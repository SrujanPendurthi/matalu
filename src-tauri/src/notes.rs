//! Granola-style meeting notes: merge what the user typed during a meeting with
//! the speaker-labeled transcript into structured notes, save the document, and
//! hand it to the UI.
//!
//! Runs on the same background thread as [`crate::diarize`], right after it —
//! speaker labels are worth waiting for, because "Ana pushed back on pricing" is
//! a note and "someone pushed back on pricing" is not.
//!
//! **The enhancement is additive, never a replacement.** The saved document
//! always carries the user's raw notes and the full transcript, whether or not
//! the model produced anything. Unlike [`crate::cleaner`], a summarizer cannot
//! be vetted against its input — a real summary paraphrases, so the word-overlap
//! guard that protects dictation is meaningless here. Keeping the source text in
//! the file is what takes its place: nothing the model writes can lose words.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::diarize::LabeledLine;

/// Tauri event carrying the finished notes document.
///
/// `{ "markdown": string | null, "path": string | null }` — `markdown` is null
/// when enhancement failed (the document was still saved), `path` is null when
/// even the save failed.
pub const NOTES_RESULT_EVENT: &str = "notes_result";

/// What `notes.py` prints on success.
#[derive(Deserialize)]
struct NotesReply {
    markdown: String,
}

/// Render the labeled transcript as `Speaker N: text` lines.
///
/// Matches the UI's naming (`ui/index.html::nameFor`) so the saved file reads
/// the same as the window it came from — including `Speaker ?` for unlabeled
/// lines, which is what a failed diarization produces.
fn transcript_markdown(labeled: &[LabeledLine]) -> String {
    labeled
        .iter()
        .map(|l| {
            let who = if l.speaker < 0 {
                "Speaker ?".to_string()
            } else {
                format!("Speaker {}", l.speaker + 1)
            };
            format!("{who}: {}", l.text)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Assemble the saved document. `enhanced` is `None` when the model was
/// unavailable or failed — the raw notes and transcript are written regardless.
fn document(enhanced: Option<&str>, notes: &str, transcript: &str) -> String {
    let notes = notes.trim();
    let mut out = String::new();
    match enhanced {
        Some(md) => out.push_str(md.trim()),
        None => out.push_str("_Notes were not generated (the notes model was unavailable)._"),
    }
    out.push_str("\n\n## My notes\n\n");
    out.push_str(if notes.is_empty() { "_(none written)_" } else { notes });
    out.push_str("\n\n## Transcript\n\n");
    out.push_str(transcript.trim());
    out.push('\n');
    out
}

/// Generate notes, save the document, and emit it. Intended to run on a
/// background thread — the model loads on demand and takes tens of seconds.
pub fn run(app: AppHandle, notes: String, labeled: Vec<LabeledLine>) {
    if labeled.is_empty() {
        tracing::info!("no transcript lines; skipping notes");
        return;
    }
    let transcript = transcript_markdown(&labeled);

    let enhanced = match enhance(&notes, &transcript) {
        Ok(md) => {
            tracing::info!(chars = md.len(), "meeting notes generated");
            Some(md)
        }
        Err(e) => {
            tracing::warn!(error = %e, "notes generation failed; saving raw notes + transcript");
            None
        }
    };

    let doc = document(enhanced.as_deref(), &notes, &transcript);
    let path = match save(&app, &doc) {
        Ok(p) => {
            tracing::info!(path = %p.display(), "meeting notes saved");
            Some(p.to_string_lossy().into_owned())
        }
        Err(e) => {
            tracing::warn!(error = %e, "failed to save meeting notes");
            None
        }
    };

    if let Err(e) = app.emit(
        NOTES_RESULT_EVENT,
        serde_json::json!({ "markdown": enhanced, "path": path }),
    ) {
        tracing::warn!(error = %e, "failed to emit notes_result");
    }
}

/// Run `sidecar/notes.py` over the notes + transcript.
fn enhance(notes: &str, transcript: &str) -> anyhow::Result<String> {
    let python = std::env::var("MATALU_PYTHON").unwrap_or_else(|_| "python3".into());
    // Dev path, anchored to the crate dir like the ASR sidecar and the diarizer
    // (cargo tauri dev runs with CWD = src-tauri/).
    //
    // ponytail: not PyInstaller-bundled. A packaged app therefore saves the
    // document unenhanced. Bundling = a new .spec + build_sidecar.sh + an
    // externalBin entry + a committed stub; do it before shipping this.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../sidecar/notes.py");

    let mut child = Command::new(&python)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let req = serde_json::json!({ "notes": notes, "transcript": transcript });
    child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("no stdin on notes.py"))?
        .write_all(serde_json::to_string(&req)?.as_bytes())?;

    let out = child.wait_with_output()?;
    if !out.status.success() {
        anyhow::bail!("notes.py exited {}", out.status);
    }
    let reply: NotesReply = serde_json::from_slice(&out.stdout)?;
    Ok(reply.markdown)
}

/// Write the document to a timestamped `.md` in the user's Documents folder,
/// the same place (and shape) as [`crate::commands::save_transcript`].
fn save(app: &AppHandle, doc: &str) -> anyhow::Result<PathBuf> {
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let dir = app.path().document_dir()?;
    let path = dir.join(format!("matalu-notes-{ts}.md"));
    std::fs::write(&path, doc)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{document, transcript_markdown};
    use crate::diarize::LabeledLine;

    fn line(speaker: i32, text: &str) -> LabeledLine {
        LabeledLine { speaker, text: text.into() }
    }

    /// Speaker ids are 0-based clusters shown 1-based, and `-1` is the unlabeled
    /// case a failed diarization produces for *every* line.
    #[test]
    fn transcript_renders_speakers_like_the_ui() {
        let out = transcript_markdown(&[line(0, "hello"), line(1, "hi"), line(-1, "who?")]);
        assert_eq!(out, "Speaker 1: hello\nSpeaker 2: hi\nSpeaker ?: who?");
    }

    /// The whole safety property: a failed model must not cost the user their
    /// notes or the transcript.
    #[test]
    fn a_failed_enhancement_still_keeps_the_notes_and_transcript() {
        let doc = document(None, "- pricing pushback", "Speaker 1: too expensive");
        assert!(doc.contains("- pricing pushback"), "{doc}");
        assert!(doc.contains("Speaker 1: too expensive"), "{doc}");
        assert!(doc.contains("not generated"), "{doc}");
    }

    #[test]
    fn sections_appear_in_order() {
        let doc = document(Some("## Summary\nShipped."), "- ship date", "Speaker 1: Thursday");
        let summary = doc.find("## Summary").expect("summary");
        let mine = doc.find("## My notes").expect("my notes");
        let transcript = doc.find("## Transcript").expect("transcript");
        assert!(summary < mine && mine < transcript, "{doc}");
    }

    /// An empty notes pane is the common case for a call you only recorded.
    #[test]
    fn empty_notes_do_not_produce_a_blank_section() {
        let doc = document(None, "   ", "Speaker 1: hi");
        assert!(doc.contains("_(none written)_"), "{doc}");
    }
}
