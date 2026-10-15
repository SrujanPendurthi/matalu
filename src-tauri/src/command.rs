//! Voice commands: turn "open Chrome" into something that happens.
//!
//! Two tiers, and the split is about latency as much as reliability. The ~20
//! phrases below are the ones said fifty times a day ("new tab", "undo"), and
//! they resolve in a table lookup — no model, no load, no chance of a
//! hallucinated action. Everything else falls through to [`crate::agent`], which
//! writes AppleScript and costs seconds.
//!
//! Nothing here ever types text. An utterance that reaches this module has
//! already been recognized as an instruction ([`crate::wake`]); if it cannot be
//! turned into an action, the user is told and **nothing happens** — typing a
//! half-understood command into whatever has focus is the failure the wake
//! phrase exists to prevent.

use std::path::PathBuf;
use std::process::Command;

use core_graphics::event::CGEventFlags;
use tauri::{AppHandle, Emitter, Manager};

use crate::injector::InjectorHandle;

/// Tauri event carrying what a spoken command did: `{ ok: bool, summary: str }`.
pub const COMMAND_RESULT_EVENT: &str = "command_result";

/// How long the outcome stays on the pill before it hides.
const RESULT_DWELL: std::time::Duration = std::time::Duration::from_millis(1800);

/// macOS ANSI virtual key codes for the chord table.
mod key {
    pub const A: u16 = 0;
    pub const S: u16 = 1;
    pub const Z: u16 = 6;
    pub const C: u16 = 8;
    pub const V: u16 = 9;
    pub const W: u16 = 13;
    pub const T: u16 = 17;
    pub const F: u16 = 3;
    pub const R: u16 = 15;
    pub const N: u16 = 45;
    pub const LEFT_BRACKET: u16 = 33;
    pub const RIGHT_BRACKET: u16 = 30;
    pub const TAB: u16 = 48;
    pub const RETURN: u16 = 36;
    pub const ESCAPE: u16 = 53;
    pub const PAGE_UP: u16 = 116;
    pub const PAGE_DOWN: u16 = 121;
}

const CMD: CGEventFlags = CGEventFlags::CGEventFlagCommand;
const CTRL: CGEventFlags = CGEventFlags::CGEventFlagControl;
const SHIFT: CGEventFlags = CGEventFlags::CGEventFlagShift;
const NONE: CGEventFlags = CGEventFlags::CGEventFlagNull;

/// Spoken phrase → chord. Order matters only for readability; lookup is exact
/// against the normalized utterance.
///
/// Synonyms are listed rather than stemmed: the set is small and closed, and a
/// table you can read is worth more here than a clever matcher.
const CHORDS: &[(&str, u16, CGEventFlags)] = &[
    ("new tab", key::T, CMD),
    ("open a new tab", key::T, CMD),
    ("close tab", key::W, CMD),
    ("close window", key::W, CMD),
    ("new window", key::N, CMD),
    ("next tab", key::TAB, CTRL),
    ("previous tab", key::TAB, CTRL.union(SHIFT)),
    ("last tab", key::TAB, CTRL.union(SHIFT)),
    ("undo", key::Z, CMD),
    ("redo", key::Z, CMD.union(SHIFT)),
    ("save", key::S, CMD),
    ("save it", key::S, CMD),
    ("copy", key::C, CMD),
    ("paste", key::V, CMD),
    ("select all", key::A, CMD),
    ("find", key::F, CMD),
    ("search", key::F, CMD),
    ("refresh", key::R, CMD),
    ("reload", key::R, CMD),
    ("go back", key::LEFT_BRACKET, CMD),
    ("go forward", key::RIGHT_BRACKET, CMD),
    ("scroll down", key::PAGE_DOWN, NONE),
    ("scroll up", key::PAGE_UP, NONE),
    ("page down", key::PAGE_DOWN, NONE),
    ("page up", key::PAGE_UP, NONE),
    ("full screen", key::F, CMD.union(CTRL)),
    ("press enter", key::RETURN, NONE),
    ("press escape", key::ESCAPE, NONE),
];

/// Verbs that launch or focus an app, longest first so "switch to" is tried
/// before "switch".
const OPEN_VERBS: &[&str] = &["switch to", "open up", "open", "launch", "start", "go to"];

/// What a recognized command does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Launch or focus an app by its spoken name.
    Open(String),
    /// Ask an app to quit.
    Quit(String),
    /// Post a key chord to whatever has focus.
    Key(u16, CGEventFlags),
    /// Run an Apple Shortcut by its spoken name.
    Shortcut(String),
}

/// Lowercase, drop punctuation, collapse whitespace.
fn normalize(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .flat_map(|c| c.to_lowercase())
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip a leading "the"/"a"/"my", which people say and the tables don't carry.
fn strip_article(s: &str) -> &str {
    for article in ["the ", "a ", "my "] {
        if let Some(rest) = s.strip_prefix(article) {
            return rest;
        }
    }
    s
}

/// Map an utterance (wake phrase already removed) to an action.
///
/// `None` means "not one of the fast verbs" — the caller hands it to the agent,
/// so this must not guess. Returning a wrong app is worse than returning `None`.
pub fn parse(text: &str) -> Option<Action> {
    let text = normalize(text);
    if text.is_empty() {
        return None;
    }

    // Chords first: "close window" must not be read as "close <app named
    // window>", and "search" must not be read as an app name.
    if let Some(&(_, code, flags)) = CHORDS.iter().find(|(phrase, ..)| *phrase == text) {
        return Some(Action::Key(code, flags));
    }

    if let Some(rest) = text.strip_prefix("quit ") {
        let app = strip_article(rest).trim();
        if !app.is_empty() {
            return Some(Action::Quit(app.to_string()));
        }
    }

    if let Some(rest) = text.strip_prefix("run ") {
        // "run the take a break shortcut" → "take a break"
        let name = strip_article(rest).trim().trim_end_matches(" shortcut").trim();
        if !name.is_empty() {
            return Some(Action::Shortcut(name.to_string()));
        }
    }

    for verb in OPEN_VERBS {
        if let Some(rest) = text.strip_prefix(&format!("{verb} ")) {
            let app = strip_article(rest).trim();
            if !app.is_empty() {
                return Some(Action::Open(app.to_string()));
            }
        }
    }

    None
}

/// Directories macOS keeps applications in.
fn app_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![PathBuf::from("/Applications"), PathBuf::from("/System/Applications")];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join("Applications"));
    }
    // Utilities is a real directory people launch things from.
    dirs.push(PathBuf::from("/System/Applications/Utilities"));
    // Finder and friends live here and nowhere else — without it "open finder"
    // falls through to the fuzzy tier and can land on FindMy.
    dirs.push(PathBuf::from("/System/Library/CoreServices"));
    dirs
}

/// Every installed app's display name (no `.app`).
///
/// Rescanned per command rather than cached: it takes ~1 ms, and a cache would
/// mean a freshly installed app is invisible until relaunch.
pub fn installed_apps() -> Vec<String> {
    let mut out = Vec::new();
    for dir in app_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(stem) = name.strip_suffix(".app") {
                out.push(stem.to_string());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Resolve a spoken app name to an installed app.
///
/// Deliberately *not* `open -a <spoken>`: LaunchServices matches loosely enough
/// to launch something the user didn't ask for, and a wrong app opening is a
/// worse outcome than being told the name wasn't recognized.
pub fn resolve_app(spoken: &str) -> Option<String> {
    let want = normalize(spoken);
    if want.is_empty() {
        return None;
    }
    let apps = installed_apps();

    let scored = |name: &String| -> Option<(usize, usize)> {
        let norm = normalize(name);
        if norm == want {
            return Some((0, name.len()));
        }
        // "chrome" → "Google Chrome": a spoken name is usually a word out of the
        // real one, so containment beats edit distance here.
        if norm.split_whitespace().any(|w| w == want) {
            return Some((1, name.len()));
        }
        if norm.contains(&want) {
            return Some((2, name.len()));
        }
        // Last resort for a mis-transcribed name ("safari" → "safri"). The
        // budget scales with length because a short name is one edit away from a
        // *different* app: "finder" and "findmy" differ by 2, and launching the
        // wrong one is exactly the failure this tier is supposed to avoid.
        let budget = if want.len() <= 7 { 1 } else { 2 };
        let d = crate::wake::distance(&norm, &want);
        (d <= budget).then_some((3 + d, name.len()))
    };

    apps.iter()
        .filter_map(|a| scored(a).map(|s| (s, a)))
        // Shortest name breaks a tie: "Mail" over "Mailbox Pro" for "mail".
        .min_by_key(|&((rank, len), _)| (rank, len))
        .map(|(_, a)| a.clone())
}

/// Apple Shortcuts the user has, via the `shortcuts` CLI.
fn shortcut_names() -> Vec<String> {
    let Ok(out) = Command::new("shortcuts").arg("list").output() else { return Vec::new() };
    String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().to_string()).collect()
}

/// Resolve a spoken shortcut name against the installed ones. Same containment
/// ranking as apps; `None` when nothing is close.
fn resolve_shortcut(spoken: &str) -> Option<String> {
    let want = normalize(spoken);
    shortcut_names()
        .into_iter()
        .filter(|n| !n.is_empty())
        .filter_map(|n| {
            let norm = normalize(&n);
            let rank = if norm == want {
                0
            } else if norm.contains(&want) || want.contains(&norm) {
                1
            } else if crate::wake::distance(&norm, &want) <= 2 {
                2
            } else {
                return None;
            };
            Some(((rank, n.len()), n))
        })
        .min_by_key(|&((rank, len), _)| (rank, len))
        .map(|(_, n)| n)
}

/// Execute an action. Returns the line shown on the pill.
fn execute(action: Action, injector: Option<&InjectorHandle>) -> Result<String, String> {
    match action {
        Action::Open(spoken) => {
            let app = resolve_app(&spoken).ok_or_else(|| format!("no app named \"{spoken}\""))?;
            Command::new("open")
                .arg("-a")
                .arg(&app)
                .status()
                .map_err(|e| format!("could not open {app}: {e}"))?;
            Ok(format!("opened {app}"))
        }
        Action::Quit(spoken) => {
            let app = resolve_app(&spoken).ok_or_else(|| format!("no app named \"{spoken}\""))?;
            osascript(&format!("tell application \"{app}\" to quit"))?;
            Ok(format!("quit {app}"))
        }
        Action::Key(code, flags) => {
            let injector = injector.ok_or("text injection is unavailable")?;
            injector.key(code, flags);
            Ok("done".to_string())
        }
        Action::Shortcut(spoken) => {
            let name =
                resolve_shortcut(&spoken).ok_or_else(|| format!("no shortcut \"{spoken}\""))?;
            let out = Command::new("shortcuts")
                .arg("run")
                .arg(&name)
                .output()
                .map_err(|e| format!("could not run {name}: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "shortcut \"{name}\" failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(format!("ran {name}"))
        }
    }
}

/// Run one AppleScript. Shared by [`execute`] and the agent fallback.
pub fn osascript(script: &str) -> Result<String, String> {
    let out = Command::new("osascript")
        .arg("-e")
        .arg(script)
        .output()
        .map_err(|e| format!("osascript failed to start: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Handle one spoken command, end to end. Runs on a spawned thread — an app
/// launch or an agent round trip must not block the session.
pub fn run(app: &AppHandle, injector: Option<InjectorHandle>, text: String) {
    let outcome = match parse(&text) {
        Some(action) => {
            tracing::info!(?action, "voice command");
            execute(action, injector.as_ref())
        }
        None => {
            tracing::info!(text = %text, "no fast verb matched; asking the agent");
            crate::agent::handle(&text)
        }
    };

    let (ok, summary) = match outcome {
        Ok(s) => (true, s),
        Err(e) => {
            tracing::warn!(error = %e, text = %text, "voice command failed");
            (false, e)
        }
    };
    let _ = app.emit(COMMAND_RESULT_EVENT, serde_json::json!({ "ok": ok, "summary": summary }));

    // The pill was left up by `Session::finish_dictation` so the outcome has
    // somewhere to appear. Hold it long enough to read, then hide it — this is
    // the one place a dictation window ends without the session doing it.
    std::thread::sleep(RESULT_DWELL);
    if let Some(win) = app.get_webview_window("pill") {
        let _ = win.hide();
    }
}

#[cfg(test)]
mod tests {
    use super::{key, parse, resolve_app, Action, CMD, CTRL, SHIFT};

    #[test]
    fn chords_match_exactly_and_ignore_punctuation() {
        assert_eq!(parse("new tab"), Some(Action::Key(key::T, CMD)));
        assert_eq!(parse("New Tab!"), Some(Action::Key(key::T, CMD)));
        assert_eq!(parse("undo"), Some(Action::Key(key::Z, CMD)));
        assert_eq!(parse("redo"), Some(Action::Key(key::Z, CMD.union(SHIFT))));
        assert_eq!(parse("previous tab"), Some(Action::Key(key::TAB, CTRL.union(SHIFT))));
    }

    /// A chord phrase must win over the open/quit verbs it starts with —
    /// otherwise "close window" launches a search for an app called "window".
    #[test]
    fn chord_phrases_beat_the_verb_prefixes() {
        assert_eq!(parse("close window"), Some(Action::Key(key::W, CMD)));
        assert_eq!(parse("close tab"), Some(Action::Key(key::W, CMD)));
        assert_eq!(parse("open a new tab"), Some(Action::Key(key::T, CMD)));
    }

    #[test]
    fn open_verbs_are_synonyms() {
        for text in ["open Chrome", "launch chrome", "switch to Chrome", "open up the chrome"] {
            assert_eq!(parse(text), Some(Action::Open("chrome".into())), "{text}");
        }
    }

    #[test]
    fn quit_and_shortcuts_parse() {
        assert_eq!(parse("quit Safari"), Some(Action::Quit("safari".into())));
        assert_eq!(parse("run Take a Break"), Some(Action::Shortcut("take a break".into())));
        assert_eq!(
            parse("run the take a break shortcut"),
            Some(Action::Shortcut("take a break".into()))
        );
    }

    /// `None` is the agent-fallback trigger, so it has to mean "not a fast
    /// verb" and nothing else. A bare verb is not an action.
    #[test]
    fn anything_else_falls_through_to_the_agent() {
        assert_eq!(parse("send an email to John saying hello"), None);
        assert_eq!(parse(""), None);
        assert_eq!(parse("open"), None);
        assert_eq!(parse("what time is it"), None);
    }

    /// Resolution reads the real filesystem. Finder ships on every Mac, so this
    /// is stable; the negative case is what actually matters — a wrong app
    /// launching is worse than being told the name wasn't recognized.
    #[test]
    fn app_resolution_prefers_a_real_app_and_refuses_nonsense() {
        assert_eq!(resolve_app("finder").as_deref(), Some("Finder"));
        assert_eq!(resolve_app("zzzzqqqx not an app"), None);
        assert_eq!(resolve_app(""), None);
        // Two real apps one edit apart. A budget wide enough to cover a
        // mis-transcription is wide enough to launch the neighbour.
        assert_ne!(resolve_app("finder").as_deref(), Some("FindMy"));
    }
}
