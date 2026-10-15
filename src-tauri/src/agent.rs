//! The long-tail half of voice commands: a local model writes AppleScript.
//!
//! Not a GUI agent. macOS is scriptable, so "send an email to John saying the
//! deck is ready" is a code-generation problem rather than a find-the-button-and
//! -click-it problem — which matters because a bad output here is a script that
//! fails to compile, not a click landing somewhere in the user's bank tab.
//!
//! **[`vet_script`] is the safety boundary, and it is the only one.** A model
//! writing code that runs on the user's machine, triggered by speech, is one ASR
//! error away from doing something unasked. Unlike [`crate::cleaner`] there is no
//! way to check the output against the input — a script is not a subset of the
//! sentence that produced it — so the check is structural: no shell escape, no
//! destructive verbs, and no talking to apps that aren't installed.
//!
//! The child is spawned on the first fallback command and unloaded after
//! [`IDLE_DEFAULT_MS`] idle: ~4.5 GB is worth reclaiming sooner than the cleanup
//! model's 860 MB, and unlike cleanup this path is not on the dictation hot path.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Wall clock for one script generation. Generous: the model is 8B and the
/// first request also waits out the load.
const TIMEOUT_DEFAULT_MS: u64 = 30_000;
/// Unload the model after this much idle.
const IDLE_DEFAULT_MS: u64 = 300_000;
/// How long to wait for the child's `ready` line (model load, first run also
/// downloads ~4.5 GB from the Hub).
const READY_TIMEOUT: Duration = Duration::from_secs(600);
const IDLE_POLL: Duration = Duration::from_secs(30);

/// AppleScript that must never run, however it was phrased.
///
/// `do shell script` is the whole boundary in one line — with it the script can
/// do anything the user can. The rest are the irreversible verbs; a voice
/// command should never be the reason a file is gone.
const FORBIDDEN: &[&str] = &[
    "do shell script",
    "delete",
    "erase",
    "empty trash",
    "empty the trash",
    "remove",
    "shut down",
    "restart",
    "log out",
];

/// Apps a script may talk to that aren't in `/Applications`.
const ALWAYS_ALLOWED: &[&str] = &["system events", "finder", "system preferences", "system settings"];

/// Check a generated script before it runs.
///
/// `installed` is the list of app names from [`crate::command::installed_apps`].
/// Pure and unit-tested — this is the piece that must be right.
pub fn vet_script(script: &str, installed: &[String]) -> Result<(), String> {
    let trimmed = script.trim();
    if trimmed.is_empty() {
        return Err("the agent produced no script".into());
    }
    let lower = trimmed.to_lowercase();

    if let Some(bad) = FORBIDDEN.iter().find(|f| lower.contains(**f)) {
        return Err(format!("refused: the script contains \"{bad}\""));
    }

    // Every `tell application "X"` target must be a real app. A hallucinated
    // app name is the most common way a generated script is nonsense, and it is
    // also how a script would reach something the user never installed.
    let mut targets = 0usize;
    for (idx, _) in lower.match_indices("tell application") {
        let rest = &lower[idx + "tell application".len()..];
        let Some(open) = rest.find('"') else { continue };
        let Some(len) = rest[open + 1..].find('"') else { continue };
        let target = &rest[open + 1..open + 1 + len];
        targets += 1;
        let known = ALWAYS_ALLOWED.contains(&target)
            || installed.iter().any(|a| a.to_lowercase() == target);
        if !known {
            return Err(format!("refused: \"{target}\" is not an installed app"));
        }
    }

    // Something that talks to no app and opens no URL is not a command; it is
    // the model answering conversationally.
    if targets == 0 && !lower.contains("open location") {
        return Err("refused: the script does not act on any app".into());
    }
    Ok(())
}

/// The running sidecar.
struct Live {
    child: Child,
    stdin: ChildStdin,
    stdout: Receiver<String>,
    last_use: Instant,
}

impl Live {
    fn shutdown(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Agent {
    live: Mutex<Option<Live>>,
    python: String,
    script: String,
    timeout: Duration,
    idle: Duration,
}

/// The one instance. A singleton rather than a field on `Session` because the
/// agent is reached only from [`crate::command::run`], and threading a 4.5 GB
/// lazily-spawned model through the session constructor would buy nothing.
static AGENT: OnceLock<Arc<Agent>> = OnceLock::new();

fn agent() -> &'static Arc<Agent> {
    AGENT.get_or_init(|| {
        let a = Arc::new(Agent {
            live: Mutex::new(None),
            python: std::env::var("MATALU_PYTHON").unwrap_or_else(|_| "python3".into()),
            script: std::env::var("MATALU_AGENT_SIDECAR").unwrap_or_else(|_| {
                concat!(env!("CARGO_MANIFEST_DIR"), "/../sidecar/agent.py").into()
            }),
            timeout: Duration::from_millis(env_ms("MATALU_AGENT_TIMEOUT_MS", TIMEOUT_DEFAULT_MS)),
            idle: Duration::from_millis(env_ms("MATALU_AGENT_IDLE_MS", IDLE_DEFAULT_MS)),
        });
        a.clone().spawn_idle_watchdog();
        a
    })
}

/// Handle one utterance the fast verbs did not match: generate a script, vet it,
/// run it. Returns the line shown on the pill.
pub fn handle(text: &str) -> Result<String, String> {
    let script = agent().generate(text)?;
    vet_script(&script, &crate::command::installed_apps())?;
    tracing::info!(script = %script, "running generated AppleScript");
    crate::command::osascript(&script)?;
    Ok(format!("ran: {}", first_line(&script)))
}

/// Scripts are often multi-line; the pill has one line.
fn first_line(script: &str) -> String {
    script.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string()
}

impl Agent {
    /// Ask the sidecar for a script. Blocking; call from a worker thread.
    fn generate(&self, text: &str) -> Result<String, String> {
        let mut guard = self.live.lock().unwrap();
        if guard.is_none() {
            tracing::info!("starting the command agent (loads a model; first run downloads it)");
            *guard = Some(self.spawn_child().map_err(|e| format!("agent unavailable: {e}"))?);
        }
        let live = guard.as_mut().expect("just spawned");

        let req = serde_json::json!({ "text": text }).to_string();
        if writeln!(live.stdin, "{req}").and_then(|_| live.stdin.flush()).is_err() {
            drop_child(&mut guard);
            return Err("agent died while sending the request".into());
        }

        let line = match live.stdout.recv_timeout(self.timeout) {
            Ok(l) => l,
            Err(RecvTimeoutError::Timeout) => {
                // Kill it: a late reply would be paired with the *next*
                // request, which is how a desync becomes a wrong action.
                drop_child(&mut guard);
                return Err("the agent took too long".into());
            }
            Err(RecvTimeoutError::Disconnected) => {
                drop_child(&mut guard);
                return Err("the agent exited".into());
            }
        };
        live.last_use = Instant::now();
        drop(guard);

        let value: serde_json::Value =
            serde_json::from_str(&line).map_err(|e| format!("bad agent reply: {e}"))?;
        if let Some(err) = value.get("error").and_then(|e| e.as_str()) {
            return Err(format!("agent error: {err}"));
        }
        value
            .get("script")
            .and_then(|s| s.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| "agent reply had no script".to_string())
    }

    fn spawn_child(&self) -> anyhow::Result<Live> {
        let mut child = Command::new(&self.python)
            .arg(&self.script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");

        let (tx, rx) = mpsc::sync_channel::<String>(8);
        std::thread::Builder::new().name("agent-reader".into()).spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        })?;

        let ready = rx.recv_timeout(READY_TIMEOUT)?;
        if !ready.contains("\"ready\"") {
            anyhow::bail!("agent sidecar did not signal ready: {ready}");
        }
        tracing::info!("command agent ready");
        Ok(Live { child, stdin, stdout: rx, last_use: Instant::now() })
    }

    fn spawn_idle_watchdog(self: Arc<Self>) {
        std::thread::Builder::new()
            .name("agent-idle".into())
            .spawn(move || loop {
                std::thread::sleep(IDLE_POLL);
                let mut guard = self.live.lock().unwrap();
                let idle = guard.as_ref().map(|l| l.last_use.elapsed() >= self.idle);
                if idle == Some(true) {
                    tracing::info!("command agent idle; unloading");
                    drop_child(&mut guard);
                }
            })
            .expect("spawn agent-idle thread");
    }
}

fn drop_child(guard: &mut MutexGuard<'_, Option<Live>>) {
    if let Some(live) = guard.take() {
        live.shutdown();
    }
}

fn env_ms(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::vet_script;

    fn installed() -> Vec<String> {
        vec!["Google Chrome".to_string(), "Mail".to_string()]
    }

    #[test]
    fn an_ordinary_script_passes() {
        assert!(vet_script("tell application \"Google Chrome\" to activate", &installed()).is_ok());
        assert!(vet_script("open location \"https://example.com\"", &installed()).is_ok());
    }

    /// The one that matters most: with `do shell script` the boundary is gone.
    #[test]
    fn a_shell_escape_is_refused() {
        let script = "tell application \"Mail\"\ndo shell script \"rm -rf ~\"\nend tell";
        assert!(vet_script(script, &installed()).unwrap_err().contains("do shell script"));
    }

    #[test]
    fn destructive_verbs_are_refused() {
        for script in [
            "tell application \"Mail\" to delete every message",
            "tell application \"Finder\" to empty trash",
        ] {
            assert!(vet_script(script, &installed()).is_err(), "{script}");
        }
    }

    /// A hallucinated app is the usual shape of a nonsense script, and also how
    /// one would reach something the user never installed.
    #[test]
    fn an_uninstalled_target_is_refused() {
        let err =
            vet_script("tell application \"Superhuman\" to activate", &installed()).unwrap_err();
        // Reported lowercased: the match is case-insensitive, and slicing the
        // original by offsets from the lowercased copy is not sound in general.
        assert!(err.to_lowercase().contains("superhuman"), "{err}");
    }

    /// The model answering conversationally instead of acting.
    #[test]
    fn a_script_that_acts_on_nothing_is_refused() {
        assert!(vet_script("return \"I am not sure what you mean\"", &installed()).is_err());
        assert!(vet_script("   ", &installed()).is_err());
    }
}
