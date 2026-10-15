//! Dictation session state machine: turns hotkey presses into "listening"
//! windows, gates whether real audio reaches the sidecar, and routes transcript
//! events to the text injector.
//!
//! States:
//! - **Idle**: the audio gate feeds *silence* to the sidecar (keeps it warm and
//!   lets its VAD stay reset); transcript events are ignored — no typing.
//! - **Listening**: real audio flows; partials type live, a VAD `final` commits
//!   an utterance mid-session.
//! - **Draining**: the user ended the session; we switch the gate back to
//!   silence but keep routing to the injector briefly so the sidecar's trailing
//!   `final` (flushed by the incoming silence) commits the last words. A
//!   watchdog forces Idle if that `final` never arrives.
//!
//! Idle feeds *silence* rather than cutting the stream so we never send real
//! speech to the model when the user isn't dictating (privacy), while the
//! sidecar's existing silence-VAD segmentation keeps working unchanged.
//!
//! ## Buffered cleanup (the Wispr-Flow shape)
//!
//! With the [`crate::cleaner`] stage enabled, nothing types while you speak.
//! Committed utterances accumulate in [`Session::utterance_buf`] and the whole
//! press→release window is cleaned and pasted as **one** edit on release. That
//! full-window context is what lets a self-correction spanning two sentences be
//! repaired at all — "ship it Tuesday, no wait, Thursday" is unfixable once
//! "Tuesday" has already been typed. The UI and pill still show raw partials
//! live (they read the app-wide `transcript` emit), so there is still feedback.
//!
//! With cleanup off, the original live-partial behavior is used verbatim.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use matalu::events::TranscriptEvent;
use tauri::{AppHandle, Emitter, Manager};

use crate::cleaner::Cleaner;
use crate::diarize::{self, Line};
use crate::injector::InjectorHandle;
use crate::notes;
use crate::pipeline::{gate, MeetingRecorder};
use matalu::audio;

/// Flush and paste mid-session once the buffer passes this many characters, so
/// a long dictation isn't minutes of nothing appearing. Costs the full-context
/// benefit at the seam, which is why it sits well above a normal utterance
/// (~600 chars is roughly 100 words, or 40 s of continuous speech).
///
/// It also bounds cleanup latency: generation cost scales with length, so at
/// this cap a flush cleans in ~4 s rather than the ~13 s a 2000-char buffer
/// would need. See `TIMEOUT_PER_CHAR` in [`crate::cleaner`].
const MAX_BUFFER_CHARS: usize = 600;

/// Tauri event carrying `{ "listening": bool }` for the UI status indicator.
pub const STATUS_EVENT: &str = "status";

/// Tauri event carrying `{ "detected": bool, "app": Option<String> }` when the
/// detector sees a conferencing app start or stop capturing the mic.
pub const MEETING_HINT_EVENT: &str = "meeting_hint";

/// Tauri event carrying `{ "message": String }` when a meeting starts degraded —
/// today, the configured Aggregate Device is missing so only the user's side of
/// the call will be transcribed. Separate from `meeting_hint` (which the
/// detector owns) so neither can clobber the other's meaning.
pub const MEETING_WARNING_EVENT: &str = "meeting_warning";

/// How the hotkey drives sessions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Hold to talk: press starts, release ends.
    PushToTalk,
    /// Tap to toggle listening on/off.
    Toggle,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Idle,
    Listening,
    Draining,
}

pub struct Session {
    state: Mutex<State>,
    mode: Mutex<Mode>,
    /// True once the sidecar is warm and mic capture is live. Activation before
    /// this is ignored (the pipeline can't hear anything yet).
    ready: Arc<AtomicBool>,
    /// Meeting-transcript mode: capture runs continuously, transcripts fill the
    /// window but are **not** injected, and the dictation hotkey is ignored.
    meeting: AtomicBool,
    /// A conferencing app is capturing the mic right now (see
    /// [`crate::meeting_detect`]). Detection only — it changes what the tray
    /// offers and nothing else. Never starts or stops a recording.
    meeting_detected: AtomicBool,
    /// Records the meeting audio to a WAV and tracks meeting-relative time, for
    /// post-hoc diarization on stop.
    recorder: Arc<MeetingRecorder>,
    /// Which device the capture thread should be on. Meeting mode repoints this
    /// at [`Session::meeting_device`] and restores [`Session::base_device`] on
    /// stop; the capture thread notices within one poll (~2 s) and reopens.
    capture_device: audio::DeviceRequest,
    /// The startup pin (`MATALU_INPUT_DEVICE`), restored when a meeting ends so
    /// a meeting does not permanently override it. `None` = follow the default.
    base_device: Option<String>,
    /// User setting: the Aggregate Device (mic + system audio) to capture during
    /// a meeting, so both sides of the call are heard. Empty/`None` = stay on
    /// whatever capture is already using.
    meeting_device: Mutex<Option<String>>,
    /// Committed meeting lines with timing, accumulated while `meeting`.
    meeting_lines: Mutex<Vec<Line>>,
    /// What the user is typing in the notes pane during a meeting, pushed here
    /// (debounced) by the frontend. Rust holds it because `stop_meeting` fires
    /// from the tray — asking the frontend for it at that point would mean a
    /// round trip the stop path has no way to wait for.
    notes: Mutex<String>,
    /// Read by the audio gate thread; one of [`gate::NONE`]/[`gate::SILENCE`]/
    /// [`gate::REAL`]. Drives what the sidecar hears per dictation phase.
    gate: Arc<AtomicU8>,
    /// None when injection is disabled/unavailable (UI still updates).
    injector: Option<InjectorHandle>,
    /// Downstream filler/grammar cleanup. `None` when unavailable — the
    /// dictation then types live and raw, exactly as before this stage existed.
    cleaner: Option<Arc<Cleaner>>,
    /// User setting. Off restores the live-partial behavior even with a cleaner.
    cleanup: AtomicBool,
    /// Committed utterances for the current dictation, joined and cleaned as one
    /// unit on release. Also used, regardless of the cleanup setting, once the
    /// current utterance is known to be a command.
    utterance_buf: Mutex<Vec<String>>,
    /// This dictation opened with the wake phrase, so it is an instruction and
    /// not text. Set as soon as a partial matches, which is what keeps the
    /// command from reaching the target app.
    command: AtomicBool,
    app: AppHandle,
    /// Last uncommitted partial text (for the drain watchdog fallback).
    last_partial: Mutex<Option<String>>,
    /// Invalidates stale drain watchdogs across rapid start/stop.
    drain_gen: AtomicU64,
    /// How long to wait in Draining for the trailing `final` before forcing Idle.
    drain_timeout: Duration,
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        app: AppHandle,
        injector: Option<InjectorHandle>,
        cleaner: Option<Arc<Cleaner>>,
        cleanup: bool,
        gate: Arc<AtomicU8>,
        recorder: Arc<MeetingRecorder>,
        capture_device: audio::DeviceRequest,
        base_device: Option<String>,
        meeting_device: Option<String>,
        mode: Mode,
        silence_ms: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::Idle),
            mode: Mutex::new(mode),
            ready: Arc::new(AtomicBool::new(false)),
            meeting: AtomicBool::new(false),
            meeting_detected: AtomicBool::new(false),
            recorder,
            capture_device,
            base_device,
            meeting_device: Mutex::new(meeting_device.filter(|s| !s.is_empty())),
            meeting_lines: Mutex::new(Vec::new()),
            notes: Mutex::new(String::new()),
            gate,
            injector,
            cleaner,
            cleanup: AtomicBool::new(cleanup),
            utterance_buf: Mutex::new(Vec::new()),
            command: AtomicBool::new(false),
            app,
            last_partial: Mutex::new(None),
            drain_gen: AtomicU64::new(0),
            // Give the sidecar time to flush a trailing `final` after we start
            // feeding silence (its VAD needs SILENCE_MS of quiet first).
            drain_timeout: Duration::from_millis(silence_ms + 800),
        })
    }

    pub fn set_mode(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }

    pub fn set_cleanup(&self, on: bool) {
        self.cleanup.store(on, Ordering::Relaxed);
    }

    pub fn set_meeting_device(&self, name: Option<String>) {
        *self.meeting_device.lock().unwrap() = name.filter(|s| !s.is_empty());
    }

    /// Whether this dictation buffers for cleanup instead of typing live.
    /// Requires both a working cleaner and the user setting.
    fn cleanup_on(&self) -> bool {
        self.cleaner.is_some() && self.cleanup.load(Ordering::Relaxed)
    }

    /// Mark the pipeline ready (sidecar warm + mic capturing). Until this is
    /// called, activation is ignored so the "listening" indicator can't lie.
    pub fn mark_ready(self: &Arc<Self>) {
        self.ready.store(true, Ordering::Relaxed);
        // Start loading the cleanup model now rather than on the first hotkey
        // press. Cold start is ~5.5 s and `Cleaner::clean` does not wait, so
        // warming only on press means the *first* dictation of the app's life
        // silently skips cleanup unless it happens to run longer than the load.
        if let Some(c) = &self.cleaner {
            c.warm();
        }
        let _ = self
            .app
            .emit(STATUS_EVENT, serde_json::json!({ "listening": false, "state": "ready" }));
        tracing::info!("session: ready (mic live, model warm)");
    }

    // --- meeting transcript mode ---------------------------------------------

    /// Replace the notes buffer. Called (debounced) from the notes pane; the
    /// frontend is the source of truth while a meeting runs.
    pub fn set_notes(&self, text: String) {
        *self.notes.lock().unwrap() = text;
    }

    pub fn is_meeting(&self) -> bool {
        self.meeting.load(Ordering::Relaxed)
    }

    pub fn meeting_detected(&self) -> bool {
        self.meeting_detected.load(Ordering::Relaxed)
    }

    /// Record what the detector saw and surface it — tray label plus a hint in
    /// the transcript window. Deliberately does **not** touch the recording.
    pub fn set_meeting_detected(&self, app_name: Option<&'static str>) {
        self.meeting_detected.store(app_name.is_some(), Ordering::Relaxed);
        let _ = self.app.emit(
            MEETING_HINT_EVENT,
            serde_json::json!({ "detected": app_name.is_some(), "app": app_name }),
        );
        crate::tray::sync_label(&self.app);
    }

    /// Start meeting transcription: capture continuously (gate always `REAL`),
    /// show the transcript window, and stop injecting. No-op until the pipeline
    /// is ready (mic live + model warm).
    pub fn start_meeting(self: &Arc<Self>) {
        if !self.ready.load(Ordering::Relaxed) {
            tracing::warn!("meeting ignored: pipeline still warming up (model loading)");
            let _ = self.app.emit(
                STATUS_EVENT,
                serde_json::json!({ "listening": false, "state": "warming" }),
            );
            return;
        }
        self.meeting.store(true, Ordering::Relaxed);
        *self.state.lock().unwrap() = State::Listening;
        self.meeting_lines.lock().unwrap().clear();
        self.notes.lock().unwrap().clear();
        self.use_meeting_device();
        // Record the meeting audio for post-hoc diarization (best-effort — if
        // recording can't start, the meeting still transcribes, just unlabeled).
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let wav = std::env::temp_dir().join(format!("matalu-meeting-{ts}.wav"));
        if let Err(e) = self.recorder.start(&wav) {
            tracing::warn!(error = %e, "failed to start meeting recorder; transcript will be unlabeled");
        }
        self.gate.store(gate::REAL, Ordering::Relaxed);
        if let Some(win) = self.app.get_webview_window("main") {
            let _ = win.show();
            let _ = win.set_focus();
        }
        let _ = self
            .app
            .emit(STATUS_EVENT, serde_json::json!({ "listening": true, "state": "meeting" }));
        tracing::info!("session: meeting transcript started");
    }

    /// Stop meeting transcription: idle the capture, keep the window up, and
    /// kick off post-hoc diarization on a background thread (loads models,
    /// takes seconds) which emits the labeled transcript when done.
    pub fn stop_meeting(self: &Arc<Self>) {
        self.meeting.store(false, Ordering::Relaxed);
        // Restore the startup pin, not `None` — a meeting must not permanently
        // override MATALU_INPUT_DEVICE.
        *self.capture_device.lock().unwrap() = self.base_device.clone();
        *self.state.lock().unwrap() = State::Idle;
        self.gate.store(gate::NONE, Ordering::Relaxed);
        self.emit_status(false);
        tracing::info!("session: meeting transcript stopped");

        let wav = self.recorder.stop();
        let lines = std::mem::take(&mut *self.meeting_lines.lock().unwrap());
        let notes = std::mem::take(&mut *self.notes.lock().unwrap());
        match wav {
            Some(wav) if !lines.is_empty() => {
                let app = self.app.clone();
                // Diarize first, then write the notes from the labeled lines:
                // "Ana pushed back on pricing" needs the speaker tags, and both
                // stages are slow model loads that must stay off this thread.
                std::thread::spawn(move || {
                    let labeled = diarize::run(app.clone(), wav, lines);
                    notes::run(app, notes, labeled);
                });
            }
            _ => tracing::info!("no meeting audio/lines to diarize"),
        }
    }

    /// Point capture at the configured Aggregate Device for the meeting.
    ///
    /// Warns *before* the fact when the device is missing. Capture falls back to
    /// the bare mic on its own, which still produces a transcript — of the
    /// user's half of the call only, indistinguishable from a working one. That
    /// silence is the whole reason this checks up front instead of trusting the
    /// fallback's log line.
    fn use_meeting_device(&self) {
        let Some(name) = self.meeting_device.lock().unwrap().clone() else {
            return;
        };
        if audio::input_device_exists(&name) {
            *self.capture_device.lock().unwrap() = Some(name.clone());
            tracing::info!(device = %name, "meeting: capturing the configured device");
            return;
        }
        tracing::warn!(
            device = %name,
            "meeting device not found; capturing the current mic — this transcript will \
             only have your side of the call"
        );
        let _ = self.app.emit(
            MEETING_WARNING_EVENT,
            serde_json::json!({
                "message": format!(
                    "\u{201c}{name}\u{201d} isn\u{2019}t available \u{2014} recording your microphone only,                      so the other participants won\u{2019}t be transcribed."
                )
            }),
        );
    }

    // --- hotkey entry points -------------------------------------------------

    /// Hotkey pressed.
    pub fn on_press(self: &Arc<Self>) {
        if self.meeting.load(Ordering::Relaxed) {
            return; // dictation hotkey is inert while a meeting is recording
        }
        let mode = *self.mode.lock().unwrap();
        match mode {
            Mode::PushToTalk => self.start(),
            Mode::Toggle => {
                let listening = matches!(*self.state.lock().unwrap(), State::Listening);
                if listening {
                    self.stop();
                } else {
                    self.start();
                }
            }
        }
    }

    /// Hotkey released (only meaningful for push-to-talk).
    pub fn on_release(self: &Arc<Self>) {
        if self.meeting.load(Ordering::Relaxed) {
            return;
        }
        if *self.mode.lock().unwrap() == Mode::PushToTalk {
            self.stop();
        }
    }

    // --- transitions ---------------------------------------------------------

    fn start(self: &Arc<Self>) {
        if !self.ready.load(Ordering::Relaxed) {
            tracing::warn!("activation ignored: pipeline still warming up (model loading)");
            let _ = self.app.emit(
                STATUS_EVENT,
                serde_json::json!({ "listening": false, "state": "warming" }),
            );
            return;
        }
        let mut st = self.state.lock().unwrap();
        if *st == State::Listening {
            return; // idempotent: ignore key-repeat / double-press
        }
        *st = State::Listening;
        self.drain_gen.fetch_add(1, Ordering::Relaxed); // cancel any pending drain
        *self.last_partial.lock().unwrap() = None;
        self.utterance_buf.lock().unwrap().clear();
        self.command.store(false, Ordering::Relaxed);
        if let Some(i) = &self.injector {
            i.reset();
        }
        // Load the cleanup model now: the seconds spent speaking hide the load,
        // so the cleanup at the end of this utterance is already warm.
        if let Some(c) = &self.cleaner {
            c.warm();
        }
        self.gate.store(gate::REAL, Ordering::Relaxed);
        drop(st);
        self.emit_status(true);
        self.set_pill(true);
        tracing::info!("session: listening");
    }

    fn stop(self: &Arc<Self>) {
        let mut st = self.state.lock().unwrap();
        if *st != State::Listening {
            return;
        }
        *st = State::Draining;
        self.gate.store(gate::SILENCE, Ordering::Relaxed); // sidecar now gets silence
        let gen = self.drain_gen.fetch_add(1, Ordering::Relaxed) + 1;
        drop(st);
        self.emit_status(false);
        tracing::info!("session: draining");
        self.spawn_drain_watchdog(gen);
    }

    /// After `drain_timeout`, if still Draining under the same generation, commit
    /// whatever partial we last saw and force Idle (the trailing `final` was lost).
    fn spawn_drain_watchdog(self: &Arc<Self>, gen: u64) {
        let me = Arc::clone(self);
        let timeout = self.drain_timeout;
        std::thread::spawn(move || {
            std::thread::sleep(timeout);
            let mut st = me.state.lock().unwrap();
            if *st != State::Draining || me.drain_gen.load(Ordering::Relaxed) != gen {
                return; // superseded by a newer session, or already finished
            }
            *st = State::Idle;
            me.gate.store(gate::NONE, Ordering::Relaxed); // stop feeding the sidecar
            drop(st);
            // The trailing `final` never arrived; the last partial is the best
            // record of what was said. Route it through the same exit as the
            // normal path so buffered text still gets cleaned and pasted.
            let salvaged = me.last_partial.lock().unwrap().take();
            match (me.buffering(), salvaged) {
                (true, Some(text)) => me.utterance_buf.lock().unwrap().push(text),
                (false, Some(text)) => {
                    if let Some(i) = &me.injector {
                        i.commit(text);
                    }
                }
                (_, None) => {
                    if let Some(i) = &me.injector {
                        i.reset();
                    }
                }
            }
            me.emit_status(false);
            me.finish_dictation();
            tracing::info!("session: drain watchdog forced idle");
        });
    }

    /// The single exit from a dictation window, reached from both the trailing
    /// `final` and the drain watchdog. With cleanup on, joins the buffered
    /// utterances, cleans them, and pastes the result as one edit; otherwise the
    /// text is already in the target app and this only hides the pill.
    ///
    /// Runs the clean off-thread — it blocks on the model for a few hundred ms.
    fn finish_dictation(self: &Arc<Self>) {
        if self.commanding() {
            self.command.store(false, Ordering::Relaxed);
            // The pill stays up: an app launch or an agent round trip happens
            // after the key is released, and `command::run` hides it once the
            // outcome has been on screen long enough to read.
            let _ = self
                .app
                .emit(STATUS_EVENT, serde_json::json!({ "listening": false, "state": "command" }));
            // Strip the wake phrase again here rather than caching the remainder
            // from the partial: the partial that tripped the flag was a prefix of
            // the utterance, and the words after it were still being spoken.
            let raw = self.take_buffer();
            let instruction = crate::wake::strip_wake(&raw).unwrap_or(raw);
            let app = self.app.clone();
            let injector = self.injector.clone();
            // Off-thread: an app launch, an osascript round trip, or an agent
            // model load must not block the transcript stream.
            std::thread::spawn(move || crate::command::run(&app, injector, instruction));
            return;
        }
        let Some(cleaner) = self.cleaner.clone().filter(|_| self.cleanup_on()) else {
            self.set_pill(false);
            return;
        };
        let raw = self.take_buffer();
        if raw.trim().is_empty() {
            self.set_pill(false);
            return;
        }
        self.spawn_clean_and_paste(cleaner, raw, true);
    }

    /// Mid-session flush so a long dictation isn't minutes of nothing appearing.
    /// Same clean-and-paste path, but the session stays live.
    fn flush_long_session(self: &Arc<Self>) {
        let Some(cleaner) = self.cleaner.clone().filter(|_| self.cleanup_on()) else {
            return;
        };
        let raw = self.take_buffer();
        if raw.trim().is_empty() {
            return;
        }
        tracing::info!(chars = raw.chars().count(), "session: flushing long dictation");
        self.spawn_clean_and_paste(cleaner, raw, false);
    }

    /// Trip the command flag if `text` opens with the wake phrase.
    ///
    /// With cleanup on nothing has been typed yet. With cleanup off, partials
    /// have been landing live, so the wake phrase is already in the user's
    /// document — `injector.partial("")` backspaces exactly what was inserted
    /// (`DiffState::step`), which is why no separate erase mechanism exists.
    fn check_wake(&self, text: &str) {
        if self.commanding() || crate::wake::strip_wake(text).is_none() {
            return;
        }
        self.command.store(true, Ordering::Relaxed);
        tracing::info!("session: command utterance");
        if let Some(i) = &self.injector {
            i.partial("");
        }
    }

    /// Is the utterance in flight an instruction rather than text?
    fn commanding(&self) -> bool {
        self.command.load(Ordering::Relaxed)
    }

    /// Hold this utterance back from the target app until the window ends.
    ///
    /// True for cleanup (the whole window is pasted as one edit) and **also for
    /// a command whatever the cleanup setting says** — the executor needs the
    /// window as one string, and none of it may be typed. Every path that
    /// decides between the buffer and the injector must ask this one question,
    /// including the drain watchdog: salvaging a command's last partial straight
    /// to `injector.commit` is how "hey Matalu open Chrome" ends up in a
    /// document.
    fn buffering(&self) -> bool {
        self.cleanup_on() || self.commanding()
    }

    fn take_buffer(&self) -> String {
        std::mem::take(&mut *self.utterance_buf.lock().unwrap()).join(" ")
    }

    /// Clean `raw` on a worker thread and paste the result. A rejected or failed
    /// clean pastes `raw` unchanged — the user's words are never dropped.
    fn spawn_clean_and_paste(
        self: &Arc<Self>,
        cleaner: Arc<Cleaner>,
        raw: String,
        hide_pill: bool,
    ) {
        let me = Arc::clone(self);
        std::thread::spawn(move || {
            let _ = me.app.emit(
                STATUS_EVENT,
                serde_json::json!({ "listening": false, "state": "cleaning" }),
            );
            let started = std::time::Instant::now();
            let cleaned = cleaner.clean(&raw);
            let used_cleanup = cleaned.is_some();
            log_pair(&raw, cleaned.as_deref());
            let text = cleaned.unwrap_or(raw);
            tracing::info!(
                ms = started.elapsed().as_millis() as u64,
                cleaned = used_cleanup,
                "dictation cleanup finished"
            );
            if let Some(i) = &me.injector {
                i.commit(text);
            }
            if hide_pill {
                me.set_pill(false);
            }
        });
    }

    // --- transcript routing --------------------------------------------------

    /// Feed a transcript event through the session. No-op while Idle.
    pub fn on_event(self: &Arc<Self>, ev: &TranscriptEvent) {
        if self.meeting.load(Ordering::Relaxed) {
            // Meeting mode: the UI receives every event via pipeline::forward()
            // (no injection). Record each committed line with its meeting-relative
            // time span so post-hoc diarization can label it by speaker.
            if let TranscriptEvent::Final { text, .. } = ev {
                let end_ms = self.recorder.elapsed_ms();
                let mut lines = self.meeting_lines.lock().unwrap();
                let start_ms = lines.last().map(|l| l.end_ms).unwrap_or(0);
                lines.push(Line { start_ms, end_ms, text: text.clone() });
            }
            return;
        }
        let mut st = self.state.lock().unwrap();
        if *st == State::Idle {
            return;
        }
        match ev {
            TranscriptEvent::Partial { text, .. } => {
                self.check_wake(text);
                // While buffering, partials stay off the target app — the whole
                // window is pasted once at the end. They still reach the UI and
                // pill via the app-wide emit in `pipeline::forward`.
                //
                // Every branch asks `buffering()` *after* `check_wake`, never
                // before: the check can flip it, and a value read a line too
                // early re-types the wake phrase the erase just removed.
                if !self.buffering() {
                    if let Some(i) = &self.injector {
                        i.partial(text.clone());
                    }
                }
                *self.last_partial.lock().unwrap() = Some(text.clone());
            }
            TranscriptEvent::Final { text, .. } => {
                // Also checked here, not only on partials: a very short
                // utterance can be finalized before any partial carried the
                // whole phrase, and that one would otherwise be typed.
                self.check_wake(text);
                let buffering = self.buffering();
                if buffering {
                    self.utterance_buf.lock().unwrap().push(text.clone());
                } else if let Some(i) = &self.injector {
                    i.commit(text.clone());
                }
                *self.last_partial.lock().unwrap() = None;
                if *st == State::Draining {
                    *st = State::Idle;
                    self.gate.store(gate::NONE, Ordering::Relaxed); // stop feeding the sidecar
                    self.drain_gen.fetch_add(1, Ordering::Relaxed);
                    drop(st);
                    self.emit_status(false);
                    self.finish_dictation();
                    tracing::info!("session: idle (trailing final committed)");
                } else {
                    // In Listening, a VAD final just segments an utterance; stay
                    // on. Only a very long dictation forces an early paste.
                    let over_cap = buffer_over_cap(&self.utterance_buf.lock().unwrap());
                    drop(st);
                    if over_cap {
                        self.flush_long_session();
                    }
                }
            }
        }
    }

    fn emit_status(&self, listening: bool) {
        let _ = self
            .app
            .emit(STATUS_EVENT, serde_json::json!({ "listening": listening }));
    }

    /// Show/hide the floating pill overlay. Visible for the whole dictation
    /// window (Listening + Draining + cleaning); hidden once the text is pasted.
    fn set_pill(&self, visible: bool) {
        if let Some(win) = self.app.get_webview_window("pill") {
            let _ = if visible { win.show() } else { win.hide() };
        }
    }
}

/// Append one `{raw, cleaned, ts}` line to `MATALU_CLEANUP_LOG`, when set.
///
/// This is the training-data capture for the QLoRA fine-tune: use matalu
/// normally, then review the file and correct the `cleaned` side to get pairs
/// in exactly the right distribution (real Parakeet output, this user's
/// speech). Rejected cleanups log `cleaned: null` — those are the interesting
/// ones. Cleanups that changed nothing are kept too: they become the identity
/// pairs that teach the model to leave already-clean text alone.
///
/// Off unless the env var is set, and failures are silent — capture must never
/// interfere with a dictation.
fn log_pair(raw: &str, cleaned: Option<&str>) {
    let Ok(path) = std::env::var("MATALU_CLEANUP_LOG") else {
        return;
    };
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let line = serde_json::json!({ "ts": ts, "raw": raw, "cleaned": cleaned }).to_string();
    let appended = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{line}\n").as_bytes()));
    if let Err(e) = appended {
        tracing::warn!(error = %e, path, "failed to append to cleanup log");
    }
}

/// Whether the buffered dictation has grown past [`MAX_BUFFER_CHARS`], counting
/// the spaces the join will add. Pure so the threshold is testable without an
/// `AppHandle`.
fn buffer_over_cap(buf: &[String]) -> bool {
    if buf.is_empty() {
        return false;
    }
    let chars: usize = buf.iter().map(|s| s.chars().count()).sum();
    chars + buf.len() - 1 > MAX_BUFFER_CHARS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utterance(chars: usize) -> String {
        "a".repeat(chars)
    }

    #[test]
    fn empty_and_short_buffers_do_not_flush() {
        assert!(!buffer_over_cap(&[]));
        assert!(!buffer_over_cap(&[utterance(10), utterance(20)]));
        // Exactly at the cap stays — only *past* it flushes.
        assert!(!buffer_over_cap(&[utterance(MAX_BUFFER_CHARS)]));
    }

    #[test]
    fn long_dictation_flushes() {
        assert!(buffer_over_cap(&[utterance(MAX_BUFFER_CHARS + 1)]));
    }

    #[test]
    fn joining_spaces_count_toward_the_cap() {
        // Two halves sum to exactly the cap, but joining adds a space -> over.
        let halves = vec![utterance(MAX_BUFFER_CHARS / 2), utterance(MAX_BUFFER_CHARS / 2)];
        assert!(buffer_over_cap(&halves));
        // One char shorter, and the joined string lands exactly on the cap.
        let under = vec![utterance(MAX_BUFFER_CHARS / 2 - 1), utterance(MAX_BUFFER_CHARS / 2)];
        assert!(!buffer_over_cap(&under));
    }

    #[test]
    fn multibyte_utterances_count_chars_not_bytes() {
        // "é" is two bytes; a byte-based cap would flush ~2x too early.
        let text = "é".repeat(MAX_BUFFER_CHARS);
        assert!(!buffer_over_cap(&[text]));
    }
}
