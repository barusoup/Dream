//! The Tessera sidecar: a long-lived Python process that turns prompts into
//! native 16x16 RGBA sprites.
//!
//! Model loading is the expensive part of Tessera inference — PyTorch, the
//! checkpoint and the frozen CLIP tower together cost far more than one
//! 16-step generation. The worker is therefore started once, kept alive
//! between prompts, and spoken to over line-delimited JSON. This module owns
//! the process, the protocol and the parsing; it deliberately knows nothing
//! about the UI.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};

/// Native sprite edge, in pixels. Tessera-small always paints a 16x16 canvas.
pub const GRID: u32 = 16;
/// Bytes in one native RGBA sprite.
pub const SPRITE_BYTES: usize = (GRID * GRID * 4) as usize;
/// Largest batch the Assets page offers.
pub const MAX_BATCH: usize = 4;
/// Decoding steps the worker runs. Fixed: the sampler is tuned, not exposed.
pub const STEPS: u32 = 16;

/// One structured message from the worker.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerEvent {
    /// The worker is still getting ready; `stage` is a short machine key.
    Loading { stage: String, message: String },
    /// The model is loaded and generation can start.
    Ready {
        model: String,
        device: String,
        dtype: String,
        grid: u32,
        params: u64,
    },
    /// One sampler step finished.
    Progress { id: u64, step: u32, total: u32 },
    /// A finished batch: native RGBA bytes, one per sprite.
    Result {
        id: u64,
        seed: u64,
        sprites: Vec<Vec<u8>>,
    },
    /// The worker reported a problem. `id` is `None` for startup failures.
    Error {
        id: Option<u64>,
        code: String,
        message: String,
    },
    /// The process ended (cleanly or not); no further results will arrive.
    Exited,
}

/// A running Tessera worker.
pub struct SpriteWorker {
    child: Child,
    stdin: ChildStdin,
    events: Receiver<WorkerEvent>,
    stopped: bool,
}

impl SpriteWorker {
    /// Start the worker, or report why it could not start.
    pub fn spawn() -> Result<Self, String> {
        Self::spawn_impl(false)
    }

    fn spawn_impl(stub: bool) -> Result<Self, String> {
        let script = worker_script().ok_or_else(|| {
            "The Tessera worker script was not found. Expected tools/tessera/worker.py next to the app or the project root.".to_string()
        })?;
        let python = python_command(&script)?;
        let mut command = Command::new(&python);
        command
            .arg("-u")
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if stub || std::env::var_os("DREAM_TESSERA_STUB").is_some_and(|value| value == "1") {
            command.arg("--stub");
        }
        hidden_console(&mut command);
        let mut child = command.spawn().map_err(|err| {
            format!(
                "Could not start {python}. Install the Tessera runtime with tools\\tessera\\setup.ps1 ({err})."
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Tessera worker has no stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Tessera worker has no stdout".to_string())?;
        let stderr = child.stderr.take();
        let (tx, events) = mpsc::channel();
        std::thread::Builder::new()
            .name("tessera-events".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let Ok(line) = line else { break };
                    if line.trim().is_empty() {
                        continue;
                    }
                    match parse_event(&line) {
                        Some(event) => {
                            if tx.send(event).is_err() {
                                break;
                            }
                        }
                        None => eprintln!("[tessera] unparsed worker line: {line}"),
                    }
                }
                let _ = tx.send(WorkerEvent::Exited);
            })
            .map_err(|err| format!("Could not start the Tessera event thread: {err}"))?;
        if let Some(stderr) = stderr {
            std::thread::Builder::new()
                .name("tessera-log".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        eprintln!("[tessera] {line}");
                    }
                })
                .ok();
        }
        eprintln!("[tessera] worker started: {}", script.display());
        Ok(Self {
            child,
            stdin,
            events,
            stopped: false,
        })
    }

    /// Queue one generation. The worker keeps the prompt's batch in order.
    pub fn generate(
        &mut self,
        id: u64,
        prompt: &str,
        count: usize,
        seed: u64,
    ) -> Result<(), String> {
        if self.stopped {
            return Err("The Tessera worker is no longer running.".to_string());
        }
        let request = json!({
            "type": "generate",
            "id": id,
            "prompt": prompt,
            "count": count.clamp(1, MAX_BATCH),
            "seed": seed,
        });
        writeln!(self.stdin, "{request}")
            .and_then(|_| self.stdin.flush())
            .map_err(|err| {
                self.stopped = true;
                format!("Could not talk to the Tessera worker: {err}")
            })
    }

    /// Drain every event that arrived since the last poll.
    pub fn poll(&mut self) -> Vec<WorkerEvent> {
        let mut out = Vec::new();
        loop {
            match self.events.try_recv() {
                Ok(event) => {
                    if event == WorkerEvent::Exited {
                        self.stopped = true;
                    }
                    out.push(event);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.stopped = true;
                    break;
                }
            }
        }
        out
    }

    /// True once the process has ended (or its pipes broke).
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Whether the process is still alive, reaped opportunistically.
    pub fn alive(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        match self.child.try_wait() {
            Ok(None) => true,
            Ok(Some(_)) | Err(_) => {
                self.stopped = true;
                false
            }
        }
    }
}

impl Drop for SpriteWorker {
    fn drop(&mut self) {
        if !self.stopped {
            let _ = self.stdin.write_all(b"{\"type\":\"quit\"}\n");
            let _ = self.stdin.flush();
        }
        // Never leave an orphaned inference process behind, whatever state the
        // pipe is in. The worker has no state worth a graceful shutdown wait.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Resolve the Python executable to run. Launchers are resolved to the real
/// interpreter they select: killing a `py.exe` wrapper on Windows would leave
/// the actual inference process orphaned.
///
/// Candidates are probed for the full Tessera dependency set, not just a
/// Python version. A machine can have several Pythons — the one with PyTorch
/// installed is the one that must run the worker, even when the `py` launcher
/// would default to a different one.
fn python_command(script: &Path) -> Result<String, String> {
    let mut candidates = Vec::new();
    if let Some(explicit) = std::env::var_os("DREAM_TESSERA_PYTHON") {
        candidates.push(explicit.to_string_lossy().into_owned());
    }
    if let Some(venv) = venv_python(script) {
        candidates.push(venv.to_string_lossy().into_owned());
    }
    #[cfg(windows)]
    if let Some(python) = py_launcher_python() {
        candidates.push(python);
    }
    candidates.extend(["python3", "python"].map(str::to_string));
    candidates.dedup();

    let mut with_torch = None;
    let mut any = None;
    for candidate in candidates {
        let Some(missing) = missing_modules(
            &candidate,
            &["torch", "transformers", "huggingface_hub", "numpy", "PIL"],
        ) else {
            continue;
        };
        if missing.is_empty() {
            return Ok(candidate);
        }
        if !missing.iter().any(|module| module == "torch") {
            with_torch.get_or_insert(candidate.clone());
        }
        any.get_or_insert(candidate);
    }
    // No candidate has everything. Prefer one with PyTorch: the worker's own
    // error then names exactly what is still missing instead of failing on
    // `torch` in a Python that was never going to be the right one.
    if let Some(candidate) = with_torch.or(any) {
        return Ok(candidate);
    }
    Err(
        "Python 3.10+ was not found. Run tools\\tessera\\setup.ps1 to install the Tessera runtime."
            .to_string(),
    )
}

/// The interpreter the Windows `py -3.12` launcher selects, as a real path.
#[cfg(windows)]
fn py_launcher_python() -> Option<String> {
    let mut command = Command::new("py");
    command
        .args(["-3.12", "-c", "import sys; print(sys.executable)"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hidden_console(&mut command);
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let path = path.trim();
    Path::new(path).is_file().then(|| path.to_string())
}

/// Which of `modules` are not importable by `program`. Uses `find_spec` rather
/// than importing, so probing a torch install does not pay torch's import cost
/// on the UI thread. `None` when the interpreter cannot run at all.
fn missing_modules(program: &str, modules: &[&str]) -> Option<Vec<String>> {
    let code = "import importlib.util,sys; print(','.join(m for m in sys.argv[1:] if importlib.util.find_spec(m) is None))";
    let mut command = Command::new(program);
    command
        .arg("-c")
        .arg(code)
        .args(modules)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hidden_console(&mut command);
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let missing = text
        .trim()
        .split(',')
        .filter(|module| !module.is_empty())
        .map(str::to_string)
        .collect();
    Some(missing)
}

/// The venv the setup script creates, if it exists.
fn venv_python(script: &Path) -> Option<PathBuf> {
    let home = script.parent()?;
    #[cfg(windows)]
    let candidate = home.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let candidate = home.join(".venv").join("bin").join("python");
    candidate.is_file().then_some(candidate)
}

/// Locate `tools/tessera/worker.py` for dev runs and installed layouts.
fn worker_script() -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = std::env::var_os("DREAM_TESSERA_HOME") {
        roots.push(PathBuf::from(home));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.to_path_buf());
        roots.push(dir.join("tools"));
        roots.push(dir.join("..").join(".."));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("tools"));
    }
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        roots.push(PathBuf::from(manifest));
    }
    for root in roots {
        for relative in [
            Path::new("tools/tessera/worker.py"),
            Path::new("tessera/worker.py"),
            Path::new("worker.py"),
        ] {
            let candidate = root.join(relative);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(windows)]
fn hidden_console(command: &mut Command) {
    use std::os::windows::process::CommandExt;

    /// `CREATE_NO_WINDOW`: the editor is a GUI app; a sidecar console would
    /// flash on every first generation.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hidden_console(_command: &mut Command) {}

/// Parse one protocol line. Unknown or malformed messages are ignored (and
/// logged by the caller) rather than taking the worker down.
fn parse_event(line: &str) -> Option<WorkerEvent> {
    let value: Value = serde_json::from_str(line).ok()?;
    let kind = value.get("type")?.as_str()?;
    match kind {
        "loading" => Some(WorkerEvent::Loading {
            stage: value.get("stage")?.as_str()?.to_string(),
            message: value.get("message")?.as_str()?.to_string(),
        }),
        "ready" => Some(WorkerEvent::Ready {
            model: value
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("tessera-small")
                .to_string(),
            device: value
                .get("device")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            dtype: value
                .get("dtype")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            grid: value
                .get("grid")
                .and_then(Value::as_u64)
                .unwrap_or(GRID as u64) as u32,
            params: value.get("params").and_then(Value::as_u64).unwrap_or(0),
        }),
        "progress" => Some(WorkerEvent::Progress {
            id: value.get("id")?.as_u64()?,
            step: value.get("step")?.as_u64()? as u32,
            total: value.get("total")?.as_u64()? as u32,
        }),
        "result" => {
            let id = value.get("id")?.as_u64()?;
            let seed = value.get("seed").and_then(Value::as_u64).unwrap_or(0);
            let array = value.get("sprites")?.as_array()?;
            let mut sprites = Vec::with_capacity(array.len());
            for sprite in array {
                let hex = sprite.get("rgba")?.as_str()?;
                sprites.push(hex_to_rgba(hex)?);
            }
            Some(WorkerEvent::Result { id, seed, sprites })
        }
        "error" => Some(WorkerEvent::Error {
            id: value.get("id").and_then(Value::as_u64),
            code: value
                .get("code")
                .and_then(Value::as_str)
                .unwrap_or("worker_error")
                .to_string(),
            message: value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Tessera reported an unknown error.")
                .to_string(),
        }),
        _ => None,
    }
}

/// Decode a native RGBA sprite from the worker's hex payload. The length is
/// checked here so a protocol slip can never reach the GPU uploader.
fn hex_to_rgba(hex: &str) -> Option<Vec<u8>> {
    if hex.len() != SPRITE_BYTES * 2 {
        return None;
    }
    let mut bytes = Vec::with_capacity(SPRITE_BYTES);
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        let high = (pair[0] as char).to_digit(16)?;
        let low = (pair[1] as char).to_digit(16)?;
        bytes.push(((high << 4) | low) as u8);
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_native_sprite_is_16_by_16_rgba() {
        assert_eq!(SPRITE_BYTES, 1024);
        let hex: String = (0..SPRITE_BYTES)
            .map(|i| format!("{:02x}", i % 256))
            .collect();
        let bytes = hex_to_rgba(&hex).expect("full sprite decodes");
        assert_eq!(bytes.len(), SPRITE_BYTES);
        assert_eq!(&bytes[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn hex_decoder_rejects_short_and_malformed_payloads() {
        let hex: String = (0..SPRITE_BYTES)
            .map(|i| format!("{:02x}", i % 256))
            .collect();
        assert!(hex_to_rgba("").is_none());
        assert!(hex_to_rgba(&hex[2..]).is_none());
        let mut bad = hex;
        bad.replace_range(0..1, "g");
        assert!(hex_to_rgba(&bad).is_none());
    }

    #[test]
    fn protocol_events_parse_into_typed_messages() {
        assert_eq!(
            parse_event(r#"{"type":"progress","id":3,"step":7,"total":16}"#),
            Some(WorkerEvent::Progress {
                id: 3,
                step: 7,
                total: 16
            })
        );
        assert_eq!(
            parse_event(r#"{"type":"error","id":3,"code":"generation_failed","message":"boom"}"#),
            Some(WorkerEvent::Error {
                id: Some(3),
                code: "generation_failed".to_string(),
                message: "boom".to_string()
            })
        );
        let ready = parse_event(
            r#"{"type":"ready","model":"tessera-small-fp16.pt","device":"cuda","dtype":"fp16","grid":16,"params":47600000}"#,
        );
        assert!(matches!(
            ready,
            Some(WorkerEvent::Ready {
                device,
                grid: 16,
                ..
            }) if device == "cuda"
        ));
    }

    #[test]
    fn result_events_carry_every_sprite_byte() {
        let hex: String = (0..SPRITE_BYTES)
            .map(|i| format!("{:02x}", i % 256))
            .collect();
        let line = format!(
            r#"{{"type":"result","id":9,"seed":42,"width":16,"height":16,"sprites":[{{"rgba":"{hex}"}}]}}"#
        );
        match parse_event(&line) {
            Some(WorkerEvent::Result { id, seed, sprites }) => {
                assert_eq!((id, seed), (9, 42));
                assert_eq!(sprites.len(), 1);
                assert_eq!(sprites[0].len(), SPRITE_BYTES);
            }
            other => panic!("expected result, got {other:?}"),
        }
    }

    /// Manual check that interpreter selection finds the installed Tessera
    /// runtime rather than whichever Python `py` happens to prefer.
    #[test]
    #[ignore = "inspects the machine's installed Python runtime; run manually"]
    fn resolved_python_has_the_tessera_dependencies() {
        let script = worker_script().expect("worker script is present");
        let python = python_command(&script).expect("a Python 3.10+ interpreter is available");
        let missing = missing_modules(
            &python,
            &["torch", "transformers", "huggingface_hub", "numpy", "PIL"],
        )
        .expect("selected interpreter runs");
        println!("[tessera] selected Python: {python}");
        assert!(missing.is_empty(), "selected Python is missing {missing:?}");
    }

    /// Manual end-to-end check of the real model. Slow and needs the Tessera
    /// runtime installed; run with `cargo test --lib -- --ignored real_worker`.
    #[test]
    #[ignore = "loads the real Tessera model; run manually"]
    fn real_worker_generates_a_sprite() {
        use std::time::{Duration, Instant};

        let mut worker = SpriteWorker::spawn_impl(false).expect("real worker spawns");
        worker
            .generate(11, "golden crown with blue gems", 1, 7)
            .expect("request is written");
        let deadline = Instant::now() + Duration::from_secs(300);
        let mut result = None;
        while Instant::now() < deadline {
            for event in worker.poll() {
                match event {
                    WorkerEvent::Result { id, sprites, .. } => {
                        assert_eq!(id, 11);
                        assert_eq!(sprites.len(), 1);
                        assert_eq!(sprites[0].len(), SPRITE_BYTES);
                        result = Some(());
                    }
                    WorkerEvent::Error { message, .. } => panic!("worker error: {message}"),
                    _ => {}
                }
            }
            if result.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(result.is_some(), "real worker returned a sprite");
    }

    /// Manual end-to-end check of the optional Python sidecar, using its
    /// dependency-free stub mode. Ignored because a bare checkout need not have
    /// Python installed; run with `cargo test --lib -- --ignored stub_worker`.
    #[test]
    #[ignore = "spawns the optional Python sidecar; run manually"]
    fn stub_worker_round_trips_a_batch() {
        use std::time::{Duration, Instant};

        let mut worker = SpriteWorker::spawn_impl(true).expect("stub worker spawns");
        worker
            .generate(7, "golden crown", 2, 42)
            .expect("request is written");
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut result = None;
        while Instant::now() < deadline {
            for event in worker.poll() {
                match event {
                    WorkerEvent::Result { id, seed, sprites } => {
                        assert_eq!((id, seed), (7, 42));
                        assert_eq!(sprites.len(), 2);
                        assert!(sprites.iter().all(|sprite| sprite.len() == SPRITE_BYTES));
                        result = Some(sprites.len());
                    }
                    WorkerEvent::Error { message, .. } => panic!("worker error: {message}"),
                    _ => {}
                }
            }
            if result.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(result, Some(2), "stub worker returned the requested batch");
    }
}
