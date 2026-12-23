//! Talks to `riven gui-bridge` (python/riven/gui_bridge.py) over JSON lines.
//!
//! One bridge process is started lazily and kept alive so numpy and the
//! native `riven_cpp` / `riven_rust` cores are imported once. If that process
//! is busy with a long sweep when another request arrives, the request runs in
//! a short-lived `gui-bridge --once` process instead, so tabs never block each
//! other (the PySide6 app this replaces ran one worker thread per tab).

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};

use serde_json::{Value, json};

struct Process {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Default)]
pub struct Bridge {
    persistent: Arc<Mutex<Option<Process>>>,
    next_id: Arc<AtomicU64>,
}

impl std::fmt::Debug for Bridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Bridge")
    }
}

/// Candidate launch commands, tried in order: an installed `riven` script,
/// then `python -m riven` (with `python/` on PYTHONPATH so an un-installed
/// checkout works too).
fn candidates() -> Vec<(String, Vec<String>)> {
    let mut list = vec![("riven".to_string(), vec![])];
    let module = vec!["-m".to_string(), "riven".to_string()];
    let pythons: &[&str] = if cfg!(windows) {
        &["python", "py"]
    } else {
        &["python3", "python"]
    };
    list.extend(pythons.iter().map(|p| ((*p).to_string(), module.clone())));
    list
}

fn python_dir() -> Option<std::path::PathBuf> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .join("python");
    dir.is_dir().then_some(dir)
}

fn spawn(once: bool) -> Result<Child, String> {
    let mut errors = Vec::new();
    for (program, prefix) in candidates() {
        let mut command = Command::new(&program);
        command.args(&prefix).arg("gui-bridge");
        if once {
            command.arg("--once");
        }
        if let Some(dir) = python_dir() {
            let mut paths = vec![dir];
            if let Some(existing) = std::env::var_os("PYTHONPATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                command.env("PYTHONPATH", joined);
            }
        }
        command
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        match command.spawn() {
            Ok(child) => return Ok(child),
            Err(error) => errors.push(format!("{program}: {error}")),
        }
    }
    Err(format!(
        "could not start the Riven bridge ({}). Build the native cores (scripts/build.ps1) and start the app with `uv run --project python`.",
        errors.join("; ")
    ))
}

fn start() -> Result<Process, String> {
    let mut child = spawn(false)?;
    let stdin = child.stdin.take().ok_or("bridge stdin unavailable")?;
    let stdout = BufReader::new(child.stdout.take().ok_or("bridge stdout unavailable")?);
    Ok(Process {
        child,
        stdin,
        stdout,
    })
}

/// Reads whatever the process wrote to stderr after it died, for the error.
fn exit_message(child: &mut Child) -> String {
    let _ = child.wait();
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
    let tail: Vec<&str> = tail.into_iter().rev().collect();
    if tail.is_empty() {
        "the Riven bridge exited unexpectedly".into()
    } else {
        format!("the Riven bridge exited:\n{}", tail.join("\n"))
    }
}

fn exchange(
    stdin: &mut ChildStdin,
    stdout: &mut BufReader<ChildStdout>,
    request: &Value,
) -> Result<Option<Value>, String> {
    writeln!(stdin, "{request}")
        .and_then(|()| stdin.flush())
        .map_err(|e| e.to_string())?;
    let mut line = String::new();
    let read = stdout.read_line(&mut line).map_err(|e| e.to_string())?;
    if read == 0 {
        return Ok(None);
    }
    serde_json::from_str(&line)
        .map(Some)
        .map_err(|e| format!("invalid bridge response: {e}"))
}

pub fn unwrap_response(response: Value) -> Result<Value, String> {
    if response["ok"].as_bool() == Some(true) {
        Ok(response["result"].clone())
    } else {
        Err(response["error"]
            .as_str()
            .unwrap_or("unknown bridge error")
            .to_string())
    }
}

impl Bridge {
    /// Blocking call; run it off the UI thread.
    pub fn call(&self, op: &str, args: Value) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = json!({"id": id, "op": op, "args": args});
        match self.persistent.try_lock() {
            Ok(mut guard) => Self::call_persistent(&mut guard, &request),
            Err(TryLockError::Poisoned(poisoned)) => {
                Self::call_persistent(&mut poisoned.into_inner(), &request)
            }
            Err(TryLockError::WouldBlock) => Self::call_once(&request),
        }
    }

    fn call_persistent(slot: &mut Option<Process>, request: &Value) -> Result<Value, String> {
        // One retry: a previous bridge may have died (e.g. after a rebuild).
        for attempt in 0..2 {
            if slot.is_none() {
                *slot = Some(start()?);
            }
            let process = slot.as_mut().expect("bridge process just started");
            match exchange(&mut process.stdin, &mut process.stdout, request) {
                Ok(Some(response)) => return unwrap_response(response),
                Ok(None) | Err(_) => {
                    let mut dead = slot.take().expect("bridge process present");
                    let message = exit_message(&mut dead.child);
                    if attempt == 1 {
                        return Err(message);
                    }
                }
            }
        }
        unreachable!("loop returns on the second attempt")
    }

    fn call_once(request: &Value) -> Result<Value, String> {
        let mut child = spawn(true)?;
        let mut stdin = child.stdin.take().ok_or("bridge stdin unavailable")?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or("bridge stdout unavailable")?);
        let response = exchange(&mut stdin, &mut stdout, request);
        drop(stdin);
        match response {
            Ok(Some(response)) => {
                let _ = child.wait();
                unwrap_response(response)
            }
            Ok(None) | Err(_) => Err(exit_message(&mut child)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_response_maps_ok_and_error() {
        assert_eq!(
            unwrap_response(json!({"id": 1, "ok": true, "result": {"x": 1}})).unwrap(),
            json!({"x": 1})
        );
        assert_eq!(
            unwrap_response(json!({"id": 1, "ok": false, "error": "boom"})).unwrap_err(),
            "boom"
        );
        assert!(unwrap_response(json!({})).is_err());
    }

    #[test]
    fn candidates_try_installed_script_first() {
        let list = candidates();
        assert_eq!(list[0].0, "riven");
        assert!(list[1..].iter().all(|(_, args)| args == &["-m", "riven"]));
    }
}
