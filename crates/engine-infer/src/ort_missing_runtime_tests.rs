//! The ONNX Runtime's load and the process exit never hang.
//!
//! `ort` 2.0.0-rc.12 hung in both. A missing library: building its load error
//! called the API that was still being set up, and the thread waited on
//! itself. An exit on Windows while a thread was creating the environment:
//! `ExitProcess` ended that thread while it held `ort`'s environment lock, and
//! `ort`'s exit hook then waited on the lock forever.
//!
//! A process loads one runtime and exits once, so each case runs this test
//! binary again as a child. A child still alive at the deadline is a hang.

use super::{ModelId, OrtBackend, OrtExecutionProvider};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const MISSING: &str =
    "ort_backend::missing_runtime_tests::child_asks_for_a_session_without_a_runtime";
const EXIT: &str =
    "ort_backend::missing_runtime_tests::child_exits_while_the_environment_is_created";
/// Milliseconds the exit child waits before its test returns.
const DELAY: &str = "FERMENT_ORT_EXIT_DELAY_MS";
const DEADLINE: Duration = Duration::from_secs(30);

fn session_builder() -> ferment_engine_core::Result<ort::session::builder::SessionBuilder> {
    OrtBackend::session_builder(ModelId::BeatThis1, OrtExecutionProvider::Cpu, None)
}

/// Runs `case` in a child with `ORT_DYLIB_PATH` set to `library`; panics when
/// the child is still running at the deadline.
fn run_child(case: &str, library: &std::path::Path, delay: Option<u64>) -> Output {
    let mut command = Command::new(std::env::current_exe().expect("test binary"));
    command
        .args([
            "--exact",
            case,
            "--ignored",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env("ORT_DYLIB_PATH", library)
        .env_remove(DELAY)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(ms) = delay {
        command.env(DELAY, ms.to_string());
    }
    let mut child = command.spawn().expect("start the child");
    let started = Instant::now();
    while child.try_wait().expect("child status").is_none() {
        if started.elapsed() > DEADLINE {
            let _ = child.kill();
            panic!("{case} is still running after {DEADLINE:?} (delay {delay:?} ms): it hung");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let output = child.wait_with_output().expect("child output");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{case} failed ({}):\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

/// Runs in a child only.
#[test]
#[ignore = "run by a_missing_onnx_runtime_is_an_error as a child process"]
fn child_asks_for_a_session_without_a_runtime() {
    // Twice: a failed load must not leave the runtime marked as loaded.
    for attempt in 1..=2 {
        let message = match session_builder() {
            Ok(_) => panic!("attempt {attempt}: a session builder without an ONNX Runtime"),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("ONNX Runtime did not load"),
            "attempt {attempt}: {message}"
        );
    }
}

/// Kill: let `ort` load the library on its first API call. It panics there
/// (2.0.0-rc.15) or never returns (2.0.0-rc.12).
#[test]
fn a_missing_onnx_runtime_is_an_error() {
    let missing = std::env::temp_dir()
        .join(format!("ferment-no-onnx-runtime-{}", std::process::id()))
        .join("onnxruntime");
    run_child(MISSING, &missing, None);
}

/// Runs in a child only: a thread creates the environment while the test
/// returns and the process exits.
#[test]
#[ignore = "run by the_process_exits_while_the_environment_is_created as a child process"]
fn child_exits_while_the_environment_is_created() {
    let delay = std::env::var(DELAY).ok().and_then(|ms| ms.parse().ok());
    let creator = std::thread::spawn(|| {
        let created = session_builder();
        eprintln!("environment created: {}", created.is_ok());
    });
    match delay {
        Some(ms) => std::thread::sleep(Duration::from_millis(ms)),
        None => creator.join().expect("the creating thread"),
    }
}

/// Kill (Windows): `ort` 2.0.0-rc.12, whose exit hook takes the environment
/// lock that an ended thread can still hold. Needs a real ONNX Runtime in
/// `ORT_DYLIB_PATH`; skipped without one.
#[test]
fn the_process_exits_while_the_environment_is_created() {
    let Some(library) = std::env::var_os("ORT_DYLIB_PATH")
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_file())
    else {
        eprintln!("skipped: ORT_DYLIB_PATH does not name an ONNX Runtime library");
        return;
    };
    let ready = run_child(EXIT, &library, None);
    assert!(
        String::from_utf8_lossy(&ready.stderr).contains("environment created: true"),
        "ORT_DYLIB_PATH must create an environment:\n{}",
        String::from_utf8_lossy(&ready.stderr)
    );
    for delay in [0, 1, 3, 10, 30] {
        run_child(EXIT, &library, Some(delay));
    }
}
