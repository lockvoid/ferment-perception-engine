//! The process's ONNX Runtime environment.
//!
//! `ort` gives the environment to its caller: sessions are built from it and
//! execution-provider libraries are registered into it. ONNX Runtime creates
//! its environment once per process, so the engine keeps one for the life of
//! the process. Sessions come and go with the cache; the environment and the
//! providers registered into it stay.
//!
//! The library is loaded here, by path, before the environment is created.
//! Left to `ort`, the first API call loads it and panics when the load fails;
//! loaded here, a missing or older ONNX Runtime is an ordinary error and the
//! next attempt loads again.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use ferment_engine_core::{EngineError, Result};
use ort::environment::Environment;

static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// The library `ort` loads by default: `ORT_DYLIB_PATH`, or the platform's
/// name for it, found the way the system loader finds libraries.
fn default_library() -> PathBuf {
    match std::env::var_os("ORT_DYLIB_PATH") {
        Some(path) if !path.is_empty() => path.into(),
        _ => format!(
            "{}onnxruntime{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        )
        .into(),
    }
}

fn create(library: &Path) -> Result<Environment> {
    ort::init_from(library)
        .map_err(|error| EngineError::inference(format!("ONNX Runtime did not load: {error}")))?
        .build()
        .map_err(|error| EngineError::inference(error.to_string()))
}

/// The environment every session is built from. The first call creates it
/// from the default library; a failed call leaves nothing behind.
pub(crate) fn environment() -> Result<Environment> {
    let mut slot = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let environment = create(&default_library())?;
    *slot = Some(environment.clone());
    Ok(environment)
}

/// Create the environment from the ONNX Runtime at `library`, for a host that
/// names its runtime itself (Android has no `ORT_DYLIB_PATH` to inherit).
///
/// `false` when the environment already exists: a session, or an earlier
/// call, created it, and `library` was not loaded. The caller decides whether
/// that is an error.
pub fn load_ort_runtime(library: &Path) -> Result<bool> {
    let mut slot = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.is_some() {
        return Ok(false);
    }
    *slot = Some(create(library)?);
    Ok(true)
}
