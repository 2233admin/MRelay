//! The MRelay extension as host: it registers a Python callable that runs its
//! own operations, and decides what clients may do in this Blender.

use crate::error::{OpResult, invalid};
use crate::runtime::{lock, scene_changed};
use bmcp_proto::{Blob, ExecPolicy, FailKind, Failure, MrelayArgs, Reply};
use pyo3::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

static CALL: Mutex<Option<Py<PyAny>>> = Mutex::new(None);
static READ_ONLY: AtomicBool = AtomicBool::new(false);
static EXEC: Mutex<ExecPolicy> = Mutex::new(ExecPolicy::Full);

/// Registers `call(name, arguments_json, query, read_only)`, which returns
/// (ok, text, changed, [(mime, bytes)]). None unregisters it.
#[pyfunction]
pub fn set_host(call: Option<Py<PyAny>>) {
    *lock(&CALL) = call;
}

/// Caps every connection, whatever its client asked for at the handshake.
#[pyfunction]
pub fn limit(read_only: bool, exec: &str) -> PyResult<()> {
    let policy = exec
        .parse()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    READ_ONLY.store(read_only, Ordering::SeqCst);
    *lock(&EXEC) = policy;
    Ok(())
}

pub fn read_only() -> bool {
    READ_ONLY.load(Ordering::SeqCst)
}

pub fn policy(asked: ExecPolicy) -> ExecPolicy {
    let rank = |p| match p {
        ExecPolicy::Off => 0,
        ExecPolicy::Guarded => 1,
        ExecPolicy::Full => 2,
    };
    let cap = *lock(&EXEC);
    if rank(cap) < rank(asked) { cap } else { asked }
}

type Answer = (bool, String, bool, Vec<(String, Vec<u8>)>);

pub fn run(py: Python<'_>, a: &MrelayArgs, read_only: bool) -> OpResult {
    let call = lock(&CALL).as_ref().map(|c| c.clone_ref(py));
    let Some(call) = call else {
        return Err(invalid(
            "MRelay is not loaded in this Blender: enable the extension, or use the other tools",
        ));
    };
    let args = serde_json::Value::Object(a.args.clone()).to_string();
    let answer = call.call1(py, (a.op.as_deref(), args, a.query.as_deref(), read_only))?;
    let (ok, text, changed, images): Answer = answer.extract(py)?;
    if changed {
        scene_changed();
    }
    if !ok {
        return Err(Failure::new(FailKind::Invalid, text).into());
    }
    let blobs = images
        .into_iter()
        .map(|(mime, bytes)| Blob {
            name: "image".into(),
            mime,
            bytes,
        })
        .collect();
    Ok(Reply {
        text,
        data: None,
        blobs,
    })
}
