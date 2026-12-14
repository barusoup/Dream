//! Opt-in cold-start stage trace.
//!
//! With `DREAM_STARTUP_TRACE` set in the environment, [`mark`] records a
//! named stage with the instant it was reached, and [`finish`] prints one
//! line per stage to standard error: the delta since the previous stage and
//! the total since the first mark. It answers "where does start-up time go"
//! without a profiler.
//!
//! With the environment variable unset, [`mark`] costs one cached atomic
//! load (the [`OnceLock`] state read) and nothing else, so the calls sit
//! permanently on the start-up path.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Whether tracing is on: the presence of `DREAM_STARTUP_TRACE`, checked
/// once and cached.
static ENABLED: OnceLock<bool> = OnceLock::new();

/// Recorded stages in arrival order, the base instant (the first mark), and
/// whether [`finish`] has already printed.
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

static FINISHED: AtomicBool = AtomicBool::new(false);

struct Trace {
    base: Instant,
    stages: Vec<(&'static str, Instant)>,
}

/// Record a start-up stage. Cheap when tracing is off: the enabled check is
/// the cached [`OnceLock`] load, and the first call also captures the base
/// instant every later delta is measured from.
pub(crate) fn mark(stage: &'static str) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let mut guard = TRACE.lock().unwrap();
    let trace = guard.get_or_insert_with(|| Trace {
        base: now,
        stages: Vec::new(),
    });
    trace.stages.push((stage, now));
}

/// Print the trace to standard error once: one line per recorded stage,
/// `startup: {stage:<32} +{delta_ms:8.2} ms  total {total_ms:8.2} ms`, with
/// the delta since the previous stage and the total since the first mark.
/// Later calls do nothing.
pub(crate) fn finish() {
    if !enabled() || FINISHED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(trace) = TRACE.lock().unwrap().take() else {
        return;
    };
    let mut previous = trace.base;
    for (stage, at) in &trace.stages {
        eprintln!(
            "startup: {stage:<32} +{:8.2} ms  total {:8.2} ms",
            at.duration_since(previous).as_secs_f64() * 1e3,
            at.duration_since(trace.base).as_secs_f64() * 1e3,
        );
        previous = *at;
    }
}

/// The cached presence of `DREAM_STARTUP_TRACE`.
fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("DREAM_STARTUP_TRACE").is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mark` records nothing while the trace is disabled, and the enabled
    /// check is the cached `OnceLock` load.
    #[test]
    fn startup_trace_mark_is_a_noop_when_disabled() {
        if enabled() {
            // DREAM_STARTUP_TRACE is set in this process; the no-op path is
            // the only thing that cannot be checked here.
            return;
        }
        mark("noop check");
        assert!(
            TRACE.lock().unwrap().is_none(),
            "a disabled mark records nothing"
        );
        // finish on a disabled trace is likewise a no-op.
        finish();
        assert!(
            TRACE.lock().unwrap().is_none(),
            "a disabled finish records nothing"
        );
    }
}
