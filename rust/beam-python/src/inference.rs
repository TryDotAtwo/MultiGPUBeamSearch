use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError, PyValueError},
    prelude::*,
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}
fn duration(seconds: f64) -> PyResult<Duration> {
    if !seconds.is_finite() || seconds <= 0. {
        return Err(PyValueError::new_err("timeout must be finite and positive"));
    }
    Duration::try_from_secs_f64(seconds).map_err(error)
}
#[pyclass]
struct InferencePool {
    inner: Mutex<beam_runtime::inference::InferencePool>,
    cancel: Arc<AtomicBool>,
    public_session: bool,
}
impl InferencePool {
    fn open(py: Python<'_>, config: &str, timeout: f64, public_session: bool) -> PyResult<Self> {
        let config =
            serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let timeout = duration(timeout)?;
        use beam_runtime::inference::InferencePool as Pool;
        let inner = py
            .allow_threads(|| {
                if public_session {
                    Pool::for_public_session(config, timeout)
                } else {
                    Pool::new(config, timeout)
                }
            })
            .map_err(error)?;
        Ok(Self {
            cancel: inner.cancellation(),
            inner: Mutex::new(inner),
            public_session,
        })
    }
}
#[pymethods]
impl InferencePool {
    #[new]
    fn new(py: Python<'_>, config: &str, timeout: f64) -> PyResult<Self> {
        Self::open(py, config, timeout, false)
    }
    #[staticmethod]
    fn for_public_session(py: Python<'_>, config: &str, timeout: f64) -> PyResult<Self> {
        Self::open(py, config, timeout, true)
    }
    fn measure(&self, py: Python<'_>, batch: u64, parents: u64, timeout: f64) -> PyResult<String> {
        let timeout = duration(timeout)?;
        if self.public_session {
            return crate::interrupt::run(py, &self.cancel, || {
                let rows = self.inner.lock().map_err(error)?
                    .measure_public_session(batch, parents, timeout)
                    .map_err(error)?
                    .ok_or_else(|| PyTimeoutError::new_err("persistent inference probe timed out"))?;
                serde_json::to_string(&rows).map_err(error)
            });
        }
        py.allow_threads(|| {
            let rows = self
                .inner
                .lock()
                .map_err(error)?
                .measure(batch, parents, timeout)
                .map_err(error)?;
            serde_json::to_string(&rows).map_err(error)
        })
    }
    fn tune(&self, py: Python<'_>, config: &str, timeout: f64) -> PyResult<String> {
        let config =
            serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let timeout = duration(timeout)?;
        py.allow_threads(|| {
            let selection = self
                .inner
                .lock()
                .map_err(error)?
                .tune(&config, timeout)
                .map_err(error)?;
            serde_json::to_string(&selection).map_err(error)
        })
    }
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.cancel();
        py.allow_threads(|| self.inner.lock().map_err(error)?.close().map_err(error))
    }
    #[getter]
    fn pids(&self) -> PyResult<Vec<Option<u32>>> {
        Ok(self.inner.lock().map_err(error)?.pids())
    }
    #[getter]
    fn starts(&self) -> PyResult<u64> {
        Ok(self.inner.lock().map_err(error)?.starts())
    }
    #[getter]
    fn capacity(&self) -> PyResult<u64> {
        Ok(self.inner.lock().map_err(error)?.capacity())
    }
}
#[pyfunction]
fn run_inference_oneshot(
    py: Python<'_>,
    helper: PathBuf,
    inputs: PathBuf,
    batch: u64,
    parents: u64,
    world: u32,
    environment: BTreeMap<String, String>,
    directory: PathBuf,
    timeout: f64,
) -> PyResult<Vec<i32>> {
    use beam_runtime::inference::{run_oneshot_batch, OneshotBatch};

    let timeout = duration(timeout)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let request = OneshotBatch {
        helper,
        inputs,
        batch,
        parents,
        world,
        environment,
        directory,
    };
    crate::interrupt::run(py, &cancel, || {
        run_oneshot_batch(request, timeout, &cancel).map_err(|failure| match failure {
            beam_runtime::Error::Io(error) => PyErr::from(error),
            other => error(other),
        })
    })
}

#[pyfunction]
#[pyo3(signature = (candidates, baseline, shared_batch, capacity_bootstrap, deadlines, clock, allowance, measure, refine))]
fn sweep_public_inference(
    candidates: Vec<u64>,
    baseline: u64,
    shared_batch: Option<u64>,
    capacity_bootstrap: bool,
    deadlines: (f64, f64),
    clock: &Bound<'_, PyAny>,
    allowance: &Bound<'_, PyAny>,
    measure: &Bound<'_, PyAny>,
    refine: &Bound<'_, PyAny>,
) -> PyResult<Option<(Vec<u64>, Vec<u64>, bool, bool)>> {
    use beam_runtime::inference_tuning::{PublicProbeOutcome, PublicSweep};

    let sweep = PublicSweep {
        candidates,
        baseline,
        shared_batch,
        capacity_bootstrap,
        deadline: deadlines.0,
        coarse_deadline: deadlines.1,
    };
    let outcome = sweep.run(
        || clock.call0()?.extract(),
        || allowance.call0()?.extract(),
        |batch, deadline, check_stability| {
            let (complete, has_samples, stable, capacity_failures) =
                measure.call1((batch, deadline, check_stability))?.extract()?;
            Ok::<_, PyErr>(PublicProbeOutcome {
                complete,
                has_samples,
                stable,
                capacity_failures,
            })
        },
        |baseline, candidates| refine.call1((baseline, candidates.to_vec()))?.extract(),
    )?;
    Ok(outcome.map(|result| {
        (
            result.coarse,
            result.refined,
            result.shared_used,
            result.capacity_limited,
        )
    }))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<InferencePool>()?;
    module.add_function(wrap_pyfunction!(sweep_public_inference, module)?)?;
    module.add_function(wrap_pyfunction!(run_inference_oneshot, module)?)?;
    Ok(())
}
