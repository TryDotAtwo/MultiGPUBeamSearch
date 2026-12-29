use beam_runtime::calibration::ProfileEvaluator;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}
#[pyclass]
struct PipelineProbe {
    inner: Mutex<beam_runtime::pipeline::PipelineProbe>,
    cancel: Arc<AtomicBool>,
}
#[pymethods]
impl PipelineProbe {
    #[new]
    fn new(py: Python<'_>, config: &str, timeout: f64) -> PyResult<Self> {
        use beam_runtime::{full_steps::FullSteps, pipeline::Config};
        // Keep Config's original public Rust struct and strict legacy decoder.
        // A short direct probe must opt into the bound natural-growth runner.
        let mut raw: serde_json::Value =
            serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let protocol = raw.as_object_mut().and_then(|o| o.remove("growth_depth_protocol"));
        let config: Config = if protocol.is_some() {
            serde_json::from_value(raw)
        } else {
            serde_json::from_str(config)
        }.map_err(|e| PyValueError::new_err(e.to_string()))?;
        let steps = FullSteps::for_runner(config.grow, protocol.as_ref().and_then(|p| p.as_str()));
        if !timeout.is_finite() || timeout <= 0. {
            return Err(PyValueError::new_err("timeout must be finite and positive"));
        }
        let timeout = Duration::try_from_secs_f64(timeout).map_err(error)?;
        let inner = py
            .allow_threads(|| {
                beam_runtime::pipeline::PipelineProbe::launch_bound(
                    config, timeout, Arc::new(AtomicBool::new(false)), steps,
                )
            })
            .map_err(error)?;
        Ok(Self {
            cancel: inner.cancellation(),
            inner: Mutex::new(inner),
        })
    }
    fn admit(&self, py: Python<'_>, environment: BTreeMap<String, String>) -> PyResult<String> {
        py.allow_threads(|| {
            let rows = self
                .inner
                .lock()
                .map_err(error)?
                .admit(&environment)
                .map_err(error)?;
            serde_json::to_string(&rows).map_err(error)
        })
    }
    fn finish_planning(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(error)?
                .finish_planning()
                .map_err(error)
        })
    }
    fn measure(
        &self,
        py: Python<'_>,
        environment: BTreeMap<String, String>,
        plans: &str,
    ) -> PyResult<String> {
        let plans: Vec<serde_json::Value> = serde_json::from_str(plans).map_err(error)?;
        py.allow_threads(|| {
            let rows = self
                .inner
                .lock()
                .map_err(error)?
                .measure(&environment, &plans)
                .map_err(error)?;
            serde_json::to_string(&rows).map_err(error)
        })
    }
    fn tune(&self, py: Python<'_>, profiles: &str, micro: u64) -> PyResult<String> {
        let profiles: Vec<beam_runtime::calibration::Profile> =
            serde_json::from_str(profiles).map_err(error)?;
        py.allow_threads(|| {
            let selection = self
                .inner
                .lock()
                .map_err(error)?
                .tune(&profiles, micro)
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
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PipelineProbe>()?;
    Ok(())
}
