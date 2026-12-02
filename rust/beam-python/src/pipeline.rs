use beam_core::components::{
    public_service_costs, ComponentTiming, ServiceGeometry, TransportReceipt,
};
use beam_runtime::calibration::ProfileEvaluator;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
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
#[pyclass]
struct PipelineProbe {
    inner: Mutex<beam_runtime::pipeline::PipelineProbe>,
    cancel: Arc<AtomicBool>,
}
#[pymethods]
impl PipelineProbe {
    #[new]
    fn new(py: Python<'_>, config: &str, timeout: f64) -> PyResult<Self> {
        let config =
            serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !timeout.is_finite() || timeout <= 0. {
            return Err(PyValueError::new_err("timeout must be finite and positive"));
        }
        let timeout = Duration::try_from_secs_f64(timeout).map_err(error)?;
        let inner = py
            .allow_threads(|| beam_runtime::pipeline::PipelineProbe::launch(config, timeout))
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
#[pyfunction]
#[pyo3(signature = (runner, puzzle_id, depth, beam, world, directory, environment, fixtures, timeout))]
fn run_pipeline_probe_ranks(
    py: Python<'_>,
    runner: PathBuf,
    puzzle_id: u64,
    depth: u64,
    beam: u64,
    world: u32,
    directory: PathBuf,
    environment: BTreeMap<String, String>,
    fixtures: Option<Vec<PathBuf>>,
    timeout: f64,
) -> PyResult<Vec<String>> {
    use beam_runtime::pipeline::{run_public_probe, PublicProbeCohort};

    if !timeout.is_finite() || timeout <= 0. {
        return Err(PyValueError::new_err("timeout must be finite and positive"));
    }
    let timeout = Duration::try_from_secs_f64(timeout).map_err(error)?;
    let request = PublicProbeCohort {
        runner,
        puzzle_id,
        depth,
        beam,
        world,
        directory,
        environment,
        fixtures,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    crate::interrupt::run(py, &cancel, || {
        run_public_probe(request, timeout, &cancel).map_err(|failure| match failure {
            beam_runtime::Error::Io(error) => PyErr::from(error),
            other => PyValueError::new_err(other.to_string()),
        })
    })
}

#[pyfunction]
fn evaluate_public_component_costs(
    rows: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyAny>,
    moves: u32,
    inference_seconds: f64,
    include_repeats: bool,
) -> PyResult<String> {
    let plan = ServiceGeometry {
        frontier_state_capacity: plan.get_item("frontier_state_capacity")?.extract()?,
        world: plan.get_item("WORLD_SIZE")?.extract()?,
        shards: plan.get_item("SHARD_COUNT")?.extract()?,
        flush: plan.get_item("STREAM4_BATCH_CANDIDATES")?.extract()?,
    };
    let rows = rows
        .try_iter()?
        .map(|row| {
            let row = row?;
            let transport = row
                .get_item("transport")?
                .try_iter()?
                .map(|entry| {
                    let entry = entry?;
                    Ok(TransportReceipt {
                        items: entry.get_item("items")?.extract()?,
                        seconds: entry.get_item("seconds")?.extract()?,
                    })
                })
                .collect::<PyResult<_>>()?;
            Ok(ComponentTiming {
                outer_candidates: row.get_item("outer_candidates")?.extract()?,
                shard_capacity: row.get_item("shard_capacity")?.extract()?,
                sort_jobs_concurrent: row.get_item("sort_jobs_concurrent")?.extract()?,
                stream3_seconds: row.get_item("stream3_seconds")?.extract()?,
                stream4_group_seconds: row.get_item("stream4_group_seconds")?.extract()?,
                union_seconds: row.get_item("union_seconds")?.extract()?,
                transport,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let result = public_service_costs(&rows, plan, moves, inference_seconds, include_repeats)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    serde_json::to_string(&result).map_err(error)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PipelineProbe>()?;
    module.add_function(wrap_pyfunction!(evaluate_public_component_costs, module)?)?;
    module.add_function(wrap_pyfunction!(run_pipeline_probe_ranks, module)?)?;
    Ok(())
}
