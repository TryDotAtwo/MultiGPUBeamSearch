use beam_core::components::{
    public_service_costs, ComponentTiming, ServiceGeometry, TransportReceipt,
};
use beam_runtime::{
    calibration::ProfileEvaluator,
    component_trials::{self, Admission, Admissions, ComponentTrials, TrialRecord},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList},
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

type ComponentAdmission = (String, Option<Py<PyAny>>, Option<u64>, Option<String>);
type ComponentRetry = (Py<PyAny>, String, crate::planning::ProfileEstimate);
type ComponentSelection = (Py<PyList>, String, Vec<(String, String)>, Option<ComponentRetry>);

struct PythonComponentTrials<'py> {
    has_time: Bound<'py, PyAny>,
    measure: Bound<'py, PyAny>,
    score: Bound<'py, PyAny>,
    admit: Bound<'py, PyAny>,
}

impl ComponentTrials for PythonComponentTrials<'_> {
    type Target = Py<PyAny>;
    type Rows = Py<PyAny>;
    type Observation = Py<PyAny>;
    type Error = PyErr;

    fn has_time(&self) -> PyResult<bool> {
        self.has_time.call0()?.extract()
    }

    fn measure(&self, target: &Self::Target) -> PyResult<Self::Rows> {
        Ok(self.measure.call1((target,))?.unbind())
    }

    fn score(
        &self,
        name: &str,
        target: &Self::Target,
        rows: &Self::Rows,
    ) -> PyResult<(Self::Observation, Vec<f64>)> {
        self.score.call1((name, target, rows))?.extract()
    }

    fn admit(&self, rows: &Self::Rows) -> PyResult<Admissions<Self::Target>> {
        let admitted: Vec<ComponentAdmission> = self.admit.call1((rows,))?.extract()?;
        admitted
            .into_iter()
            .map(|(name, target, beam, rejection)| {
                let admission = match (target, beam, rejection) {
                    (Some(target), Some(effective_beam), None) => Admission::Admitted {
                        target,
                        effective_beam,
                    },
                    (None, None, Some(reason)) => Admission::Rejected(reason),
                    _ => return Err(PyValueError::new_err("invalid component admission record")),
                };
                Ok((name, admission))
            })
            .collect()
    }

    fn value_error(&self, error: &PyErr) -> PyResult<Option<String>> {
        let py = self.measure.py();
        if error.is_instance_of::<PyValueError>(py) {
            Ok(Some(error.value(py).str()?.to_string_lossy().into_owned()))
        } else {
            Ok(None)
        }
    }

    fn error(&self, message: String, cause: Option<PyErr>) -> PyErr {
        let error = PyValueError::new_err(message);
        if cause.is_some() {
            error.set_cause(self.measure.py(), cause);
        }
        error
    }
}

#[pyfunction]
fn run_public_component_trials<'py>(
    py: Python<'py>,
    beam: u64,
    baseline: Py<PyAny>,
    has_time: Bound<'py, PyAny>,
    measure: Bound<'py, PyAny>,
    score: Bound<'py, PyAny>,
    admit: Bound<'py, PyAny>,
) -> PyResult<ComponentSelection> {
    let probe = PythonComponentTrials {
        has_time,
        measure,
        score,
        admit,
    };
    let selection = component_trials::run_public_component_trials(&probe, beam, &baseline)?;
    let records = PyList::empty(py);
    for record in selection.tested {
        match record {
            TrialRecord::Measured(observation) => records.append(observation)?,
            TrialRecord::Rejected { name, reason } => {
                let row = PyDict::new(py);
                row.set_item("name", name)?;
                row.set_item("rejected", reason)?;
                records.append(row)?;
            }
        }
    }
    let retry = selection.retry.map(|retry| {
        (
            retry.observation,
            retry.initial_error,
            crate::planning::profile_estimate(retry.estimate),
        )
    });
    Ok((records.unbind(), selection.winner, selection.rejected, retry))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PipelineProbe>()?;
    module.add_function(wrap_pyfunction!(evaluate_public_component_costs, module)?)?;
    module.add_function(wrap_pyfunction!(run_public_component_trials, module)?)?;
    module.add_function(wrap_pyfunction!(run_pipeline_probe_ranks, module)?)?;
    Ok(())
}
