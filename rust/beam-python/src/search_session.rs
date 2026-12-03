use crate::configuration::PermutationAdmission;
use beam_core::search::PermutationGraph;
use beam_runtime::search_session::{
    LaunchSpec, PreparationIdentity, PublicPermutationResult, RequestedBeam,
    ResolvedInferencePlanIdentity, SessionIdentity,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::{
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

fn search_timeout(timeout: f64) -> PyResult<Duration> {
    if !timeout.is_finite() || timeout <= 0.0 {
        return Err(PyValueError::new_err("timeout must be finite and positive"));
    }
    Duration::try_from_secs_f64(timeout).map_err(error)
}
#[pyfunction]
#[pyo3(signature=(center, generators, graph_hash, model_artifact_hash, model_backend, devices, beam_width, max_steps, runtime_build, options, cuda_visible_devices, cuda_device_order))]
fn build_session_identity(
    center: Vec<u8>,
    generators: Vec<Vec<u32>>,
    graph_hash: String,
    model_artifact_hash: String,
    model_backend: String,
    devices: Vec<u32>,
    beam_width: u64,
    max_steps: u32,
    runtime_build: String,
    options: String,
    cuda_visible_devices: Option<String>,
    cuda_device_order: Option<String>,
) -> PyResult<String> {
    let runtime_build: serde_json::Value = serde_json::from_str(&runtime_build).map_err(error)?;
    let options: serde_json::Value = serde_json::from_str(&options).map_err(error)?;
    let identity = SessionIdentity::new(
        PermutationGraph { center, generators },
        graph_hash,
        model_artifact_hash,
        model_backend,
        runtime_build,
        devices,
        beam_width,
        max_steps,
        options,
        cuda_visible_devices,
        cuda_device_order,
    );
    serde_json::to_string(&identity).map_err(error)
}
#[pyfunction]
#[pyo3(signature=(graph_hash, geometry, center, generators, model_artifact_hash, artifact_sizes, model_backend, devices, binding_scope, beam_width, max_steps, options_json, cuda_visible_devices, cuda_device_order, runtime_build))]
fn build_preparation_identity(
    graph_hash: Option<String>,
    geometry: Vec<Option<u64>>,
    center: Option<Vec<u32>>,
    generators: Option<Vec<Vec<u32>>>,
    model_artifact_hash: String,
    artifact_sizes: Option<Vec<u64>>,
    model_backend: String,
    devices: Vec<u32>,
    binding_scope: bool,
    beam_width: &Bound<'_, PyAny>,
    max_steps: u32,
    options_json: String,
    cuda_visible_devices: Option<String>,
    cuda_device_order: Option<String>,
    runtime_build: Option<String>,
) -> PyResult<String> {
    let requested_beam = match beam_width.extract::<u64>() {
        Ok(width) => RequestedBeam::Exact(width),
        Err(_) => match beam_width.extract::<String>() {
            Ok(token) if token == "max" => RequestedBeam::AutoMax,
            _ => {
                return Err(PyValueError::new_err(
                    "preparation beam_width must be a nonnegative integer or 'max'",
                ))
            }
        },
    };
    let geometry: [Option<u64>; 3] = geometry.try_into().map_err(|_| {
        PyValueError::new_err("preparation geometry must contain exactly three values")
    })?;
    let runtime_build: Option<serde_json::Value> = runtime_build
        .map(|raw| serde_json::from_str(&raw))
        .transpose()
        .map_err(error)?;
    let mut options: serde_json::Value = serde_json::from_str(&options_json).map_err(error)?;
    let Some(option_map) = options.as_object_mut() else {
        return Err(PyValueError::new_err(
            "preparation options must be a JSON object",
        ));
    };
    let resolved_inference_plan = option_map
        .remove("resolved_inference_plan")
        .map(serde_json::from_value::<ResolvedInferencePlanIdentity>)
        .transpose()
        .map_err(error)?;
    let identity = PreparationIdentity::new(
        graph_hash,
        geometry,
        center,
        generators,
        model_artifact_hash,
        artifact_sizes,
        model_backend,
        devices,
        binding_scope,
        requested_beam,
        max_steps,
        options,
        cuda_visible_devices,
        cuda_device_order,
        runtime_build,
        resolved_inference_plan,
    );
    serde_json::to_string(&identity).map_err(error)
}
#[pyclass]
#[derive(Default)]
struct PublicSearchOperation {
    gate: beam_runtime::search_session::PublicSearchOperation,
}

#[pymethods]
impl PublicSearchOperation {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn request_cancel(&mut self, rank_run_active: bool) -> bool {
        self.gate.request_cancel(rank_run_active)
    }

    fn cancellation_requested(&self) -> bool {
        self.gate.cancellation_requested()
    }

    fn seal_preparation(&mut self) {
        self.gate.seal_preparation();
    }

    fn accept_result(&mut self) -> bool {
        self.gate.accept_result()
    }
}

#[pyclass]
struct SearchSession {
    inner: Mutex<beam_runtime::search_session::SearchSession>,
    cancel: Arc<AtomicBool>,
}
#[pymethods]
impl SearchSession {
    #[new]
    fn new() -> Self {
        let inner = beam_runtime::search_session::SearchSession::new();
        Self {
            cancel: inner.cancellation(),
            inner: Mutex::new(inner),
        }
    }
    #[pyo3(signature=(identity, launch, start, run_dir, timeout, metadata, admitted_budget=None))]
    fn run(
        &self,
        py: Python<'_>,
        identity: &str,
        launch: &str,
        start: Vec<u8>,
        run_dir: PathBuf,
        timeout: f64,
        metadata: &str,
        admitted_budget: Option<PyRef<'_, PermutationAdmission>>,
    ) -> PyResult<String> {
        let timeout = search_timeout(timeout)?;
        let identity = serde_json::from_str(identity).map_err(error)?;
        let launch = serde_json::from_str::<LaunchSpec>(launch)
            .map_err(error)?
            .into_launch_with_budget(
                &identity,
                &start,
                admitted_budget.as_ref().map(|admitted| &admitted.budget),
            )
            .map_err(error)?;
        let metadata = serde_json::from_str(metadata).map_err(error)?;
        crate::interrupt::run(py, &self.cancel, || {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            let result = inner
                .run(&identity, &launch, &start, &run_dir, timeout, &metadata)
                .map_err(error)?;
            serde_json::to_string(&result).map_err(error)
        })
    }
    fn configure_resident_launch(
        &self,
        py: Python<'_>,
        identity: &str,
        launch: &str,
        start: Vec<u8>,
        admitted_budget: PyRef<'_, PermutationAdmission>,
    ) -> PyResult<()> {
        let budget = &admitted_budget.budget;
        py.allow_threads(|| {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            inner
                .configure_resident_launch(identity, launch, &start, budget)
                .map_err(error)
        })
    }
    fn run_configured(
        &self,
        py: Python<'_>,
        start: Vec<u8>,
        run_dir: PathBuf,
        timeout: f64,
    ) -> PyResult<String> {
        let timeout = search_timeout(timeout)?;
        crate::interrupt::run(py, &self.cancel, || {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            let result = inner
                .run_configured(&start, &run_dir, timeout)
                .map_err(error)?;
            serde_json::to_string(&result).map_err(error)
        })
    }
    fn run_configured_deferred(
        &self,
        py: Python<'_>,
        start: Vec<u8>,
        run_dir: PathBuf,
        timeout: f64,
    ) -> PyResult<String> {
        let timeout = search_timeout(timeout)?;
        crate::interrupt::run(py, &self.cancel, || {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            let result = inner
                .run_configured_deferred(&start, &run_dir, timeout)
                .map_err(error)?;
            serde_json::to_string(result).map_err(error)
        })
    }
    #[pyo3(signature=(run_dir, identity=None, metadata=None))]
    fn publish_configured_outcome(
        &self,
        py: Python<'_>,
        run_dir: PathBuf,
        identity: Option<&str>,
        metadata: Option<&str>,
    ) -> PyResult<()> {
        let preparation = match (identity, metadata) {
            (Some(identity), Some(metadata)) => Some((
                serde_json::from_str(identity).map_err(error)?,
                serde_json::from_str(metadata).map_err(error)?,
            )),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "identity and metadata must be supplied together",
                ))
            }
        };
        py.allow_threads(|| {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            inner
                .publish_configured_outcome(&run_dir, preparation)
                .map_err(error)
        })
    }
    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        self.cancel.store(true, Ordering::Release);
        py.allow_threads(|| {
            if let Ok(mut inner) = self.inner.try_lock() {
                inner.close().map_err(error)?;
            }
            Ok(())
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.cancel.store(true, Ordering::Release);
        py.allow_threads(|| self.inner.lock().map_err(error)?.close().map_err(error))
    }
    fn begin_preparation(&self, py: Python<'_>, identity: &str) -> PyResult<bool> {
        let identity: PreparationIdentity = serde_json::from_str(identity).map_err(error)?;
        py.allow_threads(|| {
            let mut inner = self.inner.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent native session searches are unsupported")
            })?;
            inner.begin_preparation(&identity).map_err(error)
        })
    }
    fn preparation_matches(&self, identity: &str) -> PyResult<bool> {
        let inner = self.inner.try_lock().map_err(|_| {
            PyRuntimeError::new_err("concurrent native session searches are unsupported")
        })?;
        let identity: PreparationIdentity = serde_json::from_str(identity).map_err(error)?;
        inner.preparation_matches(&identity).map_err(error)
    }
    fn remember_preparation(&self, identity: &str) -> PyResult<()> {
        let mut inner = self.inner.try_lock().map_err(|_| {
            PyRuntimeError::new_err("concurrent native session searches are unsupported")
        })?;
        let identity: PreparationIdentity = serde_json::from_str(identity).map_err(error)?;
        inner.remember_preparation(&identity).map_err(error)
    }
    fn remember_preparation_result(&self, identity: &str, metadata: &str) -> PyResult<bool> {
        let identity: PreparationIdentity = serde_json::from_str(identity).map_err(error)?;
        let metadata: serde_json::Value = serde_json::from_str(metadata).map_err(error)?;
        let mut inner = self.inner.try_lock().map_err(|_| {
            PyRuntimeError::new_err("concurrent native session searches are unsupported")
        })?;
        inner
            .remember_preparation_result(&identity, &metadata)
            .map_err(error)
    }
    #[getter]
    fn pids(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        py.allow_threads(|| Ok(self.inner.lock().map_err(error)?.pids()))
    }
    #[getter]
    fn closed(&self, py: Python<'_>) -> PyResult<bool> {
        py.allow_threads(|| Ok(self.inner.lock().map_err(error)?.is_closed()))
    }
}
#[cfg(target_os = "linux")]
#[pyfunction]
fn write_prepared_search_job(
    py: Python<'_>,
    path: PathBuf,
    identity: &str,
    launch: &str,
    start: Vec<u8>,
    timeout: f64,
) -> PyResult<()> {
    let timeout_ms = u64::try_from(
        search_timeout(timeout)?
            .as_nanos()
            .div_ceil(1_000_000)
            .max(1),
    )
    .map_err(error)?;
    py.allow_threads(|| {
        let identity = serde_json::from_str(identity).map_err(error)?;
        let launch = serde_json::from_str(launch).map_err(error)?;
        beam_runtime::prepared_job::PreparedJob::write_from_launch(
            &path, identity, launch, start, timeout_ms,
        )
        .map_err(error)
    })
}

#[pyfunction]
#[pyo3(signature=(path,graph,start,max_steps=None))]
fn parse_terminal(
    py: Python<'_>,
    path: PathBuf,
    graph: &str,
    start: Vec<u8>,
    max_steps: Option<u32>,
) -> PyResult<String> {
    let graph = serde_json::from_str(graph).map_err(error)?;
    py.allow_threads(|| {
        let result = beam_runtime::search_session::parse_terminal(&path, &graph, &start, max_steps)
            .map_err(error)?;
        serde_json::to_string(&result).map_err(error)
    })
}
#[pyfunction]
fn check_native_layout(
    report: &str,
    state_len: u32,
    storage_len: u32,
    move_count: u32,
    alignment: u32,
) -> PyResult<()> {
    let layout: beam_runtime::native_layout::PermutationLayout =
        serde_json::from_str(report).map_err(|error| PyValueError::new_err(error.to_string()))?;
    layout
        .check_build(state_len, storage_len, move_count, alignment)
        .map_err(error)
}

#[pyfunction]
#[pyo3(signature = (primary_length, return_path, model_output_dim))]
fn project_public_permutation_result<'py>(
    py: Python<'py>,
    primary_length: Option<usize>,
    return_path: bool,
    model_output_dim: Option<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let result =
        PublicPermutationResult::from_replayed_path(primary_length, return_path, model_output_dim);
    let projection = PyDict::new(py);
    projection.set_item("path_found", result.path_found)?;
    projection.set_item("path_length", result.path_length)?;
    projection.set_item("show_path", result.show_path)?;
    projection.set_item("replay_valid", result.replay_valid)?;
    projection.set_item("status", result.status)?;
    projection.set_item("scoring", result.scoring)?;
    Ok(projection)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(project_public_permutation_result, module)?)?;
    module.add_function(wrap_pyfunction!(check_native_layout, module)?)?;
    module.add("SEARCH_TERMINAL_RESULT_VERSION", 1)?;
    module.add("RESIDENT_PREPARED_LAUNCH_VERSION", 1)?;
    module.add("PREPARATION_IDENTITY_AUTO_MAX_VERSION", 1)?;
    module.add("PREPARATION_IDENTITY_SCHEMA_VERSION", 3)?;
    module.add_function(wrap_pyfunction!(build_preparation_identity, module)?)?;
    module.add_function(wrap_pyfunction!(build_session_identity, module)?)?;
    module.add_class::<SearchSession>()?;
    module.add_class::<PublicSearchOperation>()?;
    module.add_function(wrap_pyfunction!(parse_terminal, module)?)?;
    #[cfg(target_os = "linux")]
    module.add_function(wrap_pyfunction!(write_prepared_search_job, module)?)?;
    Ok(())
}
