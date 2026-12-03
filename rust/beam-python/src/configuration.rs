use pyo3::{
    exceptions::{PyOSError, PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

#[pyfunction]
fn resolve_runtime_devices(
    visible_device_count: u32,
    explicit_devices: Option<Vec<i64>>,
    num_gpus: Option<i64>,
    graph_devices: Vec<(String, Option<i64>)>,
) -> PyResult<Vec<u32>> {
    let graph_devices = graph_devices
        .into_iter()
        .map(|(kind, index)| beam_runtime::device_selection::DeviceObservation { kind, index })
        .collect();
    beam_runtime::device_selection::resolve(
        visible_device_count,
        explicit_devices,
        num_gpus,
        graph_devices,
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn resolve_runtime_device_plan(
    cuda_available: bool,
    visible_device_count: u32,
    explicit_devices: Option<Vec<i64>>,
    num_gpus: Option<i64>,
    graph_devices: Vec<(String, Option<i64>)>,
) -> PyResult<Vec<u32>> {
    let graph_devices = graph_devices
        .into_iter()
        .map(|(kind, index)| beam_runtime::device_selection::DeviceObservation { kind, index })
        .collect();
    beam_runtime::device_selection::resolve_runtime_plan(
        cuda_available,
        visible_device_count,
        explicit_devices,
        num_gpus,
        graph_devices,
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(frozen)]
pub(crate) struct PermutationAdmission {
    pub(crate) budget: beam_runtime::search_session::AdmittedSearchBudget,
}

#[pymethods]
impl PermutationAdmission {
    fn describe(&self) -> PyResult<String> {
        serde_json::to_string(self.budget.budget())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}

#[pyfunction]
fn resolve_permutation_admission(
    at_goal: bool,
    max_steps: u32,
    move_count: u32,
    radius: u32,
    max_entries: u64,
) -> PyResult<(&'static str, Option<String>)> {
    let (route, admitted) =
        admit_permutation_search(at_goal, max_steps, move_count, radius, max_entries)?;
    Ok((route, admitted.map(|value| value.describe()).transpose()?))
}

#[pyfunction]
fn admit_permutation_search(
    at_goal: bool,
    max_steps: u32,
    move_count: u32,
    radius: u32,
    max_entries: u64,
) -> PyResult<(&'static str, Option<PermutationAdmission>)> {
    use beam_core::search::{permutation_route, PermutationRoute, TOUCH_BFS_SUFFIX_PACKING};
    use beam_core::ContractError;
    use beam_runtime::search_session::AdmittedSearchBudget;

    match permutation_route(at_goal, max_steps) {
        PermutationRoute::AlreadyAtGoal => Ok(("already_at_goal", None)),
        PermutationRoute::ZeroDepthBudget => Ok(("zero_depth_budget", None)),
        PermutationRoute::Search => {
            let budget = AdmittedSearchBudget::new(max_steps, radius, move_count, max_entries)
                .map_err(|error| {
                    let message = match error {
                        ContractError::Invalid(TOUCH_BFS_SUFFIX_PACKING) =>
                            "native touch-BFS suffix packing supports at most 32 generators".into(),
                        ContractError::Capacity { .. } | ContractError::Overflow(_) => format!(
                            "native touch-BFS worst-case host allocation exceeds the {max_entries}-entry budget; reduce touch_bfs_radius or increase touch_bfs_max_entries ({error})"
                        ),
                        _ => error.to_string(),
                    };
                    PyValueError::new_err(message)
                })?;
            Ok(("search", Some(PermutationAdmission { budget })))
        }
    }
}

#[pyfunction]
fn native_depth_budget(max_steps: u64, touch_bfs_radius: u32) -> (u64, u32) {
    beam_core::search::native_depth_budget(max_steps, touch_bfs_radius)
}

#[pyfunction]
fn touch_bfs_worst_case_entries(move_count: u32, radius: u32, max_entries: u64) -> PyResult<u64> {
    beam_core::search::touch_bfs_worst_case_entries(move_count, radius, max_entries)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn validate_options(options: &str) -> PyResult<String> {
    let options: beam_core::config::NativeOptions =
        serde_json::from_str(options).map_err(|e| PyValueError::new_err(e.to_string()))?;
    options
        .validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&options).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn validate_pipeline_profile_receipt(data: &str, identity: &str) -> Option<bool> {
    beam_runtime::pipeline_cache::validate_pipeline_profile_receipt_json(data, identity)
}

#[pyfunction]
fn resolve_search_phase_plan(request: &str) -> PyResult<String> {
    let request: beam_runtime::search_plan::PermutationSearchPhaseRequest =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let plan = beam_runtime::search_plan::resolve(request);
    serde_json::to_string(&plan).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn resolve_search_execution_plan(request: &str) -> PyResult<String> {
    let request: beam_runtime::search_plan::PermutationSearchExecutionPlanRequest =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let plan = beam_runtime::search_plan::resolve_execution_plan(request)
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&plan).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn resolve_fixed_solve_launch(request: &str) -> PyResult<String> {
    let request: beam_runtime::search_plan::FixedSolveLaunchRequest =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let launch = beam_runtime::search_plan::resolve_fixed_solve_launch(request)
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&launch).map_err(|error| PyValueError::new_err(error.to_string()))
}

type SolvePreparationReports = (Py<PyAny>, Py<PyAny>);

fn solve_preparation_error(py: Python<'_>, reason: impl std::fmt::Display) -> PyErr {
    let exception = py
        .import("multigpubeamsearch.errors")
        .and_then(|module| module.getattr("NativeBackendError"))
        .and_then(|class| class.call1((format!("Rust solve preparation failed: {reason}"),)));
    match exception {
        Ok(value) => PyErr::from_value(value),
        Err(error) => error,
    }
}

#[pyfunction]
fn prepare_fixed_solve_after_snapshot(
    py: Python<'_>,
    request: &str,
    discovery: &Bound<'_, PyAny>,
    admit: &Bound<'_, PyAny>,
    tune: &Bound<'_, PyAny>,
) -> PyResult<(String, Option<SolvePreparationReports>)> {
    use beam_runtime::search_plan::{self, SolvePreparationError};

    let request =
        serde_json::from_str(request).map_err(|error| solve_preparation_error(py, error))?;
    let (launch, reports) = search_plan::prepare_fixed_solve(
        request,
        |width| discovery.call1((width,)).map(|_| ()),
        |width| admit.call1((width,))?.extract::<SolvePreparationReports>(),
        |width, (inference, planner)| {
            let result = tune.call1((width, inference.bind(py), planner.bind(py)))?;
            let (wire, downstream): (String, Py<PyAny>) = result.extract()?;
            let pipeline =
                serde_json::from_str(&wire).map_err(|error| solve_preparation_error(py, error))?;
            Ok((pipeline, (inference.clone_ref(py), downstream)))
        },
        |(_, planner)| planner.bind(py).call_method0("close").map(|_| ()),
    )
    .map_err(|error| match error {
        SolvePreparationError::Plan(reason) => solve_preparation_error(py, reason),
        SolvePreparationError::Stage(error) => error,
    })?;
    let launch =
        serde_json::to_string(&launch).map_err(|error| solve_preparation_error(py, error))?;
    Ok((launch, reports))
}

#[pyfunction]
fn prepare_maximum_solve_after_snapshot(
    py: Python<'_>,
    request: &str,
    bootstrap: &Bound<'_, PyAny>,
    refine: &Bound<'_, PyAny>,
    tune: &Bound<'_, PyAny>,
    working: &Bound<'_, PyAny>,
) -> PyResult<(String, u64, SolvePreparationReports)> {
    use beam_runtime::search_plan::{self, SolvePreparationError};

    let request =
        serde_json::from_str(request).map_err(|error| solve_preparation_error(py, error))?;
    let (launch, width, reports) = search_plan::prepare_maximum_solve(
        request,
        || bootstrap.call0()?.extract::<SolvePreparationReports>(),
        |(capacity, inference)| {
            let result = refine.call1((capacity.bind(py), inference.bind(py)))?;
            let (width, capacity, inference): (u64, Py<PyAny>, Py<PyAny>) = result.extract()?;
            Ok((width, (capacity, inference)))
        },
        |width, (_, inference)| {
            let result = tune.call1((width, inference.bind(py)))?;
            let (wire, downstream): (String, Py<PyAny>) = result.extract()?;
            let pipeline =
                serde_json::from_str(&wire).map_err(|error| solve_preparation_error(py, error))?;
            Ok((pipeline, downstream))
        },
        |width, (capacity, inference), downstream, applied| {
            let applied = serde_json::to_string(&applied)
                .map_err(|error| solve_preparation_error(py, error))?;
            let result = working.call1((
                width,
                capacity.bind(py),
                inference.bind(py),
                downstream.bind(py),
                applied,
            ))?;
            let (width, selected): (u64, Py<PyAny>) = result.extract()?;
            Ok((width, (inference, selected)))
        },
    )
    .map_err(|error| match error {
        SolvePreparationError::Plan(reason) => solve_preparation_error(py, reason),
        SolvePreparationError::Stage(error) => error,
    })?;
    let launch =
        serde_json::to_string(&launch).map_err(|error| solve_preparation_error(py, error))?;
    Ok((launch, width, reports))
}

#[pyfunction]
fn validate_search_controls(request: &str) -> PyResult<(String, String)> {
    let controls: beam_core::search::PublicSearchControls =
        serde_json::from_str(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
    match beam_core::search::validate_public_search_controls(&controls) {
        Ok(()) => Ok(("valid".into(), String::new())),
        Err(beam_core::search::SearchControlError::Invalid(message)) => {
            Ok(("invalid".into(), message))
        }
        Err(beam_core::search::SearchControlError::Unsupported(message)) => {
            Ok(("unsupported".into(), message))
        }
    }
}

#[pyfunction]
fn build_graph_contract(request: &str) -> PyResult<String> {
    let request: beam_core::search::PublicGraphContractRequest =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let contract = beam_core::search::build_public_graph_contract(request)
        .map_err(|message| PyValueError::new_err(message))?;
    serde_json::to_string(&contract).map_err(|error| PyValueError::new_err(error.to_string()))
}
#[pyfunction]
fn write_search_inputs(request: &str, run_dir: std::path::PathBuf) -> PyResult<()> {
    let request: beam_core::search::PublicGraphContractRequest =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let contract = beam_core::search::build_public_graph_contract(request)
        .map_err(|message| PyValueError::new_err(message))?;
    beam_runtime::search_inputs::write_legacy_search_inputs(&contract, &run_dir).map_err(|error| {
        match error {
            beam_runtime::Error::Io(source) => PyOSError::new_err(source.to_string()),
            other => PyRuntimeError::new_err(other.to_string()),
        }
    })
}

#[pyfunction]
fn inference_coarse_batches(cap: u64) -> PyResult<Vec<u64>> {
    beam_core::inference::coarse_batches(cap)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn inference_refinement_batches(winner: u64, cap: u64, visited: Vec<u64>) -> PyResult<Vec<u64>> {
    let visited = visited
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    beam_core::inference::refinement_batches(winner, cap, &visited)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
#[pyfunction]
fn inference_probe_time_allowance(records: Vec<Vec<f64>>, default: f64) -> PyResult<f64> {
    beam_core::inference::probe_time_allowance(&records, default)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn inference_capacity_cache_reusable(previous: &str, current: &str) -> PyResult<bool> {
    let previous: Option<std::collections::BTreeMap<String, u64>> =
        serde_json::from_str(previous).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let current: Option<std::collections::BTreeMap<String, u64>> =
        serde_json::from_str(current).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(beam_core::inference::capacity_cache_reusable(
        previous.as_ref(),
        current.as_ref(),
    ))
}

#[pyfunction]
fn inference_select_compatible(request: &str) -> PyResult<String> {
    let request: serde_json::Value =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let baseline = request
        .get("baseline")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| PyValueError::new_err("missing inference baseline"))?;
    let samples = request
        .get("samples")
        .cloned()
        .ok_or_else(|| PyValueError::new_err("missing inference samples"))?;
    let samples: Vec<beam_core::calibration::Measurement> = serde_json::from_value(samples)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let selected = beam_core::inference::select_inference_compatible(&samples, baseline)
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&selected).map_err(|error| PyValueError::new_err(error.to_string()))
}
#[pyclass]
struct InferenceCalibration {
    request: beam_runtime::inference_job::Request,
    cancel: Arc<AtomicBool>,
    running: Mutex<()>,
}
#[pyclass]
struct DownstreamCalibration {
    request: beam_runtime::downstream_job::Request,
    cancel: Arc<AtomicBool>,
    running: Mutex<()>,
}
#[pyclass]
struct FrontierCalibration {
    request: beam_runtime::frontier_job::Request,
    cancel: Arc<AtomicBool>,
    running: Mutex<()>,
}
#[pymethods]
impl FrontierCalibration {
    #[new]
    fn new(request: &str) -> PyResult<Self> {
        let request =
            serde_json::from_str(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
        beam_runtime::frontier_job::validate(&request)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            request,
            cancel: Arc::new(AtomicBool::new(false)),
            running: Mutex::new(()),
        })
    }
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        crate::interrupt::run(py, &self.cancel, || {
            let _guard = self.running.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent frontier calibration is unsupported")
            })?;
            let result = beam_runtime::frontier_job::run(&self.request, self.cancel.clone())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}
#[pymethods]
impl DownstreamCalibration {
    #[new]
    fn new(request: &str) -> PyResult<Self> {
        let request =
            serde_json::from_str(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
        beam_runtime::downstream_job::prepare(&request)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            request,
            cancel: Arc::new(AtomicBool::new(false)),
            running: Mutex::new(()),
        })
    }
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        crate::interrupt::run(py, &self.cancel, || {
            let _guard = self.running.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent downstream calibration is unsupported")
            })?;
            let result = beam_runtime::downstream_job::run(&self.request, self.cancel.clone())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}
#[pymethods]
impl InferenceCalibration {
    #[new]
    fn new(request: &str) -> PyResult<Self> {
        let request =
            serde_json::from_str(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
        beam_runtime::inference_job::prepare(&request)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            request,
            cancel: Arc::new(AtomicBool::new(false)),
            running: Mutex::new(()),
        })
    }
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        crate::interrupt::run(py, &self.cancel, || {
            let _guard = self.running.try_lock().map_err(|_| {
                PyRuntimeError::new_err("concurrent inference calibration is unsupported")
            })?;
            let data = beam_runtime::inference_job::run(&self.request, self.cancel.clone())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            serde_json::to_string(&data).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}
#[cfg(target_os = "linux")]
#[pyfunction]
fn prepare_runtime_bundle(
    py: Python<'_>,
    run_dir: std::path::PathBuf,
    runner: std::path::PathBuf,
    runner_sha256: String,
    nccl: std::path::PathBuf,
    nccl_sha256: String,
    inherited_library_path: String,
) -> PyResult<(std::path::PathBuf, String)> {
    let request = beam_runtime::runtime_bundle::BundleRequest {
        run_dir,
        runner,
        runner_sha256,
        nccl,
        nccl_sha256,
        inherited_library_path,
    };
    let bundle = py
        .allow_threads(move || beam_runtime::runtime_bundle::prepare(request))
        .map_err(crate::runtime_error)?;
    Ok((bundle.runner, bundle.library_path))
}

#[cfg(target_os = "linux")]
#[pyfunction]
fn prepare_runner_snapshot(
    py: Python<'_>,
    root: std::path::PathBuf,
    runner: std::path::PathBuf,
    metadata: &Bound<'_, pyo3::types::PyBytes>,
) -> PyResult<std::path::PathBuf> {
    let metadata = metadata.as_bytes();
    py.allow_threads(|| {
        beam_runtime::runtime_bundle::prepare_runner_snapshot(&root, &runner, metadata)
    })
        .map_err(crate::runtime_error)
}

type CalibratedBatchProjection = (u32, BTreeMap<String, String>, BTreeMap<String, u64>);

#[pyfunction]
fn resolve_calibrated_batch(
    model_backend: &str,
    output_dim: u32,
    move_count: u32,
    parent_batch: u64,
    reserve_bytes: u64,
) -> PyResult<CalibratedBatchProjection> {
    let batch = beam_runtime::microbatch::CalibratedBatch::new(
        model_backend,
        output_dim,
        move_count,
        parent_batch,
        reserve_bytes,
    )
    .map_err(crate::runtime_error)?;
    Ok((batch.rows_per_parent, batch.environment(), batch.metadata()))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("CLUSTER_RUNTIME_DEVICE_PLAN_VERSION", 1)?;
    module.add(
        "SEARCH_PHASE_PLAN_VERSION",
        beam_runtime::search_plan::SCHEMA_VERSION,
    )?;
    module.add(
        "SEARCH_EXECUTION_PLAN_VERSION",
        beam_runtime::search_plan::EXECUTION_PLAN_SCHEMA_VERSION,
    )?;
    module.add_function(wrap_pyfunction!(resolve_runtime_devices, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_runtime_device_plan, module)?)?;
    module.add_class::<PermutationAdmission>()?;
    module.add_function(wrap_pyfunction!(admit_permutation_search, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_permutation_admission, module)?)?;
    module.add_function(wrap_pyfunction!(native_depth_budget, module)?)?;
    module.add_function(wrap_pyfunction!(touch_bfs_worst_case_entries, module)?)?;
    module.add_function(wrap_pyfunction!(validate_options, module)?)?;
    module.add_function(wrap_pyfunction!(validate_search_controls, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_search_phase_plan, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_search_execution_plan, module)?)?;
    module.add(
        "FIXED_SOLVE_LAUNCH_VERSION",
        beam_runtime::search_plan::FIXED_SOLVE_LAUNCH_VERSION,
    )?;
    module.add_function(wrap_pyfunction!(resolve_fixed_solve_launch, module)?)?;
    module.add_function(wrap_pyfunction!(
        prepare_fixed_solve_after_snapshot,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        prepare_maximum_solve_after_snapshot,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_pipeline_profile_receipt, module)?)?;
    module.add_function(wrap_pyfunction!(build_graph_contract, module)?)?;
    module.add_function(wrap_pyfunction!(write_search_inputs, module)?)?;
    #[cfg(target_os = "linux")]
    module.add_function(wrap_pyfunction!(prepare_runtime_bundle, module)?)?;
    #[cfg(target_os = "linux")]
    module.add_function(wrap_pyfunction!(prepare_runner_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_calibrated_batch, module)?)?;
    module.add_function(wrap_pyfunction!(inference_coarse_batches, module)?)?;
    module.add_function(wrap_pyfunction!(inference_refinement_batches, module)?)?;
    module.add_function(wrap_pyfunction!(inference_probe_time_allowance, module)?)?;
    module.add_function(wrap_pyfunction!(inference_capacity_cache_reusable, module)?)?;
    module.add_function(wrap_pyfunction!(inference_select_compatible, module)?)?;
    module.add_class::<InferenceCalibration>()?;
    module.add_class::<DownstreamCalibration>()?;
    module.add_class::<FrontierCalibration>()?;
    Ok(())
}
