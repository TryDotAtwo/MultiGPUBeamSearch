use beam_core::{
    calibration::{Estimate, Measurement},
    inference::{estimate_calibration_compatible, select_calibration_compatible},
};
use beam_runtime::frontier_job::{
    self, InferenceFootprint, MaximumMeasurement, MaximumRefinementError,
};
use beam_runtime::{
    inference_admission::{self, PublicInferenceObservation, PublicMeasurements},
    maximum_beam,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple, PyType},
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
pyo3::create_exception!(_beam_runtime, CapacityRejected, PyValueError);

fn error(e: beam_runtime::Error) -> PyErr {
    match e {
        beam_runtime::Error::CapacityRejected(s) => CapacityRejected::new_err(s),
        beam_runtime::Error::Contract(e) => PyValueError::new_err(e.to_string()),
        e if e.to_string().contains("timed out") => PyTimeoutError::new_err(e.to_string()),
        e => PyRuntimeError::new_err(e.to_string()),
    }
}
fn duration(value: f64) -> PyResult<Duration> {
    if !value.is_finite() || value <= 0. {
        return Err(PyValueError::new_err("timeout must be finite and positive"));
    }
    Duration::try_from_secs_f64(value).map_err(|e| PyValueError::new_err(e.to_string()))
}
#[pyclass]
struct PlanningSession {
    inner: Mutex<beam_runtime::planning::PlanningSession>,
    cancellation: Arc<AtomicBool>,
}
#[pymethods]
impl PlanningSession {
    #[new]
    fn new(
        py: Python<'_>,
        command: Vec<String>,
        environment: BTreeMap<String, String>,
        world: u32,
        cwd: PathBuf,
        directory: PathBuf,
        timeout: f64,
    ) -> PyResult<Self> {
        let timeout = duration(timeout)?;
        let inner = py
            .allow_threads(|| {
                beam_runtime::planning::PlanningSession::launch(
                    &command,
                    &environment,
                    world,
                    &cwd,
                    &directory,
                    timeout,
                )
            })
            .map_err(error)?;
        Ok(Self {
            cancellation: inner.cancellation(),
            inner: Mutex::new(inner),
        })
    }
    fn admit(
        &self,
        py: Python<'_>,
        beam: u64,
        environment: BTreeMap<String, String>,
    ) -> PyResult<String> {
        py.allow_threads(|| {
            let rows = self
                .inner
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .admit(beam, &environment)
                .map_err(error)?;
            serde_json::to_string(&rows).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn measure_components(
        &self,
        py: Python<'_>,
        beam: u64,
        environment: BTreeMap<String, String>,
    ) -> PyResult<String> {
        py.allow_threads(|| {
            let rows = self
                .inner
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .measure_components(beam, &environment)
                .map_err(error)?;
            serde_json::to_string(&rows).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn set_deadline(&self, py: Python<'_>, timeout: f64) -> PyResult<()> {
        let timeout = duration(timeout)?;
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .set_deadline(timeout)
                .map_err(error)
        })
    }
    #[getter]
    fn supports_components(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .supports_components())
    }
    #[getter]
    fn pids(&self) -> PyResult<Vec<u32>> {
        Ok(self
            .inner
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .pids())
    }
    fn exit_codes(&self) -> PyResult<Vec<Option<i32>>> {
        self.inner
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .exit_codes()
            .map_err(error)
    }
    fn cancel(&self) {
        self.cancellation.store(true, Ordering::Release);
    }
    fn find_capacity(
        &self,
        py: Python<'_>,
        profiles: &str,
        upper: u64,
        alignment: u64,
    ) -> PyResult<String> {
        let profiles: Vec<BTreeMap<String, String>> =
            serde_json::from_str(profiles).map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.allow_threads(|| {
            let result = self
                .inner
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .find_capacity(&profiles, upper, alignment)
                .map_err(error)?;
            serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.cancel();
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .close()
                .map_err(error)
        })
    }
}
fn python_footprint(report: &Bound<'_, PyDict>) -> PyResult<InferenceFootprint> {
    Ok(InferenceFootprint {
        parent_batch: report.as_any().get_item("parent_batch")?.extract()?,
        reserve_bytes: report.as_any().get_item("reserve_bytes")?.extract()?,
    })
}

#[pyfunction]
fn refine_maximum_frontier<'py>(
    py: Python<'py>,
    capacity: Bound<'py, PyDict>,
    previous: Bound<'py, PyDict>,
    tune: &Bound<'py, PyAny>,
    discover: &Bound<'py, PyAny>,
    max_rounds: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let result = frontier_job::reconcile_maximum(
        capacity,
        previous,
        max_rounds,
        |capacity| capacity.as_any().get_item("effective_beam")?.extract(),
        |beam, round, previous| {
            let report = tune.call1((beam, round))?.downcast_into::<PyDict>()?;
            let receipt_matches = if let Some(signature) = report.get_item("signature")? {
                signature
                    .call_method1("get", ("requested_beam_width",))?
                    .eq(beam)?
            } else {
                false
            };
            if !receipt_matches {
                return Err(PyValueError::new_err(
                    "maximum inference receipt is not bound to the exact frontier",
                ));
            }
            if let Some(rejected) = report.get_item("rejected")? {
                let key = previous.as_any().get_item("parent_batch")?.str()?;
                if rejected
                    .call_method1("get", (key, ""))?
                    .contains("GPU telemetry")?
                {
                    return Ok(MaximumMeasurement::TelemetryRejected);
                }
            }
            Ok(MaximumMeasurement::Ready {
                previous: python_footprint(previous)?,
                chosen: python_footprint(&report)?,
                report,
            })
        },
        |report, round| Ok(discover.call1((report, round))?.downcast_into::<PyDict>()?),
    )
    .map_err(|error| match error {
        MaximumRefinementError::Source(error) => error,
        MaximumRefinementError::TelemetryRejected => PyRuntimeError::new_err(
            "cannot confirm inference winner: previous fastest batch has missing, incomplete or throttled GPU telemetry; maximum frontier must not expand by treating that cohort as a slower batch",
        ),
        MaximumRefinementError::DidNotConverge => PyRuntimeError::new_err(
            "maximum frontier/inference calibration did not converge",
        ),
    })?;
    let mut history = Vec::with_capacity(result.history.len());
    for step in result.history {
        let row = PyDict::new(py);
        row.set_item("beam", step.beam)?;
        row.set_item("parent_batch", step.parent_batch)?;
        row.set_item("reserve_bytes", step.reserve_bytes)?;
        row.set_item("readmitted", step.readmitted)?;
        history.push(row);
    }
    result.capacity.set_item("inference_refinement", history)?;
    Ok((result.capacity, result.calibration))
}

#[pyfunction]
fn choose_working_frontier<'py>(
    beam: u64,
    pipeline: Bound<'py, PyDict>,
    inspect: &Bound<'py, PyAny>,
    minimum: &Bound<'py, PyAny>,
    compare: &Bound<'py, PyAny>,
    max_rounds: usize,
) -> PyResult<(u64, Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    use beam_runtime::working_capacity::{self, Comparison, WorkingError};

    let choice = working_capacity::select(
        beam,
        pipeline,
        max_rounds,
        |beam, pipeline| {
            let evidence = inspect.call1((beam, pipeline))?.downcast_into::<PyDict>()?;
            let cached = if evidence
                .as_any()
                .get_item("efficiency_verified")?
                .is_truthy()?
            {
                let retention = evidence
                    .as_any()
                    .get_item("throughput_retention")?
                    .extract()?;
                Some(Comparison {
                    retention,
                    evidence,
                })
            } else {
                None
            };
            Ok((cached, ()))
        },
        || minimum.call0()?.extract(),
        |beam, width, pipeline, ()| {
            let (reference, evidence): (Bound<'py, PyDict>, Bound<'py, PyDict>) =
                compare.call1((beam, width, pipeline))?.extract()?;
            let retention = evidence
                .as_any()
                .get_item("throughput_retention")?
                .extract()?;
            Ok((
                reference,
                Comparison {
                    retention,
                    evidence,
                },
            ))
        },
    )
    .map_err(|error| match error {
        WorkingError::Source(error) => error,
        WorkingError::UnsaturatedReference => {
            PyValueError::new_err("working boundary has no smaller saturated comparison")
        }
        WorkingError::DidNotConverge => {
            PyValueError::new_err("bounded working-frontier comparison did not find stable scaling")
        }
    })?;
    let accepted = match choice.cached.as_ref().or_else(|| choice.comparisons.last()) {
        Some(accepted) => accepted.copy()?,
        None => {
            return Err(PyRuntimeError::new_err(
                "Rust working frontier missing accepted evidence",
            ))
        }
    };
    accepted.set_item("comparisons", choice.comparisons)?;
    Ok((choice.beam, choice.pipeline, accepted))
}

#[pyfunction]
fn discover_public_capacity(py: Python<'_>, request: &str, seconds: f64) -> PyResult<String> {
    let request =
        serde_json::from_str(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let timeout = duration(seconds)?;
    let cancel = Arc::new(AtomicBool::new(false));
    crate::interrupt::run(py, &cancel, || {
        let result =
            maximum_beam::discover_public(request, timeout, cancel.clone()).map_err(error)?;
        serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discover_public_capacity, module)?)?;
    module.add("WORKING_FRONTIER_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(choose_working_frontier, module)?)?;
    module.add("MAXIMUM_REFINEMENT_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(refine_maximum_frontier, module)?)?;
    module.add_class::<PlanningSession>()?;
    module.add(
        "CapacityRejected",
        module.py().get_type::<CapacityRejected>(),
    )?;
    module.add_function(wrap_pyfunction!(shortlist_profiles, module)?)?;
    module.add_function(wrap_pyfunction!(admit_public_inference, module)?)?;
    module.add_function(wrap_pyfunction!(qualify_public_inference, module)?)?;
    module.add_function(wrap_pyfunction!(estimate_public_profile, module)?)?;
    module.add_function(wrap_pyfunction!(select_public_profile, module)?)?;
    module.add_function(wrap_pyfunction!(
        select_public_component_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(refine_public_full_frontier, module)?)?;
    module.add_function(wrap_pyfunction!(select_profile, module)?)?;
    module.add_function(wrap_pyfunction!(rank_frontier_counts, module)?)?;
    module.add_function(wrap_pyfunction!(validate_rank_plans_json, module)?)?;
    module.add_function(wrap_pyfunction!(promote_optimization, module)?)?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (metrics, baseline, challengers))]
fn shortlist_profiles(
    metrics: Vec<(f64, u64)>,
    baseline: Option<usize>,
    challengers: usize,
) -> PyResult<Vec<usize>> {
    beam_core::planning::shortlist_profiles(&metrics, baseline, challengers)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

type PublicAdmission = (Py<PyDict>, Py<PyAny>, Vec<(Py<PyDict>, String)>);

#[pyfunction]
fn admit_public_inference(
    py: Python<'_>,
    candidates: Vec<Py<PyDict>>,
    admit: &Bound<'_, PyAny>,
    capacity_rejected: &Bound<'_, PyType>,
) -> PyResult<Option<PublicAdmission>> {
    use beam_runtime::inference_admission::{try_measured_admission, AdmissionOutcome};

    let choice = try_measured_admission(candidates, |candidate| {
        match admit.call1((candidate.bind(py),)) {
            Ok(plans) => Ok(AdmissionOutcome::Accepted(plans.unbind())),
            Err(error) if error.is_instance(py, capacity_rejected.as_any()) => {
                let reason = error.value(py).str()?.to_str()?.to_owned();
                Ok(AdmissionOutcome::CapacityRejected(reason))
            }
            Err(error) => Err(error),
        }
    })?;
    Ok(choice.map(|choice| (choice.candidate, choice.output, choice.rejected)))
}

fn public_unsigned(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u64>> {
    Ok(dict
        .get_item(key)?
        .filter(|value| value.is_exact_instance_of::<PyInt>())
        .and_then(|value| value.extract().ok()))
}

fn public_observations(
    records: &Bound<'_, PyAny>,
    world: u64,
    max_batch: u64,
) -> PyResult<Option<Vec<PublicInferenceObservation>>> {
    if !records.is_exact_instance_of::<PyList>() && !records.is_exact_instance_of::<PyTuple>() {
        return Ok(None);
    }
    let mut result = Vec::new();
    for raw in records.try_iter()? {
        let raw = raw?;
        if !raw.is_exact_instance_of::<PyDict>() {
            return Ok(None);
        }
        let row = raw.downcast::<PyDict>()?;
        // Python groups equal mixed numeric keys (for example 1 and 1.0).
        // Keep legacy handling for records outside the native input contract.
        let Some(batch) = public_unsigned(row, "batch")? else {
            return Ok(None);
        };
        if batch == 0 || batch > max_batch {
            continue;
        }
        let (Some(rank), Some(parents), Some(peak_bytes)) = (
            public_unsigned(row, "device")?,
            public_unsigned(row, "parents")?,
            public_unsigned(row, "torch_reserved_peak_bytes")?,
        ) else {
            return Ok(None);
        };
        if parents.checked_mul(world).is_none()
            || peak_bytes
                .checked_add(inference_admission::PEAK_RESERVE_MARGIN_BYTES)
                .is_none()
        {
            return Ok(None);
        }
        let passed = row.get_item("correctness_passed")?.is_some_and(|value| {
            value.is_exact_instance_of::<PyBool>() && value.extract::<bool>().unwrap_or(false)
        });
        let correctness_passed = passed
            && match row.get_item("numeric_error")? {
                Some(value) => !value.ne(0)?,
                None => false,
            };
        let Some(seconds) = row.get_item("seconds")? else {
            return Ok(None);
        };
        if !seconds.is_exact_instance_of::<PyList>() && !seconds.is_exact_instance_of::<PyTuple>() {
            return Ok(None);
        }
        let mut timings = Vec::new();
        for time in seconds.try_iter()? {
            let time = time?;
            if !time.is_exact_instance_of::<PyFloat>() {
                return Ok(None);
            }
            timings.push(time.extract()?);
        }
        result.push(PublicInferenceObservation {
            batch,
            rank,
            parents,
            peak_bytes,
            correctness_passed,
            seconds: timings,
        });
    }
    Ok(Some(result))
}

type QualifiedPublicInference = (u64, u64, ProfileEstimate);

#[pyfunction]
fn qualify_public_inference(
    py: Python<'_>,
    records: &Bound<'_, PyAny>,
    controls: (u64, u64, u64, u64),
    verify_telemetry: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<QualifiedPublicInference>>> {
    let (world, preferred_batch, max_batch, telemetry_schema) = controls;
    let Some(observations) = public_observations(records, world, max_batch)? else {
        return Ok(None);
    };
    let measurements = PublicMeasurements {
        world,
        preferred_batch,
        max_batch,
        telemetry_schema,
        observations,
    };
    let verify_telemetry = verify_telemetry.clone().unbind();
    let candidates = py.allow_threads(|| {
        inference_admission::public_measured_candidates(&measurements, |batch, full_check| {
            Python::with_gil(|py| {
                verify_telemetry
                    .bind(py)
                    .call1((batch, full_check))?
                    .extract::<bool>()
            })
        })
    })?;
    Ok(Some(
        candidates
            .into_iter()
            .map(|candidate| {
                (
                    candidate.parent_batch,
                    candidate.reserve_bytes,
                    profile_estimate(candidate.estimate),
                )
            })
            .collect(),
    ))
}

type InputMeasurement = (String, u64, Vec<f64>, bool, bool, bool);
pub(crate) type ProfileEstimate = (String, f64, f64, f64, f64, usize);
type ProfileRejections = Vec<(String, String)>;

fn profile_measurements(rows: Vec<InputMeasurement>) -> Vec<Measurement> {
    rows.into_iter()
        .map(
            |(
                profile,
                parents,
                seconds_by_rank,
                correctness_passed,
                memory_admitted,
                throttled,
            )| {
                Measurement {
                    profile,
                    parents,
                    seconds_by_rank,
                    correctness_passed,
                    memory_admitted,
                    throttled,
                }
            },
        )
        .collect()
}

pub(crate) fn profile_estimate(row: Estimate) -> ProfileEstimate {
    (
        row.profile,
        row.median,
        row.low,
        row.high,
        row.relative_mad,
        row.repeats,
    )
}

#[pyfunction]
fn estimate_public_profile(
    py: Python<'_>,
    samples: Vec<InputMeasurement>,
    profile: &str,
) -> PyResult<ProfileEstimate> {
    py.allow_threads(|| {
        estimate_calibration_compatible(profile, &profile_measurements(samples))
            .map(profile_estimate)
            .map_err(PyValueError::new_err)
    })
}

#[pyfunction]
fn select_public_profile(
    py: Python<'_>,
    samples: Vec<InputMeasurement>,
    baseline: &str,
    min_improvement: f64,
) -> PyResult<(ProfileEstimate, ProfileRejections)> {
    py.allow_threads(|| {
        let (estimate, rejected) = select_calibration_compatible(
            &profile_measurements(samples),
            baseline,
            min_improvement,
        )
        .map_err(PyValueError::new_err)?;
        Ok((profile_estimate(estimate), rejected))
    })
}

#[pyfunction]
fn select_profile(
    py: Python<'_>,
    samples: &str,
    baseline: &str,
    min_improvement: f64,
) -> PyResult<String> {
    let rows: Vec<beam_core::calibration::Measurement> =
        serde_json::from_str(samples).map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.allow_threads(|| {
        let (estimate,rejected)=beam_core::calibration::select(&rows,baseline,min_improvement).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&serde_json::json!({"estimate":estimate,"rejected":rejected,"statistics_policy":"bootstrap-2000-splitmix64-v1"}))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

type ComponentShortlist = (
    Vec<usize>,
    Vec<(usize, &'static str)>,
    &'static str,
    Option<f64>,
);

#[pyfunction]
fn select_public_component_candidates(
    candidates: Vec<(String, i64)>,
    baseline_flush: i64,
    inference: f64,
    downstream: f64,
    sort: f64,
) -> ComponentShortlist {
    let shortlist = beam_core::profile_policy::select_public_component_candidates(
        &candidates,
        baseline_flush,
        inference,
        downstream,
        sort,
    );
    (
        shortlist.selected,
        shortlist.omitted,
        shortlist.regime,
        shortlist.pressure_ratio,
    )
}

type FrontierRound = (Vec<InputMeasurement>, usize, usize, usize, bool);
type FrontierSelection = (
    ProfileEstimate,
    ProfileRejections,
    Vec<String>,
    &'static str,
);

#[pyfunction]
#[pyo3(signature = (samples, prior_stop, max_rounds, round))]
fn refine_public_full_frontier(
    samples: Vec<InputMeasurement>,
    prior_stop: Option<&str>,
    max_rounds: usize,
    round: &Bound<'_, PyAny>,
) -> PyResult<FrontierSelection> {
    use beam_runtime::frontier_refinement::{self, Round, Stop};

    let prior_stop = match prior_stop {
        None => None,
        Some("time_budget") => Some(Stop::TimeBudget),
        Some("coarse_measurement_failed") => Some(Stop::CoarseMeasurementFailed),
        Some(_) => return Err(PyValueError::new_err("invalid full-frontier coarse stop")),
    };
    let result = frontier_refinement::refine(
        profile_measurements(samples),
        prior_stop,
        max_rounds,
        |index, profile| {
            let (rows, proposed, admitted, measured, out_of_time): FrontierRound =
                round.call1((index, profile))?.extract()?;
            Ok(Round {
                samples: profile_measurements(rows),
                proposed,
                admitted,
                measured,
                out_of_time,
            })
        },
        PyValueError::new_err,
    )?;
    Ok((
        profile_estimate(result.winner),
        result.rejected,
        result.round_winners,
        result.stop.as_str(),
    ))
}

#[pyfunction]
fn promote_optimization(py: Python<'_>, pairs: &str) -> PyResult<String> {
    let rows: Vec<beam_core::calibration::PairedMeasurement> =
        serde_json::from_str(pairs).map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.allow_threads(|| {
        let decision = beam_core::calibration::paired_promotion(&rows)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&decision).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn rank_frontier_counts(plans: &str) -> PyResult<Vec<u64>> {
    let plans: Vec<beam_core::planning::RankPlan> =
        serde_json::from_str(plans).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let requested = plans
        .first()
        .map(|plan| plan.global_beam_width)
        .unwrap_or(0);
    beam_core::planning::rank_frontier_counts(&plans, requested)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn validate_rank_plans_json(plans: &str) -> PyResult<bool> {
    let rows: Vec<beam_core::planning::RankPlan> =
        serde_json::from_str(plans).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let requested = rows.first().map_or(0, |row| row.global_beam_width);
    beam_core::planning::validate_rank_plans(&rows, requested)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(true)
}
