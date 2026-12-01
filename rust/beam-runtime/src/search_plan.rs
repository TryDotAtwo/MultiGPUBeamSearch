//! Versioned permutation runtime phase selection shared by Python and Rust launchers.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: u32 = 1;
pub const EXECUTION_PLAN_SCHEMA_VERSION: u32 = 1;
pub const MAXIMUM_CALIBRATION_BEAM_WIDTH: u64 = 1_048_576;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermutationSearchPhaseRequest {
    pub autotune: bool,
    pub model_backend: String,
    pub calibration_binary_name: Option<String>,
    pub maximum_requested: bool,
    pub discover_capacity: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum RequestedBeamWidth {
    Exact(u64),
    Token(String),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermutationSearchExecutionPlanRequest {
    pub autotune: bool,
    pub model_backend: String,
    pub calibration_binary_name: Option<String>,
    pub requested_beam_width: RequestedBeamWidth,
    pub discover_capacity: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PermutationSearchPhase {
    InferenceCalibration,
    CapacityDiscovery,
    MaximumFrontierSearch,
    PipelineCalibration,
    WorkingCapacitySelection,
    Execute,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PermutationSearchPhasePlan {
    pub schema_version: u32,
    pub phases: Vec<PermutationSearchPhase>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PermutationSearchExecutionPlan {
    pub schema_version: u32,
    pub phases: Vec<PermutationSearchPhase>,
    pub calibration_beam_width: u64,
}

/// Resolve the existing calibration and capacity branches without changing their implementations.
pub fn resolve(request: PermutationSearchPhaseRequest) -> PermutationSearchPhasePlan {
    let inference_calibration = request.autotune
        && (request.model_backend == "ensemble"
            || (request.model_backend == "mlp"
                && matches!(
                    request.calibration_binary_name.as_deref(),
                    Some("stream1_native_mlp_benchmark" | "stream1_libtorch_mlp_benchmark")
                )));

    let mut phases = Vec::with_capacity(6);
    if inference_calibration {
        phases.push(PermutationSearchPhase::InferenceCalibration);
    }
    if request.discover_capacity && !request.maximum_requested {
        phases.push(PermutationSearchPhase::CapacityDiscovery);
    }
    if request.maximum_requested {
        phases.push(PermutationSearchPhase::MaximumFrontierSearch);
    }
    if inference_calibration {
        phases.push(PermutationSearchPhase::PipelineCalibration);
        if request.maximum_requested {
            phases.push(PermutationSearchPhase::WorkingCapacitySelection);
        }
    }
    phases.push(PermutationSearchPhase::Execute);

    PermutationSearchPhasePlan {
        schema_version: SCHEMA_VERSION,
        phases,
    }
}

/// Resolve the public requested width into the unchanged width used by preparation.
pub fn resolve_execution_plan(
    request: PermutationSearchExecutionPlanRequest,
) -> std::result::Result<PermutationSearchExecutionPlan, String> {
    let (maximum_requested, calibration_beam_width) = match request.requested_beam_width {
        RequestedBeamWidth::Exact(width) if width > 0 => (false, width),
        RequestedBeamWidth::Exact(_) => return Err("beam_width must be positive".into()),
        RequestedBeamWidth::Token(token) if token == "max" => {
            if !request.autotune {
                return Err("maximum beam requires autotuning".into());
            }
            (true, MAXIMUM_CALIBRATION_BEAM_WIDTH)
        }
        RequestedBeamWidth::Token(_) => {
            return Err("beam_width must be a positive integer or 'max'".into());
        }
    };
    let phases = resolve(PermutationSearchPhaseRequest {
        autotune: request.autotune,
        model_backend: request.model_backend,
        calibration_binary_name: request.calibration_binary_name,
        maximum_requested,
        discover_capacity: request.discover_capacity,
    })
    .phases;
    Ok(PermutationSearchExecutionPlan {
        schema_version: EXECUTION_PLAN_SCHEMA_VERSION,
        phases,
        calibration_beam_width,
    })
}

pub const FIXED_SOLVE_LAUNCH_VERSION: u32 = 1;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedSolveLaunchRequest {
    pub runner: String,
    pub forward_depth: u64,
    pub beam_width: u64,
    pub pipeline: Option<FixedSolvePipeline>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedSolvePipeline {
    pub phase: Option<String>,
    pub environment: Option<BTreeMap<String, String>>,
    pub current_row_budget: String,
    pub rows_per_parent: u64,
    pub move_count: u64,
    pub inference_parent_batch: u64,
}

#[derive(Debug, Serialize)]
pub struct FixedSolveLaunch {
    pub command: Vec<String>,
    pub applied_pipeline: Option<AppliedSolvePipeline>,
}

#[derive(Debug, Serialize)]
pub struct AppliedSolvePipeline {
    pub environment: BTreeMap<String, String>,
    pub microbatch: SolveMicrobatchPatch,
}

#[derive(Debug, Serialize)]
pub struct SolveMicrobatchPatch {
    pub configured_row_budget: u64,
    pub derived_parent_batch: u64,
    pub derived_candidates_per_slot: u64,
    pub inference_parent_batch: u64,
}

/// Turn the existing calibration output into the exact fixed-width search command.
/// Diagnostic results cannot override the admitted inference profile.
pub fn resolve_fixed_solve_launch(
    request: FixedSolveLaunchRequest,
) -> Result<FixedSolveLaunch, String> {
    if request.runner.is_empty() || request.forward_depth == 0 || request.beam_width == 0 {
        return Err("invalid fixed-width solve geometry".into());
    }
    let applied_pipeline = request
        .pipeline
        .filter(|calibration| {
            matches!(
                calibration.phase.as_deref(),
                Some("pipeline_measured" | "component_calibrated")
            )
        })
        .map(apply_solve_pipeline)
        .transpose()?;
    Ok(FixedSolveLaunch {
        command: vec![
            request.runner,
            "0".into(),
            request.forward_depth.to_string(),
            request.beam_width.to_string(),
        ],
        applied_pipeline,
    })
}

fn apply_solve_pipeline(calibration: FixedSolvePipeline) -> Result<AppliedSolvePipeline, String> {
    let environment = calibration
        .environment
        .ok_or("missing selected pipeline environment")?;
    let configured_row_budget = environment
        .get("BEAM_B_MICRO")
        .unwrap_or(&calibration.current_row_budget)
        .parse::<u64>()
        .map_err(|_| "invalid selected pipeline row budget")?;
    let derived_parent_batch = configured_row_budget
        .checked_div(calibration.rows_per_parent)
        .ok_or("invalid inference rows per parent")?;
    let derived_candidates_per_slot = derived_parent_batch
        .checked_mul(calibration.move_count)
        .ok_or("selected pipeline candidate capacity overflow")?;
    Ok(AppliedSolvePipeline {
        environment,
        microbatch: SolveMicrobatchPatch {
            configured_row_budget,
            derived_parent_batch,
            derived_candidates_per_slot,
            inference_parent_batch: calibration.inference_parent_batch,
        },
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolvePreparationRequest {
    pub plan: PermutationSearchExecutionPlan,
    pub runner: String,
    pub forward_depth: u64,
}

pub enum SolvePreparationError<E> {
    Plan(String),
    Stage(E),
}

/// Execute the fixed-width phases after the runner and inference inputs are
/// ready. The admission lease is returned to its provider even if measuring
/// downstream fails. A diagnostic may record capacity but cannot set width.
pub fn prepare_fixed_solve<Lease, Receipt, E>(
    request: SolvePreparationRequest,
    diagnostic: impl FnOnce(u64) -> Result<(), E>,
    admit: impl FnOnce(u64) -> Result<Lease, E>,
    measure: impl FnOnce(u64, &Lease) -> Result<(FixedSolvePipeline, Receipt), E>,
    release: impl FnOnce(Lease) -> Result<(), E>,
) -> Result<(FixedSolveLaunch, Option<Receipt>), SolvePreparationError<E>> {
    use PermutationSearchPhase::*;
    let phases = &request.plan.phases;
    if request.plan.schema_version != EXECUTION_PLAN_SCHEMA_VERSION
        || !matches!(
            phases.as_slice(),
            [Execute]
                | [CapacityDiscovery, Execute]
                | [InferenceCalibration, PipelineCalibration, Execute]
                | [
                    InferenceCalibration,
                    CapacityDiscovery,
                    PipelineCalibration,
                    Execute
                ]
        )
    {
        return Err(SolvePreparationError::Plan(
            "invalid fixed-width preparation phases".into(),
        ));
    }
    let width = request.plan.calibration_beam_width;
    if phases.contains(&CapacityDiscovery) {
        diagnostic(width).map_err(SolvePreparationError::Stage)?;
    }
    let (pipeline, receipt) = if phases.contains(&PipelineCalibration) {
        let lease = admit(width).map_err(SolvePreparationError::Stage)?;
        let measured = measure(width, &lease);
        release(lease).map_err(SolvePreparationError::Stage)?;
        let (pipeline, receipt) = measured.map_err(SolvePreparationError::Stage)?;
        (Some(pipeline), Some(receipt))
    } else {
        (None, None)
    };
    let launch = resolve_fixed_solve_launch(FixedSolveLaunchRequest {
        runner: request.runner,
        forward_depth: request.forward_depth,
        beam_width: width,
        pipeline,
    })
    .map_err(SolvePreparationError::Plan)?;
    Ok((launch, receipt))
}

/// Run the maximum-width stages using the measured full-step profile before
/// comparing working frontiers. The selected working width owns the command.
pub fn prepare_maximum_solve<Admitted, Pipeline, Selected, E>(
    request: SolvePreparationRequest,
    bootstrap: impl FnOnce() -> Result<Admitted, E>,
    refine: impl FnOnce(Admitted) -> Result<(u64, Admitted), E>,
    measure: impl FnOnce(u64, &Admitted) -> Result<(FixedSolvePipeline, Pipeline), E>,
    working: impl FnOnce(
        u64,
        Admitted,
        Pipeline,
        Option<&AppliedSolvePipeline>,
    ) -> Result<(u64, Selected), E>,
) -> Result<(FixedSolveLaunch, u64, Selected), SolvePreparationError<E>> {
    use PermutationSearchPhase::*;
    if request.plan.schema_version != EXECUTION_PLAN_SCHEMA_VERSION
        || !matches!(
            request.plan.phases.as_slice(),
            [
                InferenceCalibration,
                MaximumFrontierSearch,
                PipelineCalibration,
                WorkingCapacitySelection,
                Execute,
            ]
        )
    {
        return Err(SolvePreparationError::Plan(
            "invalid maximum-width preparation phases".into(),
        ));
    }
    let admitted = bootstrap().map_err(SolvePreparationError::Stage)?;
    let (boundary, admitted) = refine(admitted).map_err(SolvePreparationError::Stage)?;
    let (profile, measured) = measure(boundary, &admitted).map_err(SolvePreparationError::Stage)?;
    let initial = resolve_fixed_solve_launch(FixedSolveLaunchRequest {
        runner: request.runner.clone(),
        forward_depth: request.forward_depth,
        beam_width: boundary,
        pipeline: Some(profile),
    })
    .map_err(SolvePreparationError::Plan)?;
    let (width, selected) = working(
        boundary,
        admitted,
        measured,
        initial.applied_pipeline.as_ref(),
    )
    .map_err(SolvePreparationError::Stage)?;
    if width > boundary {
        return Err(SolvePreparationError::Plan(
            "working width exceeds admitted maximum".into(),
        ));
    }
    let launch = if width == boundary {
        initial
    } else {
        resolve_fixed_solve_launch(FixedSolveLaunchRequest {
            runner: request.runner,
            forward_depth: request.forward_depth,
            beam_width: width,
            pipeline: None,
        })
        .map_err(SolvePreparationError::Plan)?
    };
    Ok((launch, width, selected))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(
        autotune: bool,
        model_backend: &str,
        calibration_binary_name: Option<&str>,
        maximum_requested: bool,
        discover_capacity: bool,
    ) -> Vec<PermutationSearchPhase> {
        resolve(PermutationSearchPhaseRequest {
            autotune,
            model_backend: model_backend.into(),
            calibration_binary_name: calibration_binary_name.map(str::to_owned),
            maximum_requested,
            discover_capacity,
        })
        .phases
    }

    #[test]
    fn preserves_inference_and_pipeline_calibration_predicates() {
        use PermutationSearchPhase::*;

        assert_eq!(
            plan(
                true,
                "mlp",
                Some("stream1_native_mlp_benchmark"),
                false,
                false
            ),
            vec![InferenceCalibration, PipelineCalibration, Execute]
        );
        assert_eq!(
            plan(
                true,
                "mlp",
                Some("stream1_cutlass_mlp_benchmark"),
                false,
                false
            ),
            vec![Execute]
        );
        assert_eq!(
            plan(true, "ensemble", None, false, false),
            vec![InferenceCalibration, PipelineCalibration, Execute]
        );
        assert_eq!(plan(true, "transformer", None, false, false), vec![Execute]);
        assert_eq!(
            plan(
                false,
                "mlp",
                Some("stream1_native_mlp_benchmark"),
                false,
                false
            ),
            vec![Execute]
        );
    }

    #[test]
    fn preserves_capacity_and_maximum_stage_order_and_failure_boundary() {
        use PermutationSearchPhase::*;

        assert_eq!(
            plan(
                true,
                "mlp",
                Some("stream1_libtorch_mlp_benchmark"),
                false,
                true
            ),
            vec![
                InferenceCalibration,
                CapacityDiscovery,
                PipelineCalibration,
                Execute
            ]
        );
        assert_eq!(
            plan(
                true,
                "mlp",
                Some("stream1_libtorch_mlp_benchmark"),
                true,
                true
            ),
            vec![
                InferenceCalibration,
                MaximumFrontierSearch,
                PipelineCalibration,
                WorkingCapacitySelection,
                Execute
            ]
        );
        // Preserve the existing delayed unsupported-calibrator failure at the
        // maximum-frontier phase, after preparation and runner snapshotting.
        assert_eq!(
            plan(true, "transformer", None, true, false),
            vec![MaximumFrontierSearch, Execute]
        );
        // Fixed-width capacity discovery likewise remains a requested phase;
        // the caller raises at its former boundary when calibration is absent.
        assert_eq!(
            plan(true, "transformer", None, false, true),
            vec![CapacityDiscovery, Execute]
        );
    }
    #[test]
    fn execution_plan_preserves_exact_width_and_maximum_calibration_width() {
        let request = |requested_beam_width, autotune| PermutationSearchExecutionPlanRequest {
            autotune,
            model_backend: "transformer".into(),
            calibration_binary_name: None,
            requested_beam_width,
            discover_capacity: false,
        };
        let exact = resolve_execution_plan(request(RequestedBeamWidth::Exact(37), false)).unwrap();
        assert_eq!(exact.calibration_beam_width, 37);
        assert_eq!(exact.phases, vec![PermutationSearchPhase::Execute]);

        let maximum =
            resolve_execution_plan(request(RequestedBeamWidth::Token("max".into()), true)).unwrap();
        assert_eq!(
            maximum.calibration_beam_width,
            MAXIMUM_CALIBRATION_BEAM_WIDTH
        );
        assert_eq!(
            maximum.phases,
            vec![
                PermutationSearchPhase::MaximumFrontierSearch,
                PermutationSearchPhase::Execute
            ]
        );
        assert!(
            resolve_execution_plan(request(RequestedBeamWidth::Token("maximum".into()), true))
                .is_err()
        );
        assert!(
            resolve_execution_plan(request(RequestedBeamWidth::Token("max".into()), false))
                .is_err()
        );
    }
}
