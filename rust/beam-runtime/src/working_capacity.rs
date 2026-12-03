//! Bounded full-step comparisons; numeric widths never enter this policy.
use crate::{Error, Result};
use beam_core::calibration::{estimate, Estimate, Measurement};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub fn require_full_step(beam: u64, world: u32, pipeline: &Value) -> Result<Estimate> {
    if pipeline["phase"] != "pipeline_measured"
        || pipeline["pipeline_verified"] != true
        || pipeline["measurement_scope"] != "full_requested_frontier"
        || pipeline["requested_beam_effective"].as_u64() != Some(beam)
    {
        return Err(Error::Message(
            "working frontier requires verified full steps at the exact width".into(),
        ));
    }
    let profile = pipeline["selection"]
        .as_str()
        .ok_or_else(|| Error::Message("missing full-step selection".into()))?;
    let samples: Vec<Measurement> = serde_json::from_value(pipeline["measurements"].clone())?;
    if samples.iter().any(|r| {
        r.parents != beam || r.seconds_by_rank.len() != world as usize || r.profile != profile
    }) {
        return Err(Error::Message(
            "full-step cohort/width/profile mismatch".into(),
        ));
    }
    let result = estimate(profile, &samples)?;
    if json!(result) != pipeline["estimate"] {
        return Err(Error::Message(
            "full-step estimate differs from raw measurements".into(),
        ));
    }
    Ok(result)
}
#[derive(Debug, Serialize, Deserialize)]
pub struct WorkingSelection {
    pub beam: u64,
    pub pipeline: Value,
    pub efficiency_verified: bool,
    pub comparisons: Vec<Value>,
    pub scope: String,
}
pub struct Comparison<T> {
    pub retention: f64,
    pub evidence: T,
}

impl<T> Comparison<T> {
    fn sufficient(&self) -> bool {
        self.retention >= 0.8
    }
}

pub struct WorkingChoice<P, T> {
    pub beam: u64,
    pub pipeline: P,
    pub cached: Option<T>,
    pub comparisons: Vec<T>,
}

pub enum WorkingError<E> {
    Source(E),
    UnsaturatedReference,
    DidNotConverge,
}

/// Reuse compatible full-step evidence first, then compare a freshly measured half-width.
pub fn select<P, T, S, E>(
    mut beam: u64,
    mut pipeline: P,
    max_rounds: usize,
    mut inspect: impl FnMut(u64, &P) -> std::result::Result<(Option<Comparison<T>>, S), E>,
    mut minimum: impl FnMut() -> std::result::Result<u64, E>,
    mut compare: impl FnMut(u64, u64, &P, S) -> std::result::Result<(P, Comparison<T>), E>,
) -> std::result::Result<WorkingChoice<P, T>, WorkingError<E>> {
    let mut comparisons = vec![];
    for _ in 0..max_rounds {
        let (cached, current) = inspect(beam, &pipeline).map_err(WorkingError::Source)?;
        if let Some(cached) = cached.filter(Comparison::sufficient) {
            return Ok(WorkingChoice {
                beam,
                pipeline,
                cached: Some(cached.evidence),
                comparisons,
            });
        }
        let width = beam / 2;
        if width < minimum().map_err(WorkingError::Source)? {
            return Err(WorkingError::UnsaturatedReference);
        }
        let (reference, measured) = compare(beam, width, &pipeline, current)
            .map_err(WorkingError::Source)?;
        let accepted = measured.sufficient();
        comparisons.push(measured.evidence);
        if accepted {
            return Ok(WorkingChoice {
                beam,
                pipeline,
                cached: None,
                comparisons,
            });
        }
        beam = width;
        pipeline = reference;
    }
    Err(WorkingError::DidNotConverge)
}

pub fn choose(
    beam: u64,
    pipeline: Value,
    micro: u64,
    world: u32,
    mut measure: impl FnMut(u64, &Value) -> Result<Value>,
) -> Result<WorkingSelection> {
    let minimum = micro
        .checked_mul(world as u64)
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::Message("invalid saturated working comparison".into()))?;
    let choice = select(
        beam,
        pipeline,
        3,
        |beam, pipeline| Ok((None, require_full_step(beam, world, pipeline)?)),
        || Ok(minimum),
        |current, width, pipeline, upper| {
            let reference = measure(width, pipeline)?;
            if reference["environment"] != pipeline["environment"] {
                return Err(Error::Message(
                    "working reference changed the frozen execution profile".into(),
                ));
            }
            let lower = require_full_step(width, world, &reference)?;
            let retention = lower.median / upper.median;
            let near_linear = retention >= 0.8;
            let evidence = json!({"tested_beam":current,"reference_beam":width,
                "seconds_per_parent":upper.median,"reference_seconds_per_parent":lower.median,
                "throughput_retention":retention,"near_linear":near_linear,
                "policy":"retain at least 80% of smaller measured-width throughput"});
            Ok((reference, Comparison { retention, evidence }))
        },
    )
    .map_err(|error| match error {
        WorkingError::Source(error) => error,
        WorkingError::UnsaturatedReference => Error::Message(
            "working boundary has no smaller saturated comparison".into(),
        ),
        WorkingError::DidNotConverge => Error::Message(
            "bounded working-frontier comparison did not find stable scaling".into(),
        ),
    })?;
    Ok(WorkingSelection {
        beam: choice.beam,
        pipeline: choice.pipeline,
        efficiency_verified: true,
        comparisons: choice.comparisons,
        scope: "largest suitable measured width; not an exhaustive efficient maximum".into(),
    })
}
