//! Preserve the numeric frontier; only verified measured batches may replace it.
use crate::{profile_cache, Error, Result};
use beam_core::{
    calibration::{Estimate, Measurement},
    inference::estimate_calibration_compatible,
    planning::{validate_rank_plans, RankPlan},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const PEAK_RESERVE_MARGIN_BYTES: u64 = 512 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub parent_batch: u64,
    pub reserve_bytes: u64,
    pub estimate: Estimate,
}
pub struct PublicInferenceObservation {
    pub batch: u64,
    pub rank: u64,
    pub parents: u64,
    pub peak_bytes: u64,
    pub correctness_passed: bool,
    pub seconds: Vec<f64>,
}

pub struct PublicMeasurements {
    pub world: u64,
    pub preferred_batch: u64,
    pub max_batch: u64,
    pub telemetry_schema: u64,
    pub observations: Vec<PublicInferenceObservation>,
}

/// Public calibrations retain their historical receipt thresholds, estimator
/// and encounter order. Coarse Rust calibration has its own cache contract.
pub fn public_measured_candidates<E>(
    measurements: &PublicMeasurements,
    mut telemetry_allowed: impl FnMut(u64, bool) -> std::result::Result<bool, E>,
) -> std::result::Result<Vec<Candidate>, E> {
    let mut groups = BTreeMap::<u64, Vec<&PublicInferenceObservation>>::new();
    let mut encounter_order = Vec::new();
    for row in &measurements.observations {
        if row.batch == 0 || row.batch > measurements.max_batch {
            continue;
        }
        let group = groups.entry(row.batch).or_insert_with(|| {
            encounter_order.push(row.batch);
            Vec::new()
        });
        group.push(row);
    }

    let mut candidates = Vec::new();
    for batch in encounter_order {
        let rows = &groups[&batch];
        if rows.len() as u64 != measurements.world {
            continue;
        }
        let mut ranks = BTreeSet::new();
        if rows.iter().any(|row| {
            !row.correctness_passed || row.rank >= measurements.world || !ranks.insert(row.rank)
        }) {
            continue;
        }
        if measurements.telemetry_schema >= 3
            && !telemetry_allowed(batch, measurements.telemetry_schema >= 6)?
        {
            continue;
        }
        let parents_per_rank = rows[0].parents;
        if parents_per_rank == 0 || rows.iter().any(|row| row.parents != parents_per_rank) {
            continue;
        }
        let Some(parents) = parents_per_rank.checked_mul(measurements.world) else {
            continue;
        };
        let Some(reserve_bytes) = rows
            .iter()
            .map(|row| row.peak_bytes)
            .max()
            .and_then(|peak| peak.checked_add(PEAK_RESERVE_MARGIN_BYTES))
        else {
            continue;
        };
        let repeats = rows.iter().map(|row| row.seconds.len()).min().unwrap_or(0);
        let profile = batch.to_string();
        let samples: Vec<_> = (0..repeats)
            .map(|repeat| Measurement {
                profile: profile.clone(),
                parents,
                seconds_by_rank: rows.iter().map(|row| row.seconds[repeat]).collect(),
                correctness_passed: true,
                memory_admitted: true,
                throttled: false,
            })
            .collect();
        if let Ok(estimate) = estimate_calibration_compatible(&profile, &samples) {
            candidates.push(Candidate {
                parent_batch: batch,
                reserve_bytes,
                estimate,
            });
        }
    }
    candidates.sort_by(|a, b| {
        (a.parent_batch != measurements.preferred_batch)
            .cmp(&(b.parent_batch != measurements.preferred_batch))
            .then_with(|| a.estimate.median.total_cmp(&b.estimate.median))
            .then_with(|| a.reserve_bytes.cmp(&b.reserve_bytes))
    });
    Ok(candidates)
}

pub fn measured_candidates(data: &Value, max_batch: u64) -> Result<Vec<Candidate>> {
    let rows = data["records"]
        .as_array()
        .ok_or_else(|| Error::Message("missing inference records".into()))?;
    let signature = &data["signature"];
    let cap = signature["max_batch"]
        .as_u64()
        .unwrap_or(max_batch)
        .min(max_batch);
    let batches: BTreeSet<_> = rows
        .iter()
        .filter_map(|r| r["batch"].as_u64())
        .filter(|n| *n > 0 && *n <= cap)
        .collect();
    let mut candidates = Vec::new();
    for batch in batches {
        let peak = rows
            .iter()
            .filter(|r| r["batch"].as_u64() == Some(batch))
            .filter_map(|r| r["torch_reserved_peak_bytes"].as_u64())
            .max();
        let Some(reserve) = peak.and_then(|n| n.checked_add(PEAK_RESERVE_MARGIN_BYTES)) else {
            continue;
        };
        let mut candidate = data.clone();
        candidate["parent_batch"] = json!(batch);
        candidate["reserve_bytes"] = json!(reserve);
        // Recompute quality, rank membership, timing and telemetry from raw rows.
        if let Ok(verified) = profile_cache::normalize(&candidate, signature, cap) {
            candidates.push(Candidate {
                parent_batch: batch,
                reserve_bytes: reserve,
                estimate: serde_json::from_value(verified["estimate"].clone())?,
            });
        }
    }
    candidates.sort_by(|a, b| {
        (Some(a.parent_batch) != data["parent_batch"].as_u64())
            .cmp(&(Some(b.parent_batch) != data["parent_batch"].as_u64()))
            .then_with(|| a.estimate.median.total_cmp(&b.estimate.median))
            .then_with(|| a.reserve_bytes.cmp(&b.reserve_bytes))
            .then_with(|| a.parent_batch.cmp(&b.parent_batch))
    });
    Ok(candidates)
}
pub fn with_candidate(data: &Value, candidate: &Candidate) -> Value {
    let mut result = data.clone();
    result["parent_batch"] = json!(candidate.parent_batch);
    result["reserve_bytes"] = json!(candidate.reserve_bytes);
    result["estimate"] = json!(candidate.estimate);
    result
}
pub fn capacity_seed(data: &Value, max_batch: u64) -> Result<Value> {
    let candidate = measured_candidates(data, max_batch)?
        .into_iter()
        .min_by(|a, b| a.estimate.median.total_cmp(&b.estimate.median))
        .ok_or_else(|| {
            Error::CapacityRejected("no verified inference batch for maximum frontier".into())
        })?;
    let mut result = with_candidate(data, &candidate);
    result["capacity_bootstrap"] = json!({"objective":"fastest verified inference first; frontier uses remaining memory",
        "unconstrained_batch":data["parent_batch"]});
    Ok(result)
}
pub enum AdmissionOutcome<T> {
    Accepted(T),
    CapacityRejected(String),
}

pub struct AdmissionChoice<C, T> {
    pub candidate: C,
    pub output: T,
    pub rejected: Vec<(C, String)>,
}

/// Retain the first admitted cohort in measured order. A capacity rejection
/// permits another attempt; every other failure immediately stops admission.
pub fn try_measured_admission<C, T, E>(
    candidates: impl IntoIterator<Item = C>,
    mut admit: impl FnMut(&C) -> std::result::Result<AdmissionOutcome<T>, E>,
) -> std::result::Result<Option<AdmissionChoice<C, T>>, E> {
    let mut rejected = Vec::new();
    for candidate in candidates {
        match admit(&candidate)? {
            AdmissionOutcome::Accepted(output) => {
                return Ok(Some(AdmissionChoice { candidate, output, rejected }));
            }
            AdmissionOutcome::CapacityRejected(reason) => rejected.push((candidate, reason)),
        }
    }
    Ok(None)
}

pub fn select_admitted(
    data: &Value,
    max_batch: u64,
    beam: u64,
    mut admit: impl FnMut(&Candidate) -> Result<Vec<Value>>,
) -> Result<(Value, Vec<Value>)> {
    if data["signature"]["requested_beam_width"].as_u64() != Some(beam) || beam == 0 {
        return Err(Error::Message(
            "inference admission requires exact requested frontier".into(),
        ));
    }
    let choice = try_measured_admission(measured_candidates(data, max_batch)?, |candidate| {
        match admit(candidate) {
            Ok(plans) => Ok(AdmissionOutcome::Accepted(plans)),
            Err(Error::CapacityRejected(reason)) => Ok(AdmissionOutcome::CapacityRejected(reason)),
            Err(error) => Err(error),
        }
    })?
    .ok_or_else(|| Error::CapacityRejected(format!(
        "no measured inference batch admits requested frontier {beam}"
    )))?;
    let plans = choice.output;
    let typed: Vec<RankPlan> = serde_json::from_value(json!(plans))?;
    validate_rank_plans(&typed, beam)?;
    if data["signature"]["world_size"].as_u64() != Some(typed.len() as u64)
        || typed
            .iter()
            .enumerate()
            .any(|(rank, plan)| plan.rank != Some(rank as u32))
    {
        return Err(Error::Message(
            "inference admission does not contain the requested ordered rank cohort".into(),
        ));
    }
    let mut attempts: Vec<_> = choice.rejected.into_iter().map(|(candidate, reason)| {
        json!({"candidate":candidate,"admitted":false,"reason":reason})
    }).collect();
    attempts.push(json!({"candidate":choice.candidate,"admitted":true}));
    let mut result = with_candidate(data, &choice.candidate);
    result["inference_admission"] = json!({"unconstrained_batch":data["parent_batch"],
        "unconstrained_estimate":data["estimate"],"attempts":attempts,"requested_beam":beam,"plans":plans});
    Ok((result, plans))
}
