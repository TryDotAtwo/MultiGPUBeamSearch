//! Preserve the numeric frontier; only verified measured batches may replace it.
use crate::{profile_cache, Error, Result};
use beam_core::{
    calibration::Estimate,
    planning::{validate_rank_plans, RankPlan},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub parent_batch: u64,
    pub reserve_bytes: u64,
    pub estimate: Estimate,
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
        // Diagnostic rows are evidence, not a second way to promote an
        // unverified or non-separated challenger after memory rejection.
        .filter(|&n| {
            !data["probe_pair"].is_array()
                || Some(n) == data["probe_pair"][0].as_u64()
                || (data["comparison_status"] == "keys_equal"
                    && data["comparison_promoted"] == true
                    && Some(n) == data["probe_pair"][1].as_u64()
                    && Some(n) == data["parent_batch"].as_u64())
        })
        .collect();
    let mut candidates = Vec::new();
    for batch in batches {
        let peak = rows
            .iter()
            .filter(|r| r["batch"].as_u64() == Some(batch))
            .filter_map(crate::inference::rank_reserve)
            .max();
        let Some(reserve) = peak else {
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
/// Size from the same control that ordinary inference calibration selected.
/// A lower median can overlap the control's observed range. Do not rerank
/// alternatives here, or silently drop a winner with missing telemetry.
pub(crate) fn capacity_control(
    data: &Value,
    max_batch: u64,
    previous: Option<&Value>,
) -> Result<Value> {
    let protected = previous.unwrap_or(data)["parent_batch"].to_string();
    if data["rejected"][&protected]
        .as_str()
        .is_some_and(|s| s.contains("GPU telemetry"))
    {
        return Err(Error::Message(
            "cannot confirm inference winner with missing or throttled GPU telemetry".into(),
        ));
    }
    profile_cache::normalize(data, &data["signature"], max_batch)
}

pub fn capacity_seed(data: &Value, max_batch: u64) -> Result<Value> {
    let mut result = capacity_control(data, max_batch, None)?;
    result["capacity_bootstrap"] = json!({
        "objective":"reserve the verified calibration choice before sizing the frontier",
        "unconstrained_batch":data["parent_batch"]
    });
    Ok(result)
}
pub fn select_admitted(
    data: &Value,
    max_batch: u64,
    beam: u64,
    admit: impl FnMut(&Candidate) -> Result<Vec<Value>>,
) -> Result<(Value, Vec<Value>)> {
    select_measured(data, max_batch, beam, &mut vec![], None, admit)
}

pub(crate) fn select_measured(
    data: &Value,
    max_batch: u64,
    beam: u64,
    attempts: &mut Vec<Value>,
    recovery: Option<(u64, bool)>,
    mut admit: impl FnMut(&Candidate) -> Result<Vec<Value>>,
) -> Result<(Value, Vec<Value>)> {
    if data["signature"]["requested_beam_width"].as_u64() != Some(beam) || beam == 0 {
        return Err(Error::Message(
            "inference admission requires exact requested frontier".into(),
        ));
    }
    let candidates = measured_candidates(data, max_batch)?;
    if let Some((batch, _)) = recovery {
        if candidates.len() != 1
            || candidates[0].parent_batch != batch
            || data["reserve_bytes"].as_u64() != Some(candidates[0].reserve_bytes)
        {
            return Err(Error::Message("invalid recovery batch evidence".into()));
        }
    }
    for candidate in candidates {
        let plans = match admit(&candidate) {
            Ok(plans) => plans,
            Err(Error::CapacityRejected(reason)) => {
                attempts.push(json!({"candidate":candidate,"admitted":false,"reason":reason}));
                continue;
            }
            Err(error) => return Err(error),
        };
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
        if let Some((batch, preserve_parallel)) = recovery {
            if typed[0].outer_batch != batch {
                return Err(Error::Message("recovery plan changed the parent batch".into()));
            }
            if preserve_parallel && !crate::maximum_beam::parallel_plan(&plans)? {
                attempts.push(json!({"candidate":candidate,"admitted":false,
                    "reason":"reduced_parallelism"}));
                continue;
            }
        }
        attempts.push(json!({"candidate":candidate,"admitted":true}));
        let mut result = with_candidate(data, &candidate);
        result["inference_admission"] = json!({"unconstrained_batch":data["parent_batch"],
            "unconstrained_estimate":data["estimate"],"attempts":attempts,"requested_beam":beam,"plans":plans});
        return Ok((result, plans));
    }
    Err(Error::CapacityRejected(format!(
        "no measured inference batch admits requested frontier {beam}"
    )))
}

/// Project the admitted cohort into logical rank order before computing the
/// pipeline identity. Per-device choices cannot be reused at a different B.
pub(crate) fn bind_folded_input(
    env: &mut crate::calibration::Environment,
    data: &Value,
    world: usize,
) -> Result<()> {
    const KEY: &str = "BEAM_STREAM1_FOLDED_PROFILE";
    env.remove(KEY);
    let Some(rows) = data["records"].as_array() else {
        return Ok(());
    };
    let selected = || rows.iter().filter(|r| r["batch"] == data["parent_batch"]);
    if !selected().any(|r| !r["folded_input"].is_null()) {
        return Ok(());
    }
    let invalid = || Error::Message("invalid folded input cohort".into());
    let batch = data["parent_batch"].as_u64().filter(|v| *v > 0).ok_or_else(invalid)?;
    let mut mask = vec![None; world];
    for row in selected() {
        let rank = row["device"].as_u64().filter(|v| *v < world as u64).ok_or_else(invalid)?;
        let obs = &row["folded_input"];
        let ms = |key: &str| {
            obs[key].as_f64().filter(|v| v.is_finite() && *v >= 0.).ok_or_else(invalid)
        };
        let packed = ms("packed_ms")?;
        let reference = ms("reference_ms")?;
        let use_packed = packed > 0. && packed < reference;
        if obs["packed"].as_bool() != Some(use_packed)
            || mask[rank as usize].replace(if use_packed { '1' } else { '0' }).is_some()
        {
            return Err(invalid());
        }
    }
    let bits = mask.into_iter().collect::<Option<String>>().ok_or_else(invalid)?;
    env.insert(KEY.into(), format!("{batch}:{bits}"));
    Ok(())
}

#[test]
fn folded_input_uses_the_admitted_rank_order_and_rejects_missing_rows() {
    let mut env = crate::calibration::Environment::new();
    let slow = json!({"packed_ms": 2.0, "reference_ms": 2.0, "packed": false});
    let fast = json!({"packed_ms": 1.0, "reference_ms": 2.0, "packed": true});
    let mut data = json!({"parent_batch": 12, "records": [
        {"batch": 24, "device": 0, "folded_input": slow},
        {"batch": 12, "device": 1, "folded_input": slow},
        {"batch": 12, "device": 0, "folded_input": fast}
    ]});
    bind_folded_input(&mut env, &data, 2).unwrap();
    assert_eq!(env["BEAM_STREAM1_FOLDED_PROFILE"], "12:10");
    data["records"][2]["device"] = json!(1);
    assert!(bind_folded_input(&mut env, &data, 2).is_err());
    assert!(!env.contains_key("BEAM_STREAM1_FOLDED_PROFILE"));
}
