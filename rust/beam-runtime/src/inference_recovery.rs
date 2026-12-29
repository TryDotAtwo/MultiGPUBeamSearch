//! Sparse feasibility recovery after native rejection of every measured B.
//! Keep K fixed. Neither sparse exhaustion nor a timeout proves infeasibility.
use crate::{
    inference_admission::{select_measured, Candidate},
    Error, Result,
};
use serde_json::{json, Value};
use std::{collections::BTreeSet, time::Instant};

/// Only a complete native occupancy cohort can identify the mark plateau.
/// In particular, model row counts and model waves are not mark occupancy.
pub(crate) fn resident_parents(capacity: &Value, world: u32, moves: u64) -> Option<u64> {
    let rows = capacity["plans"].as_array()?;
    if moves == 0 || rows.len() != world as usize || rows.is_empty() {
        return None;
    }
    let mut largest = 0;
    for (rank, row) in rows.iter().enumerate() {
        if row["LOCAL_RANK"].as_u64() != Some(rank as u64)
            || row["WORLD_SIZE"].as_u64() != Some(u64::from(world))
        {
            return None;
        }
        largest = largest.max(row["rank_mark_candidates"].as_u64().filter(|n| *n > 0)?);
    }
    rows.iter()
        .all(|row| row["cohort_mark_candidates"].as_u64() == Some(largest))
        .then(|| largest.div_ceil(moves))
}

fn attempted(data: &Value) -> BTreeSet<u64> {
    let mut seen: BTreeSet<_> = data["records"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| r["batch"].as_u64())
        .collect();
    for key in ["rejected", "stat_rejected"] {
        if let Some(entries) = data[key].as_object() {
            seen.extend(entries.keys().filter_map(|s| s.parse::<u64>().ok()));
        }
    }
    if let Some(measured) = data["measured_candidates"].as_array() {
        seen.extend(measured.iter().filter_map(Value::as_u64));
    }
    seen
}

/// For u parents, j = ceil(A/u) is the number of batches covering a
/// resident mark wave. ceil(A/j) is the smallest B with that same j.
/// Halving each projected B bounds the number of probes logarithmically,
/// even when skipping previously measured or rejected points.
fn batches(
    upper: u64,
    seen: BTreeSet<u64>,
    resident: Option<u64>,
) -> impl Iterator<Item = u64> {
    let mut bound = if !seen.contains(&upper) {
        upper
    } else if resident.is_some() {
        upper.saturating_sub(1)
    } else {
        upper / 2
    };
    std::iter::from_fn(move || {
        while bound > 0 {
            let batch = resident.map_or(bound, |a| a.div_ceil(a.div_ceil(bound)));
            bound = batch / 2;
            if !seen.contains(&batch) {
                return Some(batch);
            }
        }
        None
    })
}

/// After validating the original job identity, remeasure just one shape.
/// Keep the original sample, workload and scorer. The reduced workspace
/// neither runs nor supplies evidence for the previous paired comparison.
pub(crate) fn trial_signature(signature: &Value, batch: u64) -> Value {
    let mut target = signature.clone();
    target["probe_capacity"] = json!(batch);
    if let Some(fields) = target.as_object_mut() {
        fields.remove("paired_batches");
        fields.remove("paired_counts");
    }
    target
}

pub(crate) fn select(
    data: &Value,
    max_batch: u64,
    beam: u64,
    resident: Option<u64>,
    preserve_parallel: bool,
    mut admit: impl FnMut(&Value, &Candidate) -> Result<Vec<Value>>,
    mut probe: impl FnMut(u64) -> Result<Value>,
) -> Result<Value> {
    let mut attempts = vec![];
    match select_measured(data, max_batch, beam, &mut attempts, None, |c| admit(data, c)) {
        Ok((selected, _)) => return Ok(selected),
        Err(Error::CapacityRejected(_)) if !attempts.is_empty() => {}
        Err(error) => return Err(error),
    }
    let started = Instant::now();
    let signature = &data["signature"];
    let field = |key: &str| {
        signature[key]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| Error::Message(format!("invalid recovery {key}")))
    };
    let upper = field("probe_capacity")?
        .min(field("max_batch")?)
        .min(max_batch)
        .min(beam.div_ceil(field("world_size")?));
    let prior = attempts.len();
    for batch in batches(upper, attempted(data), resident) {
        let trial = match probe(batch) {
            Ok(trial) => trial,
            Err(Error::CapacityRejected(reason)) => {
                attempts.push(json!({"parent_batch":batch,"phase":"probe",
                    "admitted":false,"reason":reason}));
                continue;
            }
            Err(error) => return Err(error),
        };
        let expected = trial_signature(signature, batch);
        if trial["signature"] != expected || trial["parent_batch"].as_u64() != Some(batch) {
            return Err(Error::Message("recovery changed the inference workload".into()));
        }
        match select_measured(
            &trial,
            max_batch,
            beam,
            &mut attempts,
            Some((batch, preserve_parallel)),
            |c| admit(&trial, c),
        ) {
            Ok((mut selected, _)) => {
                let admission = &mut selected["inference_admission"];
                admission["unconstrained_batch"] = data["parent_batch"].clone();
                admission["unconstrained_estimate"] = data["estimate"].clone();
                admission["recovery"] = json!({
                    "resident_mark_verified":resident.is_some(),
                    "resident_parents":resident, "prior_attempts":prior,
                    "preserve_parallel":preserve_parallel,
                    "wall_seconds":started.elapsed().as_secs_f64(),
                    "scope":"first admitted sparse batch at fixed width"
                });
                return Ok(selected);
            }
            Err(Error::CapacityRejected(_)) => {}
            Err(error) => return Err(error),
        }
    }
    Err(Error::CapacityRejected(format!(
        "sparse batch recovery exhausted for K={beam}, untested batches may still fit"
    )))
}
