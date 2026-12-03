//! Typed exact-capacity component receipts and a scheduling proxy, not wall time.
use crate::{
    planning::{validate_rank_plans, RankPlan},
    ContractError,
};
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, ContractError>;
fn invalid() -> ContractError {
    ContractError::Invalid("component calibration contract")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentPlan {
    #[serde(flatten)]
    pub base: RankPlan,
    pub frontier_state_capacity: u64,
    #[serde(rename = "STREAM3_RING_SLOTS")]
    pub staging: u64,
    #[serde(rename = "STREAM4_BATCH_CANDIDATES")]
    pub flush: u64,
    #[serde(rename = "SHARD_CAPACITY_CANDIDATES")]
    pub capacity: u64,
    #[serde(rename = "STREAM4_ACTIVE_SORT_SLOTS")]
    pub sort_slots: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransportReceipt {
    pub items: u64,
    pub seconds: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentReceipt {
    pub component_calibration: bool,
    pub correctness_passed: bool,
    pub full_step_verified: bool,
    pub rank: u32,
    #[serde(flatten)]
    pub timing: ComponentTiming,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentTiming {
    pub outer_candidates: u64,
    pub shard_capacity: u64,
    pub sort_jobs_concurrent: u64,
    pub stream3_seconds: Vec<f64>,
    pub stream4_group_seconds: Vec<f64>,
    pub union_seconds: Vec<f64>,
    pub transport: Vec<TransportReceipt>,
}
fn times(values: &[f64]) -> Result<()> {
    if values.len() < 5 || values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        Err(invalid())
    } else {
        Ok(())
    }
}
fn validate_row(
    row: &ComponentReceipt,
    plan: &ComponentPlan,
    moves: u32,
    rank: usize,
) -> Result<()> {
    let timing = &row.timing;
    let outer = plan
        .base
        .outer_batch
        .checked_mul(plan.staging)
        .and_then(|n| n.checked_mul(moves as u64))
        .ok_or(ContractError::Overflow("component outer candidates"))?;
    if !(1..=255).contains(&moves)
        || plan.staging == 0
        || plan.flush == 0
        || plan.capacity == 0
        || plan.sort_slots == 0
        || plan.base.shards == 0
        || plan.frontier_state_capacity == 0
        || !row.component_calibration
        || !row.correctness_passed
        || row.full_step_verified
        || row.rank != rank as u32
        || timing.outer_candidates != outer
        || timing.shard_capacity != plan.capacity
        || timing.sort_jobs_concurrent == 0
        || timing.sort_jobs_concurrent
            != plan.sort_slots.min(
                plan.base
                    .shards
                    .checked_mul(2)
                    .ok_or(ContractError::Overflow("physical component shard buffers"))?,
            )
    {
        return Err(invalid());
    }
    for values in [
        &timing.stream3_seconds,
        &timing.stream4_group_seconds,
        &timing.union_seconds,
    ] {
        times(values)?;
    }
    let mut previous = 0;
    for volume in &timing.transport {
        if volume.items <= previous || volume.items > outer {
            return Err(invalid());
        }
        previous = volume.items;
        times(&volume.seconds)?;
    }
    if (plan.base.world > 1 && previous != outer)
        || (plan.base.world == 1 && !timing.transport.is_empty())
    {
        return Err(invalid());
    }
    Ok(())
}
pub fn validate_components(
    rows: &[ComponentReceipt],
    plans: &[ComponentPlan],
    beam: u64,
    moves: u32,
) -> Result<()> {
    validate_rank_plans(
        &plans.iter().map(|p| p.base.clone()).collect::<Vec<_>>(),
        beam,
    )?;
    if rows.len() != plans.len() {
        return Err(invalid());
    }
    for (rank, (row, plan)) in rows.iter().zip(plans).enumerate() {
        validate_row(row, plan, moves, rank)?;
    }
    Ok(())
}
fn sample(values: &[f64], repeat: Option<usize>, public: bool) -> Result<f64> {
    if let Some(index) = repeat {
        return values.get(index).copied().ok_or_else(invalid);
    }
    if values.is_empty() {
        return Err(invalid());
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let middle = ordered.len() / 2;
    Ok(if ordered.len() % 2 == 0 {
        let lower = ordered[middle - 1];
        let upper = ordered[middle];
        if public {
            (lower + upper) * 0.5
        } else {
            lower * 0.5 + upper * 0.5
        }
    } else {
        ordered[middle]
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServiceEnvelope {
    pub service_envelope_seconds: f64,
    pub service_work_seconds: f64,
    pub downstream_service_work_seconds: f64,
    pub inference_seconds: f64,
    pub stream3_seconds: f64,
    pub stream4_seconds: f64,
    pub transport_seconds: f64,
    pub union_seconds: f64,
    pub scope: String,
}
#[derive(Clone, Copy, Debug)]
pub struct ServiceGeometry {
    pub frontier_state_capacity: u64,
    pub world: u32,
    pub shards: u64,
    pub flush: u64,
}

/// Score observations admitted by the public probes. In particular, NCCL can
/// measure an equal number of items per rank and report a total below the outer
/// candidate count. Use the measured volume without applying standalone admission.
pub fn public_service_costs(
    rows: &[ComponentTiming],
    plan: ServiceGeometry,
    moves: u32,
    inference_seconds: f64,
    include_repeats: bool,
) -> Result<(ServiceEnvelope, Vec<f64>)> {
    let estimate =
        calculate_service_costs(rows.iter(), plan, moves, inference_seconds, None, true)?;
    let repeats = if include_repeats {
        (0..5)
            .map(|index| {
                calculate_service_costs(
                    rows.iter(),
                    plan,
                    moves,
                    inference_seconds,
                    Some(index),
                    true,
                )
                .map(|cost| cost.downstream_service_work_seconds)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    Ok((estimate, repeats))
}

pub fn service_envelope(
    rows: &[ComponentReceipt],
    plan: &ComponentPlan,
    moves: u32,
    inference_seconds: f64,
    repeat: Option<usize>,
) -> Result<ServiceEnvelope> {
    if !inference_seconds.is_finite()
        || inference_seconds <= 0.
        || rows.len() != plan.base.world as usize
        || rows.is_empty()
    {
        return Err(invalid());
    }
    for (rank, row) in rows.iter().enumerate() {
        validate_row(row, plan, moves, rank)?;
    }
    let geometry = ServiceGeometry {
        frontier_state_capacity: plan.frontier_state_capacity,
        world: plan.base.world,
        shards: plan.base.shards,
        flush: plan.flush,
    };
    calculate_service_costs(
        rows.iter().map(|row| &row.timing),
        geometry,
        moves,
        inference_seconds,
        repeat,
        false,
    )
}

fn calculate_service_costs<'a>(
    rows: impl Iterator<Item = &'a ComponentTiming> + Clone,
    plan: ServiceGeometry,
    moves: u32,
    inference_seconds: f64,
    repeat: Option<usize>,
    public: bool,
) -> Result<ServiceEnvelope> {
    let first = rows.clone().next().ok_or_else(invalid)?;
    let flush = plan.flush.min(first.shard_capacity);
    if flush == 0
        || plan.shards == 0
        || first.outer_candidates == 0
        || first.sort_jobs_concurrent == 0
    {
        return Err(invalid());
    }
    let gross = plan.frontier_state_capacity as u128 * moves as u128;
    let slow = |get: fn(&ComponentTiming) -> &[f64]| -> Result<f64> {
        rows.clone()
            .map(|r| sample(get(r), repeat, public))
            .try_fold(0.0f64, |a, b| Ok(a.max(b?)))
    };
    let parents = if public {
        (u128::from(plan.frontier_state_capacity) * u128::from(plan.world)) as f64
    } else {
        plan.frontier_state_capacity as f64 * plan.world as f64
    };
    let inference = parents * inference_seconds;
    let s3 = gross.div_ceil(first.outer_candidates as u128) as f64 * slow(|r| &r.stream3_seconds)?;
    let jobs = plan.shards as u128 * gross.div_ceil(plan.shards as u128).div_ceil(flush as u128);
    let s4 = jobs.div_ceil(first.sort_jobs_concurrent as u128) as f64
        * slow(|r| &r.stream4_group_seconds)?;
    let mut transport = 0.0f64;
    if !first.transport.is_empty() {
        for row in rows.clone() {
            let last = row
                .transport
                .last()
                .filter(|last| last.items > 0)
                .ok_or_else(invalid)?;
            transport = transport.max(
                gross.div_ceil(last.items as u128) as f64 * sample(&last.seconds, repeat, public)?,
            );
        }
    }
    let union = plan.shards as f64 * slow(|r| &r.union_seconds)?;
    let downstream = s3 + s4 + transport + union;
    let work = if public {
        inference + s3 + s4 + transport + union
    } else {
        inference + downstream
    };
    let envelope = inference.max(s3).max(s4).max(transport) + union;
    if !work.is_finite() || !envelope.is_finite() {
        return Err(ContractError::Overflow("service timing proxy"));
    }
    Ok(ServiceEnvelope {
        service_envelope_seconds: envelope,
        service_work_seconds: work,
        downstream_service_work_seconds: downstream,
        inference_seconds: inference,
        stream3_seconds: s3,
        stream4_seconds: s4,
        transport_seconds: transport,
        union_seconds: union,
        scope: "isolated exact-capacity service envelope; not full-step timing".into(),
    })
}
