//! Bounded scheduling proposals. Only the native planner can admit memory.
use crate::{
    components::ServiceEnvelope,
    planning::{preserves_forward_batches, scheduling_key, RING_COUNT, TUNABLE_KEYS},
    ContractError,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
pub type Environment = BTreeMap<String, String>;
pub const POLICY: &str = "rust-schedule-transitions-v2";
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hardware {
    pub sm_count: u32,
    pub l2_bytes: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchGeometry {
    pub beam: u64,
    pub world: u32,
    pub moves: u32,
    pub alignment: u64,
    pub row_factor: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProposedProfile {
    pub name: String,
    pub environment: Environment,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Proposals {
    pub candidates: Vec<ProposedProfile>,
    pub omitted: Vec<String>,
    pub regime: String,
    pub policy: String,
}
fn invalid() -> ContractError {
    ContractError::Invalid("downstream scheduling proposal")
}
pub fn validate_environment(env: &Environment, micro: u64) -> Result<(), ContractError> {
    if TUNABLE_KEYS.iter().any(|key| !env.contains_key(*key))
        || !(1..=crate::inference::MAX_PROBE_BATCH).contains(&micro)
        || env.get("BEAM_ENSEMBLE_INFERENCE_MICRO") != Some(&micro.to_string())
    {
        return Err(invalid());
    }
    for (key, value) in env {
        if (!scheduling_key(key) && key != "BEAM_ENSEMBLE_INFERENCE_MICRO")
            || value.is_empty()
            || !value.bytes().all(|c| c.is_ascii_digit())
            || !value
                .parse::<u64>()
                .is_ok_and(|n| n > 0 && n <= u32::MAX as u64)
        {
            return Err(invalid());
        }
    }
    Ok(())
}
fn round_up(n: u128, alignment: u64) -> Result<u64, ContractError> {
    u64::try_from(n.div_ceil(alignment as u128) * alignment as u128)
        .map_err(|_| ContractError::Overflow("profile rounding"))
}
pub fn proposals(
    shape: &SearchGeometry,
    baseline: &Environment,
    hardware: &Hardware,
    service: &ServiceEnvelope,
    fine: bool,
    seen: &BTreeSet<Environment>,
) -> Result<Proposals, ContractError> {
    if shape.beam == 0
        || shape.world == 0
        || shape.world > 65535
        || !(1..=255).contains(&shape.moves)
        || shape.alignment == 0
        || (shape.row_factor != 1 && shape.row_factor != shape.moves as u64)
        || hardware.sm_count == 0
    {
        return Err(invalid());
    }
    let value = |key: &str| {
        baseline
            .get(key)
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(invalid)
    };
    let micro = value("BEAM_ENSEMBLE_INFERENCE_MICRO")?;
    validate_environment(baseline, micro)?;
    let (outer, shards, staging, lanes, batch) = (
        value("BEAM_B_MICRO")?,
        value("BEAM_SHARD_COUNT")?,
        value("BEAM_STREAM3_RING_SLOTS")?,
        value("BEAM_STREAM4_ACTIVE_SORT_SLOTS")?,
        value("BEAM_STREAM4_BATCH_CANDIDATES")?,
    );
    let quantum = micro
        .checked_mul(shape.row_factor)
        .ok_or(ContractError::Overflow("inference row quantum"))?;
    let local = shape.beam.div_ceil(shape.world as u64);
    let parents = outer / shape.row_factor;
    if outer % shape.row_factor != 0
        || !preserves_forward_batches(parents, micro, local)
        || (shape.row_factor != 1 && outer % quantum != 0)
    {
        return Err(invalid());
    }
    let jobs = local.div_ceil(parents);
    let candidates = parents
        .checked_mul(shape.moves as u64)
        .ok_or(ContractError::Overflow("candidates per submission"))?;
    if candidates == 0 || candidates > i32::MAX as u64 {
        return Err(invalid());
    }
    let max_staging = i32::MAX as u64 / candidates;
    let max_shards = (u32::MAX / 2) as u64;
    if shards > max_shards || staging > max_staging || lanes > shards {
        return Err(invalid());
    }
    let times = [
        service.inference_seconds,
        service.stream3_seconds,
        service.stream4_seconds,
        service.transport_seconds,
        service.union_seconds,
        service.downstream_service_work_seconds,
    ];
    if times.iter().any(|t| !t.is_finite() || *t < 0.) || service.inference_seconds <= 0. {
        return Err(invalid());
    }
    let mut pool = Vec::new();
    let mut add = |name: String, updates: Vec<(&str, u64)>| {
        let mut environment = baseline.clone();
        for (key, value) in updates {
            environment.insert(key.into(), value.to_string());
        }
        pool.push(ProposedProfile { name, environment });
    };
    // A fine step changes a discrete scheduling unit, never an arbitrary
    // fraction of the selected batch. The cold proposals also include
    // coupled changes to sort concurrency, survivor slabs and dispatches.
    let gross = local as u128 * shape.moves as u128;
    let per_shard = gross.div_ceil(shards as u128);
    let mut shard_seeds = BTreeSet::from([shards.saturating_sub(1).max(1), shards + 1]);
    let mut stage_seeds = BTreeSet::from([staging.saturating_sub(1).max(1), staging + 1]);
    let mut lane_seeds = BTreeSet::from([lanes.saturating_sub(1).max(1), lanes + 1]);
    let mut flush_seeds = BTreeSet::from([
        batch.saturating_sub(shape.alignment),
        batch.saturating_add(shape.alignment),
    ]);
    let mut outer_seeds = BTreeSet::from([outer.saturating_sub(quantum), outer + quantum]);
    if !fine {
        let sms = hardware.sm_count as u64;
        shard_seeds.extend([1, lanes, sms, local.div_ceil(shape.alignment)]);
        lane_seeds.extend([1, shards, sms.min(shards)]);
        // Measured downstream release time per transaction and measured
        // producer time per submission. The native planner admits memory.
        let transactions = jobs.div_ceil(staging);
        let release = (service.stream3_seconds + service.transport_seconds) / transactions as f64;
        let submit = service.inference_seconds / jobs as f64;
        let window = ((release / submit).ceil() as u64).saturating_add(1);
        stage_seeds.extend([1, jobs.min(max_staging), window.min(max_staging)]);
        let local_slab = round_up(local.div_ceil(shards) as u128, shape.alignment)?;
        flush_seeds.insert(local_slab);
        if per_shard <= i32::MAX as u128 {
            flush_seeds.insert(round_up(per_shard, shape.alignment)?);
        }
        if hardware.l2_bytes >= 32 {
            flush_seeds.insert(round_up((hardware.l2_bytes / 32) as u128, shape.alignment)?);
        }
        outer_seeds.insert(quantum);
        if let Some(group) = outer.checked_mul(staging) {
            outer_seeds.insert(group);
        }
    }
    if baseline.contains_key(RING_COUNT) {
        // A ring holds one transaction. One is being filled while older
        // transactions wait for Stream3 and transport to release them.
        // Only an explicitly priced study measures these proposals.
        let rings = value(RING_COUNT)?;
        let mut depths = BTreeSet::from([rings.saturating_sub(1), rings + 1]);
        if !fine {
            let release = service.stream3_seconds + service.transport_seconds;
            let pending = (release / service.inference_seconds).ceil() as u64;
            depths.extend([1, pending.saturating_add(1)]);
        }
        let useful = jobs.div_ceil(staging).min(u32::MAX as u64 / staging);
        for depth in depths.into_iter().filter(|r| *r > 0 && *r <= useful) {
            add(format!("rings-{depth}"), vec![(RING_COUNT, depth)]);
        }
    }
    for s in shard_seeds.into_iter().filter(|s| *s <= max_shards) {
        add(
            format!("shards-{s}"),
            vec![
                ("BEAM_SHARD_COUNT", s),
                ("BEAM_STREAM4_ACTIVE_SORT_SLOTS", lanes.min(s)),
            ],
        );
        if !fine {
            let slab = round_up(local.div_ceil(s) as u128, shape.alignment)?;
            if slab <= (i32::MAX / 2) as u64 {
                add(
                    format!("slab-{s}"),
                    vec![
                        ("BEAM_SHARD_COUNT", s),
                        (
                            "BEAM_STREAM4_ACTIVE_SORT_SLOTS",
                            s.min(hardware.sm_count as u64),
                        ),
                        ("BEAM_STREAM4_BATCH_CANDIDATES", slab),
                    ],
                );
            }
        }
    }
    for n in stage_seeds.into_iter().filter(|t| *t <= max_staging) {
        add(format!("staging-{n}"), vec![("BEAM_STREAM3_RING_SLOTS", n)]);
    }
    for n in lane_seeds.into_iter().filter(|n| *n <= shards) {
        add(
            format!("lanes-{n}"),
            vec![("BEAM_STREAM4_ACTIVE_SORT_SLOTS", n)],
        );
    }
    for n in flush_seeds
        .into_iter()
        .filter(|n| *n > 0 && *n <= (i32::MAX / 2) as u64)
    {
        add(
            format!("batch-{n}"),
            vec![("BEAM_STREAM4_BATCH_CANDIDATES", n)],
        );
    }
    for n in outer_seeds {
        // A one-slot center can be unaligned. Its smaller neighbors
        // must not inherit that remainder at an internal boundary.
        if n > u32::MAX as u64
            || n / shape.row_factor > local
            || !preserves_forward_batches(n / shape.row_factor, micro, local)
        {
            continue;
        }
        let grouped = (outer * staging).div_ceil(n);
        let total = (n / shape.row_factor) as u128 * shape.moves as u128 * grouped as u128;
        if total <= i32::MAX as u128 {
            add(
                format!("outer-{n}"),
                vec![("BEAM_B_MICRO", n), ("BEAM_STREAM3_RING_SLOTS", grouped)],
            );
        }
    }
    let mut used = seen.clone();
    used.insert(baseline.clone());
    let mut candidates = Vec::new();
    for row in pool {
        validate_environment(&row.environment, micro)?;
        if used.insert(row.environment.clone()) {
            candidates.push(row);
        }
    }
    candidates.sort_by(|a, b| a.environment.cmp(&b.environment));
    Ok(Proposals {
        candidates,
        omitted: Vec::new(),
        regime: "measured_service".into(),
        policy: POLICY.into(),
    })
}
