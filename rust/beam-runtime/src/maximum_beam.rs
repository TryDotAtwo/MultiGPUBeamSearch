//! Independent frozen-profile capacity searches; admission is not execution.
use crate::{
    calibration::{find_capacity, CapacityResult, Environment},
    planning::PlanningSession,
    Error, Result,
};
use beam_core::{capacity::frontier_ceiling, search::PermutationGraph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct Config {
    pub upper_bound: u64,
    pub alignment: u64,
    pub world: u32,
    pub outer: u64,
    pub minimum_flush: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Discovery {
    #[serde(flatten)]
    pub capacity: CapacityResult,
    pub memory_ceiling: CapacityResult,
    pub rejected: Vec<Value>,
    pub wall_seconds: f64,
    pub capacity_scope: String,
    pub flush_policy: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicRequest {
    pub graph: PermutationGraph,
    pub gpu_memory_bytes: Vec<u64>,
    pub storage: u64,
    pub alignment: u64,
    pub runner: String,
    pub cwd: PathBuf,
    pub directory: PathBuf,
    pub environment: Environment,
    pub working: bool,
}

pub fn discover_public(
    request: PublicRequest,
    timeout: Duration,
    cancel: Arc<AtomicBool>,
) -> Result<Discovery> {
    let world = u32::try_from(request.gpu_memory_bytes.len())
        .map_err(|_| Error::Message("invalid capacity cohort".into()))?;
    let outer = request
        .environment
        .get("BEAM_B_MICRO")
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| Error::Message("capacity search requires BEAM_B_MICRO".into()))?;
    let ceiling = frontier_ceiling(
        &request.graph,
        world,
        request.storage,
        &request.gpu_memory_bytes,
        None,
    )?;
    let config = Config {
        upper_bound: ceiling.upper_bound,
        alignment: request.alignment,
        world,
        outer,
        minimum_flush: 0,
    };
    let started = Instant::now();
    let deadline = started
        .checked_add(timeout)
        .ok_or_else(|| Error::Message("capacity deadline overflow".into()))?;
    let command = [request.runner, "0".into(), "1".into(), "1024".into()];
    let mut planner = PlanningSession::launch_cancellable(
        &command,
        &request.environment,
        world,
        &request.cwd,
        &request.directory,
        deadline.saturating_duration_since(Instant::now()),
        cancel.clone(),
    )?;
    let result = discover_with_policy(&config, request.working, deadline, true, |beam, profile| {
        if cancel.load(Ordering::Acquire) {
            return Err(Error::Message("capacity discovery cancelled".into()));
        }
        planner.admit(beam, profile)
    });
    let cleanup = planner.close();
    let mut result = result?;
    cleanup?;
    result.wall_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

pub fn discover(
    config: &Config,
    working: bool,
    deadline: Instant,
    admit: impl FnMut(u64, &Environment) -> Result<Vec<Value>>,
) -> Result<Discovery> {
    discover_with_policy(config, working, deadline, false, admit)
}

fn discover_with_policy(
    config: &Config,
    working: bool,
    deadline: Instant,
    public: bool,
    mut admit: impl FnMut(u64, &Environment) -> Result<Vec<Value>>,
) -> Result<Discovery> {
    if config.alignment == 0 || config.world == 0 || config.outer == 0 {
        return Err(Error::Message(
            "invalid maximum frontier search geometry".into(),
        ));
    }
    let started = Instant::now();
    let minimum = config
        .alignment
        .checked_mul(8)
        .ok_or_else(|| Error::Message("flush overflow".into()))?;
    let (mut best, mut memory_best): (Option<CapacityResult>, Option<CapacityResult>) =
        (None, None);
    let (mut probes, mut complete, mut rejected) = (0u64, true, vec![]);
    for shards in 1..=128u64 {
        if Instant::now() >= deadline {
            complete = false;
            break;
        }
        let stride = (config.world as u128) * shards as u128 * config.alignment as u128;
        if stride > config.upper_bound as u128 {
            continue;
        }
        let mut profile: Environment = [
            ("BEAM_B_MICRO".into(), config.outer.to_string()),
            ("BEAM_SHARD_COUNT".into(), shards.to_string()),
            ("BEAM_STREAM3_RING_SLOTS".into(), "2".into()),
            ("BEAM_STREAM4_ACTIVE_SORT_SLOTS".into(), "1".into()),
            ("BEAM_STREAM4_BATCH_CANDIDATES".into(), minimum.to_string()),
        ]
        .into();
        let mut search = |upper, profile: &Environment| {
            let mut attempts = 0;
            let result = find_capacity(
                std::slice::from_ref(profile),
                upper,
                stride as u64,
                deadline,
                |beam, env| {
                    attempts += 1;
                    admit(beam, env)
                },
            );
            // Public reports historically count searches that admitted a lower
            // bound. The coarse diagnostic reports all requests to the planner.
            probes += if public {
                result.as_ref().map_or(0, |found| found.probes)
            } else {
                attempts
            };
            result
        };
        let mut result = match search(config.upper_bound, &profile) {
            Ok(result) => result,
            Err(Error::CapacityRejected(reason)) => {
                let reason = if public {
                    json!({"shards":shards,"reason":"no frontier admitted within the search budget"})
                } else {
                    json!({"shards":shards,"phase":"memory","reason":reason})
                };
                rejected.push(reason);
                continue;
            }
            Err(error) => return Err(error),
        };
        if !public {
            complete &= result.search_complete;
        }
        if memory_best
            .as_ref()
            .is_none_or(|r| result.effective_beam > r.effective_beam)
        {
            memory_best = Some(result.clone());
        }
        if working {
            let capacity = result
                .plans
                .iter()
                .map(|p| p["SHARD_CAPACITY_CANDIDATES"].as_u64())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::Message("missing native shard capacity".into()))?
                .into_iter()
                .max()
                .unwrap_or(0);
            if capacity == 0 {
                return Err(Error::Message("zero native shard capacity".into()));
            }
            let flush =
                (capacity as u128).div_ceil(config.alignment as u128) * config.alignment as u128;
            let flush = u64::try_from(flush)
                .map_err(|_| Error::Message("working flush overflow".into()))?
                .max(minimum)
                .max(config.minimum_flush);
            // An explicit larger arrival batch is preserved as a floor. This is
            // allocation policy, never a semantic survivor or shard truncation.
            profile.insert("BEAM_STREAM4_BATCH_CANDIDATES".into(), flush.to_string());
            result = match search(result.effective_beam, &profile) {
                Ok(result) => result,
                Err(Error::CapacityRejected(reason)) => {
                    let reason = if public {
                        "no frontier admitted within the search budget".into()
                    } else {
                        reason
                    };
                    rejected.push(json!({"shards":shards,"phase":"working","reason":reason}));
                    continue;
                }
                Err(error) => return Err(error),
            };
        }
        complete &= result.search_complete;
        if best
            .as_ref()
            .is_none_or(|r| result.effective_beam > r.effective_beam)
        {
            best = Some(result);
        }
        if !complete {
            break;
        }
    }
    let mut capacity = best.ok_or_else(|| {
        let reason = if public {
            "no model/GPU frontier was admitted"
        } else {
            "no model/GPU frontier was admitted within the capacity budget"
        };
        Error::CapacityRejected(reason.into())
    })?;
    capacity.probes = probes;
    capacity.search_complete = complete;
    Ok(Discovery {
        capacity,
        memory_ceiling: memory_best.unwrap(),
        rejected,
        wall_seconds: started.elapsed().as_secs_f64(),
        capacity_scope: "native memory admission; full-step verification pending".into(),
        flush_policy: match (working, public) {
            (true, true) => "at least one admitted survivor slab per flush",
            (true, false) => "at least one admitted survivor slab and explicit arrival-batch floor",
            (false, _) => "minimum allocation flush",
        }
        .into(),
    })
}
