//! Resolve a width under the same scheduler as an ordinary integer request.
use crate::{
    calibration::{CapacityResult, Environment},
    Error, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Instant;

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
    pub memory_ceiling: Option<CapacityResult>,
    pub global_optimum_proven: bool,
    pub rejected: Vec<Value>,
    pub wall_seconds: f64,
    pub capacity_scope: String,
    pub flush_policy: String,
}
pub(crate) fn parallel_plan(plans: &[Value]) -> Result<bool> {
    parallel_against(plans, plans)
}

pub(crate) fn parallel_against(plans: &[Value], ordinary: &[Value]) -> Result<bool> {
    if plans.len() != ordinary.len() || plans.is_empty() {
        return Err(Error::Message("missing scheduler rank cohort".into()));
    }
    let mut matches = true;
    for (row, control) in plans.iter().zip(ordinary) {
        let field = |key: &str| {
            let source = if key.starts_with("preferred_") || key == "resident_staging_slots" {
                control
            } else {
                row
            };
            source[key]
                .as_u64()
                .filter(|v| *v > 0)
                .ok_or_else(|| Error::Message(format!("missing native scheduler field {key}")))
        };
        let sort = field("STREAM4_ACTIVE_SORT_SLOTS")?;
        let rings = field("RING_COUNT")?;
        let staging = field("STREAM3_RING_SLOTS")?;
        let lanes = field("STREAM1_CONCURRENCY")?;
        let wave = field("resident_staging_slots")?;
        matches &= sort >= field("preferred_sort_slots")?
            && rings >= field("preferred_ring_count")?
            && staging >= lanes.max(wave);
    }
    Ok(matches)
}

fn environment(config: &Config) -> Environment {
    let mut env = Environment::from([("BEAM_B_MICRO".into(), config.outer.to_string())]);
    if config.minimum_flush > 0 {
        env.insert(
            "BEAM_STREAM4_BATCH_CANDIDATES".into(),
            config.minimum_flush.to_string(),
        );
    }
    env
}

// Only a capacity refusal or lost concurrency explains a previous OOM.
// A malformed rank reply must fail the entire discovery.
fn predicted(
    planner: &mut crate::planning::PlanningSession,
    width: u64,
    profile: &Environment,
) -> Result<bool> {
    match planner.admit(width, profile) {
        Ok(plans) => parallel_plan(&plans),
        Err(Error::CapacityRejected(_)) => Ok(false),
        Err(error) => Err(error),
    }
}

/// A real OOM without a new byte estimate starts physical recovery.
/// The first successful interior upload can price a previously unknown
/// shortfall. Stop loading intermediate widths if the new arithmetic
/// bound already excludes that refusal. Always confirm the final plan.
pub(crate) fn discover_confirmed(
    config: &Config,
    working: bool,
    deadline: Instant,
    planner: &mut crate::planning::PlanningSession,
) -> Result<Discovery> {
    let started = Instant::now();
    let mut limits = config.clone();
    let env = environment(config);
    let mut rejections = Vec::new();
    let mut probes = 0;
    let mut refusal = None;
    loop {
        let mut result = discover(&limits, working, deadline, |width, profile| {
            let plans = planner.admit_for_search(width, profile)?;
            let Some(high) = refusal else { return Ok(plans) };
            if !parallel_plan(&plans)? {
                return Ok(plans);
            }
            let charge = planner.startup.as_ref().map(|m| m.headroom_bytes);
            let result = planner.confirm(width, profile, plans);
            match &result {
                Ok(actual) if parallel_plan(actual)? => {
                    if high > width + 1 && charge != planner.startup.as_ref().map(|m| m.headroom_bytes) {
                        probes += 1;
                        if !predicted(planner, high, profile)? {
                            refusal = None;
                        }
                    }
                }
                Ok(_) | Err(Error::CapacityRejected(_)) => refusal = Some(width),
                Err(_) => {}
            }
            result
        })?;
        let capacity = &mut result.capacity;
        let width = capacity.effective_beam;
        probes += capacity.probes;
        rejections.append(&mut result.rejected);
        let previous = planner.startup.as_ref().map(|m| m.headroom_bytes);
        let plans = std::mem::take(&mut capacity.plans);
        let reason = match planner.confirm(width, &env, plans) {
            Ok(plans) if parallel_plan(&plans)? => {
                capacity.plans = plans;
                capacity.probes = probes;
                if capacity.upper_rejected_beam.is_none()
                    && limits.upper_bound < config.upper_bound
                {
                    capacity.upper_rejected_beam = limits.upper_bound.checked_add(1);
                }
                result.global_optimum_proven = width == config.upper_bound;
                result.rejected = rejections;
                result.wall_seconds = started.elapsed().as_secs_f64();
                return Ok(result);
            }
            Ok(_) => "setup_reduced_parallelism",
            Err(Error::CapacityRejected(_)) => "setup_capacity",
            Err(error) => return Err(error),
        };
        rejections.push(json!({"beam":width,"reason":reason}));
        if width == 1 {
            return Err(Error::CapacityRejected(
                "no width passed setup with ordinary parallelism".into(),
            ));
        }
        limits.upper_bound = width - 1;
        let unchanged = previous == planner.startup.as_ref().map(|m| m.headroom_bytes);
        if !unchanged {
            probes += 1;
        }
        refusal = if unchanged || predicted(planner, width, &env)? {
            Some(width)
        } else {
            None
        };
    }
}

/// Bisection proposes widths. A different automatic layout can win at any
/// K, so closing a local bracket is not proof of a global memory maximum.
pub fn discover(
    config: &Config,
    _working: bool,
    deadline: Instant,
    mut admit: impl FnMut(u64, &Environment) -> Result<Vec<Value>>,
) -> Result<Discovery> {
    if config.alignment == 0 || config.world == 0 || config.outer == 0 || config.upper_bound == 0 {
        return Err(Error::Message("invalid frontier search geometry".into()));
    }
    let started = Instant::now();
    let env = environment(config);
    let mut low = 0u128;
    let mut high = config.upper_bound as u128 + 1;
    let mut probes = 0;
    let mut rejected = vec![];
    let mut winner = None;
    while high - low > 1 && Instant::now() < deadline {
        let k = ((low + high) / 2) as u64;
        probes += 1;
        let reason = match admit(k, &env) {
            Ok(plans) => {
                if plans.len() != config.world as usize
                    || plans
                        .iter()
                        .any(|r| r["GLOBAL_BEAM_WIDTH_EFFECTIVE"].as_u64() != Some(k))
                {
                    return Err(Error::Message(
                        "ordinary admission changed rank count or K".into(),
                    ));
                }
                if parallel_plan(&plans)? {
                    winner = Some(plans);
                    low = k as u128;
                    continue;
                }
                "reduced_parallelism"
            }
            Err(Error::CapacityRejected(_)) => "capacity",
            Err(error) => return Err(error),
        };
        high = k as u128;
        rejected.push(json!({"beam":k, "reason":reason}));
    }
    let complete = high - low == 1;
    let plans = winner.ok_or_else(|| {
        if complete {
            Error::CapacityRejected("no width with ordinary parallelism".into())
        } else {
            Error::Message("capacity planning deadline expired before admission".into())
        }
    })?;
    let capacity = CapacityResult {
        requested_beam: low as u64,
        effective_beam: low as u64,
        profile: Environment::new(),
        plans,
        probes,
        upper_rejected_beam: (high <= config.upper_bound as u128).then_some(high as u64),
        search_complete: complete,
        full_step_verified: false,
    };
    Ok(Discovery {
        capacity,
        memory_ceiling: None,
        global_optimum_proven: low == config.upper_bound as u128,
        rejected,
        wall_seconds: started.elapsed().as_secs_f64(),
        capacity_scope: "admitted width estimate preserving configured parallelism".into(),
        flush_policy: "ordinary fixed-width planner".into(),
    })
}
