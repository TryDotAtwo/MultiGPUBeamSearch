//! Persistent exact-capacity planner; no rank enters NCCL before all are ready.
pub(crate) mod frontier;

use crate::{probes::ProbeCohort, Error, Result};
use beam_core::planning::{
    scheduling_key, validate_rank_plans, RankPlan, RING_COUNT, SHARD_COUNT, TUNABLE_KEYS,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub(crate) const HEADROOM: &str = "BEAM_GPU_HEADROOM_BYTES";

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct StartupMeasurement {
    pub beam: u64,
    pub overhead_by_rank: Vec<u64>,
    pub final_by_rank: Vec<u64>,
    pub headroom_bytes: u64,
    // All ranks, including the actual K, pool dimensions, receiver stride,
    // routing policy and allocations. A new native field is significant by
    // default. Ignore accounting and scheduler targets: pinning a proven
    // shape can change targets while all executed dimensions stay fixed.
    layout: Vec<Value>,
    // A physical retry pins its own request only, not the next width.
    #[serde(skip)]
    recovery: Option<BTreeMap<String, String>>,
}

fn layout(plans: &[Value]) -> Vec<Value> {
    let mut identity = plans.to_vec();
    for plan in &mut identity {
        if let Some(fields) = plan.as_object_mut() {
            for field in [
                "startup_overhead_bytes",
                "gpu_headroom_bytes",
                "gpu_budget_bytes",
                // Availability is rechecked on every admission, but a fresh
                // process's host snapshot is not part of the GPU layout.
                "history_shared_available_bytes",
                "preferred_ring_count",
                "preferred_sort_slots",
                "preferred_staging_slots",
                "resident_staging_slots",
            ] {
                fields.remove(field);
            }
        }
    }
    identity
}

impl StartupMeasurement {
    pub(crate) fn covers(&self, beam: u64, plans: &[Value]) -> bool {
        self.beam == beam && self.layout == layout(plans)
    }
}

fn ring_capability(rows: &[Value]) -> Result<bool> {
    let mut supported = 0;
    for row in rows {
        match row.get("ring_depth_tuning").map(Value::as_u64) {
            None | Some(Some(0)) => {}
            Some(Some(1)) => supported += 1,
            _ => return Err(Error::Message("invalid ring depth capability".into())),
        }
    }
    if supported != 0 && supported != rows.len() {
        return Err(Error::Message("mixed ring depth capabilities".into()));
    }
    Ok(supported != 0)
}

pub(crate) fn ring_depth(plans: &[Value]) -> Result<Option<u64>> {
    if !ring_capability(plans)? {
        return Ok(None);
    }
    let depth = plans[0]["RING_COUNT"]
        .as_u64()
        .filter(|n| (1..=u32::MAX as u64).contains(n))
        .ok_or_else(|| Error::Message("invalid native ring count".into()))?;
    if plans.iter().any(|plan| plan["RING_COUNT"] != depth) {
        return Err(Error::Message("rank ring counts disagree".into()));
    }
    Ok(Some(depth))
}

fn startup_supported(ready: &[Value]) -> Result<bool> {
    let mut supported = 0;
    for row in ready {
        match row.get("startup_protocol") {
            None => {}
            Some(v) if v == "cuda-setup-v1" => supported += 1,
            Some(_) => return Err(Error::Message("invalid native startup protocol".into())),
        }
    }
    if supported != 0 && supported != ready.len() {
        return Err(Error::Message("mixed native startup service cohort".into()));
    }
    Ok(supported != 0)
}

// Setup, charged re-admission and subsequent capacity probes share the
// same rejection contract. A malformed peer must never cause a smaller K.
fn decode_admission(
    rows: &[Value],
    beam: u64,
    measure: bool,
    charged: Option<u64>,
) -> Result<(Vec<Value>, Vec<u64>)> {
    let mut reasons = Vec::new();
    let mut overhead = Vec::new();
    let mut values = Vec::new();
    let mut plans = Vec::new();
    let mut shape = None;
    for (rank, row) in rows.iter().enumerate() {
        if row["capacity_rejected"] == true {
            if row.get("plan").is_some() || row.get("admitted").is_some_and(|v| v != false) {
                return Err(Error::Message("contradictory native capacity rejection".into()));
            }
            reasons.push(row["reason"].as_str().ok_or_else(|| {
                Error::Message("missing native capacity rejection reason".into())
            })?);
            continue;
        }
        if row["admitted"] != true || row.get("capacity_rejected").is_some_and(|v| v != false) {
            return Err(Error::Message("invalid native admission receipt".into()));
        }
        let raw = &row["plan"];
        let plan: RankPlan = serde_json::from_value(raw.clone())?;
        if plan.rank != Some(rank as u32) || plan.world as usize != rows.len() {
            return Err(Error::Message("planning response has wrong communicator rank".into()));
        }
        if measure {
            overhead.push(raw["startup_overhead_bytes"].as_u64().ok_or_else(|| {
                Error::Message("invalid native startup measurement".into())
            })?);
        }

        // Older planners omit these fields. When supplied, they describe the
        // physical receiver and the charge actually used for this arithmetic.
        let stride = raw.get("final_history_entry_bytes");
        let headroom = raw.get("gpu_headroom_bytes");
        let valid_stride = |v: &Value| matches!(v.as_u64(), Some(4 | 8 | 32));
        if stride.is_some_and(|v| !valid_stride(v))
            || headroom.is_some_and(|v| {
                !v.is_u64() || charged.is_some_and(|n| v.as_u64() != Some(n))
            })
        {
            return Err(Error::Message("invalid native history or headroom plan".into()));
        }
        let fields = (
            plan.beam_alignment,
            plan.batch_alignment,
            plan.shards,
            plan.outer_batch,
            stride,
            headroom,
        );
        if shape.replace(fields).is_some_and(|first| first != fields) {
            return Err(Error::Message("native rank plans disagree on layout".into()));
        }
        values.push(raw.clone());
        plans.push(plan);
    }
    if !reasons.is_empty() {
        frontier::binding(&values)?;
        if plans.iter().any(|p| {
            p.global_beam_width != beam
                || p.required_bytes > p.budget_bytes
                || p.beam_alignment == 0
                || p.batch_alignment == 0
                || p.shards == 0
                || p.outer_batch == 0
        }) {
            return Err(Error::Message("invalid partial admission receipt".into()));
        }
        return Err(Error::CapacityRejected(reasons.join("; ")));
    }
    validate_rank_plans(&plans, beam)?;
    Ok((values, overhead))
}

pub struct PlanningSession {
    group: ProbeCohort,
    inference_micro: Option<String>,
    inherited_shards: Option<u64>,
    components: bool,
    can_measure_startup: bool,
    ring_depth_tuning: bool,
    frontier: frontier::Policy,
    inherited_headroom: Option<u64>,
    pub(crate) startup: Option<StartupMeasurement>,
    world: usize,
    deadline: Instant,
}
impl PlanningSession {
    /// `command` contains runner, puzzle, depth and initial beam. World and rank
    /// are appended; every process owns its own CUDA pointers and NCCL context.
    pub fn launch(
        command: &[String],
        environment: &BTreeMap<String, String>,
        world: u32,
        cwd: &Path,
        directory: &Path,
        timeout: Duration,
    ) -> Result<Self> {
        Self::launch_cancellable(
            command,
            environment,
            world,
            cwd,
            directory,
            timeout,
            Arc::new(AtomicBool::new(false)),
        )
    }
    pub fn launch_cancellable(
        command: &[String],
        environment: &BTreeMap<String, String>,
        world: u32,
        cwd: &Path,
        directory: &Path,
        timeout: Duration,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        if world == 0 || cancel.load(Ordering::Acquire) {
            return Err(Error::Message("empty planning cohort".into()));
        }
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::Message("planning deadline overflow".into()))?;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let id = format!(
            "plan-session-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        );
        let directory = if directory.is_absolute() {
            directory.to_path_buf()
        } else {
            std::env::current_dir()?.join(directory)
        };
        let mut commands = Vec::new();
        let mut environments = Vec::new();
        for rank in 0..world {
            let mut args = command.to_vec();
            args.extend([world.to_string(), rank.to_string()]);
            commands.push(args);
            let mut env = environment.clone();
            for (key, value) in [
                ("BEAM_CALIBRATION_PLAN_SESSION", "1".into()),
                ("BEAM_BENCHMARK_PLAN_ONLY", "1".into()),
                ("BEAM_NCCL_RUN_ID", id.clone()),
                (
                    "BEAM_NCCL_ID_FILE",
                    directory.join("nccl-id.bin").to_string_lossy().into_owned(),
                ),
                ("RANK", rank.to_string()),
                ("LOCAL_RANK", rank.to_string()),
                ("WORLD_SIZE", world.to_string()),
                ("LOCAL_WORLD_SIZE", world.to_string()),
            ] {
                env.insert(key.into(), value);
            }
            environments.push(env);
        }
        let mut group = ProbeCohort::launch(&commands, &environments, cwd, &directory, timeout)?;
        group.bind_cancellation(cancel);
        let ready = match group.collect(deadline.saturating_duration_since(Instant::now())) {
            Ok(ready) => ready,
            Err(error) => {
                let _ = group.close();
                let failures: Vec<_> = (0..world)
                    .filter_map(|rank| {
                        std::fs::read_to_string(directory.join(format!("rank-{rank}.log"))).ok()
                    })
                    .flat_map(|text| {
                        text.lines()
                            .filter_map(|line| {
                                line.strip_prefix("production_runner_error=")
                                    .map(str::to_owned)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
                if Instant::now() < deadline
                    && !group.cancellation().load(Ordering::Acquire)
                    && !failures.is_empty()
                    && failures
                        .iter()
                        .all(|s| s == "insufficient blend GPU reserve")
                {
                    return Err(Error::CapacityRejected(
                        "native planner initialization rejected measured blend reserve".into(),
                    ));
                }
                return Err(error);
            }
        };
        let mut capabilities = Vec::new();
        for (rank, row) in ready.iter().enumerate() {
            if row["ready"] != true || row["rank"].as_u64() != Some(rank as u64) {
                return Err(Error::Message(
                    "native planning service did not acknowledge its rank".into(),
                ));
            }
            capabilities.push(row["component_protocol"] == "persistent-exact-capacity-v1");
        }
        let components = capabilities.iter().all(|v| *v);
        if !components && capabilities.iter().any(|v| *v) {
            return Err(Error::Message(
                "mixed native component service cohort".into(),
            ));
        }
        let ring_depth_tuning = ring_capability(&ready)?;
        Ok(Self {
            group,
            frontier: frontier::Policy::new(&ready, environment)?,
            ring_depth_tuning,
            inference_micro: environment.get("BEAM_ENSEMBLE_INFERENCE_MICRO").cloned(),
            inherited_shards: environment.get(SHARD_COUNT).and_then(|s| s.parse().ok()),
            components,
            can_measure_startup: startup_supported(&ready)?,
            inherited_headroom: environment.get(HEADROOM).and_then(|s| s.parse().ok()),
            startup: None,
            world: world as usize,
            deadline,
        })
    }
    pub fn supports_components(&self) -> bool {
        self.components
    }
    pub fn pids(&self) -> Vec<u32> {
        self.group.pids()
    }
    pub fn cancellation(&self) -> Arc<AtomicBool> {
        self.group.cancellation()
    }
    pub fn exit_codes(&mut self) -> Result<Vec<Option<i32>>> {
        self.group.exit_codes()
    }
    pub fn set_deadline(&mut self, timeout: Duration) -> Result<()> {
        self.deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::Message("planning deadline overflow".into()))?;
        self.group.set_deadline(timeout)
    }
    fn overrides(
        &self,
        environment: &BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, String>> {
        let mut env = environment.clone();
        if let Some(value) = env.remove("BEAM_ENSEMBLE_INFERENCE_MICRO") {
            if Some(&value) != self.inference_micro.as_ref() {
                return Err(Error::Message(
                    "planner cannot change frozen model inference microbatch".into(),
                ));
            }
        }
        if let Some(shards) = self.inherited_shards {
            crate::calibration::bind_shards(&mut env, shards)?;
        }
        if env.contains_key(RING_COUNT) && !self.ring_depth_tuning {
            // Profiles cached on a newer worker are ineligible here. Never
            // send an unrecognized field to a legacy planning session.
            return Err(beam_core::ContractError::Invalid("unsupported ring depth").into());
        }
        for (key, value) in &env {
            if !scheduling_key(key) || !value.parse::<u32>().is_ok_and(|n| n > 0) {
                return Err(Error::Message(format!(
                    "invalid planning override {key}; cannot change semantic/capacity policy"
                )));
            }
        }
        // This is an internal charge, never a caller-tunable scheduling key.
        if let Some(measurement) = &self.startup {
            env.insert(HEADROOM.into(), measurement.headroom_bytes.to_string());
        }
        Ok(env)
    }
    fn exchange(&mut self, request: Value) -> Result<Vec<Value>> {
        self.group.send(&vec![request; self.world])?;
        self.group
            .collect(self.deadline.saturating_duration_since(Instant::now()))
    }
    // Only the owner of the same model, kernels and rank cohort can pass a
    // previous observation. An external headroom is a policy, not evidence.
    pub(crate) fn resume_startup(&mut self, prior: &StartupMeasurement) -> Result<()> {
        if !self.can_measure_startup || self.inherited_headroom != Some(prior.headroom_bytes) {
            return Err(Error::Message("incompatible startup measurement".into()));
        }
        self.startup = Some(prior.clone());
        Ok(())
    }

    /// The same frozen model is used throughout one width discovery.
    /// An arithmetic rejection or setup OOM leaves the measurement pending.
    pub(crate) fn admit_for_search(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
    ) -> Result<Vec<Value>> {
        if self.can_measure_startup && self.inherited_headroom.is_none() && self.startup.is_none() {
            self.request_admission(beam, environment, true)?;
            // Re-admit this same K under the new cohort-wide budget.
        }
        self.admit(beam, environment)
    }

    pub(crate) fn admit_selected(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
    ) -> Result<Vec<Value>> {
        let plans = self.admit_for_search(beam, environment)?;
        self.confirm(beam, environment, plans)
    }

    /// Width proposals are cheap arithmetic. At commitment the setup must
    /// cover the selected layout, even if charging the first observation
    /// selected a different configuration at the very same width.
    pub(crate) fn confirm(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
        mut plans: Vec<Value>,
    ) -> Result<Vec<Value>> {
        // During recovery a later rejected width can increase the charge
        // after the previous lower bound was accepted.
        if let Some(prior) = &self.startup {
            if plans.iter().any(|row| {
                row["gpu_headroom_bytes"].as_u64() != Some(prior.headroom_bytes)
            }) {
                plans = self.admit(beam, environment)?;
            }
        }
        while let Some(previous) = &self.startup {
            if previous.covers(beam, &plans) {
                break;
            }
            let charge = previous.headroom_bytes;
            let measured = self.request_admission(beam, environment, true)?;
            let startup = self.startup.as_ref().unwrap();
            if layout(&plans) != layout(&measured) {
                if startup.recovery.is_none() || !frontier::valid_retry(&plans, &measured)? {
                    return Err(Error::Message(
                        "native startup changed layout on the same charged request".into(),
                    ));
                }
                plans = measured;
            }
            if startup.headroom_bytes == charge {
                break;
            }
            // The charge only increases. If the new arithmetic plan is
            // different we must observe it too, within the same deadline.
            plans = self.admit(beam, environment)?;
        }
        Ok(plans)
    }

    pub fn admit(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
    ) -> Result<Vec<Value>> {
        self.request_admission(beam, environment, false)
    }

    fn request_admission(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
        measure_startup: bool,
    ) -> Result<Vec<Value>> {
        if beam == 0 {
            return Err(Error::Message("beam must be positive".into()));
        }
        let mut env = self.overrides(environment)?;
        self.frontier.resume(beam, &mut env, self.startup.as_ref())?;
        let mut request = json!({"beam":beam,"environment":env});
        if measure_startup {
            request["measure_startup"] = json!(true);
        }
        let rows = self.exchange(request)?;
        let charged = self
            .startup
            .as_ref()
            .map(|m| m.headroom_bytes)
            .or(self.inherited_headroom);
        let (values, final_by_rank) = decode_admission(&rows, beam, measure_startup, charged)?;
        let mut recovery = self.frontier.recovered(&rows, &values, &env, measure_startup)?;
        if env.contains_key(frontier::SINGLE) {
            let loaded = self.startup.as_ref().expect("resumed physical recovery");
            if !frontier::same_controls(&loaded.layout, &values) {
                return Err(Error::Message("native planner changed recovered geometry".into()));
            }
            recovery.clone_from(&loaded.recovery);
        }
        if env
            .get(SHARD_COUNT)
            .is_some_and(|s| s.parse::<u64>().ok() != values[0]["SHARD_COUNT"].as_u64())
        {
            return Err(beam_core::ContractError::Invalid("native logical shard count").into());
        }
        let rings = ring_depth(&values)?;
        if rings.is_some() != self.ring_depth_tuning
            || env
                .get(RING_COUNT)
                .is_some_and(|requested| requested.parse::<u64>().ok() != rings)
        {
            return Err(Error::Message("native ring depth contract changed".into()));
        }
        if measure_startup {
            // Keep per-device high water when a measured charge changes
            // deployment. Never sum costs of mutually exclusive layouts.
            let mut overhead_by_rank = final_by_rank.clone();
            if let Some(prior) = &self.startup {
                for (peak, &old) in overhead_by_rank.iter_mut().zip(&prior.overhead_by_rank) {
                    *peak = (*peak).max(old);
                }
            }
            let headroom_bytes = overhead_by_rank
                .iter()
                .copied()
                .max()
                .ok_or_else(|| Error::Message("empty startup cohort".into()))?;
            self.startup = Some(StartupMeasurement {
                beam,
                overhead_by_rank,
                final_by_rank,
                headroom_bytes,
                layout: layout(&values),
                recovery,
            });
        }
        Ok(values)
    }
    pub fn measure_components(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
    ) -> Result<Vec<Value>> {
        self.measure_admitted_components(beam, environment, &[])
    }

    pub(crate) fn measure_admitted_components(
        &mut self,
        beam: u64,
        environment: &BTreeMap<String, String>,
        plans: &[Value],
    ) -> Result<Vec<Value>> {
        if !self.components {
            return Err(Error::Message(
                "native component session unsupported".into(),
            ));
        }
        if beam == 0 {
            return Err(Error::Message("beam must be positive".into()));
        }
        let mut env = self.overrides(environment)?;
        if !plans.is_empty() {
            if let Some(n) = self.frontier.verify(plans, &env)? {
                env.insert(frontier::SINGLE.into(), n.to_string());
            }
        }
        let ready =
            self.exchange(json!({"beam":beam,"environment":env,"prepare_component":true}))?;
        if ready
            .iter()
            .enumerate()
            .any(|(rank, r)| r["prepared"] != true || r["rank"].as_u64() != Some(rank as u64))
        {
            let cancelled = self.exchange(json!({"cancel_component":true}))?;
            if cancelled
                .iter()
                .enumerate()
                .any(|(rank, r)| r["cancelled"] != true || r["rank"].as_u64() != Some(rank as u64))
            {
                let _ = self.group.close();
                return Err(Error::Message(
                    "component cancellation was not acknowledged by every rank".into(),
                ));
            }
            return Err(Error::CapacityRejected(
                "component allocation was not prepared on every rank".into(),
            ));
        }
        self.exchange(json!({"run_component":true}))
    }
    pub fn close(&mut self) -> Result<()> {
        self.group.close()
    }
    pub fn find_capacity(
        &mut self,
        profiles: &[BTreeMap<String, String>],
        upper: u64,
        alignment: u64,
    ) -> Result<crate::calibration::CapacityResult> {
        if profiles
            .iter()
            .any(|p| TUNABLE_KEYS.iter().any(|key| !p.contains_key(*key)))
        {
            return Err(Error::Message(
                "capacity search requires all five scheduling fields frozen".into(),
            ));
        }
        crate::calibration::find_capacity(profiles, upper, alignment, self.deadline, |beam, env| {
            self.admit(beam, env)
        })
    }
}

#[test]
fn startup_contract_charged_admission_distinguishes_oom_from_broken_replies() {
    let accepted = |rank| json!({"admitted":true,"plan":{
        "GLOBAL_BEAM_WIDTH_EFFECTIVE":13,"BEAM_WIDTH_ALIGNMENT":1,
        "WORLD_SIZE":3,"LOCAL_RANK":rank,"B_MICRO":2,"SHARD_COUNT":1,
        "STREAM4_BATCH_ALIGNMENT":1,"estimated_required_device_bytes":50,
        "gpu_budget_bytes":60,"gpu_headroom_bytes":40,"final_history_entry_bytes":4
    }});
    let mut rows = [accepted(0), accepted(1), accepted(2)];
    let read = |rows: &[Value]| decode_admission(rows, 13, false, Some(40));
    let mut one = accepted(0);
    one["plan"]["WORLD_SIZE"] = json!(1);
    for stride in [4, 8, 32] {
        one["plan"]["final_history_entry_bytes"] = json!(stride);
        read(std::slice::from_ref(&one)).unwrap();
    }
    one["plan"]["final_history_entry_bytes"] = json!(16);
    assert!(read(&[one]).is_err());
    let (plans, overhead) = read(&rows).unwrap();
    assert_eq!(plans.len(), 3);
    assert!(overhead.is_empty());
    rows[2] = json!({"capacity_rejected":true,"admitted":false,"reason":"capacity"});
    assert!(matches!(read(&rows), Err(Error::CapacityRejected(_))));
    for (key, value) in [
        ("gpu_headroom_bytes", 0),
        ("final_history_entry_bytes", 8),
        ("B_MICRO", 1),
    ] {
        let mut broken = rows.clone();
        broken[1]["plan"][key] = json!(value);
        assert!(matches!(read(&broken), Err(Error::Message(_))), "{key}");
    }
    rows[2]["plan"] = accepted(2)["plan"].clone();
    assert!(matches!(read(&rows), Err(Error::Message(_))));
    rows[2] = json!({"capacity_rejected":true,"reason":null});
    assert!(matches!(read(&rows), Err(Error::Message(_))));
}
