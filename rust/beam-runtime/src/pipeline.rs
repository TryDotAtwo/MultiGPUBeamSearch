//! Coarse native pipeline calibration. Complete steps are the timing unit.
use crate::{
    calibration::{bind_shards, tune_profiles, Environment, FullTrial, Profile, ProfileEvaluator, Selection},
    full_steps::{FullSteps, WARMUP},
    planning::{frontier, PlanningSession},
    probes::ProbeCohort,
    telemetry::Telemetry,
};
use crate::{Error, Result};
use beam_core::{
    calibration::Measurement,
    planning::{preserves_forward_batches, rank_frontier_counts, RankPlan},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub runner: PathBuf,
    pub environment: Environment,
    pub beam: u64,
    pub world: u32,
    pub cwd: PathBuf,
    pub directory: PathBuf,
    pub fixtures: Vec<PathBuf>,
    pub physical_bytes: u64,
    pub repeats: usize,
    pub puzzle_id: u64,
    pub grow: bool,
    pub gpu_uuids: Vec<String>,
    pub device_indices: Vec<u32>,
}
pub struct PipelineProbe {
    config: Config,
    planner: Option<PlanningSession>,
    cancel: Arc<AtomicBool>,
    deadline: Instant,
    counter: u64,
    fastest: Option<Duration>,
    steps: FullSteps,
    closed: bool,
}
impl PipelineProbe {
    pub fn launch(config: Config, timeout: Duration) -> Result<Self> {
        Self::launch_cancellable(config, timeout, Arc::new(AtomicBool::new(false)))
    }
    pub fn launch_cancellable(
        config: Config,
        timeout: Duration,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        Self::launch_bound(config, timeout, cancel, FullSteps::for_runner(false, None))
    }

    pub fn launch_bound(
        mut config: Config,
        timeout: Duration,
        cancel: Arc<AtomicBool>,
        steps: FullSteps,
    ) -> Result<Self> {
        let steps = steps.requested(config.repeats)?;
        // Never inherit a comparison threshold in the planning owner or
        // baseline. Only the tuner may derive one from a complete control.
        config.environment.remove("BEAM_BENCHMARK_BEAT_SECONDS");
        if config.beam == 0
            || !(1..=65535).contains(&config.world)
            || (!config.grow && steps.copy_slots())
            || config.physical_bytes == 0
            || config.device_indices.len() != config.world as usize
            || (!config.grow && config.fixtures.len() != config.world as usize)
            || timeout.is_zero()
        {
            return Err(Error::Message(
                "invalid pipeline calibration geometry/timeout".into(),
            ));
        }
        config.runner = config.runner.canonicalize()?;
        config.cwd = config.cwd.canonicalize()?;
        if !config.directory.is_absolute() {
            config.directory = std::env::current_dir()?.join(&config.directory);
        }
        if !config.grow {
            for path in &mut config.fixtures {
                *path = path.canonicalize()?;
            }
        }
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::Message("pipeline deadline overflow".into()))?;
        fs::create_dir(&config.directory)?;
        let command = vec![
            config.runner.to_string_lossy().into_owned(),
            config.puzzle_id.to_string(),
            "1".into(),
            "1024".into(),
        ];
        let planner = PlanningSession::launch_cancellable(
            &command,
            &config.environment,
            config.world,
            &config.cwd,
            &config.directory.join("planning"),
            timeout,
            cancel.clone(),
        )?;
        Ok(Self {
            config,
            planner: Some(planner),
            cancel,
            deadline,
            counter: 0,
            fastest: None,
            steps,
            closed: false,
        })
    }
    pub(crate) fn history_scope(&self) -> &'static str {
        if self.steps.copy_slots() { "copy_slots" } else { "search" }
    }
    pub fn cancellation(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
    fn remaining(&self) -> Result<Duration> {
        if self.closed || self.cancel.load(Ordering::Acquire) {
            return Err(Error::Message(
                "pipeline calibration cancelled or closed".into(),
            ));
        }
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| Error::Message("pipeline calibration timed out".into()))
    }
    pub fn tune(&mut self, profiles: &[Profile], micro: u64) -> Result<Selection> {
        self.remaining()?;
        tune_profiles(self, profiles, self.config.beam, micro, self.deadline)
    }
    pub fn close(&mut self) -> Result<()> {
        self.closed = true;
        self.finish_planning()
    }
    fn run(
        &mut self,
        environment: &Environment,
        beat_seconds: Option<f64>,
    ) -> Result<(Vec<String>, PathBuf, Duration, bool)> {
        let remaining = self.remaining()?;
        let allowance = self
            .fastest
            .map(|d| d.saturating_mul(4).max(Duration::from_secs(30)))
            .unwrap_or(remaining)
            .min(remaining);
        self.counter = self
            .counter
            .checked_add(1)
            .ok_or_else(|| Error::Message("pipeline trial counter overflow".into()))?;
        let directory = self.config.directory.join(self.counter.to_string());
        fs::create_dir(&directory)?;
        fs::create_dir(directory.join("test_results"))?;
        let mut env = self.config.environment.clone();
        env.extend(environment.clone());
        for key in [
            "BEAM_BENCHMARK_PLAN_ONLY",
            "BEAM_BENCHMARK_FRONTIER_FILE",
            "BEAM_BENCHMARK_GROW_STEPS",
            "BEAM_BENCHMARK_GROW_DEPTH_V2",
            "BEAM_BENCHMARK_BEAT_SECONDS",
            "BEAM_RANK_STATUS_DIR",
            "BEAM_CALIBRATION_COMPONENT_ONLY",
            "BEAM_CALIBRATION_PLAN_SESSION",
            "BEAM_SESSION_DIR",
        ] {
            env.remove(key);
        }
        for (key, value) in [
            (
                "BEAM_NCCL_RUN_ID",
                format!("pipeline-{}-{}", std::process::id(), directory.display()),
            ),
            (
                "BEAM_NCCL_ID_FILE",
                directory.join("nccl-id.bin").to_string_lossy().into_owned(),
            ),
            (
                "BEAM_BENCHMARK_FRONTIER_REPEATS",
                self.config.repeats.to_string(),
            ),
            (
                "BEAM_HISTORY_DIR",
                directory.join("history").to_string_lossy().into_owned(),
            ),
            (
                "BEAM_HISTORY_DISK_PATH",
                directory.join("history").to_string_lossy().into_owned(),
            ),
        ] {
            env.insert(key.into(), value);
        }
        if self.config.grow {
            env.insert(
                "BEAM_BENCHMARK_GROW_STEPS".into(),
                self.config.repeats.to_string(),
            );
        }
        let mut commands = Vec::new();
        let mut environments = Vec::new();
        if let Some(bound) = beat_seconds {
            if !self.steps.copy_slots() || !bound.is_finite() || bound <= 0. {
                return Err(Error::Message("invalid natural trial control".into()));
            }
            env.insert("BEAM_BENCHMARK_BEAT_SECONDS".into(), bound.to_string());
        }
        let depth = if self.steps.copy_slots() {
            env.insert("BEAM_BENCHMARK_GROW_DEPTH_V2".into(), "1".into());
            u32::MAX as usize
        } else if self.config.grow {
            64 // natural-growth-v1 runner's CLI bound
        } else {
            self.config.repeats
        };
        for rank in 0..self.config.world {
            let mut rank_env = env.clone();
            for (key, value) in [
                ("RANK", rank),
                ("LOCAL_RANK", rank),
                ("WORLD_SIZE", self.config.world),
                ("LOCAL_WORLD_SIZE", self.config.world),
            ] {
                rank_env.insert(key.into(), value.to_string());
            }
            if !self.config.grow {
                rank_env.insert(
                    "BEAM_BENCHMARK_FRONTIER_FILE".into(),
                    self.config.fixtures[rank as usize]
                        .to_string_lossy()
                        .into_owned(),
                );
            }
            commands.push(vec![
                self.config.runner.to_string_lossy().into_owned(),
                self.config.puzzle_id.to_string(),
                depth.to_string(),
                self.config.beam.to_string(),
                self.config.world.to_string(),
                rank.to_string(),
            ]);
            environments.push(rank_env);
        }
        let began = Instant::now();
        let telemetry = Telemetry::start()?;
        let run = (|| {
            let mut group = ProbeCohort::launch(
                &commands,
                &environments,
                &directory,
                &directory.join("ranks"),
                allowance,
            )?;
            group.bind_cancellation(self.cancel.clone());
            group.finish(allowance.min(self.remaining()?))?;
            (0..self.config.world)
                .map(|rank| {
                    let text =
                        fs::read_to_string(directory.join(format!("ranks/rank-{rank}.log")))?;
                    if text.contains("production_runner_error=") {
                        return Err(Error::Message(format!(
                            "native calibration failed in rank {rank}"
                        )));
                    }
                    Ok(text)
                })
                .collect::<Result<Vec<_>>>()
        })();
        let receipt = telemetry.finish()?;
        fs::write(
            directory.join("gpu-telemetry.json"),
            serde_json::to_vec_pretty(&receipt)?,
        )?;
        let verified = receipt.verified(&self.config.gpu_uuids, &self.config.device_indices);
        let texts = run.map_err(|error| {
            crate::probes::rank_error(error, &directory.join("ranks"), self.config.world as usize)
        })?;
        Ok((texts, directory, began.elapsed(), verified))
    }
}
impl ProfileEvaluator for PipelineProbe {
    fn full_steps(&self) -> FullSteps {
        self.steps
    }
    fn admit(&mut self, environment: &Environment) -> Result<Vec<Value>> {
        self.remaining()?;
        self.planner
            .as_mut()
            .ok_or_else(|| Error::Message("pipeline planning owner was released".into()))?
            .admit(self.config.beam, environment)
    }
    fn finish_planning(&mut self) -> Result<()> {
        if let Some(mut planner) = self.planner.take() {
            planner.close()?;
        }
        Ok(())
    }
    fn measure(&mut self, environment: &Environment, plans: &[Value]) -> Result<Vec<Measurement>> {
        match self.measure_trial(environment, plans, None)? {
            FullTrial::Complete(rows) => Ok(rows),
            FullTrial::RangeExcluded(_) => Err(Error::Message("unexpected range exclusion".into())),
        }
    }
    fn measure_trial(
        &mut self,
        environment: &Environment,
        plans: &[Value],
        beat_seconds: Option<f64>,
    ) -> Result<FullTrial> {
        if self.planner.is_some() {
            return Err(Error::Message(
                "release planning owner before full-step measurement".into(),
            ));
        }
        let typed: Vec<RankPlan> = plans
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<std::result::Result<_, _>>()?;
        let counts = rank_frontier_counts(&typed, self.config.beam)?;
        if counts.len() != self.config.world as usize {
            return Err(Error::Message("pipeline rank cohort changed".into()));
        }
        // PyO3 also exposes direct measurements outside tune_profiles.
        let frozen = self.config.environment.get("BEAM_ENSEMBLE_INFERENCE_MICRO");
        let requested = environment.get("BEAM_ENSEMBLE_INFERENCE_MICRO");
        if let Some(value) = frozen.or(requested) {
            let micro = value.parse().unwrap_or(0);
            let outer = typed[0].outer_batch;
            let rows = environment
                .get("BEAM_B_MICRO")
                .or_else(|| self.config.environment.get("BEAM_B_MICRO"));
            let ensemble = self
                .config
                .environment
                .get("BEAM_BLEND_DIR")
                .is_some_and(|path| !path.is_empty());
            if requested.is_some_and(|n| n != value)
                || !preserves_forward_batches(outer, micro, counts[0])
                || (ensemble && rows.is_some_and(|n| n.parse::<u64>().ok() != Some(outer)))
            {
                return Err(beam_core::ContractError::Invalid(
                    "outer slot changes the frozen inference partition",
                )
                .into());
            }
        }
        if !self.config.grow {
            for (path, count) in self.config.fixtures.iter().zip(&counts) {
                let required = count
                    .checked_mul(self.config.physical_bytes)
                    .ok_or_else(|| Error::Message("frontier fixture size overflow".into()))?;
                if fs::metadata(path)?.len() != required {
                    return Err(Error::Message(format!(
                        "frontier fixture must fill exact rank: required={required} actual={}",
                        fs::metadata(path)?.len()
                    )));
                }
            }
        }
        // Direct PyO3 probes can omit the count. Run the admitted geometry
        // rather than asking a fresh worker to choose another tie order.
        let mut bound = environment.clone();
        bind_shards(&mut bound, typed[0].shards)?;
        let single = frontier::bind(&mut bound, plans)?;
        if single.is_some_and(|n| {
            self.config.environment.get(frontier::SINGLE).is_some_and(|v| v != &n.to_string())
        }) {
            return Err(Error::Message("configured single_frontier changed".into()));
        }
        if self
            .config
            .environment
            .get(beam_core::planning::SHARD_COUNT)
            .is_some_and(|s| s.parse::<u64>().ok() != Some(typed[0].shards))
        {
            return Err(beam_core::ContractError::Invalid("configured logical shard count").into());
        }
        let (texts, directory, wall, telemetry_verified) = self.run(&bound, beat_seconds)?;
        let completed = completed_steps(&texts, self.steps, beat_seconds)?;
        let excluded = completed < self.steps.repeats;
        let mut seconds = Vec::new();
        for (rank, (text, count)) in texts.iter().zip(&counts).enumerate() {
            if self.steps.copy_slots() && !text.lines().any(|l| l == "calibration_history=copy_slots") {
                return Err(Error::Message("natural calibration history mode mismatch".into()));
            }
            let fields = parse_plan(text)?;
            if fields.get("GLOBAL_BEAM_WIDTH_EFFECTIVE") != Some(&self.config.beam) {
                return Err(Error::Message(
                    "full-step runner changed exact frontier".into(),
                ));
            }
            if fields.get("SHARD_COUNT") != Some(&typed[0].shards) {
                return Err(Error::Message(
                    "full-step runner changed logical shard count".into(),
                ));
            }
            if single.is_some_and(|n| fields.get("single_frontier") != Some(&n)) {
                return Err(Error::Message("full-step runner changed single_frontier".into()));
            }
            if self.config.grow
                && fields.get("calibration_saturated_steps") != Some(&(completed as u64))
            {
                return Err(Error::Message(
                    "natural search did not complete saturated frontier cohort".into(),
                ));
            }
            for line in text.lines().filter(|l| l.starts_with("calibration_depth=")) {
                let row: BTreeMap<_, _> = line
                    .split_whitespace()
                    .filter_map(|v| v.split_once('='))
                    .collect();
                if row.get("rank").and_then(|n| n.parse::<usize>().ok()) != Some(rank)
                    || row
                        .get("next_frontier_size")
                        .and_then(|n| n.parse::<u64>().ok())
                        != Some(*count)
                {
                    return Err(Error::Message(
                        "full-step output frontier/rank mismatch".into(),
                    ));
                }
            }
            seconds.push(parse_depths(text, *count, completed)?);
        }
        let rows: Vec<_> = (WARMUP..completed)
            .map(|i| Measurement {
                profile: String::new(),
                parents: self.config.beam,
                seconds_by_rank: seconds.iter().map(|r| r[i]).collect(),
                correctness_passed: true,
                memory_admitted: true,
                throttled: !telemetry_verified,
            })
            .collect();
        if excluded {
            // Do not price subsequent complete trials from a shortened run.
            let control = beat_seconds
                .ok_or_else(|| Error::Message("missing full-step control".into()))?;
            self.steps.verify_loss(&rows, control)?;
            fs::write(
                directory.join("range-excluded.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "control_seconds": control, "measured_prefix": rows
                }))?,
            )?;
            return Ok(FullTrial::RangeExcluded(rows));
        }
        self.fastest = Some(self.fastest.map_or(wall, |old| old.min(wall)));
        fs::write(
            directory.join("measurements.json"),
            serde_json::to_vec_pretty(&rows)?,
        )?;
        Ok(FullTrial::Complete(rows))
    }
}

fn completed_steps(texts: &[String], steps: FullSteps, bound: Option<f64>) -> Result<usize> {
    const MARKER: &str = "calibration_range_excluded=";
    if !texts.iter().any(|text| text.lines().any(|line| line.starts_with(MARKER))) {
        return Ok(steps.repeats);
    }
    let completed = texts[0].lines().filter(|l| l.starts_with("calibration_depth=")).count();
    let saturated = format!("calibration_saturated_steps={completed}");
    if bound.is_none() || !steps.copy_slots() || !(WARMUP + 1..steps.repeats).contains(&completed)
        || texts.iter().any(|text| {
            !text.lines().filter(|line| line.starts_with(MARKER))
                .eq(["calibration_range_excluded=1"])
                || !text.lines().filter(|l| l.starts_with("calibration_saturated_steps="))
                    .eq([saturated.as_str()])
        })
    {
        return Err(Error::Message("unexpected or incomplete native range exclusion".into()));
    }
    Ok(completed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excluded_prefix_requires_every_rank_and_a_real_control() {
        let steps = FullSteps::for_runner(true, Some("caller-or-copy-slots-v2"));
        let full = "calibration_depth=0\ncalibration_depth=1\ncalibration_saturated_steps=2\n";
        let marked = format!("{full}calibration_range_excluded=1\n");
        let logs = vec![marked.clone(), marked.clone()];
        assert_eq!(completed_steps(&logs, steps, Some(1.)).unwrap(), 2);
        assert!(completed_steps(&logs, steps, None).is_err());
        for other in [
            full.into(),
            marked.replace("steps=2", "steps=1"),
            marked.replace("excluded=1", "excluded=0"),
            format!("{marked}calibration_range_excluded=1\n"),
        ] {
            assert!(completed_steps(&[marked.clone(), other], steps, Some(1.)).is_err());
        }
        // No marker: a truncated run still owes the whole cohort.
        assert_eq!(completed_steps(&[full.into()], steps, Some(1.)).unwrap(), 3);
    }
}

impl Drop for PipelineProbe {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub fn parse_plan(text: &str) -> Result<BTreeMap<String, u64>> {
    let mut values = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.is_empty()
            || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || !key.as_bytes()[0].is_ascii_alphabetic() && key.as_bytes()[0] != b'_'
        {
            continue;
        }
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let number = value
            .parse::<u64>()
            .map_err(|_| Error::Message(format!("native plan integer overflow: {key}")))?;
        if values
            .insert(key.into(), number)
            .is_some_and(|old| old != number)
        {
            return Err(Error::Message(format!("native plan changes {key}")));
        }
    }
    if !values.contains_key("GLOBAL_BEAM_WIDTH_EFFECTIVE") {
        return Err(Error::Message("native plan missing effective beam".into()));
    }
    Ok(values)
}
pub fn parse_depths(text: &str, expected_parents: u64, repeats: usize) -> Result<Vec<f64>> {
    let mut rows = Vec::new();
    for line in text.lines().filter(|l| l.starts_with("calibration_depth=")) {
        let fields: BTreeMap<_, _> = line
            .split_whitespace()
            .filter_map(|f| f.split_once('='))
            .collect();
        let number = |key: &str| fields.get(key).and_then(|v| v.parse::<u64>().ok());
        if number("calibration_depth") != Some(rows.len() as u64) {
            return Err(Error::Message(
                "missing, duplicate or reordered calibration depth".into(),
            ));
        }
        if number("parents") != Some(expected_parents) {
            return Err(Error::Message(
                "frontier workload changed during calibration".into(),
            ));
        }
        let seconds = fields
            .get("depth_sec")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.)
            .ok_or_else(|| Error::Message("invalid complete-depth timing".into()))?;
        rows.push(seconds);
    }
    if rows.len() != repeats {
        return Err(Error::Message(
            "native run did not complete all calibration depths".into(),
        ));
    }
    Ok(rows)
}
