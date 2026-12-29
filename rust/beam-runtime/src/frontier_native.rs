//! Native process ownership for the coarse frontier job.
use crate::{
    artifacts,
    calibration::{bind_shards, Environment, Profile},
    downstream_job,
    frontier_job::Request,
    full_steps::FullSteps,
    inference_admission::{self, Candidate},
    inference_job, inference_recovery, maximum_beam,
    pipeline::{Config, PipelineProbe},
    planning::{PlanningSession, StartupMeasurement, HEADROOM},
    Error, Result,
};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

// The owner fixes the model, row factor and device cohort for one search.
// Only these inference inputs can differ between its planner launches.
type StartupProfile = [Option<String>; 3];
fn startup_profile(env: &Environment) -> StartupProfile {
    [
        "BEAM_ENSEMBLE_INFERENCE_MICRO",
        "BEAM_ENSEMBLE_RESERVE_BYTES",
        "BEAM_STREAM1_FOLDED_PROFILE",
    ]
    .map(|key| env.get(key).cloned())
}

// Discovery, fixed-width re-admission and the launch must use one model
// profile. Only the per-rank folded kernel decision matters, not its timings.
fn bind_profile(env: &mut Environment, inference: &Value, world: usize) -> Result<u64> {
    let micro = inference["parent_batch"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::Message("missing inference microbatch".into()))?;
    let reserve = inference["reserve_bytes"]
        .as_u64()
        .ok_or_else(|| Error::Message("missing verified inference reserve".into()))?;
    env.insert("BEAM_ENSEMBLE_INFERENCE_MICRO".into(), micro.to_string());
    env.insert("BEAM_ENSEMBLE_RESERVE_BYTES".into(), reserve.to_string());
    inference_admission::bind_folded_input(env, inference, world)?;
    Ok(micro)
}

pub(crate) fn refinement_profile(inference: &Value) -> Result<StartupProfile> {
    let world = inference["signature"]["device_indices"]
        .as_array()
        .map_or(0, Vec::len);
    let mut env = Environment::new();
    bind_profile(&mut env, inference, world)?;
    Ok(startup_profile(&env))
}

pub(crate) struct Owner<'a> {
    request: &'a Request,
    pub root: PathBuf,
    pub world: u32,
    deadline: Instant,
    cancel: Arc<AtomicBool>,
    startup: RefCell<BTreeMap<StartupProfile, StartupMeasurement>>,
}
impl<'a> Owner<'a> {
    pub fn new(request: &'a Request, cancel: Arc<AtomicBool>) -> Result<Self> {
        let budget = Duration::try_from_secs_f64(request.inference.options.timeout_seconds)
            .map_err(|_| Error::Message("invalid frontier deadline".into()))?;
        let deadline = Instant::now()
            .checked_add(budget)
            .ok_or_else(|| Error::Message("frontier deadline overflow".into()))?;
        let root = request.inference.run_dir.join("frontier-control");
        fs::create_dir(&root)?;
        Ok(Self {
            request,
            root,
            world: request.inference.signature["world_size"].as_u64().unwrap() as u32,
            deadline,
            cancel,
            startup: RefCell::default(),
        })
    }
    fn remaining(&self) -> Result<Duration> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(Error::Message("frontier calibration cancelled".into()));
        }
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| Error::Message("frontier calibration timed out".into()))
    }
    pub fn verify(&self) -> Result<()> {
        self.remaining()?;
        self.request.execution.runner.verify()?;
        self.request.inference.helper.verify()?;
        artifacts::verify_all(&self.request.inference.artifacts)?;
        artifacts::verify_all(&self.request.execution.fixtures)?;
        self.remaining()?;
        Ok(())
    }
    fn directory(&self, name: &str) -> Result<PathBuf> {
        let path = self.root.join(name);
        fs::create_dir(&path)?;
        Ok(path)
    }
    pub fn inference(&self, beam: u64, name: &str, live: Option<&Value>) -> Result<Value> {
        let mut request = self.request.inference.clone();
        request.run_dir = self.directory(name)?;
        // A memory-only bootstrap stops at the first small admissible batch.
        // Symbolic maximum reserves the fastest verified inference cohort.
        if request.beam_width != beam {
            request.shared_profile = None;
        }
        request.beam_width = beam;
        request.capacity_bootstrap = false;
        request.options.calibration_seconds = request
            .options
            .calibration_seconds
            .min(self.remaining()?.as_secs_f64());
        inference_job::run_with_probe(&request, self.cancel.clone(), live)
    }
    pub fn environment(&self, inference: &Value) -> Result<Environment> {
        let mut env = self.request.inference.environment.clone();
        let micro = bind_profile(&mut env, inference, self.world as usize)?;
        let outer = micro
            .checked_mul(self.request.execution.row_factor)
            .ok_or_else(|| Error::Message("input row count overflow".into()))?;
        env.insert("BEAM_B_MICRO".into(), outer.to_string());
        // This same environment reaches re-admission, downstream and the worker.
        if let Some(prior) = self.startup.borrow().get(&startup_profile(&env)) {
            env.insert(HEADROOM.into(), prior.headroom_bytes.to_string());
        }
        Ok(env)
    }
    /// Start one pipeline budget after initial inference. The previous
    /// search deadline continues to cap admission and all later work.
    pub fn begin_pipeline(&mut self) -> Result<()> {
        self.remaining()?;
        let budget = Duration::try_from_secs_f64(
            self.request.inference.options.calibration_pipeline_seconds,
        )
        .map_err(|_| Error::Message("invalid pipeline budget".into()))?;
        if let Some(end) = Instant::now().checked_add(budget) {
            self.deadline = self.deadline.min(end);
        }
        Ok(())
    }
    fn planner(
        &self,
        env: &Environment,
        directory: &Path,
        timeout: Duration,
    ) -> Result<PlanningSession> {
        let command = vec![
            self.request
                .execution
                .runner
                .path
                .to_string_lossy()
                .into_owned(),
            self.request.execution.puzzle_id.to_string(),
            "1".into(),
            "1024".into(),
        ];
        let mut planner = PlanningSession::launch_cancellable(
            &command,
            env,
            self.world,
            &self.request.execution.cwd,
            &directory.join("ranks"),
            timeout,
            self.cancel.clone(),
        )?;
        if let Some(prior) = self.startup.borrow().get(&startup_profile(env)) {
            planner.resume_startup(prior)?;
        }
        artifacts::atomic_json(
            &directory.join("workers.json"),
            &json!({"pids":planner.pids()}),
        )?;
        Ok(planner)
    }
    fn close(
        &self,
        planner: &mut PlanningSession,
        directory: &Path,
        environment: &Environment,
    ) -> Result<()> {
        planner.close()?;
        let mut data = json!({"pids":planner.pids(),"exit_codes":planner.exit_codes()?});
        if let Some(measurement) = &planner.startup {
            self.startup
                .borrow_mut()
                .insert(startup_profile(environment), measurement.clone());
            data["startup"] = json!(measurement);
        }
        artifacts::atomic_json(&directory.join("closed.json"), &data)
    }
    pub fn admit_fixed(&self, beam: u64, inference: &Value, capacity: &Value) -> Result<Value> {
        let directory = self.directory("inference-admission")?;
        let resident = inference_recovery::resident_parents(
            capacity,
            self.world,
            self.request.inference.graph.generators.len() as u64,
        );
        // Only max has an accepted plan for this K at this point. An optional
        // capacity diagnostic must never constrain an ordinary integer search.
        let maximum = self.request.beam_width == beam_core::capacity::BeamWidth::Maximum;
        let fixed_shards = if maximum {
            Some(capacity["plans"][0]["SHARD_COUNT"].as_u64().ok_or_else(|| {
                Error::Message("missing admitted maximum shard count".into())
            })?)
        } else {
            None
        };
        let selected = inference_recovery::select(
            inference,
            self.request.inference.options.calibration_max_batch,
            beam,
            resident,
            maximum,
            |evidence, candidate: &Candidate| {
                let env =
                    self.environment(&inference_admission::with_candidate(evidence, candidate))?;
                let path = directory.join(candidate.parent_batch.to_string());
                fs::create_dir(&path)?;
                let mut planner = self.planner(&env, &path, self.remaining()?)?;
                let mut overrides = Environment::from([
                    ("BEAM_B_MICRO".into(), env["BEAM_B_MICRO"].clone()),
                    (
                        "BEAM_ENSEMBLE_INFERENCE_MICRO".into(),
                        candidate.parent_batch.to_string(),
                    ),
                ]);
                // The same closure admits measured batches and sparse recovery.
                if let Some(shards) = fixed_shards {
                    bind_shards(&mut overrides, shards)?;
                }
                // A previous discovery pays for exactly the layout it loaded.
                // Another K or new arithmetic choice must stand on its own.
                let result = planner
                    .admit_selected(beam, &overrides)
                    .and_then(|plans| {
                        if planner.startup.is_some()
                            && maximum
                            && !maximum_beam::parallel_plan(&plans)?
                        {
                            Err(Error::CapacityRejected("reduced parallelism at setup".into()))
                        } else {
                            Ok(plans)
                        }
                    });
                let cleanup = self.close(&mut planner, &path, &env);
                artifacts::atomic_json(
                    &path.join("admission.json"),
                    &json!({"candidate":candidate,"beam":beam,
                    "plans":result.as_ref().ok(),"error":result.as_ref().err().map(ToString::to_string)}),
                )?;
                cleanup?;
                self.remaining()?;
                result
            },
            |batch| {
                self.remaining()?;
                let mut request = self.request.inference.clone();
                request.run_dir = directory.join(format!("probe-{batch}"));
                fs::create_dir(&request.run_dir)?;
                request.beam_width = beam;
                request.capacity_bootstrap = false;
                request.shared_profile = None;
                inference_job::run_prepared(
                    &request,
                    self.cancel.clone(),
                    None,
                    Some(inference_job::Recovery {
                        batch,
                        original_signature: &inference["signature"],
                        deadline: self.deadline,
                    }),
                )
            },
        );
        if Instant::now() >= self.deadline && !self.cancel.load(Ordering::Acquire) {
            let detail = selected.err().map(|e| e.to_string()).unwrap_or_default();
            return Err(Error::Message(format!(
                "fixed-K admission timed out for K={beam}, feasibility undetermined. {detail}"
            )));
        }
        self.remaining()?;
        let selected = selected?;
        artifacts::atomic_json(&directory.join("selection.json"), &selected)?;
        Ok(selected)
    }
    pub fn discover(&self, inference: &Value, working: bool, name: &str) -> Result<Value> {
        let directory = self.directory(name)?;
        let env = self.environment(inference)?;
        let parse = |key: &str, default: u64| -> Result<u64> {
            match env.get(key) {
                Some(s) => s
                    .parse::<u64>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| Error::Message(format!("invalid {key}"))),
                None => Ok(default),
            }
        };
        let alignment = parse("BEAM_STREAM4_BATCH_ALIGNMENT", 1024)?;
        let ceiling = self.request.capacity_ceiling()?;
        let config = maximum_beam::Config {
            upper_bound: ceiling.upper_bound,
            alignment,
            world: self.world,
            outer: parse("BEAM_B_MICRO", 1)?,
            minimum_flush: parse("BEAM_STREAM4_BATCH_CANDIDATES", 0)?,
        };
        let budget = self.remaining()?;
        let deadline = self.deadline;
        let mut planner = self.planner(&env, &directory, budget)?;
        let result = maximum_beam::discover_confirmed(&config, working, deadline, &mut planner);
        self.close(&mut planner, &directory, &env)?;
        let mut data = json!(result?);
        data["ceiling"] = json!(ceiling);
        artifacts::atomic_json(&directory.join("maximum-beam.json"), &data)?;
        Ok(data)
    }
    pub fn downstream(
        &self,
        beam: u64,
        inference: &Value,
        env: &Environment,
        legacy_comparison: bool,
    ) -> Result<Value> {
        let mut options = self.request.inference.options.clone();
        options.calibration_full_frontier |= legacy_comparison;
        options.calibration_pipeline_seconds = options
            .calibration_pipeline_seconds
            .min(self.remaining()?.as_secs_f64());
        let execution = &self.request.execution;
        let mut observations = self.startup.borrow_mut();
        downstream_job::after_admission(
            &downstream_job::Request {
                options,
                graph: self.request.inference.graph.clone(),
                runner: execution.runner.clone(),
                artifacts: self.request.inference.artifacts.clone(),
                inference: inference.clone(),
                environment: env.clone(),
                beam_width: beam,
                row_factor: execution.row_factor,
                hardware: execution.hardware.clone(),
                run_dir: self.directory("downstream")?,
                cwd: execution.cwd.clone(),
                physical_bytes: execution.physical_bytes,
                puzzle_id: execution.puzzle_id,
                grow: execution.grow,
                fixtures: execution.fixtures.clone(),
            },
            self.cancel.clone(),
            downstream_job::Admission {
                startup: observations.get_mut(&startup_profile(env)),
                preserve_parallel: self.request.beam_width == beam_core::capacity::BeamWidth::Maximum,
            },
        )
    }
    pub fn reference(
        &self,
        width: u64,
        pipeline: &Value,
        inference: &Value,
        env: &Environment,
    ) -> Result<Value> {
        self.verify()?;
        let budget = self.remaining()?;
        let seconds = match crate::inference_comparison::selected_replay(inference, width)? {
            Some(interval) => interval.low_seconds,
            None => inference["estimate"]["low"].as_f64().unwrap_or(f64::INFINITY) * width as f64,
        };
        let execution = &self.request.execution;
        let steps = FullSteps::from_receipt(pipeline)?;
        if steps.protocol != FullSteps::from_signature(execution.grow, &inference["signature"]).protocol {
            return Err(Error::Message("working reference changed the full-step protocol".into()));
        }
        let predicted = seconds * steps.repeats as f64;
        if !predicted.is_finite() || predicted >= budget.as_secs_f64() {
            return Err(Error::Message(
                "working reference exceeds full-step verification budget".into(),
            ));
        }
        let directory = self.directory(&format!("working-reference-{width}"))?;
        let mut environment = env.clone();
        for key in [
            "BEAM_SOLVED_NEIGHBORHOOD_RADIUS",
            "BEAM_STREAM2_SUFFIX_RADIUS",
            "BEAM_SOLVE_BUCKET_MODE",
        ] {
            environment.insert(key.into(), "0".into());
        }
        let mut owner = PipelineProbe::launch_bound(
            Config {
                runner: execution.runner.path.clone(),
                environment,
                beam: width,
                world: self.world,
                cwd: execution.cwd.clone(),
                directory: directory.join("probe"),
                fixtures: vec![],
                physical_bytes: execution.physical_bytes,
                repeats: steps.repeats,
                puzzle_id: execution.puzzle_id,
                grow: execution.grow,
                gpu_uuids: serde_json::from_value(inference["signature"]["gpu_uuids"].clone())?,
                device_indices: serde_json::from_value(
                    inference["signature"]["device_indices"].clone(),
                )?,
            },
            budget,
            self.cancel.clone(),
            steps,
        )?;
        let history = owner.history_scope();
        let profile = Profile {
            name: "baseline".into(),
            environment: serde_json::from_value(pipeline["environment"].clone())?,
        };
        let result = owner.tune(&[profile], inference["parent_batch"].as_u64().unwrap());
        let cleanup = owner.close();
        let selected = result?;
        cleanup?;
        self.verify()?;
        let mut data = json!({"phase":"pipeline_measured","pipeline_verified":true,"measurement_scope":"full_requested_frontier",
            "calibration_history":history,
            "requested_beam_width":width,"requested_beam_effective":width,"selection":selected.estimate.profile,
            "environment":selected.environment,"estimate":selected.estimate,"measurements":selected.measurements,
            "cache_hit":false,"policy":"fresh same-profile working-width comparison"});
        steps.annotate(&mut data);
        artifacts::atomic_json(&directory.join("selection.json"), &data)?;
        Ok(data)
    }
}

#[cfg(all(test, unix))]
#[path = "frontier_startup_tests.rs"]
mod startup_tests;
