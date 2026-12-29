//! One coarse job owns inference admission, downstream policy and symbolic width.
use crate::{
    artifacts::{self, Artifact},
    frontier_native::{refinement_profile, Owner},
    inference_admission, inference_job, working_capacity, Error, Result,
};
use beam_core::{
    capacity::{search_ceiling, BeamWidth, FrontierCeiling},
    config::MaximumObjective,
    profile_policy::Hardware,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Execution {
    pub runner: Artifact,
    pub row_factor: u64,
    pub hardware: Hardware,
    pub physical_bytes: u64,
    pub puzzle_id: u64,
    pub grow: bool,
    pub fixtures: Vec<Artifact>,
    pub cwd: PathBuf,
    pub gpu_memory_bytes: Vec<u64>,
    /// Optional bound for an explicitly bounded diagnostic/coarse request.
    /// The public adapter leaves it unset; it is not the fixture state budget.
    #[serde(default)]
    pub frontier_ceiling: Option<u64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub beam_width: BeamWidth,
    pub inference: inference_job::Request,
    pub execution: Execution,
}
impl Request {
    /// Bind storage before either width discovery or a fixed-width inference
    /// job. The owner reuses this signature for each later exact-width probe.
    fn with_storage_domain(&self) -> Result<Cow<'_, Self>> {
        if self.inference.signature.get("inference_domain").is_some() {
            return Ok(Cow::Borrowed(self));
        }
        let domain = inference_job::frontier_domain(
            &self.inference,
            self.execution.physical_bytes,
            &self.execution.gpu_memory_bytes,
        )?;
        let mut bound = self.clone();
        bound.inference.signature["inference_domain"] = domain;
        Ok(Cow::Owned(bound))
    }

    /// Start with one complete caller-bounded inference batch on each rank.
    /// Only the subsequent native admission determines the running width.
    pub fn initial_inference_width(&self) -> Result<u64> {
        match self.beam_width {
            BeamWidth::Exact(n) => Ok(n),
            BeamWidth::Maximum => {
                let bound = self.with_storage_domain()?;
                let cap = inference_job::proposal_limit(&bound.inference)?;
                bound.inference.signature["world_size"]
                    .as_u64()
                    .and_then(|n| n.checked_mul(cap))
                    .map(|n| n.min(self.execution.frontier_ceiling.unwrap_or(u64::MAX)))
                    .filter(|n| *n > 0)
                    .ok_or_else(|| Error::Message("invalid inference bootstrap size".into()))
            }
        }
    }

    pub fn capacity_ceiling(&self) -> Result<FrontierCeiling> {
        let world = self.inference.signature["world_size"]
            .as_u64()
            .filter(|n| *n > 0 && *n <= 65535)
            .ok_or_else(|| Error::Message("invalid capacity cohort".into()))?
            as u32;
        Ok(search_ceiling(
            &self.inference.graph,
            world,
            self.execution.physical_bytes,
            &self.execution.gpu_memory_bytes,
            self.execution.frontier_ceiling,
        )?)
    }
}
pub fn validate(request: &Request) -> Result<()> {
    validated(request).map(drop)
}

fn validated(request: &Request) -> Result<Cow<'_, Request>> {
    let request = request.with_storage_domain()?;
    let prepared = inference_job::prepare(&request.inference)?;
    let execution = &request.execution;
    if !request.inference.options.autotune
        || execution.hardware.sm_count == 0
        || (execution.row_factor != 1
            && execution.row_factor != request.inference.graph.generators.len() as u64)
        || execution.physical_bytes < request.inference.graph.center.len() as u64
        || execution.physical_bytes % 16 != 0
        || execution.physical_bytes > 4096
        || execution.gpu_memory_bytes.len() != prepared.world as usize
        || execution.gpu_memory_bytes.contains(&0)
        || execution.frontier_ceiling == Some(0)
        // A purchased pair must not follow a provisional width through
        // maximum discovery or be silently replayed at a different K.
        || (request.inference.probe_pair.is_some()
            && request.beam_width != BeamWidth::Exact(request.inference.beam_width))
        || (request.beam_width == BeamWidth::Maximum
            && (request.inference.options.calibration_full_frontier
                || request.inference.options.maximum_objective == MaximumObjective::Working)
            && !execution.grow)
        || (matches!(request.beam_width, BeamWidth::Exact(0)))
    {
        return Err(Error::Message(
            "invalid frontier calibration contract or unsupported full trial".into(),
        ));
    }
    Ok(request)
}
pub fn refine_maximum(
    mut capacity: Value,
    mut previous: Value,
    max_batch: u64,
    mut tune: impl FnMut(u64, usize) -> Result<Value>,
    mut discover: impl FnMut(&Value, usize) -> Result<Value>,
) -> Result<(Value, Value)> {
    let mut history = vec![];
    let mut visited = std::collections::BTreeSet::new();
    let mut profile = refinement_profile(&previous)?;
    loop {
        let round = history.len();
        let beam = capacity["effective_beam"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| Error::Message("missing admitted maximum width".into()))?;
        if !visited.insert((beam, profile.clone())) {
            return Err(Error::Message("maximum inference/admission cycle".into()));
        }
        let measured = tune(beam, round)?;
        if measured["signature"]["requested_beam_width"].as_u64() != Some(beam) {
            return Err(Error::Message(
                "maximum inference is not bound to exact frontier".into(),
            ));
        }
        let calibration =
            inference_admission::capacity_control(&measured, max_batch, Some(&previous))?;
        let next = refinement_profile(&calibration)?;
        let changed = next != profile;
        if changed {
            capacity = discover(&calibration, round)?;
        }
        history.push(
            json!({"beam":beam,"parent_batch":calibration["parent_batch"],
            "reserve_bytes":calibration["reserve_bytes"],"readmitted":changed}),
        );
        if capacity["effective_beam"].as_u64() == Some(beam) {
            capacity["inference_refinement"] = json!(history);
            return Ok((capacity, calibration));
        }
        previous = calibration;
        profile = next;
    }
}
pub fn run(request: &Request, cancel: Arc<AtomicBool>) -> Result<Value> {
    let bound = validated(request)?;
    let request = bound.as_ref();
    let started = Instant::now();
    let mut owner = Owner::new(request, cancel)?;
    let result: Result<Value> = (|| {
        owner.verify()?;
        let maximum = request.beam_width == BeamWidth::Maximum;
        let initial_width = request.initial_inference_width()?;
        let initial = owner.inference(initial_width, "initial", None)?;
        owner.begin_pipeline()?;
        let (beam, inference, mut capacity) = if maximum {
            let seed = inference_admission::capacity_seed(
                &initial,
                request.inference.options.calibration_max_batch,
            )?;
            let capacity = owner.discover(&seed, true, "initial-capacity")?;
            let (capacity, calibration) = refine_maximum(
                capacity,
                seed,
                request.inference.options.calibration_max_batch,
                |width, index| {
                    owner.inference(width, &format!("maximum-inference-{index}"), Some(&initial))
                },
                |chosen, index| owner.discover(chosen, true, &format!("maximum-capacity-{index}")),
            )?;
            (
                capacity["effective_beam"].as_u64().unwrap(),
                calibration,
                capacity,
            )
        } else {
            let capacity = if request.inference.options.calibration_discover_capacity {
                let seed = inference_admission::capacity_seed(
                    &initial,
                    request.inference.options.calibration_max_batch,
                )?;
                let mut capacity = owner.discover(&seed, false, "diagnostic-capacity")?;
                capacity["requested_execution_beam"] = json!(initial_width);
                capacity["execution_width_changed"] = json!(false);
                capacity
            } else {
                Value::Null
            };
            (initial_width, initial, capacity)
        };
        // No geometry from sizing may override an ordinary integer request.
        let inference = owner.admit_fixed(beam, &inference, &capacity)?;
        let options = &request.inference.options;
        let paired = maximum && options.maximum_objective == MaximumObjective::Working;
        if maximum {
            capacity["maximum_objective"] = json!(options.maximum_objective);
        }
        artifacts::atomic_json(&owner.root.join("capacity.json"), &capacity)?;
        // Only the final fixed-K admission is authoritative. A width probe or
        // an earlier batch must not turn automatic storage into a user pin.
        let deployed = || {
            let mut env = owner.environment(&inference)?;
            let plans = inference["inference_admission"]["plans"]
                .as_array()
                .ok_or_else(|| Error::Message("missing admitted frontier layout".into()))?;
            crate::planning::frontier::bind(&mut env, plans)?;
            Ok::<_, Error>(env)
        };
        let mut pipeline = owner.downstream(beam, &inference, &deployed()?, paired)?;
        // A selected cache hit can have raised the measured deployment charge.
        let mut environment = deployed()?;
        let mut width = beam;
        let mut working = Value::Null;
        if maximum && (paired || options.calibration_full_frontier) {
            working_capacity::require_full_step(beam, owner.world, &pipeline)?;
            capacity["full_step_boundary_beam"] = json!(beam);
            capacity["full_step_verified"] = json!(true);
            let objective = options.maximum_objective;
            capacity["full_step_source"] = json!("explicit_calibration");
            capacity["capacity_scope"] = json!("full-step verified; selection pending");
            artifacts::atomic_json(&owner.root.join("capacity.json"), &capacity)?;
            let selection = working_capacity::select(
                objective,
                beam,
                pipeline,
                inference["parent_batch"].as_u64().unwrap(),
                owner.world,
                |width, profile| owner.reference(width, profile, &inference, &environment),
            )?;
            width = selection.beam;
            working = json!(selection);
            pipeline = selection.pipeline;
            // A smaller measured working width does not relabel the inference
            // calibration's original width or the admitted memory ceiling.
            capacity["effective_beam"] = json!(width);
            capacity["capacity_scope"] = working["scope"].clone();
            capacity["working_capacity"] = working.clone();
            artifacts::atomic_json(&owner.root.join("capacity.json"), &capacity)?;
        }
        let mut selected: crate::calibration::Environment =
            serde_json::from_value(pipeline["environment"].clone())?;
        let shards = inference["inference_admission"]["plans"][0]["SHARD_COUNT"]
            .as_u64()
            .ok_or_else(|| Error::Message("missing admitted frontier shard count".into()))?;
        crate::calibration::bind_shards(&mut selected, shards)?;
        environment.extend(selected);
        owner.verify()?;
        let data = json!({"policy":"rust-frontier-owner-v1","requested_beam_width":request.beam_width,
            "effective_beam_width":width,"inference":inference,"pipeline":pipeline,"environment":environment,
            "capacity":capacity,"working_capacity":working,"wall_seconds":started.elapsed().as_secs_f64()});
        artifacts::atomic_json(&owner.root.join("selection.json"), &data)?;
        Ok(data)
    })();
    if let Err(error) = &result {
        artifacts::atomic_json(
            &owner.root.join("failure.json"),
            &json!({"error":error.to_string()}),
        )?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_storage_binds_each_probe_without_changing_the_search() {
        let artifact = json!({"path":"/helper","sha256":"a".repeat(64)});
        // A wider build, two moves, two 32-byte Stream 3 records per move.
        // The second rank lacks one byte for a third parent.
        let bytes = 64u64 + 2 * 32 * 2;
        let mut job: Request = serde_json::from_value(json!({
            "beam_width":"max",
            "inference":{
                "options":{},
                "graph":{"center":[0,1,2],"generators":[[1,0,2],[0,2,1]]},
                "helper":artifact,"artifacts":[artifact],"probe_manifest":{},"ensemble":false,
                "signature":{"world_size":2,"device_indices":[0,1],"gpu_uuids":["a","b"]},
                "beam_width":13,"protocol":"oneshot","capacity_bootstrap":false,
                "run_dir":"/run","environment":{}
            },
            "execution":{
                "runner":artifact,"row_factor":2,"hardware":{"sm_count":1,"l2_bytes":0},
                "physical_bytes":64,"puzzle_id":0,"grow":true,"fixtures":[],"cwd":"/run",
                "gpu_memory_bytes":[bytes*5,bytes*3-1]
            }
        }))
        .unwrap();
        assert_eq!(job.initial_inference_width().unwrap(), 4);
        let bounded = validated(&job).unwrap();
        let first = inference_job::prepare(&bounded.inference).unwrap();
        assert_eq!((first.parents, first.cap), (2, 2));
        assert_eq!(first.signature["inference_domain"]["storage_len"], 64);
        // The caller's unbound offline descriptor must not be modified.
        assert_eq!(inference_job::prepare(&job.inference).unwrap().parents, 7);

        job.beam_width = BeamWidth::Exact(13);
        job.execution.gpu_memory_bytes.reverse();
        job.execution.row_factor = 1;
        let exact = validated(&job).unwrap();
        assert_eq!(exact.initial_inference_width().unwrap(), 13);
        assert_eq!(inference_job::prepare(&exact.inference).unwrap().parents, 2);

        job.execution.gpu_memory_bytes = vec![u64::MAX; 2];
        job.beam_width = BeamWidth::Maximum;
        assert_eq!(
            job.initial_inference_width().unwrap(),
            2 * u64::from(u32::MAX / 64)
        );
        job.inference.options.calibration_max_batch = 3;
        assert_eq!(job.initial_inference_width().unwrap(), 6);
        job.execution.gpu_memory_bytes[0] = bytes - 1;
        assert!(validate(&job).is_err());

        // Supplied domains still pass through as-is for native admission.
        job.inference.signature["inference_domain"] = json!({"source":"caller","probe_cap":2});
        assert!(matches!(validated(&job).unwrap(), Cow::Borrowed(_)));
        assert_eq!(job.initial_inference_width().unwrap(), 4);
    }
}
