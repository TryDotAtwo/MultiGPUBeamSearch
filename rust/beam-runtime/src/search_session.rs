//! Compatible resource lifetime and independently validated search outcomes.
use crate::{
    calibration::Environment,
    native_layout::{Geometry, EXPECTED_GEOMETRY_ENV},
    probes::ProbeSession,
    resident_image::{ImageDigests, PREPARED_IMAGE_BINDING},
    Error, ResidentWorkers, Result,
};
use beam_core::search::{
    permutation_graph_hash, permutation_route, search_budget, PermutationGraph, PermutationRoute,
    SearchBudget, TerminalParser, TerminalResult,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionIdentity {
    pub graph: PermutationGraph,
    pub graph_hash: String,
    pub model_artifact_hash: String,
    pub model_backend: String,
    pub runtime_build: Value,
    pub devices: Vec<u32>,
    pub beam_width: u64,
    pub max_steps: u32,
    pub options: Value,
    pub cuda_visible_devices: Option<String>,
    pub cuda_device_order: Option<String>,
}
impl SessionIdentity {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: PermutationGraph,
        graph_hash: String,
        model_artifact_hash: String,
        model_backend: String,
        runtime_build: Value,
        devices: Vec<u32>,
        beam_width: u64,
        max_steps: u32,
        options: Value,
        cuda_visible_devices: Option<String>,
        cuda_device_order: Option<String>,
    ) -> Self {
        Self {
            graph,
            graph_hash,
            model_artifact_hash,
            model_backend,
            runtime_build,
            devices,
            beam_width,
            max_steps,
            options,
            cuda_visible_devices,
            cuda_device_order,
        }
    }

    fn native_geometry(&self) -> Result<Geometry> {
        let state_alignment = self
            .runtime_build
            .get("shape")
            .and_then(|shape| shape.get("alignment"))
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()?;
        Ok(Geometry {
            state_len: self.graph.center.len() as u32,
            move_count: self.graph.generators.len() as u32,
            state_alignment,
        })
    }

    pub fn validate(&self) -> Result<()> {
        self.graph.validate()?;
        let hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        if !hash(&self.graph_hash)
            || !hash(&self.model_artifact_hash)
            || self.model_backend.is_empty()
            || !self.runtime_build.is_object()
            || !self.options.is_object()
            || self.runtime_build["binary_sha256"]
                .as_str()
                .is_none_or(|s| !hash(s))
            || self.beam_width == 0
            || self.devices.is_empty()
            || self.devices.len() > 65535
            || self
                .devices
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != self.devices.len()
        {
            return Err(Error::Message("invalid prepared session identity".into()));
        }
        if permutation_graph_hash(&self.graph) != self.graph_hash {
            return Err(Error::Message(
                "graph hash does not match permutation graph".into(),
            ));
        }
        let geometry = self.native_geometry()?;
        let physical = beam_core::Domain::permutation(
            u64::from(geometry.state_len),
            geometry.move_count,
            geometry.state_alignment.unwrap_or(16),
        )?
        .state_bytes()?;
        self.beam_width
            .div_ceil(self.devices.len() as u64)
            .checked_mul(physical)
            .ok_or(beam_core::ContractError::Overflow("session frontier"))?;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestedBeam {
    Exact(u64),
    AutoMax,
}

impl Serialize for RequestedBeam {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Exact(width) => serializer.serialize_u64(*width),
            Self::AutoMax => serializer.serialize_str("max"),
        }
    }
}

impl<'de> Deserialize<'de> for RequestedBeam {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum WireValue {
            Exact(u64),
            Token(String),
        }

        match WireValue::deserialize(deserializer)? {
            WireValue::Exact(width) => Ok(Self::Exact(width)),
            WireValue::Token(token) if token == "max" => Ok(Self::AutoMax),
            WireValue::Token(token) => Err(<D::Error as serde::de::Error>::custom(format!(
                "unsupported requested beam width {token:?}"
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedInferencePlanIdentity {
    pub backend: String,
    pub policy: String,
    pub inference_row_limit: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparationIdentity {
    pub graph_hash: Option<String>,
    pub geometry: [Option<u64>; 3],
    pub center: Option<Vec<u32>>,
    pub generators: Option<Vec<Vec<u32>>>,
    pub model_artifact_hash: String,
    pub artifact_sizes: Option<Vec<u64>>,
    pub model_backend: String,
    pub devices: Vec<u32>,
    pub binding_scope: bool,
    #[serde(rename = "beam_width")]
    pub requested_beam: RequestedBeam,
    pub max_steps: u32,
    pub options: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_inference_plan: Option<ResolvedInferencePlanIdentity>,
    pub cuda_visible_devices: Option<String>,
    pub cuda_device_order: Option<String>,
    pub runtime_build: Option<Value>,
}
impl PreparationIdentity {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph_hash: Option<String>,
        geometry: [Option<u64>; 3],
        center: Option<Vec<u32>>,
        generators: Option<Vec<Vec<u32>>>,
        model_artifact_hash: String,
        artifact_sizes: Option<Vec<u64>>,
        model_backend: String,
        devices: Vec<u32>,
        binding_scope: bool,
        requested_beam: RequestedBeam,
        max_steps: u32,
        options: Value,
        cuda_visible_devices: Option<String>,
        cuda_device_order: Option<String>,
        runtime_build: Option<Value>,
        resolved_inference_plan: Option<ResolvedInferencePlanIdentity>,
    ) -> Self {
        Self {
            graph_hash,
            geometry,
            center,
            generators,
            model_artifact_hash,
            artifact_sizes,
            model_backend,
            devices,
            binding_scope,
            requested_beam,
            max_steps,
            options,
            resolved_inference_plan,
            cuda_visible_devices,
            cuda_device_order,
            runtime_build,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    pub command: Vec<String>,
    pub protocol_command: Vec<String>,
    pub environment: Environment,
    pub cwd: PathBuf,
}
#[derive(Deserialize)]
#[serde(untagged)]
pub enum LaunchSpec {
    Prepared(PreparedLaunch),
    Compatibility(Launch),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedLaunch {
    pub worker: String,
    pub native_library: String,
    pub requested_beam: RequestedBeam,
    pub environment: Environment,
    pub cwd: PathBuf,
}

#[derive(Deserialize)]
struct PreparedSolveOptions {
    touch_bfs_radius: u32,
    touch_bfs_max_entries: u64,
    solution_mode: String,
    collect_extra_depths: u32,
    max_collected_solutions: u64,
}

/// A budget produced by admission in this process and bound to its move count.
pub struct AdmittedSearchBudget {
    budget: SearchBudget,
    moves: u32,
}

impl AdmittedSearchBudget {
    pub fn new(
        max_steps: u32,
        radius: u32,
        moves: u32,
        max_entries: u64,
    ) -> std::result::Result<Self, beam_core::ContractError> {
        Ok(Self {
            budget: search_budget(max_steps, radius, moves, max_entries)?,
            moves,
        })
    }

    pub fn budget(&self) -> &SearchBudget {
        &self.budget
    }

    fn check_request(
        &self,
        max_steps: u32,
        moves: u32,
        policy: &PreparedSolveOptions,
    ) -> Result<()> {
        if self.budget.requested_max_steps != max_steps
            || self.moves != moves
            || self.budget.configured_touch_bfs_radius != policy.touch_bfs_radius
            || self.budget.touch_bfs_max_entries != policy.touch_bfs_max_entries
        {
            return Err(Error::Message(
                "admitted permutation budget does not match the resident request".into(),
            ));
        }
        Ok(())
    }
}

impl LaunchSpec {
    pub fn into_launch(self, identity: &SessionIdentity, start: &[u8]) -> Result<Launch> {
        self.into_launch_with_budget(identity, start, None)
    }

    pub fn into_launch_with_budget(
        self,
        identity: &SessionIdentity,
        start: &[u8],
        admitted: Option<&AdmittedSearchBudget>,
    ) -> Result<Launch> {
        match self {
            Self::Prepared(launch) => launch.into_launch(identity, start, admitted),
            Self::Compatibility(launch) if admitted.is_none() => Ok(launch),
            Self::Compatibility(_) => Err(Error::Message(
                "admitted permutation budget requires a prepared resident launch".into(),
            )),
        }
    }
}

impl PreparedLaunch {
    fn into_launch(
        self,
        identity: &SessionIdentity,
        start: &[u8],
        admitted: Option<&AdmittedSearchBudget>,
    ) -> Result<Launch> {
        if matches!(self.requested_beam, RequestedBeam::Exact(width) if width != identity.beam_width)
        {
            return Err(Error::Message(
                "resident final beam width differs from the requested width".into(),
            ));
        }
        if self.native_library.is_empty() {
            return Err(Error::Message("missing resident native library".into()));
        }
        if permutation_route(start == identity.graph.center, identity.max_steps)
            != PermutationRoute::Search
        {
            return Ok(Launch {
                command: Vec::new(),
                protocol_command: Vec::new(),
                environment: self.environment,
                cwd: self.cwd,
            });
        }
        let policy: PreparedSolveOptions = serde_json::from_value(identity.options.clone())?;
        let moves = u32::try_from(identity.graph.generators.len())
            .map_err(|_| Error::Message("resident move count exceeds uint32".into()))?;
        let legacy_budget;
        let budget = match admitted {
            Some(admitted) => {
                admitted.check_request(identity.max_steps, moves, &policy)?;
                admitted.budget()
            }
            None => {
                legacy_budget = search_budget(
                    identity.max_steps,
                    policy.touch_bfs_radius,
                    moves,
                    policy.touch_bfs_max_entries,
                )?;
                &legacy_budget
            }
        };
        let command = crate::search_plan::resolve_fixed_solve_launch(
            crate::search_plan::FixedSolveLaunchRequest {
                runner: self.worker.clone(),
                forward_depth: u64::from(budget.native_forward_depth_limit),
                beam_width: identity.beam_width,
                pipeline: None,
            },
        )
        .map_err(Error::Message)?
        .command;
        let mut environment = self.environment;
        // Bind the rank group to the same visibility snapshot used by the
        // session identity. The rendezvous belongs to this group's first run.
        let visible = crate::cluster::cuda_visibility(
            &identity.devices,
            identity.cuda_visible_devices.as_deref(),
        )
        .map_err(|error| Error::Message(error.to_string()))?;
        environment.insert("CUDA_VISIBLE_DEVICES".into(), visible);
        environment.remove("CUDA_DEVICE_ORDER");
        if let Some(order) = &identity.cuda_device_order {
            environment.insert("CUDA_DEVICE_ORDER".into(), order.clone());
        }
        let rendezvous = self.cwd.join("nccl-id.bin");
        let rendezvous = rendezvous
            .to_str()
            .ok_or_else(|| Error::Message("prepared run directory is not UTF-8".into()))?;
        environment.insert("BEAM_NCCL_ID_FILE".into(), rendezvous.into());
        environment.insert("BEAM_NATIVE_LIBRARY".into(), self.native_library);
        environment.insert(
            "BEAM_SOLVED_NEIGHBORHOOD_RADIUS".into(),
            budget.effective_touch_bfs_radius.to_string(),
        );
        environment.insert(
            "BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES".into(),
            budget.touch_bfs_max_entries.to_string(),
        );
        environment.extend(
            crate::cluster::search_policy_environment(
                &crate::cluster::SearchPolicyEnvironmentRequest {
                    solution_mode: policy.solution_mode,
                    collect_extra_depths: policy.collect_extra_depths,
                    max_collected_solutions: policy.max_collected_solutions,
                },
            )
            .map_err(|error| Error::Message(error.to_string()))?,
        );
        Ok(Launch {
            command,
            protocol_command: vec![self.worker, "--resident-protocol-info".into()],
            environment,
            cwd: self.cwd,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub path: Option<Vec<u32>>,
    pub elapsed_seconds: f64,
    pub effective_beam_width: Option<u64>,
    pub metadata: Value,
}
/// Public result semantics after the caller has replayed the primary path.
pub struct PublicPermutationResult {
    pub path_found: bool,
    pub path_length: usize,
    pub show_path: bool,
    pub replay_valid: Option<bool>,
    pub status: &'static str,
    pub scoring: &'static str,
}

impl PublicPermutationResult {
    pub fn from_replayed_path(
        primary_length: Option<usize>,
        return_path: bool,
        model_output_dim: Option<u32>,
    ) -> Self {
        let path_found = primary_length.is_some();
        let path_length = primary_length.unwrap_or(0);
        Self {
            path_found,
            path_length,
            show_path: path_found && (return_path || path_length == 0),
            replay_valid: path_found.then_some(true),
            status: if path_found {
                "found"
            } else {
                "not_found_within_budget"
            },
            scoring: match model_output_dim {
                None => "not_evaluated",
                Some(1) => "scalar_children",
                Some(_) => "parent_q",
            },
        }
    }
}

pub fn parse_terminal(
    path: &Path,
    graph: &PermutationGraph,
    start: &[u8],
    max_steps: Option<u32>,
) -> Result<TerminalResult> {
    let mut parser = TerminalParser::new(graph, start, max_steps)?;
    let mut reader = BufReader::new(File::open(path)?);
    let mut line = Vec::new();
    const MAX_LINE: u64 = 16 << 20;
    loop {
        line.clear();
        if reader
            .by_ref()
            .take(MAX_LINE + 1)
            .read_until(b'\n', &mut line)?
            == 0
        {
            break;
        }
        if line.len() as u64 > MAX_LINE {
            return Err(Error::Message("native terminal line exceeds 16 MiB".into()));
        }
        parser.line(&String::from_utf8_lossy(&line))?;
    }
    Ok(parser.finish()?)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutcomePublication {
    Immediate,
    Deferred,
}

/// Cancellation and publication decisions for one public search, including
/// preparation before a resident group exists.
#[derive(Default)]
pub struct PublicSearchOperation {
    preparation_sealed: bool,
    cancelled: bool,
}

impl PublicSearchOperation {
    pub fn request_cancel(&mut self, rank_run_active: bool) -> bool {
        if self.preparation_sealed && !rank_run_active {
            return false;
        }
        self.cancelled = true;
        true
    }

    pub fn cancellation_requested(&self) -> bool {
        self.cancelled
    }

    pub fn seal_preparation(&mut self) {
        self.preparation_sealed = true;
    }

    pub fn accept_result(&mut self) -> bool {
        if self.cancelled {
            return false;
        }
        self.seal_preparation();
        true
    }
}

pub struct SearchSession {
    workers: Option<ResidentWorkers>,
    identity: Option<SessionIdentity>,
    preparation_identity: Option<PreparationIdentity>,
    configured_launch: Option<(SessionIdentity, Launch)>,
    metadata: Option<Value>,
    last_outcome_path: Option<PathBuf>,
    pending_outcome: Option<(PathBuf, Outcome)>,
    mlp_host_bound: bool,
    cancellation: Arc<AtomicBool>,
    closed: bool,
    owner: u32,
}
impl Default for SearchSession {
    fn default() -> Self {
        Self::new()
    }
}
impl SearchSession {
    pub fn new() -> Self {
        Self {
            workers: None,
            identity: None,
            preparation_identity: None,
            configured_launch: None,
            metadata: None,
            last_outcome_path: None,
            pending_outcome: None,
            mlp_host_bound: false,
            cancellation: Arc::new(AtomicBool::new(false)),
            closed: false,
            owner: std::process::id(),
        }
    }
    pub fn cancellation(&self) -> Arc<AtomicBool> {
        self.cancellation.clone()
    }
    pub fn pids(&self) -> Vec<u32> {
        self.workers
            .as_ref()
            .map_or_else(Vec::new, ResidentWorkers::pids)
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    pub fn begin_preparation(&mut self, identity: &PreparationIdentity) -> Result<bool> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        if self.preparation_identity.as_ref() == Some(identity) {
            return Ok(true);
        }
        self.release()?;
        Ok(false)
    }
    pub fn preparation_matches(&self, identity: &PreparationIdentity) -> Result<bool> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        Ok(self.preparation_identity.as_ref() == Some(identity))
    }
    pub fn remember_preparation(&mut self, identity: &PreparationIdentity) -> Result<()> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        self.preparation_identity = Some(identity.clone());
        Ok(())
    }
    pub fn remember_preparation_result(
        &mut self,
        identity: &PreparationIdentity,
        metadata: &Value,
    ) -> Result<bool> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        if self.pending_outcome.is_some() {
            return Err(Error::Message(
                "configured resident outcome must be published explicitly".into(),
            ));
        }
        if !metadata.is_object() {
            return Err(Error::Message("invalid prepared session metadata".into()));
        }
        self.preparation_identity = Some(identity.clone());
        self.metadata = Some(metadata.clone());
        let Some(path) = self.last_outcome_path.as_ref() else {
            return Ok(false);
        };
        let mut outcome: Value = serde_json::from_reader(File::open(path)?)?;
        outcome
            .as_object_mut()
            .ok_or_else(|| Error::Message("invalid resident outcome".into()))?
            .insert("metadata".into(), metadata.clone());
        crate::atomic_json(path, &outcome)?;
        Ok(true)
    }

    pub fn publish_configured_outcome(
        &mut self,
        run_dir: &Path,
        preparation: Option<(PreparationIdentity, Value)>,
    ) -> Result<()> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        let path = run_dir.join("native-outcome.json");
        let (expected_path, pending) = self
            .pending_outcome
            .as_ref()
            .ok_or_else(|| Error::Message("no pending configured resident outcome".into()))?;
        if expected_path != &path {
            return Err(Error::Message(
                "pending resident outcome belongs to a different directory".into(),
            ));
        }
        let reused = pending.metadata["persistent_session"]["reused"].as_bool() == Some(true);
        match &preparation {
            Some((prepared, metadata)) if !reused && metadata.is_object() => {
                let active = self.identity.as_ref().ok_or_else(|| {
                    Error::Message("pending resident outcome lacks its launch identity".into())
                })?;
                if prepared.graph_hash.as_ref() != Some(&active.graph_hash)
                    || prepared.model_artifact_hash != active.model_artifact_hash
                    || prepared.model_backend != active.model_backend
                    || prepared.devices != active.devices
                    || prepared.max_steps != active.max_steps
                    || matches!(prepared.requested_beam, RequestedBeam::Exact(width) if width != active.beam_width)
                {
                    return Err(Error::Message(
                        "resident preparation identity does not match the pending launch".into(),
                    ));
                }
                for field in [
                    "graph_hash",
                    "model_artifact_hash",
                    "devices",
                    "requested_beam_width",
                    "terminal_records",
                    "persistent_session",
                    "replay_valid",
                ] {
                    if metadata.get(field) != pending.metadata.get(field) {
                        return Err(Error::Message(format!(
                            "configured resident outcome metadata changed {field}"
                        )));
                    }
                }
            }
            None if reused && self.preparation_identity.is_some() => {}
            _ => {
                return Err(Error::Message(
                    "configured resident outcome has invalid preparation metadata".into(),
                ))
            }
        }

        let cancellation = self.cancellation.clone();
        let (_, mut outcome) = self
            .pending_outcome
            .take()
            .expect("checked pending outcome");
        let preparation = preparation.map(|(identity, metadata)| {
            outcome.metadata = metadata;
            identity
        });
        crate::atomic_json_checked(&path, &outcome, || {
            if cancellation.load(Ordering::Acquire) {
                return Err(Error::Message("native session cancelled".into()));
            }
            if path.try_exists()? {
                return Err(Error::Message(
                    "native outcome already exists in run directory".into(),
                ));
            }
            Ok(())
        })?;
        if let Some(identity) = preparation {
            self.preparation_identity = Some(identity);
            self.metadata = Some(outcome.metadata);
        }
        Ok(())
    }
    fn check_owner(&self) -> Result<()> {
        if self.owner != std::process::id() {
            return Err(Error::Message(
                "native session cannot be shared across processes".into(),
            ));
        }
        Ok(())
    }
    fn release(&mut self) -> Result<()> {
        self.identity.take();
        self.preparation_identity = None;
        self.configured_launch = None;
        self.metadata.take();
        self.last_outcome_path = None;
        self.pending_outcome = None;
        self.mlp_host_bound = false;
        if let Some(mut workers) = self.workers.take() {
            workers.close()?;
        }
        Ok(())
    }
    pub fn close(&mut self) -> Result<()> {
        self.check_owner()?;
        self.closed = true;
        self.cancellation.store(true, Ordering::Release);
        self.release()
    }
    /// Replace the retained command and its rank group, including after an invalid request.
    pub fn configure_resident_launch(
        &mut self,
        identity: &str,
        launch: &str,
        start: &[u8],
        admitted: &AdmittedSearchBudget,
    ) -> Result<()> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        self.release()?;
        let identity = serde_json::from_str(identity)?;
        let launch = serde_json::from_str::<PreparedLaunch>(launch)?.into_launch(
            &identity,
            start,
            Some(admitted),
        )?;
        if launch.command.is_empty() {
            return Err(Error::Message(
                "cannot retain a resident launch for an early search result".into(),
            ));
        }
        self.configured_launch = Some((identity, launch));
        Ok(())
    }

    pub fn run_configured(
        &mut self,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
    ) -> Result<Outcome> {
        self.run_configured_with_publication(start, run_dir, timeout, OutcomePublication::Immediate)
    }

    pub fn run_configured_deferred(
        &mut self,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
    ) -> Result<&Outcome> {
        let outcome = self.run_configured_with_publication(
            start,
            run_dir,
            timeout,
            OutcomePublication::Deferred,
        )?;
        Ok(&self
            .pending_outcome
            .insert((run_dir.join("native-outcome.json"), outcome))
            .1)
    }

    fn run_configured_with_publication(
        &mut self,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
        publication: OutcomePublication,
    ) -> Result<Outcome> {
        if self.pending_outcome.is_some() {
            return Err(Error::Message(
                "configured resident outcome is still pending".into(),
            ));
        }
        // The first run may release worker state while binding this identity.
        let (identity, launch) = self
            .configured_launch
            .take()
            .ok_or_else(|| Error::Message("no configured resident launch".into()))?;
        let result = self.run_with_publication(
            &identity,
            &launch,
            start,
            run_dir,
            timeout,
            &json!({}),
            publication,
        );
        if result.is_ok() {
            self.configured_launch = Some((identity, launch));
        }
        result
    }

    pub fn run(
        &mut self,
        identity: &SessionIdentity,
        launch: &Launch,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
        metadata: &Value,
    ) -> Result<Outcome> {
        self.run_with_publication(
            identity,
            launch,
            start,
            run_dir,
            timeout,
            metadata,
            OutcomePublication::Immediate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_publication(
        &mut self,
        identity: &SessionIdentity,
        launch: &Launch,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
        metadata: &Value,
        publication: OutcomePublication,
    ) -> Result<Outcome> {
        self.check_owner()?;
        if self.closed || self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Message("native session cancelled or closed".into()));
        }
        // An explicit launch supersedes any retained command. run_configured
        // has already taken its command out of this slot.
        if self.configured_launch.is_some() {
            self.release()?;
        }
        self.last_outcome_path = None;
        let result = self.run_inner(
            identity,
            launch,
            start,
            run_dir,
            timeout,
            metadata,
            publication,
        );
        if result.is_err() {
            let _ = self.release();
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &mut self,
        identity: &SessionIdentity,
        launch: &Launch,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
        metadata: &Value,
        publication: OutcomePublication,
    ) -> Result<Outcome> {
        let started = Instant::now();
        let deadline = started
            .checked_add(timeout)
            .ok_or_else(|| Error::Message("session deadline overflow".into()))?;
        let cancellation = self.cancellation.clone();
        let remaining = || {
            if cancellation.load(Ordering::Acquire) {
                return Err(Error::Message("native session cancelled".into()));
            }
            deadline
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or_else(|| Error::Message("native session timed out".into()))
        };
        identity.validate()?;
        identity.graph.validate_start(start)?;
        if !metadata.is_object() || timeout.is_zero() {
            return Err(Error::Message("invalid session metadata/timeout".into()));
        }
        let route = permutation_route(start == identity.graph.center, identity.max_steps);
        let verify_image = match identity.runtime_build.get(PREPARED_IMAGE_BINDING) {
            None => false,
            Some(Value::Bool(true)) => route == PermutationRoute::Search,
            Some(_) => {
                return Err(Error::Message(
                    "invalid prepared resident image binding".into(),
                ));
            }
        };
        let acceptance_trace = launch
            .environment
            .get("MGBS_ACCEPTANCE_RANK_TRACE")
            .is_some_and(|value| value == "1");
        let expected_image = (verify_image || acceptance_trace)
            .then(|| ImageDigests::from_build(&identity.runtime_build))
            .transpose()?;
        let bind_mlp_host = match (
            launch.environment.get("BEAM_MLP_GRAPH_HASH"),
            launch.environment.get("BEAM_MLP_ARTIFACT_HASH"),
        ) {
            (None, None) => false,
            (Some(graph), Some(artifact))
                if identity.model_backend == "mlp"
                    && graph == &identity.graph_hash
                    && artifact == &identity.model_artifact_hash =>
            {
                true
            }
            _ => {
                return Err(Error::Message(
                    "MLP host binding does not match the prepared session identity".into(),
                ))
            }
        };
        if self.identity.as_ref() != Some(identity)
            || self.workers.as_ref().is_some_and(|workers| {
                workers.expected_image() != expected_image.as_ref()
                    || self.mlp_host_bound != bind_mlp_host
            })
        {
            self.release()?;
        }
        if route != PermutationRoute::Search {
            if publication == OutcomePublication::Deferred {
                return Err(Error::Message(
                    "a deferred resident outcome requires a search".into(),
                ));
            }
            let solved = route == PermutationRoute::AlreadyAtGoal;
            return Ok(Outcome {
                path: solved.then(Vec::new),
                elapsed_seconds: 0.,
                effective_beam_width: None,
                metadata: if solved {
                    json!({"already_solved":true,"replay_valid":true})
                } else {
                    json!({"budget_exhausted":true})
                },
            });
        }
        if run_dir.join("native-outcome.json").exists() {
            return Err(Error::Message(
                "native outcome already exists in run directory".into(),
            ));
        }
        let reused = self.workers.is_some();
        if !reused {
            if launch.command.is_empty() || launch.protocol_command.is_empty() {
                return Err(Error::Message(
                    "empty native launch/protocol command".into(),
                ));
            }
            // These values belong to the validated session, not its caller's
            // environment. Requiring the capability makes an old worker fail
            // before it can silently ignore the graph identity.
            let mut environment = launch.environment.clone();
            environment.insert(
                "BEAM_EXPECTED_GRAPH_HASH".into(),
                identity.graph_hash.clone(),
            );
            environment.insert("BEAM_REQUIRE_LOADED_GRAPH_BINDING".into(), "1".into());
            environment.insert(
                EXPECTED_GEOMETRY_ENV.into(),
                serde_json::to_string(&identity.native_geometry()?)?,
            );
            let mut probe = ProbeSession::launch(
                &launch.protocol_command,
                &launch.cwd,
                &environment,
                &run_dir.join("resident-protocol.log"),
                remaining()?.min(Duration::from_secs(15)),
            )?;
            probe.bind_cancellation(self.cancellation.clone());
            let reply = probe.receive(remaining()?.min(Duration::from_secs(15)))?;
            if reply != json!({"protocol":"resident-search-v1", "loaded_graph_binding":1}) {
                return Err(Error::Message(
                    "runner lacks resident-search-v1 loaded graph binding".into(),
                ));
            }
            probe.finish(remaining()?.min(Duration::from_secs(15)))?;
            remaining()?;
            let mut workers = ResidentWorkers::launch_for_search(
                &launch.command,
                identity.devices.len() as u32,
                &run_dir.join("resident-session"),
                &launch.cwd,
                &environment,
                expected_image,
            )?;
            workers.bind_parent_cancellation(self.cancellation.clone());
            self.workers = Some(workers);
            self.identity = Some(identity.clone());
        }
        let workers = self
            .workers
            .as_mut()
            .ok_or_else(|| Error::Message("missing native workers".into()))?;
        workers.submit(start, run_dir, remaining()?)?;
        if bind_mlp_host && !self.mlp_host_bound {
            workers.verify_mlp_host_binding(&identity.model_artifact_hash)?;
            self.mlp_host_bound = true;
        }
        let terminal = parse_terminal(
            &run_dir.join("native.log"),
            &identity.graph,
            start,
            Some(identity.max_steps),
        )?;
        if terminal.effective_beam_width != Some(identity.beam_width) {
            return Err(Error::Message(
                "resident effective beam differs from requested".into(),
            ));
        }
        let expected = if terminal.path.is_some() {
            1
        } else {
            identity.devices.len() as u64
        };
        if terminal.metadata["terminal_records"].as_u64() != Some(expected) {
            return Err(Error::Message(
                "resident search has unexpected terminal record count".into(),
            ));
        }
        if terminal.metadata["collected_solutions"]
            .as_array()
            .is_some_and(|rows| {
                rows.iter().any(|r| {
                    r["owner_rank"]
                        .as_u64()
                        .is_none_or(|n| n >= identity.devices.len() as u64)
                })
            })
        {
            return Err(Error::Message(
                "collection contains unknown owner rank".into(),
            ));
        }
        let mut output = if reused {
            self.metadata
                .clone()
                .ok_or_else(|| Error::Message("missing resident metadata".into()))?
        } else {
            metadata.clone()
        };
        let fields = output
            .as_object_mut()
            .ok_or_else(|| Error::Message("invalid resident metadata".into()))?;
        // An earlier run can have rank-specific or collection fields that are
        // absent in the current run. Do not carry those fields across jobs.
        for key in [
            "native_seconds",
            "terminal_records",
            "collected_solutions",
            "collection_status",
            "observed_parent_batch",
            "observed_parent_batch_by_rank_values",
            "observed_inference_rows",
            "observed_inference_rows_by_rank_values",
            "observed_stream3_batch_candidates",
            "observed_stream3_batch_candidates_by_rank_values",
            "resident_rank_images",
            "mlp_host_binding",
        ] {
            fields.remove(key);
        }
        for (key, value) in terminal.metadata.as_object().unwrap() {
            fields.insert(key.clone(), value.clone());
        }
        fields.insert("graph_hash".into(), json!(identity.graph_hash));
        fields.insert(
            "model_artifact_hash".into(),
            json!(identity.model_artifact_hash),
        );
        fields.insert("devices".into(), json!(identity.devices));
        fields.insert("requested_beam_width".into(), json!(identity.beam_width));
        fields.insert("replay_valid".into(), json!(terminal.path.is_some()));
        fields.insert("log_path".into(), json!(run_dir.join("native.log")));
        if !workers.rank_images().is_empty() {
            fields.insert("resident_rank_images".into(), json!(workers.rank_images()));
        }
        if self.mlp_host_bound {
            fields.insert(
                "mlp_host_binding".into(),
                json!({"artifact_hash": identity.model_artifact_hash, "ranks": identity.devices.len()}),
            );
        }
        fields.insert("persistent_session".into(),json!({"reused":reused,"worker_pids":workers.pids(),"request_count":workers.sequence()}));
        if reused {
            let profile = fields.entry("profile").or_insert_with(|| json!({}));
            let profile = profile
                .as_object_mut()
                .ok_or_else(|| Error::Message("invalid resident profile".into()))?;
            profile.remove("observed_saturated_depths");
            profile.insert("resident_profile_reused".into(), json!(true));
            profile.insert(
                "original_calibration_wall_seconds".into(),
                profile
                    .get("calibration_total_wall_seconds")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            profile.insert("calibration_total_wall_seconds".into(), json!(0.0));
        }
        if !reused && publication == OutcomePublication::Immediate {
            self.metadata = Some(output.clone());
        }
        let outcome = Outcome {
            path: terminal.path,
            elapsed_seconds: started.elapsed().as_secs_f64(),
            effective_beam_width: terminal.effective_beam_width,
            metadata: output,
        };
        match publication {
            OutcomePublication::Immediate => {
                let outcome_path = run_dir.join("native-outcome.json");
                crate::atomic_json_checked(&outcome_path, &outcome, || remaining().map(|_| ()))?;
                self.last_outcome_path = Some(outcome_path);
            }
            OutcomePublication::Deferred => {
                remaining()?;
            }
        }
        Ok(outcome)
    }
}
impl Drop for SearchSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod public_search_operation_tests {
    use super::PublicSearchOperation;

    #[test]
    fn committed_result_accepts_cancellation_only_during_another_rank_run() {
        let mut operation = PublicSearchOperation::default();
        assert!(operation.accept_result());
        assert!(!operation.request_cancel(false));
        assert!(!operation.cancellation_requested());
        assert!(operation.request_cancel(true));
        assert!(!operation.accept_result());
    }

    #[test]
    fn cancelled_result_does_not_close_preparation_until_handoff() {
        let mut operation = PublicSearchOperation::default();
        assert!(operation.request_cancel(false));
        assert!(!operation.accept_result());
        assert!(operation.request_cancel(false));
        operation.seal_preparation();
        assert!(!operation.request_cancel(false));
        assert!(operation.cancellation_requested());
    }
}
