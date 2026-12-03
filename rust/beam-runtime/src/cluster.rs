//! Externally scheduled rank supervision. CUDA and NCCL remain in the child.
#[cfg(target_os = "linux")]
pub use crate::cluster_job::prepare as prepare_cluster_job;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) const MAX_WORLD_SIZE: u64 = 128;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub gpus_per_node: Vec<u32>,
    pub beam_width: u64,
    pub shard_count: u32,
    pub batch_alignment: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PlannedRank {
    pub global_rank: u64,
    pub node_rank: u64,
    pub local_rank: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ClusterPlan {
    pub ranks: Vec<PlannedRank>,
    pub requested_beam: u64,
    pub effective_beam: u64,
    pub alignment: u64,
    pub local_frontier_capacity: u64,
    pub shard_count: u32,
    pub hardware_verified: bool,
}

/// Preserve the public cluster planner's existing integer rules in beam-runtime.
pub fn plan_cluster(request: &PlanRequest) -> Result<ClusterPlan> {
    if request.gpus_per_node.is_empty() || request.gpus_per_node.contains(&0) {
        return Err(ClusterError::Invalid(
            "each node must have a positive GPU count".into(),
        ));
    }
    let world = request
        .gpus_per_node
        .iter()
        .try_fold(0u64, |total, &count| total.checked_add(u64::from(count)))
        .ok_or_else(|| ClusterError::Invalid("native cluster world size overflows".into()))?;
    if world > MAX_WORLD_SIZE {
        return Err(ClusterError::Invalid(format!(
            "native final exchange supports at most {MAX_WORLD_SIZE} ranks"
        )));
    }
    if request.beam_width == 0 {
        return Err(ClusterError::Invalid(
            "beam_width must be a positive uint64".into(),
        ));
    }
    if request.shard_count == 0 {
        return Err(ClusterError::Invalid(
            "shard_count must be a positive uint32".into(),
        ));
    }
    if request.batch_alignment == 0 {
        return Err(ClusterError::Invalid(
            "batch_alignment must be a positive uint32".into(),
        ));
    }
    let alignment =
        u128::from(world) * u128::from(request.shard_count) * u128::from(request.batch_alignment);
    let beam = u128::from(request.beam_width);
    let capacity = (beam + u128::from(world) - 1) / u128::from(world);
    if alignment >= (1u128 << 64) || capacity >= (1u128 << 32) {
        return Err(ClusterError::Invalid(
            "native alignment or rank-local frontier index overflows".into(),
        ));
    }

    let mut ranks = Vec::with_capacity(world as usize);
    for (node_rank, &count) in request.gpus_per_node.iter().enumerate() {
        for local_rank in 0..u64::from(count) {
            ranks.push(PlannedRank {
                global_rank: ranks.len() as u64,
                node_rank: node_rank as u64,
                local_rank,
            });
        }
    }

    Ok(ClusterPlan {
        ranks,
        requested_beam: request.beam_width,
        effective_beam: request.beam_width,
        alignment: alignment as u64,
        local_frontier_capacity: capacity as u64,
        shard_count: request.shard_count,
        hardware_verified: false,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Runtime(String),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
type Result<T> = std::result::Result<T, ClusterError>;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ScheduledRank {
    pub global_rank: u64,
    pub node_rank: u64,
    pub local_rank: u64,
    pub world_size: u64,
    pub local_world_size: u64,
}

fn decimal(value: &str) -> Option<u64> {
    if value.is_empty() || value.len() > 10 || !value.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

fn number(env: &BTreeMap<String, String>, name: &str) -> Result<u64> {
    env.get(name)
        .and_then(|value| decimal(value))
        .ok_or_else(|| {
            ClusterError::Invalid(format!("missing or invalid scheduler variable {name}"))
        })
}

fn slurm_task_rank(value: &str, world: u64, local: u64, local_size: u64) -> Result<u64> {
    let invalid = || ClusterError::Invalid("invalid Slurm SLURM_GTIDS task list".into());
    let ranks = value
        .split(',')
        .take(local_size as usize + 1)
        .map(|id| decimal(id).filter(|&id| id < world).ok_or_else(invalid))
        .collect::<Result<Vec<_>>>()?;
    let distinct = ranks.iter().collect::<BTreeSet<_>>();
    if ranks.len() != local_size as usize || distinct.len() != ranks.len() {
        return Err(invalid());
    }
    Ok(ranks[local as usize])
}

fn slurm_counts(value: &str) -> Result<Vec<u64>> {
    fn positive(text: &str) -> Option<u64> {
        if text.is_empty()
            || text.len() > 3
            || text.starts_with('0')
            || !text.bytes().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        text.parse().ok()
    }
    let mut counts = Vec::new();
    for part in value.split(',') {
        let (count, repeats) = match part.split_once("(x") {
            Some((count, rest)) => (positive(count), rest.strip_suffix(')').and_then(positive)),
            None => (positive(part), Some(1)),
        };
        let (count, repeats) = match (count, repeats) {
            (Some(count), Some(repeats)) => (count, repeats),
            _ => {
                return Err(ClusterError::Invalid(
                    "invalid Slurm tasks-per-node list".into(),
                ))
            }
        };
        if counts.len() as u64 + repeats > MAX_WORLD_SIZE {
            return Err(ClusterError::Invalid("invalid Slurm node count".into()));
        }
        counts.extend(std::iter::repeat_n(count, repeats as usize));
    }
    Ok(counts)
}

fn is_torchrun(env: &BTreeMap<String, String>) -> bool {
    env.contains_key("TORCHELASTIC_RUN_ID") || !env.contains_key("SLURM_PROCID")
}

fn scheduler_global_rank(env: &BTreeMap<String, String>) -> Result<(u64, u64)> {
    if is_torchrun(env) {
        Ok((number(env, "WORLD_SIZE")?, number(env, "RANK")?))
    } else {
        let world_key = if env.contains_key("SLURM_STEP_NUM_TASKS") {
            "SLURM_STEP_NUM_TASKS"
        } else {
            "SLURM_NTASKS"
        };
        Ok((number(env, world_key)?, number(env, "SLURM_PROCID")?))
    }
}

pub fn scheduler_rank(env: &BTreeMap<String, String>) -> Result<ScheduledRank> {
    let (world, rank) = scheduler_global_rank(env)?;
    let (local_size, local, node);
    let mut rank_offset = None;
    if is_torchrun(env) {
        local_size = number(env, "LOCAL_WORLD_SIZE")?;
        local = number(env, "LOCAL_RANK")?;
        node = number(env, "GROUP_RANK")?;
        if local_size == 0 || world % local_size != 0 || node >= world / local_size {
            return Err(ClusterError::Invalid(
                "invalid torchrun node or local group size".into(),
            ));
        }
    } else {
        local = number(env, "SLURM_LOCALID")?;
        node = number(env, "SLURM_NODEID")?;
        let counts = slurm_counts(
            env.get("SLURM_STEP_TASKS_PER_NODE")
                .or_else(|| env.get("SLURM_TASKS_PER_NODE"))
                .map(String::as_str)
                .unwrap_or(""),
        )?;
        if counts.iter().sum::<u64>() != world || node >= counts.len() as u64 {
            return Err(ClusterError::Invalid(
                "Slurm node counts disagree with the current step".into(),
            ));
        }
        local_size = counts[node as usize];
        rank_offset = Some(counts[..node as usize].iter().sum::<u64>());
    }
    if !(1..=MAX_WORLD_SIZE).contains(&world) || rank >= world || local >= local_size {
        return Err(ClusterError::Invalid(format!(
            "invalid rank or world size (maximum {MAX_WORLD_SIZE})"
        )));
    }
    if let Some(offset) = rank_offset {
        // Slurm lists the actual global IDs in node-local task order.
        let expected_rank = match env.get("SLURM_GTIDS") {
            Some(ids) => slurm_task_rank(ids, world, local, local_size)?,
            None => offset + local,
        };
        if rank != expected_rank {
            return Err(ClusterError::Invalid(
                "Slurm rank does not match node/local assignment".into(),
            ));
        }
    }
    Ok(ScheduledRank {
        global_rank: rank,
        node_rank: node,
        local_rank: local,
        world_size: world,
        local_world_size: local_size,
    })
}

/// Apply the existing scheduler-rank to process-local CUDA ordinal mapping.
pub fn cuda_ordinal(local_rank: i64, visible_devices: u64) -> Result<i64> {
    if visible_devices == 0 {
        return Err(ClusterError::Invalid("no visible CUDA devices".into()));
    }
    if visible_devices == 1 {
        return Ok(0);
    }
    if i128::from(local_rank) >= i128::from(visible_devices) {
        return Err(ClusterError::Invalid(
            "LOCAL_RANK exceeds the visible CUDA devices".into(),
        ));
    }
    Ok(local_rank)
}

/// Map selected logical CUDA indices through a scheduler-provided visibility list.
pub fn cuda_visibility(devices: &[u32], inherited: Option<&str>) -> Result<String> {
    let Some(inherited) = inherited else {
        return Ok(devices
            .iter()
            .map(|device| device.to_string())
            .collect::<Vec<_>>()
            .join(","));
    };
    let tokens: Vec<&str> = inherited.split(',').map(str::trim).collect();
    let mut mapped = Vec::with_capacity(devices.len());
    for &device in devices {
        let index = usize::try_from(device).map_err(|_| {
            ClusterError::Invalid(
                "cannot map selected devices through inherited CUDA_VISIBLE_DEVICES".into(),
            )
        })?;
        let token = tokens.get(index).copied().unwrap_or("");
        if token.is_empty() || token == "-1" {
            return Err(ClusterError::Invalid(
                "cannot map selected devices through inherited CUDA_VISIBLE_DEVICES".into(),
            ));
        }
        mapped.push(token);
    }
    Ok(mapped.join(","))
}

const CHILD_ENV_FILTER_PREFIXES: [&str; 12] = [
    "BEAM_",
    "TORCHELASTIC_",
    "TORCHRUN_",
    "CUDA_",
    "NCCL_",
    "PUBLISH_",
    "RESULTS_INGEST_",
    "SHARD_",
    "STREAM1_",
    "STREAM3_",
    "STREAM4_",
    "GLOBAL_",
];

const CHILD_ENV_FILTER_KEYS: [&str; 11] = [
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NODE_RANK",
    "OMP_NUM_THREADS",
];

fn child_env_key_is_filtered(key: &str) -> bool {
    CHILD_ENV_FILTER_KEYS.contains(&key)
        || CHILD_ENV_FILTER_PREFIXES
            .iter()
            .any(|prefix| key.starts_with(prefix))
}

/// Build the same isolated child environment used by the Python adapter.
pub fn child_environment(
    inherited: &BTreeMap<String, String>,
    devices: &[u32],
    nccl_id_file: &str,
) -> Result<BTreeMap<String, String>> {
    let mut environment: BTreeMap<String, String> = inherited
        .iter()
        .filter(|(key, _)| !child_env_key_is_filtered(key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    environment.insert(
        "CUDA_VISIBLE_DEVICES".into(),
        cuda_visibility(
            devices,
            inherited.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
        )?,
    );
    if let Some(order) = inherited.get("CUDA_DEVICE_ORDER") {
        environment.insert("CUDA_DEVICE_ORDER".into(), order.clone());
    }
    environment.insert("BEAM_NCCL_ID_FILE".into(), nccl_id_file.into());
    Ok(environment)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchEnvironmentRequest {
    pub puzzle_info: String,
    pub test_csv: String,
    pub weight_dir: String,
    pub run_dir: String,
    pub effective_touch_bfs_radius: u32,
    pub touch_bfs_max_entries: u64,
}

/// Build the fixed permutation worker environment consumed by the native runner.
pub fn search_environment(request: &SearchEnvironmentRequest) -> BTreeMap<String, String> {
    let history_dir = Path::new(&request.run_dir)
        .join("history")
        .to_string_lossy()
        .into_owned();
    [
        ("BEAM_GENERATOR_PATH", request.puzzle_info.clone()),
        ("BEAM_PUZZLE_INFO_JSON", request.puzzle_info.clone()),
        ("BEAM_TEST_CSV", request.test_csv.clone()),
        ("BEAM_WEIGHT_DIR", request.weight_dir.clone()),
        ("BEAM_RUNTIME_CONFIG_MODE", "auto".into()),
        (
            "BEAM_SOLVED_NEIGHBORHOOD_RADIUS",
            request.effective_touch_bfs_radius.to_string(),
        ),
        (
            "BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES",
            request.touch_bfs_max_entries.to_string(),
        ),
        ("BEAM_STREAM2_SUFFIX_RADIUS", "0".into()),
        ("BEAM_SOLVE_BUCKET_MODE", "0".into()),
        ("BEAM_HISTORY_MODE", "disk".into()),
        ("BEAM_HISTORY_DIR", history_dir.clone()),
        ("BEAM_HISTORY_DISK_PATH", history_dir),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect()
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlpHostBindingIdentity {
    pub graph_hash: String,
    pub artifact_hash: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchModelEnvironmentRequest {
    pub model_backend: String,
    pub ensemble_blend_dir: Option<String>,
    pub ensemble_first_weights_dir: Option<String>,
    pub inference_backend: Option<String>,
    pub mlp_host_binding: Option<MlpHostBindingIdentity>,
}

/// Build fixed model-family variables for the permutation runner.
/// Python still owns framework objects and model preparation; the Rust runtime
/// receives only the prepared paths, route, and optional binding identity.
pub fn search_model_environment(
    request: &SearchModelEnvironmentRequest,
) -> Result<BTreeMap<String, String>> {
    if request.model_backend.is_empty() {
        return Err(ClusterError::Invalid(
            "model backend must be a nonempty string".into(),
        ));
    }
    if request
        .inference_backend
        .as_deref()
        .is_some_and(|backend| !matches!(backend, "libtorch" | "cutlass"))
    {
        return Err(ClusterError::Invalid(
            "unsupported model inference backend".into(),
        ));
    }

    let ensemble = request.model_backend == "ensemble";
    let mut environment = BTreeMap::new();
    match (
        ensemble,
        request.ensemble_blend_dir.as_deref(),
        request.ensemble_first_weights_dir.as_deref(),
    ) {
        (true, Some(blend_dir), Some(first_weights_dir))
            if !blend_dir.is_empty() && !first_weights_dir.is_empty() =>
        {
            environment.insert("BEAM_BLEND_DIR".into(), blend_dir.into());
            environment.insert("BEAM_WEIGHT_DIR".into(), first_weights_dir.into());
            if let Some(backend) = request.inference_backend.as_deref() {
                environment.insert("BEAM_ENSEMBLE_BACKEND".into(), backend.into());
            }
        }
        (false, None, None) => {}
        _ => {
            return Err(ClusterError::Invalid(
                "ensemble environment paths do not match the model family".into(),
            ))
        }
    }

    if request.inference_backend.as_deref() == Some("libtorch")
        || matches!(
            request.model_backend.as_str(),
            "piece_transformer" | "ensemble"
        )
    {
        environment.insert("BEAM_STREAM1_EXECUTOR".into(), "libtorch_eager".into());
    }

    if let Some(binding) = &request.mlp_host_binding {
        let valid_hash = |value: &str| {
            value.len() == 64
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        };
        if request.model_backend != "mlp"
            || !valid_hash(&binding.graph_hash)
            || !valid_hash(&binding.artifact_hash)
        {
            return Err(ClusterError::Invalid(
                "MLP host binding requires an MLP model and SHA256 identities".into(),
            ));
        }
        environment.insert("BEAM_MLP_GRAPH_HASH".into(), binding.graph_hash.clone());
        environment.insert(
            "BEAM_MLP_ARTIFACT_HASH".into(),
            binding.artifact_hash.clone(),
        );
    }
    Ok(environment)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchPolicyEnvironmentRequest {
    pub solution_mode: String,
    pub collect_extra_depths: u32,
    pub max_collected_solutions: u64,
}

/// Build the fixed solution collection policy passed to the permutation runner.
pub fn search_policy_environment(
    request: &SearchPolicyEnvironmentRequest,
) -> Result<BTreeMap<String, String>> {
    let solve_bucket_mode = match request.solution_mode.as_str() {
        "first" => "0",
        "collect" => "1",
        _ => {
            return Err(ClusterError::Invalid(
                "solution_mode must be first or collect".into(),
            ))
        }
    };
    if !(1..=1_000_000).contains(&request.max_collected_solutions) {
        return Err(ClusterError::Invalid(
            "max_collected_solutions must be between 1 and 1000000".into(),
        ));
    }

    Ok([
        ("BEAM_SOLVE_BUCKET_MODE", solve_bucket_mode.to_string()),
        (
            "BEAM_SOLVE_BUCKET_EXTRA_DEPTHS",
            request.collect_extra_depths.to_string(),
        ),
        (
            "BEAM_SOLVE_BUCKET_MAX_SOLUTIONS",
            request.max_collected_solutions.to_string(),
        ),
        (
            "BEAM_SOLVE_BUCKET_RESULT_TSV",
            "collected-solutions.tsv".into(),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect())
}

pub struct LocalRanksRequest {
    pub command: Vec<String>,
    pub world_size: u32,
    pub cwd: PathBuf,
    pub log_path: PathBuf,
    pub worker_logs: PathBuf,
    pub timeout: f64,
    pub environment: BTreeMap<String, String>,
}

pub(crate) struct LocalOwnedChild {
    pub(crate) child: Child,
    cleanup_group: bool,
}

impl LocalOwnedChild {
    pub(crate) fn new(child: Child) -> Self {
        Self {
            child,
            cleanup_group: true,
        }
    }

    /// Launch with one open file shared by stdout and stderr and null stdin.
    pub(crate) fn launch_to_log(command: Command, path: &Path) -> io::Result<Self> {
        let log = File::create(path)?;
        Self::launch_with_output(command, log.try_clone()?, log)
    }

    fn launch_with_output(mut command: Command, stdout: File, stderr: File) -> io::Result<Self> {
        command
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        Ok(Self::new(command.spawn()?))
    }

    pub(crate) fn wait_before(
        &mut self,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> io::Result<Option<std::process::ExitStatus>> {
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "rank wait cancelled",
                ));
            }
            if let Some(status) = self.child.try_wait()? {
                return Ok(Some(status));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            thread::sleep(remaining.min(Duration::from_millis(5)));
        }
    }

    /// Release ownership after try_wait has already reaped a normal exit.
    pub(crate) fn release_after_exit(mut self) {
        self.cleanup_group = false;
    }
}

impl Drop for LocalOwnedChild {
    fn drop(&mut self) {
        if !self.cleanup_group {
            return;
        }
        let pid = self.child.id();
        #[cfg(unix)]
        {
            let _ = beam_native_sys::terminate_process_group(pid);
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(2) {
                match self.child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) => thread::sleep(Duration::from_millis(10)),
                }
            }
            let _ = beam_native_sys::kill_process_group(pid);
            let _ = self.child.wait();
        }
        #[cfg(not(unix))]
        {
            if matches!(self.child.try_wait(), Ok(None)) {
                let _ = self.child.kill();
            }
            let _ = self.child.wait();
        }
    }
}

/// Run a single build command with its own process group and diagnostic log.
pub fn run_logged_command(
    command: &[String],
    cwd: &Path,
    environment: &BTreeMap<String, String>,
    timeout_seconds: f64,
    log_path: &Path,
    cancel: &AtomicBool,
) -> Result<f64> {
    run_command_output(
        command,
        cwd,
        environment,
        timeout_seconds,
        log_path,
        None,
        cancel,
    )
}

pub(crate) fn run_command_output(
    command: &[String],
    cwd: &Path,
    environment: &BTreeMap<String, String>,
    timeout_seconds: f64,
    log_path: &Path,
    stdout_path: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<f64> {
    let Some((program, arguments)) = command.split_first() else {
        return Err(ClusterError::Invalid("empty native process command".into()));
    };
    let timeout = Duration::try_from_secs_f64(timeout_seconds)
        .ok()
        .filter(|duration| !duration.is_zero())
        .ok_or_else(|| {
            ClusterError::Invalid("native process timeout must be finite and positive".into())
        })?;
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut sidecar = log_path.as_os_str().to_os_string();
    sidecar.push(".command.json");
    let mut command_json = serde_json::to_vec(command)?;
    command_json.push(b'\n');
    fs::write(sidecar, command_json)?;

    let started = Instant::now();
    let deadline = started
        .checked_add(timeout)
        .ok_or_else(|| ClusterError::Invalid("native process deadline overflow".into()))?;
    if cancel.load(Ordering::Acquire) {
        return Err(ClusterError::Runtime("native process cancelled".into()));
    }
    let mut process = Command::new(program);
    process
        .args(arguments)
        .current_dir(cwd)
        .env_clear()
        .envs(environment);
    let execute_error = |error: io::Error| {
        ClusterError::Runtime(format!(
            "cannot execute native process; log={}: {error}",
            log_path.display()
        ))
    };
    let mut child = match stdout_path {
        Some(path) => File::create(path).and_then(|stdout| {
            LocalOwnedChild::launch_with_output(process, stdout, File::create(log_path)?)
        }),
        None => LocalOwnedChild::launch_to_log(process, log_path),
    }
    .map_err(execute_error)?;
    let result = child
        .wait_before(deadline, cancel)
        .map_err(execute_error)
        .and_then(|status| match status {
            Some(status) if status.success() => Ok(()),
            Some(status) => {
                let code = status.code().unwrap_or_else(|| {
                    #[cfg(unix)]
                    {
                        use std::os::unix::process::ExitStatusExt;
                        return -status.signal().unwrap_or(1);
                    }
                    #[cfg(not(unix))]
                    -1
                });
                Err(ClusterError::Runtime(format!(
                    "native process failed rc={code}; log={}",
                    log_path.display()
                )))
            }
            None => Err(ClusterError::Runtime(format!(
                "native process timed out after {timeout_seconds}s; log={}",
                log_path.display()
            ))),
        });
    match result {
        Ok(()) => {
            child.release_after_exit();
            Ok(started.elapsed().as_secs_f64())
        }
        Err(error) => {
            // Keep a reaper for the group if its leader does not exit after
            // SIGKILL, for example while blocked in uninterruptible I/O.
            let (done, finished) = std::sync::mpsc::sync_channel(1);
            let reaper = thread::Builder::new()
                .name("beam-build-reaper".into())
                .spawn(move || {
                    drop(child);
                    let _ = done.send(());
                });
            if reaper.is_ok() {
                let _ = finished.recv_timeout(Duration::from_secs(7));
            }
            Err(error)
        }
    }
}

/// Spawn and supervise every local rank in one coarse Rust runtime call.
/// The working directory, rank variables, argv suffix, and log layout match
/// the public Python launcher contract.
pub fn run_local_search_ranks(request: LocalRanksRequest, cancel: &AtomicBool) -> Result<f64> {
    if request.command.is_empty()
        || request.world_size == 0
        || !request.timeout.is_finite()
        || request.timeout <= 0.0
    {
        return Err(ClusterError::Invalid(
            "invalid local rank launch geometry or timeout".into(),
        ));
    }
    let world_size = usize::try_from(request.world_size)
        .map_err(|_| ClusterError::Invalid("local world size does not fit host".into()))?;
    let started = Instant::now();
    let session_root = request.worker_logs.join("native");
    fs::create_dir_all(&session_root)?;
    let root = session_root.join("attempt_0");
    fs::create_dir(&root)?;
    if let Some(parent) = request.log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&request.log_path, "single-host direct native ranks\n")?;

    static NEXT_LOCAL_RUN: AtomicU64 = AtomicU64::new(0);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let run_id = format!(
        "native-local-{}-{timestamp}-{}",
        std::process::id(),
        NEXT_LOCAL_RUN.fetch_add(1, Ordering::Relaxed)
    );
    let mut children = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let directory = root.join(rank.to_string());
        fs::create_dir(&directory)?;
        let mut command = request.command.clone();
        command.push(request.world_size.to_string());
        command.push(rank.to_string());
        let mut command_json = serde_json::to_vec(&command)?;
        command_json.push(b'\n');
        fs::write(directory.join("command.json"), command_json)?;
        let stdout = File::create(directory.join("stdout.log"))?;
        let stderr = File::create(directory.join("stderr.log"))?;
        let mut environment = request.environment.clone();
        environment.insert("WORLD_SIZE".into(), request.world_size.to_string());
        environment.insert("RANK".into(), rank.to_string());
        environment.insert("LOCAL_RANK".into(), rank.to_string());
        environment.insert("OMP_NUM_THREADS".into(), "1".into());
        environment.insert("BEAM_NCCL_RUN_ID".into(), run_id.clone());

        let mut child_command = Command::new(&request.command[0]);
        child_command
            .args(&command[1..])
            .current_dir(&request.cwd)
            .env_clear()
            .envs(&environment)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            child_command.process_group(0);
        }
        // The spawning thread supervises these ranks until the request ends.
        #[cfg(target_os = "linux")]
        beam_native_sys::terminate_child_on_parent_exit(&mut child_command);
        children.push(LocalOwnedChild::new(child_command.spawn()?));
    }

    loop {
        let mut codes = Vec::with_capacity(world_size);
        let mut failed = false;
        let mut all_succeeded = true;
        for child in &mut children {
            match child.child.try_wait()? {
                Some(status) => {
                    let code = status.code().unwrap_or(-1);
                    codes.push(Some(code));
                    failed |= code != 0;
                }
                None => {
                    codes.push(None);
                    all_succeeded = false;
                }
            }
        }
        if failed {
            return Err(ClusterError::Runtime(format!(
                "native local ranks failed; exit codes={codes:?}; log={}",
                request.log_path.display()
            )));
        }
        if all_succeeded {
            return Ok(started.elapsed().as_secs_f64());
        }
        if cancel.load(Ordering::Acquire) {
            return Err(ClusterError::Runtime("native local ranks cancelled".into()));
        }
        if started.elapsed().as_secs_f64() >= request.timeout {
            return Err(ClusterError::Runtime(format!(
                "native local ranks timed out after {}s; log={}",
                request.timeout,
                request.log_path.display()
            )));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

pub struct Request {
    pub command: Vec<String>,
    /// Verified executable supplied by the prepared-launch ABI.
    pub executable: Option<PathBuf>,
    pub shared_dir: PathBuf,
    pub run_id: Option<String>,
    pub timeout: f64,
    pub environment: BTreeMap<String, String>,
}

#[cfg(target_os = "linux")]
pub(crate) fn resolve_scheduler_path(base: &Path, path: &Path) -> io::Result<PathBuf> {
    use std::path::Component;

    let absolute = base.join(path);
    if let Ok(canonical) = absolute.canonicalize() {
        return Ok(canonical);
    }

    // Inputs and the shared root can be missing. Resolve symlinks and parent
    // components without requiring the remaining path to exist.
    fn resolve_into(result: &mut PathBuf, path: &Path, links_left: &mut u32) -> io::Result<()> {
        for component in path.components() {
            match component {
                Component::ParentDir => {
                    result.pop();
                }
                Component::Normal(name) => {
                    result.push(name);
                    if let Ok(target) = fs::read_link(&*result) {
                        if *links_left == 0 {
                            return Err(io::Error::other("too many scheduler input symlinks"));
                        }
                        *links_left -= 1;
                        result.pop();
                        resolve_into(result, &target, links_left)?;
                    }
                }
                other => result.push(other.as_os_str()),
            }
        }
        Ok(())
    }

    let mut result = PathBuf::new();
    let mut links_left = 40;
    resolve_into(&mut result, &absolute, &mut links_left)?;
    Ok(result)
}

#[cfg(target_os = "linux")]
fn prepare_caller_paths(request: &mut Request, caller_dir: &Path) -> Result<()> {
    use rustix::fs::{access, Access};
    use std::{env, ffi::OsString};

    for (key, default) in [
        ("BEAM_PUZZLE_INFO_JSON", Some("data/puzzle_info.json")),
        ("BEAM_TEST_CSV", Some("data/test.csv")),
        ("BEAM_WEIGHT_DIR", Some("stream1_weights")),
        ("BEAM_GENERATOR_PATH", None),
        ("BEAM_BLEND_DIR", None),
        ("BEAM_START_STATE_FILE", None),
        ("BEAM_TARGET_STATE_FILE", None),
    ] {
        let input = request.environment.get(key).map(String::as_str).or(default);
        if let Some(input) = input.filter(|input| !input.is_empty()) {
            let resolved = resolve_scheduler_path(caller_dir, Path::new(input))?;
            let resolved = resolved.to_str().ok_or_else(|| {
                ClusterError::Invalid(format!("resolved {key} path is not valid UTF-8"))
            })?;
            request.environment.insert(key.into(), resolved.into());
        }
    }

    let executable = |relative: &Path| {
        let candidate = caller_dir.join(relative);
        if access(&candidate, Access::EXEC_OK).is_ok() && !candidate.is_dir() {
            candidate.canonicalize().ok()
        } else {
            None
        }
    };
    let program = &request.command[0];
    request.executable = if program.contains('/') {
        executable(Path::new(program))
    } else {
        let path = request
            .environment
            .get("PATH")
            .map(|path| OsString::from(path.as_str()))
            .or_else(|| env::var_os("PATH"))
            .unwrap_or_else(|| OsString::from("/bin:/usr/bin"));
        if path.is_empty() {
            None
        } else {
            env::split_paths(&path).find_map(|entry| executable(&entry.join(program)))
        }
    };
    Ok(())
}

fn valid_run_id(id: &str) -> bool {
    let mut bytes = id.bytes();
    id.len() <= 128
        && id != "none"
        && bytes.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && bytes.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

struct OwnedChild(Child);

impl OwnedChild {
    #[cfg(target_os = "linux")]
    fn exit_code(&mut self) -> io::Result<Option<i32>> {
        use rustix::process::{waitid, Pid, WaitId, WaitIdOptions};

        // Keep the leader PID reserved until its group has been cleaned up.
        let pid = Pid::from_child(&self.0);
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        let status = rustix::io::retry_on_intr(|| waitid(WaitId::Pid(pid), options))?;
        Ok(status.map(|status| {
            status
                .exit_status()
                .unwrap_or_else(|| -status.terminating_signal().unwrap_or(0))
        }))
    }

    #[cfg(not(target_os = "linux"))]
    fn exit_code(&mut self) -> io::Result<Option<i32>> {
        Ok(self.0.try_wait()?.map(|status| {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                status
                    .code()
                    .unwrap_or_else(|| -status.signal().unwrap_or(0))
            }
            #[cfg(not(unix))]
            status.code().unwrap_or(-1)
        }))
    }
}

impl Drop for OwnedChild {
    #[cfg(target_os = "linux")]
    fn drop(&mut self) {
        let mut status = self.exit_code();
        if status.is_err() {
            return;
        }
        let pid = self.0.id();
        let _ = beam_native_sys::terminate_process_group(pid);
        let began = Instant::now();
        while matches!(status, Ok(None)) && began.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
            status = self.exit_code();
        }
        if status.is_ok() {
            // Even a terminal leader can still have live descendants.
            let _ = beam_native_sys::kill_process_group(pid);
            let _ = self.0.wait();
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(None)) {
            return;
        }
        #[cfg(unix)]
        let _ = beam_native_sys::terminate_process(self.0.id());
        #[cfg(not(unix))]
        let _ = self.0.kill();
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(2) {
            if !matches!(self.0.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Own a single scheduler-assigned native child until it exits or is cancelled.
pub fn run(request: Request, cancel: &AtomicBool) -> Result<PathBuf> {
    run_rank(request, cancel, None, None)
}

/// Resolve launch paths in the scheduler caller's directory before entering its rank directory.
#[cfg(target_os = "linux")]
pub fn run_from_cwd(request: Request, caller_dir: &Path, cancel: &AtomicBool) -> Result<PathBuf> {
    run_rank(request, cancel, Some(caller_dir), None)
}

/// Supervise one rank of a common, prepared permutation job.
#[cfg(target_os = "linux")]
pub fn run_job_from_cwd(
    request: Request,
    job: &Path,
    caller_dir: &Path,
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    run_rank(request, cancel, Some(caller_dir), Some(job))
}

fn scheduler_attempt(
    request: &Request,
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] caller_dir: Option<&Path>,
) -> Result<(String, PathBuf)> {
    #[cfg(target_os = "linux")]
    let resolved_dir;
    let shared_dir = match caller_dir {
        #[cfg(target_os = "linux")]
        Some(caller_dir) => {
            resolved_dir = resolve_scheduler_path(caller_dir, &request.shared_dir)?;
            &resolved_dir
        }
        _ => &request.shared_dir,
    };
    let run_id = request
        .run_id
        .clone()
        .or_else(|| {
            request
                .environment
                .get("TORCHELASTIC_RUN_ID")
                .cloned()
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            match (
                request.environment.get("SLURM_JOB_ID"),
                request.environment.get("SLURM_STEP_ID"),
            ) {
                (Some(job), Some(step)) if !job.is_empty() && !step.is_empty() => {
                    Some(format!("slurm-{job}-{step}"))
                }
                _ => None,
            }
        })
        .filter(|s| valid_run_id(s))
        .ok_or_else(|| {
            ClusterError::Invalid("supply a unique --run-id shared by all nodes".into())
        })?;
    let restart_key = if is_torchrun(&request.environment) {
        "TORCHELASTIC_RESTART_COUNT"
    } else {
        "SLURM_RESTART_COUNT"
    };
    let attempt = if request.environment.contains_key(restart_key) {
        number(&request.environment, restart_key)?
    } else {
        0
    };
    let root = shared_dir.join(&run_id).join(format!("attempt-{attempt}"));
    Ok((run_id, root))
}

fn publish_placement_failure(
    request: &Request,
    caller_dir: Option<&Path>,
    error: &ClusterError,
) -> Result<()> {
    let (world, rank) = scheduler_global_rank(&request.environment)?;
    if !(1..=MAX_WORLD_SIZE).contains(&world) || rank >= world {
        return Ok(());
    }
    let (_, root) = scheduler_attempt(request, caller_dir)?;
    fs::create_dir_all(&root)?;
    // Another process already owns this rank if the directory exists.
    fs::create_dir(root.join(format!("rank-{rank}")))?;
    publish_rank_failure(&root.join("FAILED"), rank, error)?;
    Ok(())
}

fn run_rank(
    mut request: Request,
    cancel: &AtomicBool,
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] caller_dir: Option<&Path>,
    prepared_job: Option<&Path>,
) -> Result<PathBuf> {
    let rank = match scheduler_rank(&request.environment) {
        Ok(rank) => rank,
        Err(error) => {
            // Keep the original error if the attempt or rank cannot be claimed.
            let _ = publish_placement_failure(&request, caller_dir, &error);
            return Err(error);
        }
    };
    if (prepared_job.is_none() && request.command.is_empty())
        || !request.timeout.is_finite()
        || request.timeout <= 0.0
    {
        return Err(ClusterError::Invalid(
            "a native argument vector and a positive finite timeout are required".into(),
        ));
    }
    let (run_id, root) = scheduler_attempt(&request, caller_dir)?;
    fs::create_dir_all(&root)?;
    let directory = root.join(format!("rank-{}", rank.global_rank));
    fs::create_dir(&directory)?;
    let failed = root.join("FAILED");
    let mut owned_child: Option<OwnedChild> = None;
    let result = (|| -> Result<PathBuf> {
        fs::create_dir(root.join(format!("node-{}-local-{}", rank.node_rank, rank.local_rank)))?;
        if failed.exists() {
            return Err(ClusterError::Runtime(format!(
                "a peer failed; see {}",
                failed.display()
            )));
        }
        let admission_started = Instant::now();
        #[cfg(target_os = "linux")]
        let job_sha = prepared_job
            .map(|job| {
                let checkpoint = crate::cluster_job::AdmissionCheckpoint::new(
                    &root,
                    admission_started,
                    request.timeout,
                    cancel,
                );
                crate::cluster_job::bind(
                    &caller_dir.unwrap_or(Path::new(".")).join(job),
                    &rank,
                    &mut request,
                    &checkpoint,
                )
            })
            .transpose()?;
        #[cfg(target_os = "linux")]
        if let Some(caller_dir) = caller_dir {
            prepare_caller_paths(&mut request, caller_dir)?;
        }
        for (name, value) in [
            ("RANK", rank.global_rank.to_string()),
            ("WORLD_SIZE", rank.world_size.to_string()),
            ("GROUP_RANK", rank.node_rank.to_string()),
            ("LOCAL_RANK", rank.local_rank.to_string()),
            ("LOCAL_WORLD_SIZE", rank.local_world_size.to_string()),
            (
                "BEAM_NCCL_ID_FILE",
                root.join("nccl-id.bin").to_string_lossy().into_owned(),
            ),
            ("BEAM_NCCL_RUN_ID", run_id.clone()),
            ("BEAM_CLUSTER_LAUNCH", "1".into()),
        ] {
            request.environment.insert(name.into(), value);
        }
        request
            .environment
            .entry("BEAM_HISTORY_MODE".into())
            .or_insert_with(|| "disk".into());
        request
            .environment
            .entry("BEAM_HISTORY_DIR".into())
            .or_insert_with(|| directory.join("history").to_string_lossy().into_owned());
        let executable = request.executable.as_ref().ok_or_else(|| {
            ClusterError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("cannot find native executable: {}", request.command[0]),
            ))
        })?;
        request.command[0] = executable.to_string_lossy().into_owned();
        let mut launch = serde_json::json!({"argv":request.command,"rank":rank.global_rank,"world_size":rank.world_size,
            "node":rank.node_rank,"local_rank":rank.local_rank,"local_world_size":rank.local_world_size,
            "cuda_visible_devices":request.environment.get("CUDA_VISIBLE_DEVICES")});
        #[cfg(target_os = "linux")]
        if let Some(digest) = &job_sha {
            crate::cluster_job::admit(
                &root,
                &directory,
                &rank,
                digest,
                admission_started,
                request.timeout,
                cancel,
            )?;
            launch["scheduled_job_sha256"] = digest.clone().into();
        }
        let mut manifest = File::create(directory.join("launch.json"))?;
        serde_json::to_writer_pretty(&mut manifest, &launch)?;
        writeln!(manifest)?;
        let log_path = directory.join("native.log");
        let log = File::create(&log_path)?;
        if cancel.load(Ordering::Acquire) {
            return Err(ClusterError::Runtime("native rank cancelled".into()));
        }
        let started = if prepared_job.is_some() {
            if admission_started.elapsed().as_secs_f64() >= request.timeout {
                return Err(ClusterError::Runtime(
                    "scheduled job timed out before native launch".into(),
                ));
            }
            admission_started
        } else {
            Instant::now()
        };
        let mut command = Command::new(executable);
        command
            .args(&request.command[1..])
            .env_clear()
            .envs(&request.environment)
            .current_dir(&directory)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log));
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
            beam_native_sys::terminate_child_on_parent_exit(&mut command);
        }
        owned_child = Some(OwnedChild(command.spawn()?));
        loop {
            let code = owned_child.as_mut().expect("owned child").exit_code()?;
            if cancel.load(Ordering::Acquire) {
                return Err(ClusterError::Runtime("native rank cancelled".into()));
            }
            if let Some(code) = code {
                if code == 0 {
                    return Ok(directory.clone());
                }
                return Err(ClusterError::Runtime(format!(
                    "native rank {} exited {code}; see {}",
                    rank.global_rank,
                    log_path.display()
                )));
            }
            if failed.exists() {
                return Err(ClusterError::Runtime(format!(
                    "a peer failed; see {}",
                    failed.display()
                )));
            }
            let remaining = request.timeout - started.elapsed().as_secs_f64();
            if remaining <= 0.0 {
                return Err(ClusterError::Runtime(format!(
                    "native rank {} timed out; see {}",
                    rank.global_rank,
                    log_path.display()
                )));
            }
            thread::sleep(Duration::from_secs_f64(remaining.min(0.2)));
        }
    })();
    if let Err(error) = &result {
        publish_rank_failure(&failed, rank.global_rank, error)?;
    }
    result
}

fn publish_rank_failure(path: &Path, rank: u64, error: impl std::fmt::Display) -> io::Result<()> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(mut file) => writeln!(file, "rank {rank}: {error}"),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error),
    }
}

/// Signal cancellation to peers when the caller interrupted an otherwise
/// successful run. The rank directory comes from `run` or `run_from_cwd`.
pub fn publish_cancelled_completion(directory: PathBuf) -> io::Result<()> {
    let rank = directory
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("rank-"))
        .and_then(|rank| rank.parse().ok())
        .ok_or_else(|| io::Error::other("invalid completed rank directory"))?;
    let attempt = directory
        .parent()
        .ok_or_else(|| io::Error::other("completed rank directory has no attempt parent"))?;
    publish_rank_failure(&attempt.join("FAILED"), rank, "native rank cancelled")
}
