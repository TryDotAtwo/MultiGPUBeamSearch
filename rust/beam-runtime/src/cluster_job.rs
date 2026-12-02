//! Common job agreement before a scheduler-managed CUDA child is started.
use crate::{
    artifacts::{create_json, sha256_bytes, Artifact},
    cluster::{ClusterError, Request, ScheduledRank},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, ClusterError>;

const REQUIRED_INPUT_KEYS: &[&str] = &[
    "BEAM_PUZZLE_INFO_JSON",
    "BEAM_TEST_CSV",
    "BEAM_GENERATOR_PATH",
];
const OPTIONAL_INPUT_KEYS: &[&str] = &["BEAM_START_STATE_FILE", "BEAM_TARGET_STATE_FILE"];

fn is_input(key: &str) -> bool {
    REQUIRED_INPUT_KEYS.contains(&key) || OPTIONAL_INPUT_KEYS.contains(&key)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Job {
    version: u32,
    world_size: u64,
    puzzle_id: u64,
    forward_depth: u32,
    beam_width: u64,
    runner: Artifact,
    #[serde(default)]
    environment: BTreeMap<String, String>,
    #[serde(default)]
    inputs: BTreeMap<String, Artifact>,
}

fn verify(artifact: &Artifact) -> Result<()> {
    if !artifact.path.is_absolute() {
        return Err(ClusterError::Invalid(format!(
            "scheduled job needs an absolute artifact path: {}",
            artifact.path.display()
        )));
    }
    artifact
        .verify()
        .map_err(|error| ClusterError::Runtime(format!("scheduled job artifact: {error}")))
}

pub(super) fn bind(path: &Path, rank: &ScheduledRank, request: &mut Request) -> Result<String> {
    let job: Job = serde_json::from_reader(File::open(path)?)?;
    if job.version != 1 {
        return Err(ClusterError::Invalid(format!(
            "unsupported scheduled job version {}",
            job.version
        )));
    }
    if job.world_size != rank.world_size {
        return Err(ClusterError::Invalid(format!(
            "scheduled job world size {} disagrees with scheduler world size {}",
            job.world_size, rank.world_size
        )));
    }
    if job.beam_width == 0 || job.beam_width.div_ceil(rank.world_size) > u64::from(u32::MAX) {
        return Err(ClusterError::Invalid(
            "scheduled beam must fit a positive per-rank uint32 capacity".into(),
        ));
    }
    for (key, value) in &job.environment {
        if !key.starts_with("BEAM_")
            || key.contains(['=', '\0'])
            || value.contains('\0')
            || key.starts_with("BEAM_NCCL_")
            || key.starts_with("BEAM_REPAIR_")
            || key.starts_with("BEAM_BENCHMARK_")
            || key.starts_with("BEAM_STOP_AFTER_TRACKED_")
            || is_input(key)
            || matches!(
                key.as_str(),
                "BEAM_CLUSTER_LAUNCH"
                    | "BEAM_SESSION_DIR"
                    | "BEAM_START_STATE_TEXT"
                    | "BEAM_TARGET_STATE_TEXT"
                    | "BEAM_CALIBRATION_PLAN_SESSION"
                    | "BEAM_CALIBRATION_COMPONENT_ONLY"
            )
        {
            return Err(ClusterError::Invalid(format!(
                "scheduled job cannot set environment variable {key}"
            )));
        }
    }
    for &key in REQUIRED_INPUT_KEYS {
        if !job.inputs.contains_key(key) {
            return Err(ClusterError::Invalid(format!(
                "scheduled job requires pinned input {key}"
            )));
        }
    }
    for (key, artifact) in &job.inputs {
        if !is_input(key) {
            return Err(ClusterError::Invalid(format!(
                "unsupported scheduled job input {key}"
            )));
        }
        verify(artifact)?;
    }
    verify(&job.runner)?;
    let digest = sha256_bytes(&serde_json::to_vec(&job)?);
    // The scheduler owns placement, loader and transport variables. A typed
    // job must not pick up different ambient search controls on each node.
    request
        .environment
        .retain(|key, _| !key.starts_with("BEAM_") || key.starts_with("BEAM_NCCL_"));
    request.environment.extend(job.environment);
    for (key, artifact) in job.inputs {
        let path = artifact.path.to_str().ok_or_else(|| {
            ClusterError::Invalid(format!("scheduled job input {key} is not valid UTF-8"))
        })?;
        request.environment.insert(key, path.into());
    }
    let runner = job
        .runner
        .path
        .to_str()
        .ok_or_else(|| ClusterError::Invalid("scheduled job runner path is not UTF-8".into()))?;
    request.command = vec![
        runner.into(),
        job.puzzle_id.to_string(),
        job.forward_depth.to_string(),
        job.beam_width.to_string(),
    ];
    Ok(digest)
}

fn check_wait(root: &Path, started: Instant, timeout: f64, cancel: &AtomicBool) -> Result<f64> {
    if cancel.load(Ordering::Acquire) {
        return Err(ClusterError::Runtime("native rank cancelled".into()));
    }
    let failed = root.join("FAILED");
    if failed.try_exists()? {
        return Err(ClusterError::Runtime(format!(
            "a peer failed; see {}",
            failed.display()
        )));
    }
    let remaining = timeout - started.elapsed().as_secs_f64();
    if remaining <= 0.0 {
        return Err(ClusterError::Runtime(
            "timed out waiting for scheduled job admission".into(),
        ));
    }
    Ok(remaining)
}

fn await_digest(
    path: &Path,
    root: &Path,
    started: Instant,
    timeout: f64,
    cancel: &AtomicBool,
) -> Result<String> {
    loop {
        let remaining = check_wait(root, started, timeout, cancel)?;
        match File::open(path) {
            Ok(file) => return Ok(serde_json::from_reader(file)?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                thread::sleep(Duration::from_secs_f64(remaining.min(0.02)));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn publish(path: &Path, digest: &str) -> Result<()> {
    create_json(path, &digest).map_err(|error| ClusterError::Runtime(error.to_string()))
}

pub(super) fn admit(
    root: &Path,
    directory: &Path,
    rank: &ScheduledRank,
    digest: &str,
    started: Instant,
    timeout: f64,
    cancel: &AtomicBool,
) -> Result<()> {
    check_wait(root, started, timeout, cancel)?;
    publish(&directory.join("job-sha256.json"), digest)?;
    let approved = root.join("ADMITTED.json");
    if rank.global_rank == 0 {
        for peer in 1..rank.world_size {
            let vote = root.join(format!("rank-{peer}")).join("job-sha256.json");
            if await_digest(&vote, root, started, timeout, cancel)? != digest {
                return Err(ClusterError::Runtime(format!(
                    "scheduled jobs disagree on rank {peer}"
                )));
            }
        }
        check_wait(root, started, timeout, cancel)?;
        publish(&approved, digest)?;
    } else if await_digest(&approved, root, started, timeout, cancel)? != digest {
        return Err(ClusterError::Runtime(
            "scheduled job disagrees with admission".into(),
        ));
    }
    check_wait(root, started, timeout, cancel)?;
    Ok(())
}
