//! Common job agreement before a scheduler-managed CUDA child is started.
use crate::{
    artifacts::{create_json, sha256_bytes, Artifact},
    cluster::{ClusterError, Request, ScheduledRank},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io,
    path::{Component, Path, PathBuf},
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
    weights: ModelDirectory,
    blend: Option<ModelDirectory>,
    #[serde(default)]
    environment: BTreeMap<String, String>,
    #[serde(default)]
    inputs: BTreeMap<String, Artifact>,
}

#[derive(Deserialize)]
struct EnsembleModels {
    models: Vec<EnsembleMember>,
}

#[derive(Deserialize)]
struct EnsembleMember {
    weights_dir: PathBuf,
}

fn relative_model_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn verify_ensemble(pin: &Artifact, path: &Path) -> Result<()> {
    let bytes = fs::read(path)?;
    if pin.bytes.is_some_and(|size| size != bytes.len() as u64)
        || sha256_bytes(&bytes) != pin.sha256
    {
        return Err(ClusterError::Runtime(format!(
            "scheduled model artifact changed: {}",
            path.display()
        )));
    }
    let root = path.parent().ok_or_else(|| {
        ClusterError::Invalid("scheduled ensemble manifest needs a parent directory".into())
    })?;
    let ensemble: EnsembleModels = serde_json::from_slice(&bytes)?;
    if ensemble.models.is_empty() {
        return Err(ClusterError::Invalid("scheduled ensemble has no members".into()));
    }
    for member in ensemble.models {
        // The CUDA loader also accepts absolute paths; scheduled members must
        // resolve within the model tree this job verified.
        if !relative_model_path(&member.weights_dir) || !root.join(&member.weights_dir).is_dir() {
            return Err(ClusterError::Invalid(format!(
                "scheduled ensemble member must be a directory inside its pinned blend: {}",
                member.weights_dir.display()
            )));
        }
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ModelDirectory {
    directory: PathBuf,
    files: Vec<Artifact>,
}

impl ModelDirectory {
    fn prepare(&mut self) -> Result<PathBuf> {
        if !self.directory.is_absolute() || self.files.is_empty() {
            return Err(ClusterError::Invalid(
                "scheduled model needs an absolute directory and a nonempty file list".into(),
            ));
        }
        self.files.sort_by(|a, b| a.path.cmp(&b.path));
        for file in &self.files {
            if !relative_model_path(&file.path) {
                return Err(ClusterError::Invalid(format!(
                    "scheduled model file needs a relative path inside its directory: {}",
                    file.path.display()
                )));
            }
        }
        if self.files.windows(2).any(|pair| pair[0].path == pair[1].path) {
            return Err(ClusterError::Invalid(
                "scheduled model has duplicate file paths".into(),
            ));
        }
        Ok(self.directory.canonicalize()?)
    }

    fn require_subtree(&self, relative: &Path, nested: &Self) -> Result<()> {
        let outer = self.files.iter().filter_map(|file| {
            let path = file.path.strip_prefix(relative).ok()?;
            Some((path, file.sha256.as_str(), file.bytes))
        });
        let inner = nested
            .files
            .iter()
            .map(|file| (file.path.as_path(), file.sha256.as_str(), file.bytes));
        if !outer.eq(inner) {
            return Err(ClusterError::Invalid(
                "overlapping scheduled model pins disagree".into(),
            ));
        }
        Ok(())
    }

    fn verify(
        &self,
        root: &Path,
        ensemble: Option<&Path>,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        let mut remaining: BTreeMap<_, _> = self
            .files
            .iter()
            .map(|file| (file.path.as_path(), file))
            .collect();
        let mut directories = vec![PathBuf::new()];
        while let Some(directory) = directories.pop() {
            check()?;
            for entry in fs::read_dir(root.join(&directory))? {
                check()?;
                let entry = entry?;
                let relative = directory.join(entry.file_name());
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    directories.push(relative);
                } else if kind.is_file() {
                    let pin = remaining.remove(relative.as_path()).ok_or_else(|| {
                        ClusterError::Invalid(format!(
                            "unlisted scheduled model file: {}",
                            relative.display()
                        ))
                    })?;
                    if ensemble == Some(relative.as_path()) {
                        verify_ensemble(pin, &entry.path())?;
                    } else {
                        pin.verify_at(&entry.path()).map_err(|error| {
                            ClusterError::Runtime(format!("scheduled model artifact: {error}"))
                        })?;
                    }
                } else {
                    return Err(ClusterError::Invalid(format!(
                        "scheduled model entry is not a regular file or directory: {}",
                        relative.display()
                    )));
                }
            }
        }
        if let Some((path, _)) = remaining.first_key_value() {
            return Err(ClusterError::Invalid(format!(
                "missing scheduled model file: {}",
                path.display()
            )));
        }
        Ok(())
    }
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

pub(super) fn bind(
    path: &Path,
    rank: &ScheduledRank,
    request: &mut Request,
    check: impl Fn() -> Result<()>,
) -> Result<String> {
    let mut job: Job = serde_json::from_reader(File::open(path)?)?;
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
            || (key == "BEAM_STREAM1_MODE" && value != "model")
            || is_input(key)
            || matches!(
                key.as_str(),
                "BEAM_CLUSTER_LAUNCH"
                    | "BEAM_SESSION_DIR"
                    | "BEAM_WEIGHT_DIR"
                    | "BEAM_BLEND_DIR"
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
        check()?;
        verify(artifact)?;
    }
    let weights = job.weights.prepare()?;
    let blend = job.blend.as_mut().map(ModelDirectory::prepare).transpose()?;
    if let (Some(model), Some(path)) = (&job.blend, &blend) {
        let ensemble = Path::new("ensemble.json");
        if let Ok(nested) = weights.strip_prefix(path) {
            model.require_subtree(nested, &job.weights)?;
            model.verify(path, Some(ensemble), &check)?;
        } else if let Ok(nested) = path.strip_prefix(&weights) {
            job.weights.require_subtree(nested, model)?;
            job.weights
                .verify(&weights, Some(&nested.join(ensemble)), &check)?;
        } else {
            job.weights.verify(&weights, None, &check)?;
            model.verify(path, Some(ensemble), &check)?;
        }
    } else {
        job.weights.verify(&weights, None, &check)?;
    }
    check()?;
    verify(&job.runner)?;
    let digest = sha256_bytes(&serde_json::to_vec(&job)?);
    // The scheduler owns placement, loader and transport variables. A typed
    // job must not pick up different ambient search controls on each node.
    request
        .environment
        .retain(|key, _| !key.starts_with("BEAM_") || key.starts_with("BEAM_NCCL_"));
    request.environment.extend(job.environment);
    for (key, path) in [("BEAM_WEIGHT_DIR", Some(weights)), ("BEAM_BLEND_DIR", blend)] {
        if let Some(path) = path {
            let resolved = path.to_str().ok_or_else(|| {
                ClusterError::Invalid(format!("scheduled model path for {key} is not valid UTF-8"))
            })?;
            request.environment.insert(key.into(), resolved.into());
        }
    }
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

pub(super) fn check_wait(
    root: &Path,
    started: Instant,
    timeout: f64,
    cancel: &AtomicBool,
) -> Result<f64> {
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
