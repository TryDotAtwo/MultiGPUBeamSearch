//! Common job agreement before a scheduler-managed CUDA child is started.
use crate::{
    artifacts::{create_json, hash_file_checked, sha256_bytes, Artifact},
    cluster::{resolve_scheduler_path, ClusterError, Request, ScheduledRank, MAX_WORLD_SIZE},
};
use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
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
#[serde(deny_unknown_fields, bound(deserialize = "A: Deserialize<'de>, M: Deserialize<'de>"))]
struct Job<A, M> {
    version: u32,
    world_size: u64,
    puzzle_id: u64,
    forward_depth: u32,
    beam_width: u64,
    runner: A,
    weights: M,
    blend: Option<M>,
    #[serde(default)]
    environment: BTreeMap<String, String>,
    #[serde(default)]
    inputs: BTreeMap<String, A>,
}

impl<A, M> Job<A, M> {
    fn validate(&self) -> Result<()> {
        if self.version != 1 {
            return Err(ClusterError::Invalid(format!(
                "unsupported scheduled job version {}",
                self.version
            )));
        }
        if !(1..=MAX_WORLD_SIZE).contains(&self.world_size) {
            return Err(ClusterError::Invalid(
                "invalid scheduled job world size".into(),
            ));
        }
        if self.beam_width == 0 || self.beam_width.div_ceil(self.world_size) > u64::from(u32::MAX) {
            return Err(ClusterError::Invalid(
                "scheduled beam must fit a positive per-rank uint32 capacity".into(),
            ));
        }
        for (key, value) in &self.environment {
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
            if !self.inputs.contains_key(key) {
                return Err(ClusterError::Invalid(format!(
                    "scheduled job requires pinned input {key}"
                )));
            }
        }
        for key in self.inputs.keys() {
            if !is_input(key) {
                return Err(ClusterError::Invalid(format!(
                    "unsupported scheduled job input {key}"
                )));
            }
        }
        Ok(())
    }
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

fn verify_ensemble(
    pin: &Artifact,
    path: &Path,
    read_check: &impl Fn() -> Result<()>,
) -> Result<()> {
    let mut bytes = Vec::new();
    let (size, hash) = hash_file_checked(
        path,
        read_check,
        |error| match error {
            crate::Error::Io(error) => ClusterError::Io(error),
            error => ClusterError::Runtime(error.to_string()),
        },
        |chunk| bytes.extend_from_slice(chunk),
    )?;
    if pin.bytes.is_some_and(|expected| expected != size) || hash != pin.sha256 {
        return Err(ClusterError::Runtime(format!(
            "scheduled model artifact changed: {}",
            path.display()
        )));
    }
    validate_ensemble(&bytes, path)
}

fn validate_ensemble(bytes: &[u8], path: &Path) -> Result<()> {
    let root = path.parent().ok_or_else(|| {
        ClusterError::Invalid("scheduled ensemble manifest needs a parent directory".into())
    })?;
    let ensemble: EnsembleModels = serde_json::from_slice(bytes)?;
    if ensemble.models.is_empty() {
        return Err(ClusterError::Invalid(
            "scheduled ensemble has no members".into(),
        ));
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
        read_check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        let mut remaining: BTreeMap<_, _> = self
            .files
            .iter()
            .map(|file| (file.path.as_path(), file))
            .collect();
        walk_model(root, check, |relative, path| {
            let pin = remaining.remove(relative.as_path()).ok_or_else(|| {
                ClusterError::Invalid(format!(
                    "unlisted scheduled model file: {}",
                    relative.display()
                ))
            })?;
            if ensemble == Some(relative.as_path()) {
                verify_ensemble(pin, &path, read_check)
            } else {
                pin.verify_at_checked(&path, read_check, |error| {
                    ClusterError::Runtime(format!("scheduled model artifact: {error}"))
                })
            }
        })?;
        if let Some((path, _)) = remaining.first_key_value() {
            return Err(ClusterError::Invalid(format!(
                "missing scheduled model file: {}",
                path.display()
            )));
        }
        Ok(())
    }
}

fn walk_model(
    root: &Path,
    check: &impl Fn() -> Result<()>,
    mut visit: impl FnMut(PathBuf, PathBuf) -> Result<()>,
) -> Result<()> {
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
                visit(relative, entry.path())?;
            } else {
                return Err(ClusterError::Invalid(format!(
                    "scheduled model entry is not a regular file or directory: {}",
                    relative.display()
                )));
            }
        }
    }
    Ok(())
}

fn capture(path: PathBuf) -> Result<Artifact> {
    if !fs::metadata(&path)?.is_file() {
        return Err(ClusterError::Invalid(format!(
            "scheduled artifact is not a regular file: {}",
            path.display()
        )));
    }
    Artifact::capture(path)
        .map_err(|error| ClusterError::Runtime(format!("scheduled job artifact: {error}")))
}

fn capture_model(root: &Path, ensemble: Option<&Path>) -> Result<ModelDirectory> {
    let mut files = Vec::new();
    let mut found_ensemble = false;
    walk_model(
        root,
        &|| Ok(()),
        |relative, path| {
            let artifact = if ensemble == Some(relative.as_path()) {
                let bytes = fs::read(&path)?;
                validate_ensemble(&bytes, &path)?;
                found_ensemble = true;
                Artifact {
                    path: relative,
                    sha256: sha256_bytes(&bytes),
                    bytes: Some(bytes.len() as u64),
                }
            } else {
                Artifact {
                    path: relative,
                    ..capture(path)?
                }
            };
            files.push(artifact);
            Ok(())
        },
    )?;
    if let Some(path) = ensemble.filter(|_| !found_ensemble) {
        return Err(ClusterError::Invalid(format!(
            "missing scheduled ensemble manifest: {}",
            root.join(path).display()
        )));
    }
    model_with_files(root, files)
}

fn model_with_files(root: &Path, mut files: Vec<Artifact>) -> Result<ModelDirectory> {
    if files.is_empty() {
        return Err(ClusterError::Invalid(format!(
            "scheduled model directory has no files: {}",
            root.display()
        )));
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(ModelDirectory {
        directory: root.to_path_buf(),
        files,
    })
}

fn capture_subtree(outer: &ModelDirectory, root: &Path, prefix: &Path) -> Result<ModelDirectory> {
    let files = outer
        .files
        .iter()
        .filter_map(|artifact| {
            let path = artifact.path.strip_prefix(prefix).ok()?.to_path_buf();
            Some(Artifact {
                path,
                ..artifact.clone()
            })
        })
        .collect();
    model_with_files(root, files)
}

fn capture_models(
    weights: &Path,
    blend: Option<&Path>,
) -> Result<(ModelDirectory, Option<ModelDirectory>)> {
    let Some(blend) = blend else {
        return Ok((capture_model(weights, None)?, None));
    };
    let ensemble = Path::new("ensemble.json");
    if let Ok(prefix) = weights.strip_prefix(blend) {
        let model = capture_model(blend, Some(ensemble))?;
        Ok((capture_subtree(&model, weights, prefix)?, Some(model)))
    } else if let Ok(prefix) = blend.strip_prefix(weights) {
        let model = capture_model(weights, Some(&prefix.join(ensemble)))?;
        let nested = capture_subtree(&model, blend, prefix)?;
        Ok((model, Some(nested)))
    } else {
        Ok((
            capture_model(weights, None)?,
            Some(capture_model(blend, Some(ensemble))?),
        ))
    }
}

fn open_job(path: &Path) -> Result<File> {
    use rustix::fs::{open, Mode, OFlags};

    // A FIFO supplied in place of a job must not stop the worker from
    // observing the peer failure marker or its cancellation flag.
    let handle = open(
        path,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(io::Error::from)?;
    let file = File::from(handle);
    if !file.metadata()?.is_file() {
        return Err(ClusterError::Invalid(format!(
            "scheduled job must be a regular file: {}",
            path.display()
        )));
    }
    Ok(file)
}

/// Bind staged artifacts and publish a new version-1 scheduler job.
pub fn prepare(spec: &Path, output: &Path, caller_dir: &Path) -> Result<()> {
    use rustix::fs::{access, Access};

    let spec = caller_dir.join(spec).canonicalize()?;
    let spec_dir = spec.parent().ok_or_else(|| {
        ClusterError::Invalid("scheduled job spec needs a parent directory".into())
    })?;
    let source: Job<PathBuf, PathBuf> = serde_json::from_reader(open_job(&spec)?)?;
    source.validate()?;
    let output = resolve_scheduler_path(caller_dir, output)?;
    let weights = spec_dir.join(source.weights).canonicalize()?;
    let blend = source
        .blend
        .map(|path| spec_dir.join(path).canonicalize())
        .transpose()?;
    if output.starts_with(&weights)
        || blend.as_ref().is_some_and(|path| output.starts_with(path))
    {
        return Err(ClusterError::Invalid(
            "scheduled job output must be outside the model directories".into(),
        ));
    }
    if output.try_exists()? {
        return Err(ClusterError::Invalid(format!(
            "scheduled job output already exists: {}",
            output.display()
        )));
    }
    let runner = spec_dir.join(source.runner).canonicalize()?;
    access(&runner, Access::EXEC_OK).map_err(io::Error::from)?;
    let runner = capture(runner)?;
    let inputs = source
        .inputs
        .into_iter()
        .map(|(key, path)| Ok((key, capture(spec_dir.join(path).canonicalize()?)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let (weights, blend) = capture_models(&weights, blend.as_deref())?;
    let job = Job {
        version: source.version,
        world_size: source.world_size,
        puzzle_id: source.puzzle_id,
        forward_depth: source.forward_depth,
        beam_width: source.beam_width,
        runner,
        weights,
        blend,
        environment: source.environment,
        inputs,
    };
    create_json(&output, &job)
        .map_err(|error| ClusterError::Runtime(format!("write scheduled job: {error}")))
}

fn verify(artifact: &Artifact, read_check: &impl Fn() -> Result<()>) -> Result<()> {
    if !artifact.path.is_absolute() {
        return Err(ClusterError::Invalid(format!(
            "scheduled job needs an absolute artifact path: {}",
            artifact.path.display()
        )));
    }
    artifact.verify_at_checked(&artifact.path, read_check, |error| {
        ClusterError::Runtime(format!("scheduled job artifact: {error}"))
    })
}

pub(super) fn bind(
    path: &Path,
    rank: &ScheduledRank,
    request: &mut Request,
    admission: &AdmissionCheckpoint<'_>,
) -> Result<String> {
    let check = || admission.check();
    let read_check = || admission.check_during_read();
    check()?;
    let mut job: Job<Artifact, ModelDirectory> = serde_json::from_reader(open_job(path)?)?;
    job.validate()?;
    if job.world_size != rank.world_size {
        return Err(ClusterError::Invalid(format!(
            "scheduled job world size {} disagrees with scheduler world size {}",
            job.world_size, rank.world_size
        )));
    }
    for artifact in job.inputs.values() {
        check()?;
        verify(artifact, &read_check)?;
    }
    let weights = job.weights.prepare()?;
    let blend = job.blend.as_mut().map(ModelDirectory::prepare).transpose()?;
    if let (Some(model), Some(path)) = (&job.blend, &blend) {
        let ensemble = Path::new("ensemble.json");
        if let Ok(nested) = weights.strip_prefix(path) {
            model.require_subtree(nested, &job.weights)?;
            model.verify(path, Some(ensemble), &check, &read_check)?;
        } else if let Ok(nested) = path.strip_prefix(&weights) {
            job.weights.require_subtree(nested, model)?;
            job.weights.verify(
                &weights,
                Some(&nested.join(ensemble)),
                &check,
                &read_check,
            )?;
        } else {
            job.weights.verify(&weights, None, &check, &read_check)?;
            model.verify(path, Some(ensemble), &check, &read_check)?;
        }
    } else {
        job.weights.verify(&weights, None, &check, &read_check)?;
    }
    check()?;
    verify(&job.runner, &read_check)?;
    check()?;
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

pub(super) struct AdmissionCheckpoint<'a> {
    root: &'a Path,
    started: Instant,
    timeout: f64,
    cancel: &'a AtomicBool,
    last_peer_check: Cell<Instant>,
}

impl<'a> AdmissionCheckpoint<'a> {
    pub(super) fn new(
        root: &'a Path,
        started: Instant,
        timeout: f64,
        cancel: &'a AtomicBool,
    ) -> Self {
        Self {
            root,
            started,
            timeout,
            cancel,
            last_peer_check: Cell::new(started),
        }
    }

    fn check(&self) -> Result<()> {
        self.last_peer_check.set(Instant::now());
        check_wait(self.root, self.started, self.timeout, self.cancel).map(|_| ())
    }

    fn check_during_read(&self) -> Result<()> {
        // Inspect FAILED on the same cadence as admission waits. Local
        // cancellation and deadline can interrupt the next block immediately.
        let now = Instant::now();
        if self.cancel.load(Ordering::Acquire)
            || now.duration_since(self.started).as_secs_f64() >= self.timeout
            || now.duration_since(self.last_peer_check.get()) >= Duration::from_millis(20)
        {
            self.check()?;
        }
        Ok(())
    }
}

fn check_wait(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduled_weight_verification_can_cancel_between_reads() {
        struct TestDirectory(PathBuf);

        impl Drop for TestDirectory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let root = std::env::temp_dir().join(format!(
            "beam-scheduled-weight-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let directory = TestDirectory(root);
        let relative = Path::new("weight.fp16");
        let path = directory.0.join(relative);
        fs::write(&path, vec![42_u8; 256 << 10]).unwrap();
        let mut pin = Artifact::capture(path).unwrap();
        pin.path = relative.to_path_buf();
        let model = ModelDirectory {
            directory: directory.0.clone(),
            files: vec![pin],
        };

        let cancelled = AtomicBool::new(false);
        let checkpoint = AdmissionCheckpoint::new(&directory.0, Instant::now(), 60.0, &cancelled);
        let read_checks = Cell::new(0);
        let error = model
            .verify(
                &directory.0,
                None,
                &|| checkpoint.check(),
                &|| {
                    read_checks.set(read_checks.get() + 1);
                    if read_checks.get() == 2 {
                        // The first chunk was hashed. A second check occurs
                        // inside this file before any more bytes are read.
                        cancelled.store(true, Ordering::Release);
                    }
                    checkpoint.check_during_read()
                },
            )
            .unwrap_err();
        assert!(matches!(
            error,
            ClusterError::Runtime(ref message) if message == "native rank cancelled"
        ));
        assert_eq!(read_checks.get(), 2);

        cancelled.store(false, Ordering::Release);
        model
            .verify(
                &directory.0,
                None,
                &|| checkpoint.check(),
                &|| checkpoint.check_during_read(),
            )
            .unwrap();
    }
}
