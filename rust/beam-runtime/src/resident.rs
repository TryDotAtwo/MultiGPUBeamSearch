use crate::{
    atomic_json_checked,
    resident_image::{ImageDigests, EXPECTED_IMAGE_ENV},
    Error, Receipt, Request, Result,
};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(target_os = "linux")]
const OWNER_PID_ENV: &str = "BEAM_RESIDENT_OWNER_PID";

/// Watch the process that owns this resident worker, even during a native call.
#[cfg(target_os = "linux")]
pub fn watch_resident_owner() -> Result<()> {
    use rustix::{
        event::{poll, PollFd, PollFlags},
        io::{retry_on_intr, Errno},
        process::{getpid, getppid, kill_process, pidfd_open, Pid, PidfdFlags, Signal},
    };
    use std::{env, io};

    let value = match env::var(OWNER_PID_ENV) {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => return Ok(()),
        Err(error) => return Err(Error::Message(format!("invalid {OWNER_PID_ENV}: {error}"))),
    };
    let owner = value
        .parse::<i32>()
        .ok()
        .and_then(Pid::from_raw)
        .ok_or_else(|| Error::Message(format!("invalid {OWNER_PID_ENV}")))?;
    let owner_is_parent = move || getppid() == Some(owner);
    let missing_owner = || Error::Message("resident worker lost its process owner".into());
    if !owner_is_parent() {
        return Err(missing_owner());
    }
    let descriptor = match pidfd_open(owner, PidfdFlags::empty()) {
        Ok(fd) => Some(fd),
        // Older kernels and sandboxed containers can lack pidfd_open.
        Err(Errno::NOSYS | Errno::PERM | Errno::ACCESS) => None,
        Err(error) => return Err(io::Error::from(error).into()),
    };
    // Check the relationship again after acquiring the process descriptor.
    if !owner_is_parent() {
        return Err(missing_owner());
    }
    thread::Builder::new()
        .name("resident-owner".into())
        .spawn(move || {
            if let Some(fd) = descriptor {
                let mut events = [PollFd::new(&fd, PollFlags::IN)];
                // A pidfd signals process exit, independently of the request
                // thread that spawned this worker. A broken watch fails closed.
                let _ = retry_on_intr(|| poll(&mut events, None));
            } else {
                while owner_is_parent() {
                    thread::sleep(Duration::from_millis(25));
                }
            }
            // Only signal this rank. Native teardown may be stuck in CUDA/NCCL.
            let _ = kill_process(getpid(), Signal::KILL);
            std::process::abort();
        })?;
    Ok(())
}

fn observe_exit(child: &mut Child) -> std::io::Result<Option<i32>> {
    #[cfg(target_os = "linux")]
    {
        use rustix::process::{waitid, Pid, WaitId, WaitIdOptions};

        // The unreaped leader keeps its PID reserved until close signals its group.
        let pid = Pid::from_child(child);
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        let status = rustix::io::retry_on_intr(|| waitid(WaitId::Pid(pid), options))?;
        Ok(status.map(|status| status.exit_status().unwrap_or(-1)))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(child.try_wait()?.map(|status| status.code().unwrap_or(-1)))
    }
}

/// Owns only processes it launched. No shell, global process search, serialized
/// device pointers, or access to another session's process group.
pub struct ResidentWorkers {
    directory: PathBuf,
    children: Vec<Child>,
    sequence: u64,
    closed: bool,
    owner_pid: u32,
    cancel: Arc<AtomicBool>,
    parent_cancel: Option<Arc<AtomicBool>>,
    expected_image: Option<ImageDigests>,
    rank_images: Vec<Receipt>,
}
impl ResidentWorkers {
    pub fn launch(
        command: &[String],
        world: u32,
        directory: &Path,
        cwd: &Path,
        env: &BTreeMap<String, String>,
    ) -> Result<Self> {
        Self::launch_for_search(command, world, directory, cwd, env, None)
    }

    pub(crate) fn launch_for_search(
        command: &[String],
        world: u32,
        directory: &Path,
        cwd: &Path,
        env: &BTreeMap<String, String>,
        expected_image: Option<ImageDigests>,
    ) -> Result<Self> {
        if command.is_empty() || world == 0 || world > 65535 {
            return Err(Error::Message("invalid resident command/world".into()));
        }
        let cwd = cwd.canonicalize()?;
        let directory = if directory.is_absolute() {
            directory.to_owned()
        } else {
            std::env::current_dir()?.join(directory)
        };
        if let Some(parent) = directory.parent() {
            fs::create_dir_all(parent)?;
        }
        let image_env = expected_image
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        fs::create_dir(&directory)?;
        let mut group = Self {
            directory,
            children: Vec::new(),
            sequence: 0,
            closed: false,
            owner_pid: std::process::id(),
            cancel: Arc::new(AtomicBool::new(false)),
            parent_cancel: None,
            expected_image,
            rank_images: Vec::new(),
        };
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| Error::Message(e.to_string()))?
            .as_nanos();
        let rendezvous = format!("resident-{}-{nonce}", group.owner_pid);
        for rank in 0..world {
            let log = File::create(group.directory.join(format!("bootstrap-{rank}.log")))?;
            let mut child = Command::new(&command[0]);
            child
                .args(&command[1..])
                .current_dir(&cwd)
                .env_clear()
                .envs(env)
                .env_remove(EXPECTED_IMAGE_ENV)
                .env("BEAM_SESSION_DIR", &group.directory)
                .env("WORLD_SIZE", world.to_string())
                .env("RANK", rank.to_string())
                .env("LOCAL_RANK", rank.to_string())
                .env("LOCAL_WORLD_SIZE", world.to_string())
                .env("BEAM_NCCL_RUN_ID", &rendezvous)
                .stdin(Stdio::null())
                .stdout(log.try_clone()?)
                .stderr(log);
            #[cfg(target_os = "linux")]
            child.env(OWNER_PID_ENV, group.owner_pid.to_string());
            if let Some(expected) = image_env.as_ref() {
                child.env(EXPECTED_IMAGE_ENV, expected);
            }
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                child.process_group(0);
            }
            group.children.push(child.spawn()?);
        }
        Ok(group)
    }
    fn check_owner(&self) -> Result<()> {
        if self.owner_pid != std::process::id() {
            Err(Error::Message(
                "native session cannot be shared across processes".into(),
            ))
        } else {
            Ok(())
        }
    }
    pub fn pids(&self) -> Vec<u32> {
        self.children.iter().map(Child::id).collect()
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub(crate) fn expected_image(&self) -> Option<&ImageDigests> {
        self.expected_image.as_ref()
    }
    pub(crate) fn rank_images(&self) -> &[Receipt] {
        &self.rank_images
    }
    pub(crate) fn verify_mlp_host_binding(&self, artifact: &str) -> Result<()> {
        let prefix = b"BEAM_MLP_ARTIFACT_VERIFIED=";
        for rank in 0..self.children.len() {
            let path = self.directory.join(format!("bootstrap-{rank}.log"));
            let unavailable = |error| {
                Error::Message(format!(
                    "MLP host binding receipt unavailable for rank {rank}: {error}"
                ))
            };
            let source = BufReader::new(File::open(path).map_err(unavailable)?);
            let mut verified = false;
            for line in source.split(b'\n') {
                let line = line.map_err(unavailable)?;
                let Some(digest) = line.strip_prefix(prefix) else {
                    continue;
                };
                if verified || digest.strip_suffix(b"\r").unwrap_or(digest) != artifact.as_bytes() {
                    return Err(Error::Message(format!(
                        "MLP host binding receipt invalid for rank {rank}"
                    )));
                }
                verified = true;
            }
            if !verified {
                return Err(Error::Message(format!(
                    "MLP host binding receipt missing for rank {rank}"
                )));
            }
        }
        Ok(())
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    pub fn cancellation(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
    pub(crate) fn bind_parent_cancellation(&mut self, cancel: Arc<AtomicBool>) {
        self.parent_cancel = Some(cancel);
    }
    pub fn exit_codes(&mut self) -> Result<Vec<Option<i32>>> {
        self.check_owner()?;
        let closed = self.closed;
        self.children
            .iter_mut()
            .map(|child| {
                if closed {
                    Ok(child.try_wait()?.map(|status| status.code().unwrap_or(-1)))
                } else {
                    Ok(observe_exit(child)?)
                }
            })
            .collect()
    }
    pub fn submit(&mut self, start: &[u8], run_dir: &Path, timeout: Duration) -> Result<Duration> {
        self.check_owner()?;
        if self.closed {
            return Err(Error::Message("resident worker group is closed".into()));
        }
        let result = self.submit_inner(start, run_dir, timeout);
        if result.is_err() {
            let _ = self.close();
        }
        result
    }
    fn check_cancelled(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire)
            || self
                .parent_cancel
                .as_ref()
                .is_some_and(|v| v.load(Ordering::Acquire))
        {
            return Err(Error::Message("resident search cancelled".into()));
        }
        Ok(())
    }

    fn submit_inner(
        &mut self,
        start: &[u8],
        run_dir: &Path,
        timeout: Duration,
    ) -> Result<Duration> {
        if timeout.is_zero() {
            return Err(Error::Message("search timeout must be positive".into()));
        }
        let directory = run_dir.canonicalize()?;
        if !directory.is_dir() {
            return Err(Error::Message("output directory must exist".into()));
        }
        let began = Instant::now();
        let request = Request {
            sequence: self.sequence,
            start: start.to_vec(),
            run_dir: directory.clone(),
        };
        let path = self
            .directory
            .join(format!("request-{}.json", self.sequence));
        if serde_json::to_vec(&request)?.len() > 65536 {
            return Err(Error::Message("resident request too large".into()));
        }
        atomic_json_checked(&path, &request, || self.check_cancelled())?;
        let rank_images = loop {
            self.check_cancelled()?;
            let codes = self.exit_codes()?;
            if codes.iter().any(Option::is_some) {
                return Err(Error::Message(format!(
                    "resident worker exited: {codes:?}; logs={}",
                    self.directory.display()
                )));
            }
            let mut complete = true;
            let mut rank_images = Vec::new();
            for (rank, child) in self.children.iter().enumerate() {
                let rank = rank as u32;
                let path = self
                    .directory
                    .join(format!("done-{}-{rank}.json", self.sequence));
                if !path.is_file() {
                    complete = false;
                    break;
                }
                if fs::metadata(&path)?.len() > 1024 {
                    return Err(Error::Message("invalid resident completion receipt".into()));
                }
                let actual: Receipt = serde_json::from_slice(&fs::read(path)?)?;
                if actual.sequence != self.sequence || actual.rank != rank {
                    return Err(Error::Message("invalid resident completion receipt".into()));
                }
                match (self.expected_image.as_ref(), actual.image.as_ref()) {
                    (None, None) => {}
                    (Some(expected), Some(image))
                        if image.pid == child.id() && &image.digests == expected =>
                    {
                        rank_images.push(actual);
                    }
                    _ => {
                        return Err(Error::Message(format!(
                            "invalid resident rank {rank} image identity"
                        )));
                    }
                }
            }
            if complete {
                break rank_images;
            }
            if began.elapsed() >= timeout {
                return Err(Error::Message(format!(
                    "resident search timed out; logs={}",
                    self.directory.display()
                )));
            }
            thread::sleep(Duration::from_millis(10));
        };
        let mut output = File::create(directory.join("native.log"))?;
        for rank in 0..self.children.len() {
            writeln!(output, "[rank {rank}]")?;
            // Stream the log; do not make another full-sized in-memory copy.
            let mut input = File::open(directory.join(format!("resident-rank-{rank}.log")))?;
            std::io::copy(&mut input, &mut output)?;
            writeln!(output)?;
        }
        output.flush()?;
        self.check_cancelled()?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| Error::Message("request sequence overflow".into()))?;
        self.rank_images = rank_images;
        Ok(began.elapsed())
    }
    pub fn close(&mut self) -> Result<()> {
        self.check_owner()?;
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.cancel.store(true, Ordering::Release);
        let mut errors = Vec::new();
        if let Err(e) = File::create(self.directory.join("stop")) {
            errors.push(e.to_string());
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let mut running = false;
            for child in &mut self.children {
                match observe_exit(child) {
                    Ok(None) => running = true,
                    Ok(Some(_)) => {}
                    Err(e) => errors.push(e.to_string()),
                }
            }
            if !running || Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        for child in &mut self.children {
            let status = match observe_exit(child) {
                Ok(status) => status,
                Err(e) => {
                    errors.push(e.to_string());
                    continue;
                }
            };
            #[cfg(not(target_os = "linux"))]
            if status.is_some() {
                continue;
            }
            // On Linux even an exited leader can have live workers in its group.
            if let Err(e) = beam_native_sys::kill_process_group(child.id()) {
                errors.push(e.to_string());
            }
            // Also supports platforms without Unix process groups.
            if status.is_none() {
                let _ = child.kill();
            }
            if let Err(e) = child.wait() {
                errors.push(e.to_string());
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(Error::Message(format!(
                "failed to reap resident workers: {}",
                errors.join("; ")
            )))
        }
    }
}
impl Drop for ResidentWorkers {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
