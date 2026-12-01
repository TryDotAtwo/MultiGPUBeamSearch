//! File-based submission of one already prepared permutation search.
use crate::{
    calibration::Environment,
    cluster::{cuda_visibility, MAX_WORLD_SIZE},
    search_session::{
        LaunchSpec, Outcome, PreparedLaunch, RequestedBeam, SearchSession, SessionIdentity,
    },
    Error, Result,
};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::BufReader,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedJob {
    version: u32,
    identity: SessionIdentity,
    native_library: PathBuf,
    environment: Environment,
    requested_beam: RequestedBeam,
    run_dir: PathBuf,
    start_state: Vec<u8>,
    timeout_ms: u64,
}

impl PreparedJob {
    pub fn read(path: &Path) -> Result<Self> {
        Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
    }

    pub fn run(self, session: &mut SearchSession, worker: &Path) -> Result<Outcome> {
        if self.version != 1 {
            return Err(Error::Message(format!(
                "unsupported prepared search job version {}",
                self.version
            )));
        }
        let world = self.identity.devices.len() as u64;
        if !(1..=MAX_WORLD_SIZE).contains(&world) {
            return Err(Error::Message(format!(
                "prepared search requires between 1 and {MAX_WORLD_SIZE} devices"
            )));
        }
        if self.identity.beam_width.div_ceil(world) > u64::from(u32::MAX) {
            return Err(Error::Message(
                "prepared beam exceeds per-rank uint32 capacity".into(),
            ));
        }
        if self.timeout_ms == 0 || !self.run_dir.is_absolute() {
            return Err(Error::Message(
                "prepared search needs a positive timeout and an absolute new run directory".into(),
            ));
        }
        fn executable_path(path: &Path) -> Result<String> {
            if !path.is_absolute() {
                return Err(Error::Message(format!(
                    "prepared search needs an absolute file path: {}",
                    path.display()
                )));
            }
            path.to_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::Message("prepared executable path is not UTF-8".into()))
        }

        let mut launch = LaunchSpec::Prepared(PreparedLaunch {
            worker: executable_path(worker)?,
            native_library: executable_path(&self.native_library)?,
            requested_beam: self.requested_beam,
            environment: self.environment,
            cwd: self.run_dir.clone(),
        })
        .into_launch(&self.identity, &self.start_state)?;

        let mut run_dir = self.run_dir;
        if !launch.command.is_empty() {
            if !self.native_library.is_file() {
                return Err(Error::Message(format!(
                    "prepared native library is unavailable: {}",
                    self.native_library.display()
                )));
            }
            let visible = cuda_visibility(
                &self.identity.devices,
                self.identity.cuda_visible_devices.as_deref(),
            )
            .map_err(|error| Error::Message(error.to_string()))?;
            launch.environment.insert("CUDA_VISIBLE_DEVICES".into(), visible);
            launch.environment.remove("CUDA_DEVICE_ORDER");
            if let Some(order) = &self.identity.cuda_device_order {
                launch.environment.insert("CUDA_DEVICE_ORDER".into(), order.clone());
            }
            // Each launch claims its own rendezvous, logs, and request directory.
            fs::create_dir(&run_dir)?;
            run_dir = run_dir.canonicalize()?;
            let rendezvous = run_dir.join("nccl-id.bin");
            let rendezvous = rendezvous
                .to_str()
                .ok_or_else(|| Error::Message("prepared run directory is not UTF-8".into()))?;
            launch
                .environment
                .insert("BEAM_NCCL_ID_FILE".into(), rendezvous.into());
            launch.cwd = run_dir.clone();
        }
        session.run(
            &self.identity,
            &launch,
            &self.start_state,
            &run_dir,
            Duration::from_millis(self.timeout_ms),
            &serde_json::json!({}),
        )
    }
}
