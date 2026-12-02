//! File-based submission of one already prepared permutation search.
use crate::{
    artifacts::Artifact,
    calibration::Environment,
    cluster::MAX_WORLD_SIZE,
    resident_image::{ImageDigests, PREPARED_IMAGE_BINDING},
    search_session::{
        LaunchSpec, Outcome, PreparedLaunch, RequestedBeam, SearchSession, SessionIdentity,
    },
    Error, Result,
};
use beam_core::search::{permutation_route, PermutationRoute};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::BufReader,
    path::{Component, Path, PathBuf},
    time::Duration,
};

const PREPARED_MODEL_BINDING: &str = "prepared_model_binding";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedModelBinding {
    root: PathBuf,
    first_member: Option<PathBuf>,
    files: Vec<Artifact>,
}

impl PreparedModelBinding {
    fn check_layout(&self, environment: &Environment, model_backend: &str) -> Result<()> {
        let relative = |path: &Path| {
            !path.as_os_str().is_empty()
                && path.components().all(|part| matches!(part, Component::Normal(_)))
        };
        let ensemble = model_backend == "ensemble";
        if !self.root.is_absolute()
            || self.first_member.is_some() != ensemble
            || self.first_member.as_deref().is_some_and(|path| {
                path != Path::new(".") && !relative(path)
            })
        {
            return Err(Error::Message("invalid prepared model binding layout".into()));
        }
        let weight_dir = self
            .first_member
            .as_ref()
            .map_or_else(|| self.root.clone(), |member| self.root.join(member));
        let bound_path = |name| environment.get(name).map(Path::new);
        if bound_path("BEAM_WEIGHT_DIR") != Some(weight_dir.as_path())
            || bound_path("BEAM_BLEND_DIR") != ensemble.then_some(self.root.as_path())
        {
            return Err(Error::Message(
                "prepared model binding does not match the loader paths".into(),
            ));
        }

        let mut paths = BTreeSet::new();
        for file in &self.files {
            if file.bytes.is_none() || !relative(&file.path) || !paths.insert(file.path.as_path()) {
                return Err(Error::Message("invalid prepared model binding file".into()));
            }
        }
        let manifest = if ensemble { "ensemble.json" } else { "manifest.json" };
        if !paths.contains(Path::new(manifest)) {
            return Err(Error::Message("prepared model binding lacks its manifest".into()));
        }
        Ok(())
    }

    fn verify(&self, environment: &Environment, model_backend: &str) -> Result<()> {
        self.check_layout(environment, model_backend)?;
        if self.root.canonicalize()? != self.root {
            return Err(Error::Message("prepared model binding root changed".into()));
        }
        for file in &self.files {
            let path = self.root.join(&file.path);
            let artifact_error = |error: Error| {
                Error::Message(format!("prepared model artifact {}: {error}", file.path.display()))
            };
            let resolved = path
                .canonicalize()
                .map_err(|error| artifact_error(error.into()))?;
            if resolved != path {
                return Err(Error::Message(format!(
                    "prepared model artifact is no longer a regular file path: {}",
                    file.path.display()
                )));
            }
            file.verify_at(&path).map_err(artifact_error)?;
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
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

    pub fn write_from_launch(
        path: &Path,
        identity: SessionIdentity,
        launch: PreparedLaunch,
        start_state: Vec<u8>,
        timeout_ms: u64,
    ) -> Result<()> {
        let mut job = Self {
            version: 1,
            identity,
            native_library: PathBuf::from(launch.native_library),
            environment: launch.environment,
            requested_beam: launch.requested_beam,
            run_dir: launch.cwd,
            start_state,
            timeout_ms,
        };
        job.validate_limits()?;
        job.identity.validate()?;
        job.identity.graph.validate_start(&job.start_state)?;
        if permutation_route(
            job.start_state == job.identity.graph.center,
            job.identity.max_steps,
        ) == PermutationRoute::Search
        {
            ImageDigests::from_build(&job.identity.runtime_build)?;
            if let Some(pins) = job.identity.runtime_build.get(PREPARED_MODEL_BINDING) {
                let binding: PreparedModelBinding = serde_json::from_value(pins.clone())?;
                binding.check_layout(&job.environment, &job.identity.model_backend)?;
            }
            job.identity.runtime_build[PREPARED_IMAGE_BINDING] = serde_json::Value::Bool(true);
        }
        crate::artifacts::create_json(path, &job)
    }

    fn validate_limits(&self) -> Result<()> {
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
        Ok(())
    }

    pub fn run(self, session: &mut SearchSession, worker: &Path) -> Result<Outcome> {
        self.validate_limits()?;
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

        let mut identity = self.identity;
        let launch = LaunchSpec::Prepared(PreparedLaunch {
            worker: executable_path(worker)?,
            native_library: executable_path(&self.native_library)?,
            requested_beam: self.requested_beam,
            environment: self.environment,
            cwd: self.run_dir.clone(),
        })
        .into_launch(&identity, &self.start_state)?;

        let run_dir = self.run_dir;
        if !launch.command.is_empty() {
            if !self.native_library.is_file() {
                return Err(Error::Message(format!(
                    "prepared native library is unavailable: {}",
                    self.native_library.display()
                )));
            }
            if let Some(pins) = identity
                .runtime_build
                .as_object_mut()
                .and_then(|build| build.remove(PREPARED_MODEL_BINDING))
            {
                let binding: PreparedModelBinding = serde_json::from_value(pins)?;
                binding.verify(&launch.environment, &identity.model_backend)?;
            }
            // Each invocation claims a fresh directory for its rendezvous and results.
            fs::create_dir(&run_dir)?;
        }
        session.run(
            &identity,
            &launch,
            &self.start_state,
            &run_dir,
            Duration::from_millis(self.timeout_ms),
            &serde_json::json!({}),
        )
    }
}
