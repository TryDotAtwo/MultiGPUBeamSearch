//! Cache and command lifetime of the managed permutation CUDA runner.
use crate::{artifacts, cluster, Error};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub specification: String,
    pub cache_dir: PathBuf,
    pub run_dir: PathBuf,
    pub build_jobs: u32,
    pub timeout_seconds: f64,
}

pub struct Configure {
    pub command: Vec<String>,
    pub environment: BTreeMap<String, String>,
}

struct BuildLock(PathBuf);

impl Drop for BuildLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

fn message(value: impl Into<String>) -> Error {
    Error::Message(value.into())
}

pub fn ensure<E: From<Error>>(
    request: Request,
    cancel: &AtomicBool,
    configure: impl FnOnce(&Path) -> Result<Configure, E>,
    recheck_inputs: impl FnOnce() -> Result<(), E>,
    validate_runner: impl FnOnce(&Path) -> Result<Map<String, Value>, E>,
) -> Result<(PathBuf, Map<String, Value>), E> {
    // Hash the established canonical bytes, not a Rust reserialization.
    let key = artifacts::sha256_bytes(request.specification.as_bytes());
    let specification: Map<String, Value> =
        serde_json::from_str(&request.specification).map_err(Error::from)?;
    let target = specification
        .get("target")
        .and_then(Value::as_str)
        .filter(|name| matches!(*name, "production_runner" | "production_runner_libtorch_stream1"))
        .ok_or_else(|| message("invalid managed runner target"))?;
    let calibration_target = match specification.get("calibration_binary_name") {
        Some(Value::Null) | None => None,
        Some(Value::String(name))
            if matches!(
                name.as_str(),
                "stream1_ensemble_benchmark"
                    | "stream1_native_mlp_benchmark"
                    | "stream1_libtorch_mlp_benchmark"
            ) =>
        {
            Some(name.as_str())
        }
        _ => return Err(message("native calibration executable name is invalid").into()),
    };
    let root = request.cache_dir.join("builds");
    let directory = root.join(&key);
    let runner = directory.join(target);
    let receipt = directory.join("native-build.json");
    let validate = || {
        let metadata = validate_runner(&runner)?;
        if metadata.get("build_key").and_then(Value::as_str) != Some(key.as_str())
            || specification
                .iter()
                .any(|(name, value)| metadata.get(name) != Some(value))
        {
            return Err(message(
                "cached native runner build key or provenance does not match the request",
            )
            .into());
        }
        Ok((runner.clone(), metadata))
    };
    if receipt.is_file() {
        return validate();
    }

    fs::create_dir_all(&root).map_err(Error::from)?;
    let lock = root.join(format!("{key}.lock"));
    fs::create_dir(&lock).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            message(format!(
                "native build is already active or has a retained lock: {}",
                lock.display()
            ))
        } else {
            error.into()
        }
    })?;
    let _lock = BuildLock(lock);
    // Another builder may have committed between the initial lookup and the lock.
    if receipt.is_file() {
        return validate();
    }

    fs::create_dir_all(&directory).map_err(Error::from)?;
    let Configure {
        command,
        environment,
    } = configure(&directory)?;
    let cmake = command
        .first()
        .ok_or_else(|| message("empty native process command"))?;
    let run = |argv: &[String], log_name: &str| {
        cluster::run_logged_command(
            argv,
            &request.run_dir,
            &environment,
            request.timeout_seconds,
            &request.run_dir.join(log_name),
            cancel,
        )
        .map_err(|error| message(error.to_string()))
    };
    run(&command, "cmake-configure.log")?;
    let directory_argument = directory
        .to_str()
        .ok_or_else(|| message("native build directory is not valid UTF-8"))?;
    let mut build = vec![
        cmake.clone(),
        "--build".into(),
        directory_argument.into(),
        "--target".into(),
        target.into(),
    ];
    build.extend(calibration_target.map(str::to_owned));
    build.extend(["--parallel".into(), request.build_jobs.to_string()]);
    run(&build, "cmake-build.log")?;

    recheck_inputs()?;
    if !runner.is_file() {
        return Err(message("native build completed without producing the requested executable").into());
    }
    let mut metadata = specification.clone();
    metadata.insert("build_key".into(), Value::String(key.clone()));
    metadata.insert(
        "binary_sha256".into(),
        Value::String(artifacts::sha256_file(&runner)?),
    );
    if let Some(helper) = calibration_target {
        metadata.insert(
            "calibration_binary_sha256".into(),
            Value::String(artifacts::sha256_file(&directory.join(helper))?),
        );
    }
    if cancel.load(Ordering::Acquire) {
        return Err(message("native process cancelled").into());
    }
    artifacts::atomic_json(&receipt, &metadata)?;
    validate()
}
