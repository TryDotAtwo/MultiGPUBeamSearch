//! Build and admit the CUDA library used by resident permutation ranks.
use crate::{
    artifacts, cluster,
    managed_runner::{BuildLock, CmakeBuild, Configure},
    native_layout::PermutationLayout,
    Error, Result,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub runner: PathBuf,
    pub worker: PathBuf,
    pub run_dir: PathBuf,
    pub specification: Map<String, Value>,
    pub build_jobs: u32,
    pub timeout_seconds: f64,
    pub inspection_environment: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Identity {
    target: String,
    runner_sha256: String,
    worker_sha256: String,
    shape: Shape,
}

#[derive(Deserialize)]
struct Shape {
    state_len: u32,
    storage_len: u32,
    move_count: u32,
    alignment: u32,
}

fn message(error: impl Into<String>) -> Error {
    Error::Message(error.into())
}

fn inspection_directory(root: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let directory = root.join(format!(
            "native-library-abi-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&directory) {
            Ok(()) => return Ok(directory),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
}

fn diagnostic_tail(path: &Path) -> io::Result<String> {
    const LIMIT: u64 = 4000;
    let mut file = File::open(path)?;
    let begin = file.metadata()?.len().saturating_sub(LIMIT);
    file.seek(SeekFrom::Start(begin))?;
    let mut bytes = Vec::new();
    file.take(LIMIT).read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn inspect(
    request: &Request,
    identity: &Identity,
    library: &Path,
    expected_digest: &str,
    cancel: &AtomicBool,
) -> Result<PermutationLayout> {
    let changed = || message("native library or worker changed during ABI inspection");
    if artifacts::sha256_file(&request.worker)? != identity.worker_sha256 {
        return Err(changed());
    }
    let path_argument = |path: &Path| {
        path.to_str()
            .map(str::to_owned)
            .ok_or_else(|| message("native ABI path is not valid UTF-8"))
    };
    let command = [
        path_argument(&request.worker)?,
        "--native-abi-info".to_owned(),
    ];
    let mut environment = request.inspection_environment.clone();
    environment.insert("BEAM_NATIVE_LIBRARY".into(), path_argument(library)?);
    let directory = inspection_directory(&request.run_dir)?;
    let stdout = directory.join("stdout.json");
    let stderr = directory.join("stderr.log");
    cluster::run_command_output(
        &command,
        &request.run_dir,
        &environment,
        30.0,
        &stderr,
        Some(&stdout),
        cancel,
    )
    .map_err(|error| {
        let tail = diagnostic_tail(&stderr).unwrap_or_default();
        if tail.is_empty() {
            message(format!("cannot inspect native ABI in worker: {error}"))
        } else {
            message(format!("cannot inspect native ABI in worker: {error}: {tail}"))
        }
    })?;
    let layout: PermutationLayout =
        serde_json::from_reader(BufReader::new(File::open(stdout)?))
            .map_err(|_| message("native ABI worker returned invalid JSON"))?;
    layout.check_build(
        identity.shape.state_len,
        identity.shape.storage_len,
        identity.shape.move_count,
        identity.shape.alignment,
    )?;
    if artifacts::sha256_file(&request.worker)? != identity.worker_sha256
        || artifacts::sha256_file(library)? != expected_digest
    {
        return Err(changed());
    }
    Ok(layout)
}

pub fn ensure<E: From<Error>>(
    request: Request,
    cancel: &AtomicBool,
    configure: impl FnOnce(&Path) -> std::result::Result<Configure, E>,
    recheck_inputs: impl FnOnce() -> std::result::Result<(), E>,
) -> std::result::Result<(PathBuf, Value), E> {
    let identity: Identity = serde_json::from_value(Value::Object(request.specification.clone()))
        .map_err(Error::from)?;
    if !matches!(identity.target.as_str(), "beam_native" | "beam_native_libtorch") {
        return Err(message("invalid managed native library target").into());
    }
    let directory = request
        .runner
        .parent()
        .ok_or_else(|| message("native runner must have a managed build directory"))?;
    let library = directory.join(format!("lib{}.so", identity.target));
    let sidecar = directory.join("native-library-build.json");
    let requested = Value::Object(request.specification.clone());
    let legacy_trace = if requested["acceptance_rank_trace"] == true {
        let mut specification = request.specification.clone();
        specification.remove("acceptance_rank_trace");
        Some(Value::Object(specification))
    } else {
        None
    };

    let cached = || -> Result<Option<Value>> {
        let file = match File::open(&sidecar) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(message(format!(
                    "native library metadata is missing or invalid: {error}"
                )));
            }
        };
        let receipt: Value = serde_json::from_reader(BufReader::new(file)).map_err(|error| {
            message(format!("native library metadata is missing or invalid: {error}"))
        })?;
        if receipt["schema_version"] != 1 {
            return Err(message("native library metadata does not match the requested build"));
        }
        // Only the exact old untraced specification is eligible for an upgrade.
        if legacy_trace.as_ref() == Some(&receipt["specification"]) {
            return Ok(None);
        }
        if receipt["specification"] != requested {
            return Err(message("native library metadata does not match the requested build"));
        }
        let digest_mismatch = || message("native library SHA256 differs from its build metadata");
        let wanted = receipt["library_sha256"].as_str().ok_or_else(digest_mismatch)?;
        if !library.is_file() || artifacts::sha256_file(&library)? != wanted {
            return Err(digest_mismatch());
        }
        let layout = inspect(&request, &identity, &library, wanted, cancel)?;
        if serde_json::to_value(layout)? != receipt["layout"] {
            return Err(message("native library layout differs from its build metadata"));
        }
        Ok(Some(receipt))
    };

    if let Some(receipt) = cached()? {
        return Ok((library, receipt));
    }
    let _lock = BuildLock::acquire(directory.join(".native-library.lock"), "native library build")?;
    if let Some(receipt) = cached()? {
        return Ok((library, receipt));
    }

    CmakeBuild {
        directory,
        run_dir: &request.run_dir,
        build_jobs: request.build_jobs,
        timeout_seconds: request.timeout_seconds,
        log_stem: "native-library",
    }
    .run(configure(directory)?, [identity.target.as_str()], cancel)?;
    recheck_inputs()?;
    if artifacts::sha256_file(&request.worker)? != identity.worker_sha256
        || artifacts::sha256_file(&request.runner)? != identity.runner_sha256
    {
        return Err(message("worker or runner changed during native library build").into());
    }
    if !library.is_file() {
        return Err(message("native build did not produce the requested shared library").into());
    }
    let digest = artifacts::sha256_file(&library)?;
    let layout = inspect(&request, &identity, &library, &digest, cancel)?;
    let receipt = json!({
        "schema_version": 1,
        "specification": requested,
        "library_sha256": digest,
        "layout": layout,
    });
    if cancel.load(Ordering::Acquire) {
        return Err(message("native process cancelled").into());
    }
    artifacts::atomic_json(&sidecar, &receipt)?;
    Ok((library, receipt))
}
