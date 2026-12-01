//! Private executable and loader artifacts for permutation jobs.
use crate::{artifacts::sha256_file, Error, Result};
use rustix::fs::{renameat_with, RenameFlags, CWD};
use std::{
    fs::{self, OpenOptions},
    io::{self, ErrorKind},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

pub struct BundleRequest {
    pub run_dir: PathBuf,
    pub runner: PathBuf,
    pub runner_sha256: String,
    pub nccl: PathBuf,
    pub nccl_sha256: String,
    pub inherited_library_path: String,
}

pub struct RuntimeBundle {
    pub runner: PathBuf,
    pub library_path: String,
}

pub fn prepare(request: BundleRequest) -> Result<RuntimeBundle> {
    if !valid_sha256(&request.nccl_sha256) {
        return Err(Error::Message(
            "native build metadata has no valid NCCL library SHA256".into(),
        ));
    }
    if !valid_sha256(&request.runner_sha256) {
        return Err(Error::Message(
            "native build metadata has no valid runner SHA256".into(),
        ));
    }
    let root = request.run_dir.canonicalize()?;
    let library_dir = root.join("runtime-libs");
    let mut library_path = library_dir
        .to_str()
        .ok_or_else(|| Error::Message("private native runtime path is not valid UTF-8".into()))?
        .to_owned();
    if !request.inherited_library_path.is_empty() {
        library_path.push(':');
        library_path.push_str(&request.inherited_library_path);
    }
    fs::create_dir(&library_dir).map_err(|error| {
        if error.kind() == ErrorKind::AlreadyExists {
            Error::Message(format!(
                "private native runtime library directory already exists at {}",
                library_dir.display()
            ))
        } else {
            snapshot_error("NCCL library", error)
        }
    })?;
    let library = library_dir.join("libnccl.so.2");
    let mut library_published = false;
    let result = (|| {
        snapshot(
            &request.nccl,
            &library,
            &library_dir.join(".libnccl.so.2.tmp"),
            &request.nccl_sha256,
            0o500,
            "NCCL library",
        )?;
        library_published = true;
        prepare_results_directory(&root)?;
        let runner = root.join("production_runner");
        snapshot(
            &request.runner,
            &runner,
            &root.join(".production_runner.tmp"),
            &request.runner_sha256,
            0o700,
            "runner",
        )?;
        Ok(RuntimeBundle {
            runner,
            library_path,
        })
    })();
    if result.is_err() {
        if library_published {
            let _ = fs::remove_file(library);
        }
        let _ = fs::remove_dir(library_dir);
    }
    result
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn prepare_results_directory(root: &Path) -> Result<()> {
    let results = root.join("test_results");
    match fs::create_dir(&results) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            if fs::symlink_metadata(&results)?.is_dir()
                && results.canonicalize()?.parent() == Some(root)
            {
                Ok(())
            } else {
                Err(Error::Message(
                    "native result directory must remain inside the private run directory".into(),
                ))
            }
        }
        Err(error) => Err(error.into()),
    }
}

fn snapshot(
    source: &Path,
    target: &Path,
    staging: &Path,
    expected: &str,
    mode: u32,
    name: &str,
) -> Result<()> {
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(staging)
        .map_err(|error| {
            if error.kind() == ErrorKind::AlreadyExists {
                Error::Message(format!(
                    "private native {name} staging path already exists at {}",
                    staging.display()
                ))
            } else {
                snapshot_error(name, error)
            }
        })?;
    let result = (|| {
        let mut input = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(source)?;
        if !input.metadata()?.is_file() {
            return Err(Error::Message(format!(
                "native {name} snapshot source is not a regular file"
            )));
        }
        io::copy(&mut input, &mut output)?;
        output.set_permissions(fs::Permissions::from_mode(mode))?;
        drop(output);
        if sha256_file(staging)? != expected {
            return Err(Error::Message(format!(
                "native {name} changed while its private snapshot was copied"
            )));
        }
        renameat_with(CWD, staging, CWD, target, RenameFlags::NOREPLACE).map_err(|error| {
            if error == rustix::io::Errno::EXIST {
                Error::Message(format!(
                    "private native {name} snapshot already exists at {}",
                    target.display()
                ))
            } else {
                snapshot_error(name, error.into())
            }
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result.map_err(|error| match error {
        Error::Io(error) => snapshot_error(name, error),
        other => other,
    })
}

fn snapshot_error(name: &str, error: io::Error) -> Error {
    Error::Message(format!(
        "could not create private native {name} snapshot: {error}"
    ))
}
