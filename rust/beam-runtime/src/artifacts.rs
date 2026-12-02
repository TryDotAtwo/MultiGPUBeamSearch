//! Streaming content binding and atomic host artifacts. No model-sized buffers.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn sha256_file(path: &Path) -> Result<String> {
    hash_file(path).map(|(_, digest)| digest)
}

fn hash_file(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(Error::Message(format!(
            "artifact is not a regular file: {}",
            path.display()
        )));
    }
    let mut buffer = vec![0u8; 64 << 10];
    let mut hash = Sha256::new();
    let mut size = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        size += n as u64;
    }
    Ok((size, format!("{:x}", hash.finalize())))
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: Option<u64>,
}
impl Artifact {
    #[cfg(target_os = "linux")]
    pub(crate) fn capture(path: PathBuf) -> Result<Self> {
        let (bytes, sha256) = hash_file(&path)?;
        Ok(Self {
            path,
            sha256,
            bytes: Some(bytes),
        })
    }

    pub fn verify(&self) -> Result<()> {
        self.verify_at(&self.path)
    }

    pub(crate) fn verify_at(&self, path: &Path) -> Result<()> {
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(Error::Message("invalid artifact SHA256".into()));
        }
        let metadata = fs::metadata(path)?;
        if !metadata.is_file()
            || self.bytes.is_some_and(|size| size != metadata.len())
            || sha256_file(path)? != self.sha256
        {
            return Err(Error::Message(format!(
                "artifact changed: {}",
                path.display()
            )));
        }
        Ok(())
    }
}
pub fn verify_all(artifacts: &[Artifact]) -> Result<()> {
    for artifact in artifacts {
        artifact.verify()?;
    }
    Ok(())
}
/// Linux rename replaces the old cache atomically. On unsupported filesystems an
/// error leaves the previous entry intact. Temporary files have unique owners.
pub fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    publish_json(path, value, |temp, path| fs::rename(temp, path))
}

#[cfg(target_os = "linux")]
pub(crate) fn create_json(path: &Path, value: &impl Serialize) -> Result<()> {
    publish_json(path, value, |temp, path| {
        fs::hard_link(temp, path)?;
        let _ = fs::remove_file(temp);
        Ok(())
    })
}

fn publish_json(
    path: &Path,
    value: &impl Serialize,
    publish: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .ok_or_else(|| Error::Message("artifact has no parent directory".into()))?;
    fs::create_dir_all(parent)?;
    let temp = parent.join(format!(
        ".beam-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, value)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        publish(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
