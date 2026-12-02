//! Artifact identity for resident workers that load a pinned image.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

pub const EXPECTED_IMAGE_ENV: &str = "BEAM_EXPECTED_RESIDENT_IMAGE";
// This producer-owned policy fits the open runtime-build object in v1 jobs.
pub(crate) const PREPARED_IMAGE_BINDING: &str = "prepared_resident_image_bound";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ImageDigests {
    pub worker_sha256: String,
    pub library_sha256: String,
}

impl ImageDigests {
    pub(crate) fn from_build(build: &serde_json::Value) -> Result<Self> {
        let read = |name: &str| {
            build[name]
                .as_str()
                .filter(|digest| {
                    digest.len() == 64
                        && digest
                            .bytes()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                })
                .map(str::to_owned)
                .ok_or_else(|| {
                    Error::Message(format!("strict resident build has no valid {name}"))
                })
        };
        Ok(Self {
            worker_sha256: read("rust_worker_sha256")?,
            library_sha256: read("native_library_sha256")?,
        })
    }
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct LoadedImage {
    pub pid: u32,
    pub digests: ImageDigests,
}

#[cfg(target_os = "linux")]
pub struct VerifiedLibrary {
    pub(crate) library: beam_native_sys::NativeLibrary,
    digests: ImageDigests,
    // Keep the exact loaded inode pinned to its descriptor for the worker lifetime.
    _file: std::fs::File,
}

#[cfg(target_os = "linux")]
impl VerifiedLibrary {
    pub(crate) fn digests(&self) -> &ImageDigests {
        &self.digests
    }

    pub fn open(path: &std::path::Path, expected: &std::ffi::OsStr) -> Result<Self> {
        use crate::artifacts::sha256_file;
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        use std::path::Path;

        let encoded = expected
            .to_str()
            .ok_or_else(|| Error::Message("strict resident image digests are not UTF-8".into()))?;
        let expected: ImageDigests = serde_json::from_str(encoded)?;
        if sha256_file(Path::new("/proc/self/exe"))? != expected.worker_sha256 {
            return Err(Error::Message(
                "strict resident Rust worker digest mismatch".into(),
            ));
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        if !file.metadata()?.is_file() {
            return Err(Error::Message(
                "strict resident CUDA library is not a regular file".into(),
            ));
        }
        let opened = format!("/proc/self/fd/{}", file.as_raw_fd());
        let opened = Path::new(&opened);
        if sha256_file(opened)? != expected.library_sha256 {
            return Err(Error::Message(
                "strict resident CUDA library digest mismatch".into(),
            ));
        }
        // Managed Linux libraries use absolute loader paths. The descriptor keeps
        // name replacement between hashing and dlopen from changing the image.
        let library = beam_native_sys::NativeLibrary::load(opened)?;
        Ok(Self {
            library,
            digests: expected,
            _file: file,
        })
    }
}
