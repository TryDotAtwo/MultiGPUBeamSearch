//! Checked streaming reads of manifest-bound model files.
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

const READ_SIZE: usize = 1024 * 1024;

pub(crate) struct BoundFile {
    pub(crate) size: u64,
    pub(crate) sha: [u8; 32],
}

pub(crate) struct BoundReader<'a> {
    root: PathBuf,
    cancel: &'a AtomicBool,
    scratch: Vec<u8>,
}

impl<'a> BoundReader<'a> {
    pub(crate) fn new(path: &Path, cancel: &'a AtomicBool) -> Result<Self> {
        check_cancelled(cancel)?;
        Ok(Self {
            root: fs::canonicalize(path)?,
            cancel,
            scratch: Vec::with_capacity(READ_SIZE),
        })
    }

    pub(crate) fn inspect(
        &mut self,
        name: &str,
        expected: &str,
        escaped: &str,
        checksum_prefix: &str,
        mut inspect_chunk: impl FnMut(u64, &[u8]),
    ) -> Result<BoundFile> {
        check_cancelled(self.cancel)?;
        let path = fs::canonicalize(self.root.join(name))?;
        if !path.starts_with(&self.root) {
            return Err(Error::Message(escaped.into()));
        }
        let mut source = File::open(path)?;
        let mut sha = Sha256::new();
        let mut size = 0_u64;
        loop {
            check_cancelled(self.cancel)?;
            self.scratch.clear();
            let count = source
                .by_ref()
                .take(READ_SIZE as u64)
                .read_to_end(&mut self.scratch)?;
            if count == 0 {
                break;
            }
            sha.update(&self.scratch);
            inspect_chunk(size, &self.scratch);
            size += count as u64;
        }
        let sha = sha.finalize();
        if format!("{sha:x}") != expected {
            return Err(Error::Message(format!("{checksum_prefix}: {name}")));
        }
        Ok(BoundFile {
            size,
            sha: sha.into(),
        })
    }
}

pub(crate) fn check_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(Error::Message(
            "native model artifact validation cancelled".into(),
        ))
    } else {
        Ok(())
    }
}
