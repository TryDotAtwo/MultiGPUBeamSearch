//! Stream the opaque TorchScript backbone without changing its artifact identity.
use crate::{bound_model_file::stream_model_file, Result};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::atomic::AtomicBool};

pub struct Admission {
    pub digest: String,
    pub pins: Vec<(String, u64, String)>,
}

pub fn admit(
    directory: &Path,
    manifest: &[u8],
    metadata: &[u8],
    graph_hash: &str,
    expected: &str,
    record_pins: bool,
    cancel: &AtomicBool,
) -> Result<Option<Admission>> {
    let mut digest = Sha256::new_with_prefix(metadata);
    digest.update(manifest);
    let mut scratch = Vec::new();
    let backbone = stream_model_file(
        &directory.join("backbone.pt"),
        &mut scratch,
        cancel,
        |_, chunk| digest.update(chunk),
    )?;
    if backbone.sha_hex != expected {
        return Ok(None);
    }
    digest.update(graph_hash.as_bytes());
    let pins = if record_pins {
        vec![
            (
                "manifest.json".into(),
                manifest.len() as u64,
                format!("{:x}", Sha256::digest(manifest)),
            ),
            (
                "gnn.json".into(),
                metadata.len() as u64,
                format!("{:x}", Sha256::digest(metadata)),
            ),
            ("backbone.pt".into(), backbone.size, backbone.sha_hex),
        ]
    } else {
        Vec::new()
    };
    Ok(Some(Admission {
        digest: format!("{:x}", digest.finalize()),
        pins,
    }))
}
