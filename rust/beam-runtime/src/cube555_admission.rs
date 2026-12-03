//! File admission for Cube555 MLP and Transformer feature bundles.
use crate::{Error, Result};
use beam_core::precision::{finite_16le, Float16Format};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const FILES: [&str; 5] = [
    "features.ts",
    "layout.json",
    "output_bias.fp32",
    "output_weight.fp16",
    "puzzle_info.json",
];
const READ_SIZE: usize = 1024 * 1024;
type FilePin = (String, u64, String);

pub struct Admission {
    pub digest: String,
    pub pins: Vec<FilePin>,
    pub layout_json: Vec<u8>,
    pub puzzle_info_json: Vec<u8>,
    pub readout_error: Option<String>,
}

pub fn admit(
    path: &Path,
    manifest: &[u8],
    graph_hash: &str,
    width: u32,
    bindings: &BTreeMap<String, String>,
    record_pins: bool,
    cancel: &AtomicBool,
) -> Result<Admission> {
    let check_cancelled = || {
        if cancel.load(Ordering::Acquire) {
            Err(Error::Message(
                "native model artifact validation cancelled".into(),
            ))
        } else {
            Ok(())
        }
    };
    check_cancelled()?;
    if !(8..=65_536).contains(&width) || width % 8 != 0 {
        return Err(Error::Message("invalid Cube555 readout width".into()));
    }
    if bindings.len() != FILES.len() || FILES.iter().any(|name| !bindings.contains_key(*name)) {
        return Err(Error::Message(
            "Cube555 bundle requires exact file bindings".into(),
        ));
    }

    let root = fs::canonicalize(path)?;
    let mut digest = Sha256::new_with_prefix(manifest);
    let mut pins = Vec::new();
    if record_pins {
        pins.push((
            "manifest.json".into(),
            manifest.len() as u64,
            format!("{:x}", digest.clone().finalize()),
        ));
    }
    digest.update(graph_hash.as_bytes());

    let mut layout_json = Vec::new();
    let mut puzzle_info_json = Vec::new();
    let mut weight_error = None;
    let mut bias_error = None;
    let mut scratch = Vec::with_capacity(READ_SIZE);
    for name in FILES {
        check_cancelled()?;
        let path = fs::canonicalize(root.join(name))?;
        if !path.starts_with(&root) {
            return Err(Error::Message("Cube555 artifact escaped snapshot".into()));
        }
        let mut source = File::open(path)?;
        let mut sha = Sha256::new();
        let mut size = 0_u64;
        let mut finite = true;
        loop {
            check_cancelled()?;
            scratch.clear();
            let count = source
                .by_ref()
                .take(READ_SIZE as u64)
                .read_to_end(&mut scratch)?;
            if count == 0 {
                break;
            }
            size += count as u64;
            sha.update(&scratch);
            match name {
                "layout.json" => layout_json.extend_from_slice(&scratch),
                "puzzle_info.json" => puzzle_info_json.extend_from_slice(&scratch),
                "output_weight.fp16" => {
                    finite &= count % 2 == 0 && finite_16le(&scratch, Float16Format::Fp16)?;
                }
                "output_bias.fp32" => {
                    finite &= scratch.chunks_exact(4).all(|word| {
                        f32::from_le_bytes([word[0], word[1], word[2], word[3]]).is_finite()
                    });
                }
                _ => {}
            }
        }
        let actual_sha = sha.finalize();
        let actual = format!("{actual_sha:x}");
        if actual != bindings[name] {
            return Err(Error::Message(format!(
                "Cube555 checksum mismatch: {name}"
            )));
        }
        digest.update(name.as_bytes());
        digest.update(actual_sha);
        if record_pins {
            pins.push((name.into(), size, actual));
        }
        match name {
            "output_weight.fp16" => {
                weight_error = readout_error(name, size, u64::from(width) * 30 * 2, finite);
            }
            "output_bias.fp32" => {
                bias_error = readout_error(name, size, 30 * 4, finite);
            }
            _ => {}
        }
    }
    Ok(Admission {
        digest: format!("{:x}", digest.finalize()),
        pins,
        layout_json,
        puzzle_info_json,
        // The adapter checks graph/layout before reporting numerical errors.
        readout_error: weight_error.or(bias_error),
    })
}

fn readout_error(name: &str, size: u64, expected: u64, finite: bool) -> Option<String> {
    if size != expected {
        Some(format!("Cube555 readout size mismatch: {name}"))
    } else if !finite {
        Some("Cube555 readout contains nonfinite values".into())
    } else {
        None
    }
}
