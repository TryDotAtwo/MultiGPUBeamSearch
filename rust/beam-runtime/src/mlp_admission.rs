//! Admission of the standard MLP tensor files used by the native loader.
use crate::{Error, Result};
use beam_core::precision::{finite_16le, Float16Format};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{ErrorKind, Read},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

pub struct Layout {
    pub state_len: u32,
    pub classes: u32,
    pub hidden1: u32,
    pub hidden2: u32,
    pub residuals: u32,
    pub outputs: u32,
    pub format: Float16Format,
    pub layernorm: bool,
}

impl Layout {
    fn tensors(&self) -> BTreeMap<String, u128> {
        let hidden1 = u128::from(self.hidden1);
        let hidden2 = u128::from(self.hidden2);
        let outputs = u128::from(self.outputs);
        let features = u128::from(self.state_len) * u128::from(self.classes);
        let mut tensors = BTreeMap::new();
        let mut layer = |prefix: &str, input_width: u128, width: u128, may_normalize: bool| {
            tensors.insert(format!("{prefix}_weight_hxk"), input_width * width);
            tensors.insert(format!("{prefix}_bias"), width);
            if self.layernorm && may_normalize {
                tensors.insert(format!("{prefix}_ln_gamma"), width);
                tensors.insert(format!("{prefix}_ln_beta"), width);
            }
        };
        layer("input", features, hidden1, true);
        layer("hidden", hidden1, hidden2, true);
        layer("output", hidden2, outputs, false);
        for residual in 0..self.residuals {
            for fc in [1, 2] {
                layer(&format!("residual{residual}_fc{fc}"), hidden2, hidden2, true);
            }
        }
        tensors
    }
}

pub struct Admission {
    pub digest: String,
    pub files: Vec<String>,
    pub sizes: Vec<u64>,
    pub pins: Vec<(String, u64, String)>,
}

pub fn admit(
    path: &Path,
    manifest_bytes: &[u8],
    graph_hash: &str,
    layout: Layout,
    record_pins: bool,
    cancel: &AtomicBool,
) -> Result<Admission> {
    let cancelled = || {
        if cancel.load(Ordering::Acquire) {
            Err(Error::Message("native model artifact validation cancelled".into()))
        } else {
            Ok(())
        }
    };
    cancelled()?;
    if layout.residuals > 1024 {
        return Err(Error::Message(
            "native adapter supports at most 1024 residual blocks".into(),
        ));
    }
    let mut digest = Sha256::new();
    digest.update(manifest_bytes);
    let mut files = vec!["manifest.json".to_owned()];
    let mut sizes = vec![manifest_bytes.len() as u64];
    let mut pins = if record_pins {
        vec![(
            files[0].clone(),
            sizes[0],
            format!("{:x}", digest.clone().finalize()),
        )]
    } else {
        Vec::new()
    };
    digest.update(graph_hash.as_bytes());

    let extension = match layout.format {
        Float16Format::Fp16 => "fp16",
        Float16Format::Bf16 => "bf16",
    };
    let mut scratch = vec![0_u8; 1024 * 1024];
    for (name, count) in layout.tensors() {
        cancelled()?;
        let name = format!("{name}.{extension}");
        let blob = path.join(&name);
        let bytes = count * 2;
        let wrong_length = || {
            Error::Message(format!(
                "native blob {name} missing or wrong length (expected {bytes} bytes)"
            ))
        };
        let observed = match fs::metadata(&blob) {
            Ok(value) if value.is_file() && u128::from(value.len()) == bytes => value.len(),
            Ok(_) => return Err(wrong_length()),
            Err(error) if error.kind() == ErrorKind::NotFound => return Err(wrong_length()),
            Err(error) => return Err(error.into()),
        };
        let changed = || Error::Message(format!("native blob {name} changed while being read"));
        let mut source = File::open(blob)?;
        if source.metadata()?.len() != observed {
            return Err(changed());
        }
        digest.update(name.as_bytes());
        let mut sha = record_pins.then(Sha256::new);
        let mut pending = observed;
        while pending > 0 {
            cancelled()?;
            let count = pending.min(scratch.len() as u64) as usize;
            let block = &mut scratch[..count];
            match source.read_exact(block) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Err(changed()),
                Err(error) => return Err(error.into()),
            }
            if !finite_16le(block, layout.format)? {
                return Err(Error::Message(format!(
                    "native artifact contains non-finite values in {name}"
                )));
            }
            digest.update(&*block);
            if let Some(sha) = &mut sha {
                sha.update(&*block);
            }
            pending -= count as u64;
        }
        if source.read(&mut scratch[..1])? > 0 {
            return Err(changed());
        }
        if let Some(sha) = sha {
            pins.push((name.clone(), observed, format!("{:x}", sha.finalize())));
        }
        files.push(name);
        sizes.push(observed);
    }
    Ok(Admission {
        digest: format!("{:x}", digest.finalize()),
        files,
        sizes,
        pins,
    })
}
