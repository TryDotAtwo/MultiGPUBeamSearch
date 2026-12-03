//! File admission for the existing shared Cube444 scoring bundle.
use crate::{bound_model_file::BoundReader, Error, Result};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path, sync::atomic::AtomicBool};

#[derive(Clone, Copy)]
pub enum TensorEncoding {
    Float32ToFp16,
    Positions,
    PieceTypes,
    PositionOffsets,
}

impl TensorEncoding {
    fn valid(self, offset: u64, bytes: &[u8]) -> bool {
        bytes.chunks_exact(4).enumerate().all(|(index, bytes)| {
            let word = [bytes[0], bytes[1], bytes[2], bytes[3]];
            match self {
                Self::Float32ToFp16 => f32::from_le_bytes(word).abs() <= 65_504.0,
                Self::Positions => (0..96).contains(&i32::from_le_bytes(word)),
                Self::PieceTypes => (0..3).contains(&i32::from_le_bytes(word)),
                Self::PositionOffsets => {
                    let index = offset / 4 + index as u64;
                    index.checked_mul(6).is_some_and(|expected| {
                        u64::try_from(i32::from_le_bytes(word)).ok() == Some(expected)
                    })
                }
            }
        })
    }
}

pub struct Admission {
    pub digest: String,
    pub pins: Vec<(String, u64, String)>,
    pub tensors: BTreeMap<String, (u64, bool)>,
    pub tsv: Option<Vec<u8>>,
}

pub fn admit(
    path: &Path,
    manifest: &[u8],
    graph_hash: &str,
    bindings: &BTreeMap<String, String>,
    tensor_encodings: &BTreeMap<String, TensorEncoding>,
    record_pins: bool,
    cancel: &AtomicBool,
) -> Result<Admission> {
    let mut reader = BoundReader::new(path, cancel)?;
    let mut digest = Sha256::new_with_prefix(manifest);
    let mut pins = Vec::new();
    if record_pins {
        pins.push((
            "blend.json".into(),
            manifest.len() as u64,
            format!("{:x}", digest.clone().finalize()),
        ));
    }
    digest.update(graph_hash.as_bytes());

    let mut tensors = BTreeMap::new();
    let mut tsv = None;
    for (name, expected) in bindings {
        if (name != "tensors.tsv" && !name.strip_suffix(".bin").is_some_and(is_sha256))
            || !is_sha256(expected)
        {
            return Err(Error::Message("unsafe bundle binding".into()));
        }
        let encoding = tensor_encodings.get(name).copied();
        let mut valid = true;
        let mut index = (name == "tensors.tsv").then(Vec::new);
        let file = reader.inspect(
            name,
            expected,
            "bundle file escaped snapshot",
            "bundle checksum mismatch",
            |offset, bytes| {
                if let Some(index) = &mut index {
                    index.extend_from_slice(bytes);
                } else if let Some(encoding) = encoding {
                    valid = valid && encoding.valid(offset, bytes);
                }
            },
        )?;
        digest.update(name.as_bytes());
        digest.update(file.sha);
        if record_pins {
            pins.push((name.clone(), file.size, expected.clone()));
        }
        if let Some(index) = index {
            tsv = Some(index);
        } else if encoding.is_some() {
            tensors.insert(name.clone(), (file.size, valid));
        }
    }
    Ok(Admission {
        digest: format!("{:x}", digest.finalize()),
        pins,
        tensors,
        tsv,
    })
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
