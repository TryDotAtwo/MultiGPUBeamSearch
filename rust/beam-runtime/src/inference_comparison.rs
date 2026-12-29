//! The helper writes raw int32 scores in (parent, move) order after timing.
//! An explicitly requested comparison is diagnostic until every rank agrees.
use crate::{inference_tuning::TuneConfig, Result};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

pub(crate) type Counts = BTreeMap<String, BTreeSet<u64>>;

pub(crate) fn valid_pair([control, candidate]: [u64; 2], cap: u64) -> bool {
    control != candidate && (1..=cap).contains(&control) && (1..=cap).contains(&candidate)
}

pub(crate) fn counts(pair: [u64; 2], width: u64, world: u32, parents: u64) -> Counts {
    let ranks = u64::from(world);
    let quotas = [width / ranks, width.div_ceil(ranks), parents, pair[0].max(pair[1])];
    pair.into_iter()
        .map(|b| {
            let mut lengths = BTreeSet::from([1, b]);
            lengths.extend(quotas.iter().map(|&n| n % b).filter(|&tail| tail != 0));
            (b.to_string(), lengths)
        })
        .collect()
}

pub(crate) struct Capture {
    inputs: PathBuf,
    world: u32,
    pair: [u64; 2],
    period: usize,
    stride: usize,
    pub(crate) counts: Counts,
}

impl Capture {
    pub(crate) fn prepare(inputs: &Path, config: &TuneConfig) -> Option<Self> {
        let pair = config.probe_pair?;
        let width = config.probe_width.filter(|&n| n > 0)?;
        let root = config.probe_start.as_ref().filter(|s| !s.is_empty())?;
        // InferencePool.tune also accepts caller-owned direct inputs. Only
        // trust an unambiguous manifest with the actual root at position zero.
        let mut paths = ["calibration.json", "ensemble.json"]
            .into_iter()
            .map(|name| inputs.join(name))
            .filter(|path| path.is_file());
        let file = File::open(paths.next()?).ok()?;
        if paths.next().is_some() {
            return None;
        }
        let manifest: Value = serde_json::from_reader(file).ok()?;
        let samples = manifest["calibration_states"].as_array()?;
        let period = samples.len();
        let moves = manifest["generators"].as_array()?.len();
        if samples.first()? != &json!(root)
            || period as u64 > pair[0].min(pair[1])
            || moves == 0
        {
            return None;
        }
        let capture = Self {
            inputs: inputs.to_owned(),
            world: config.world,
            pair,
            period,
            stride: moves.checked_mul(std::mem::size_of::<i32>())?,
            counts: counts(pair, width, config.world, config.parents),
        };
        // A reused directory must never supply evidence for a new probe.
        // Do not overwrite caller-owned files or infer freshness from mtime.
        for rank in 0..capture.world {
            for batch in pair {
                for &n in &capture.counts[&batch.to_string()] {
                    match fs::symlink_metadata(capture.path(rank, batch, n)) {
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        _ => return None,
                    }
                }
            }
        }
        Some(capture)
    }

    fn path(&self, rank: u32, batch: u64, n: u64) -> PathBuf {
        self.inputs.join(format!("compare-{rank}-{batch}-{n}.bin"))
    }

    pub(crate) fn keys_agree(&self, check: impl Fn() -> Result<()>) -> Result<bool> {
        let Some(bytes) = self.period.checked_mul(self.stride) else {
            return Ok(false);
        };
        let mut block = vec![0u8; bytes];
        for rank in 0..self.world {
            let mut reference: Option<Vec<u8>> = None;
            for batch in self.pair {
                // Largest count first: it includes a complete input period.
                for &n in self.counts[&batch.to_string()].iter().rev() {
                    check()?;
                    let Ok(mut file) = File::open(self.path(rank, batch, n)) else {
                        return Ok(false);
                    };
                    let Some(mut left) = (n as usize).checked_mul(self.stride) else {
                        return Ok(false);
                    };
                    if !file.metadata().is_ok_and(|m| m.is_file() && m.len() == left as u64) {
                        return Ok(false);
                    }
                    while left > 0 {
                        check()?;
                        let take = bytes.min(left);
                        if file.read_exact(&mut block[..take]).is_err() {
                            return Ok(false);
                        }
                        let expected = reference.get_or_insert_with(|| block.clone());
                        if block[..take] != expected[..take] {
                            return Ok(false);
                        }
                        left -= take;
                    }
                }
            }
        }
        check()?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_covers_repeated_rows_in_the_second_rank_tail() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("beam-pair-{}", std::process::id()));
        fs::create_dir(&dir)?;
        fs::write(
            dir.join("calibration.json"),
            json!({"calibration_states":[[1,0],[0,1]],"generators":[[1,0],[0,1]]}).to_string(),
        )?;
        let mut config: TuneConfig = serde_json::from_value(json!({
            "cap":5,"parents":9,"world":2,"capacity_bootstrap":false,
            "device_indices":[0,1],"gpu_uuids":["a","b"],
            "probe_width":17,"probe_start":[0,1],"probe_pair":[3,5]
        }))?;
        assert!(Capture::prepare(&dir, &config).is_none());
        config.probe_start = Some(vec![1, 0]);
        let capture = Capture::prepare(&dir, &config).unwrap();
        assert_eq!(json!(capture.counts), json!({"3":[1,2,3],"5":[1,3,4,5]}));
        assert!(!capture.keys_agree(|| Ok(()))?);
        for rank in 0..capture.world {
            for b in capture.pair {
                for &n in &capture.counts[&b.to_string()] {
                    let keys: Vec<_> = (0..n)
                        .flat_map(|row| [row as i32 % 2, 7])
                        .flat_map(i32::to_le_bytes)
                        .collect();
                    fs::write(capture.path(rank, b, n), keys)?;
                }
            }
        }
        assert!(capture.keys_agree(|| Ok(()))?);
        assert!(Capture::prepare(&dir, &config).is_none());
        let tail = capture.path(1, 5, 4);
        let mut keys = fs::read(&tail)?;
        *keys.last_mut().unwrap() ^= 1;
        fs::write(tail, keys)?;
        assert!(!capture.keys_agree(|| Ok(()))?);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
