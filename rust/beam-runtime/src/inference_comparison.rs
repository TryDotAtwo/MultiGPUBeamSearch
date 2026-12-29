//! The helper writes raw int32 scores in (parent, move) order after timing.
//! An explicitly requested comparison is diagnostic until every rank agrees.
use crate::{inference_tuning::TuneConfig, Error, Result};
use beam_core::calibration::Measurement;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

pub(crate) type Counts = BTreeMap<String, BTreeSet<u64>>;

pub(crate) fn valid_pair(
    [control, candidate]: [u64; 2],
    cap: u64,
    width: Option<u64>,
    world: u32,
) -> bool {
    // Direct pools can have a larger workspace than this request. Neither
    // proposal may exceed the actual largest quota or the local index ABI.
    let limit = match width {
        Some(width) => {
            let n = width.div_ceil(u64::from(world));
            if n > u64::from(u32::MAX) {
                return false;
            }
            cap.min(n)
        }
        None => cap, // Diagnostic only. No shape or key-based promotion.
    };
    control != candidate && (1..=limit).contains(&control) && (1..=limit).contains(&candidate)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ReplayInterval {
    pub probe_replays: u64,
    pub rank_replays: u64,
    pub low_seconds: f64,
    pub median_seconds: f64,
    pub high_seconds: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ReplayForecast {
    pub kind: String,
    pub width: u64,
    pub world: u32,
    pub parents_per_rank: u64,
    pub largest_rank_parents: u64,
    pub by_batch: BTreeMap<u64, ReplayInterval>,
}

pub(crate) enum PairTiming {
    Incompatible,
    Measured,
    Forecast(ReplayForecast),
}

/// The native CUDA graph is captured for the full batch. Updating the
/// valid row count on a tail still replays that graph. Eager execution
/// can instead narrow the forward itself and has no such extrapolation.
pub(crate) fn pair_timing(
    config: &TuneConfig,
    pair: [u64; 2],
    width: u64,
    records: &[Value],
    samples: &[Measurement],
) -> Result<PairTiming> {
    // tune() already verified the complete, distinct rank receipts and
    // accepted both timing cohorts. A missing tag is the ensemble protocol.
    let executor = records.first().and_then(|r| r.get("executor"));
    if records.len() != 2 * config.world as usize
        || records.iter().any(|row| row.get("executor") != executor)
        || executor.is_some_and(|tag| tag.as_str().unwrap_or_default().is_empty())
    {
        return Ok(PairTiming::Incompatible);
    }
    if executor.and_then(Value::as_str) != Some("native_cuda_graph") {
        return Ok(PairTiming::Measured);
    }
    let largest_rank_parents = width.div_ceil(u64::from(config.world));
    let mut by_batch = BTreeMap::new();
    for batch in pair {
        let name = batch.to_string();
        let probe_replays = config.parents.div_ceil(batch);
        let rank_replays = largest_rank_parents.div_ceil(batch);
        let mut times = Vec::new();
        for row in samples.iter().filter(|s| s.profile == name) {
            // Estimate the longest rank for each synchronized repeat.
            // Keep the measured rows and their per-parent estimate intact.
            let slowest = row.seconds_by_rank.iter().copied().fold(0., f64::max);
            let seconds = slowest * rank_replays as f64 / probe_replays as f64;
            if !seconds.is_finite() || seconds <= 0. {
                return Err(Error::Message("invalid CUDA graph replay forecast".into()));
            }
            times.push(seconds);
        }
        times.sort_by(f64::total_cmp);
        let len = times.len();
        if len == 0 {
            return Err(Error::Message("empty CUDA graph timing cohort".into()));
        }
        let mid = len / 2;
        let median_seconds = if len % 2 == 0 {
            times[mid - 1] * 0.5 + times[mid] * 0.5
        } else {
            times[mid]
        };
        by_batch.insert(batch, ReplayInterval {
            probe_replays,
            rank_replays,
            low_seconds: times[0],
            median_seconds,
            high_seconds: times[len - 1],
        });
    }
    Ok(PairTiming::Forecast(ReplayForecast {
        kind: "native_cuda_graph_largest_rank_replay_forecast".into(),
        width,
        world: config.world,
        parents_per_rank: config.parents,
        largest_rank_parents,
        by_batch,
    }))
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
