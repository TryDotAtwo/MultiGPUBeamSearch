//! The helper writes raw int32 scores in (parent, move) order after timing.
//! An explicitly requested comparison is diagnostic until every rank agrees.
use crate::{inference_tuning::TuneConfig, Error, Result};
use beam_core::planning::rank_frontier_quotas;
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rank_replays_by_rank: Vec<u64>,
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
    MissingEagerTiming,
    Measured,
    Forecast(ReplayForecast),
}

pub(crate) const REPLAY_KIND: &str = "native_cuda_graph_rank_replay_forecast";
pub(crate) const EAGER_KIND: &str = "libtorch_eager_rank_dispatch_forecast";

/// Called after rank receipt validation. The benchmark gives every worker
/// P parents. In the search, rank r executes ceil(quota[r] / B) replays.
/// Project each repeat before taking its maximum, including zero-work ranks.
fn replay_interval(records: &[Value], width: u64, world: u32, batch: u64) -> Result<ReplayInterval> {
    let invalid = || Error::Message("invalid CUDA graph replay cohort".into());
    let mut rows: Vec<_> = records
        .iter()
        .filter(|row| row["batch"].as_u64() == Some(batch))
        .collect();
    if width == 0 || world == 0 || rows.len() != world as usize || batch == 0 {
        return Err(invalid());
    }
    // The helper's device field is the communicator rank. device_indices
    // names physical devices for telemetry, not the ordering of arrivals.
    rows.sort_unstable_by_key(|row| row["device"].as_u64());
    let parents = rows[0]["parents"].as_u64().filter(|&p| p >= batch).ok_or_else(invalid)?;
    let declared = crate::inference::receipt_repeats(rows[0])?;
    let probe_replays = parents.div_ceil(batch);
    let rank_replays_by_rank: Vec<_> = rank_frontier_quotas(width, world)
        .map(|quota| quota.div_ceil(batch))
        .collect();
    let mut times = Vec::<f64>::new();
    for (rank, row) in rows.into_iter().enumerate() {
        if row["device"].as_u64() != Some(rank as u64)
            || row["parents"].as_u64() != Some(parents)
            || row["executor"] != "native_cuda_graph"
        {
            return Err(invalid());
        }
        let raw = row["seconds"].as_array().ok_or_else(invalid)?;
        if crate::inference::receipt_repeats(row)? != declared
            || declared.is_some_and(|n| raw.len() != n)
        {
            return Err(invalid());
        }
        if rank == 0 {
            times.resize(raw.len(), 0.);
        }
        // A spare legacy repeat may be dropped. Declared series are exact.
        times.truncate(raw.len());
        for (critical, value) in times.iter_mut().zip(raw) {
            let seconds = value.as_f64().ok_or_else(invalid)?;
            let scaled = seconds * rank_replays_by_rank[rank] as f64 / probe_replays as f64;
            if !seconds.is_finite() || seconds <= 0. || !scaled.is_finite() {
                return Err(invalid());
            }
            *critical = (*critical).max(scaled);
        }
    }
    interval(times, probe_replays, rank_replays_by_rank).ok_or_else(invalid)
}

fn interval(
    mut times: Vec<f64>,
    probe_replays: u64,
    rank_replays_by_rank: Vec<u64>,
) -> Option<ReplayInterval> {
    times.sort_by(f64::total_cmp);
    let len = times.len();
    if len == 0 || times[0] <= 0. {
        return None;
    }
    let mid = len / 2;
    let median_seconds = if len % 2 == 0 {
        times[mid - 1] * 0.5 + times[mid] * 0.5
    } else {
        times[mid]
    };
    Some(ReplayInterval {
        probe_replays,
        rank_replays: *rank_replays_by_rank.iter().max()?,
        rank_replays_by_rank,
        low_seconds: times[0],
        median_seconds,
        high_seconds: times[len - 1],
    })
}

/// Reprice the admitted shape at the actual width of a full-step probe.
/// Eager and legacy receipts have no fixed replay model.
pub(crate) fn selected_replay(data: &Value, width: u64) -> Result<Option<ReplayInterval>> {
    let invalid = || Error::Message("missing selected inference cohort".into());
    let batch = data["parent_batch"].as_u64().ok_or_else(invalid)?;
    let records = data["records"].as_array().ok_or_else(invalid)?;
    let mut selected = records.iter().filter(|r| r["batch"].as_u64() == Some(batch));
    let first = selected.next().ok_or_else(invalid)?;
    if first["executor"] != "native_cuda_graph"
        && !selected.any(|r| r["executor"] == "native_cuda_graph")
    {
        return Ok(None);
    }
    let world = data["signature"]["world_size"]
        .as_u64()
        .and_then(|w| u32::try_from(w).ok())
        .ok_or_else(invalid)?;
    if crate::inference::signature_repeats(&data["signature"])?
        != crate::inference::receipt_repeats(first)?
    {
        return Err(invalid());
    }
    replay_interval(records, width, world, batch).map(Some)
}

/// One eager probe processes P rows. If it ends on a short dispatch,
/// its group time does not identify the cost of a full dispatch.
#[derive(Clone, Copy)]
enum EagerPlan {
    Groups(u64),
    Split { full: u64, tail: u64 },
}

fn eager_plan(quota: u64, parents: u64, batch: u64) -> EagerPlan {
    if quota == 0 || quota == parents || (parents % batch == 0 && quota % parents == 0) {
        EagerPlan::Groups(quota / parents)
    } else {
        EagerPlan::Split { full: quota / batch, tail: quota % batch }
    }
}

/// The common manifest needs the union of shapes for the two possible
/// quota sizes. The projection below still uses the *ordered* rank quotas.
pub(crate) fn eager_dispatch_counts(
    pair: [u64; 2],
    width: u64,
    world: u32,
    parents: u64,
) -> Counts {
    let world = u64::from(world);
    let mut counts = Counts::new();
    for batch in pair {
        let mut needed = BTreeSet::new();
        for quota in [width / world, width.div_ceil(world)] {
            if let EagerPlan::Split { full, tail } = eager_plan(quota, parents, batch) {
                if full > 0 && parents % batch != 0 {
                    needed.insert(batch);
                }
                if tail > 0 {
                    needed.insert(tail);
                }
            }
        }
        if !needed.is_empty() {
            counts.insert(batch.to_string(), needed);
        }
    }
    counts
}

fn eager_interval(
    records: &[Value],
    width: u64,
    world: u32,
    parents: u64,
    batch: u64,
    captured: &BTreeSet<u64>,
) -> Option<ReplayInterval> {
    let mut rows: Vec<_> = records
        .iter()
        .filter(|row| row["batch"].as_u64() == Some(batch))
        .collect();
    if rows.len() != world as usize {
        return None;
    }
    rows.sort_unstable_by_key(|row| row["device"].as_u64());
    let mut times = Vec::<f64>::new();
    let mut launches = Vec::with_capacity(rows.len());
    let ranked = rows.into_iter().zip(rank_frontier_quotas(width, world));
    for (rank, (row, quota)) in ranked.enumerate() {
        // Admission can receive a serialized pair. Bind both cohorts,
        // including the unselected control, to the same rank and workload.
        crate::inference::validate_receipt(row, rank as u32, batch, parents).ok()?;
        let raw = row["seconds"].as_array()?;
        let mut dispatch = BTreeMap::new();
        if let Some(extra) = row.get("eager_dispatch_seconds") {
            for (key, values) in extra.as_object()? {
                let count = key.parse::<u64>().ok()?;
                let samples = values.as_array()?;
                if count.to_string() != key.as_str()
                    || !captured.contains(&count)
                    || samples.len() != raw.len()
                    || samples.iter().any(|t| !t.as_f64().is_some_and(|s| s.is_finite() && s > 0.))
                {
                    return None;
                }
                dispatch.insert(count, samples);
            }
        }
        launches.push(quota.div_ceil(batch));
        if rank == 0 {
            times.resize(raw.len(), 0.);
        }
        times.truncate(raw.len());
        let plan = eager_plan(quota, parents, batch);
        for (i, critical) in times.iter_mut().enumerate() {
            let measured = raw[i].as_f64()?;
            let timed = |n: u64| dispatch.get(&n)?.get(i)?.as_f64();
            let seconds = match plan {
                EagerPlan::Groups(groups) => measured * groups as f64,
                EagerPlan::Split { full, tail } => {
                    let unit = if full == 0 {
                        0.
                    } else if parents % batch == 0 {
                        measured / (parents / batch) as f64
                    } else {
                        timed(batch)?
                    };
                    unit * full as f64 + if tail == 0 { 0. } else { timed(tail)? }
                }
            };
            if !seconds.is_finite() || (quota > 0 && seconds <= 0.) {
                return None;
            }
            *critical = (*critical).max(seconds);
        }
    }
    interval(times, parents.div_ceil(batch), launches)
}

/// A missing executor tag is the legacy ensemble protocol. Older eager helpers
/// can still support the exact measured workload and whole measured groups.
pub(crate) fn pair_timing(
    pair: [u64; 2],
    width: u64,
    world: u32,
    parents: u64,
    records: &[Value],
) -> Result<PairTiming> {
    let Some(first) = records.first() else {
        return Ok(PairTiming::Incompatible);
    };
    let executor = first.get("executor");
    if records.len() != 2 * world as usize
        || records.iter().any(|row| {
            row.get("executor") != executor
                || row.get("sample_protocol") != first.get("sample_protocol")
                || row.get("repeats") != first.get("repeats")
                || row.get("key_protocol") != first.get("key_protocol")
                || (first.get("key_protocol").is_some() && row.get("readout") != first.get("readout"))
        })
        || executor.is_some_and(|tag| tag.as_str().unwrap_or_default().is_empty())
    {
        return Ok(PairTiming::Incompatible);
    }
    let graph = executor.and_then(Value::as_str) == Some("native_cuda_graph");
    let mut by_batch = BTreeMap::new();
    if graph {
        for batch in pair {
            by_batch.insert(batch, replay_interval(records, width, world, batch)?);
        }
    } else {
        if width == parents * u64::from(world) {
            return Ok(PairTiming::Measured);
        }
        if executor.is_some_and(|tag| tag != "libtorch_eager") {
            return Ok(PairTiming::Incompatible);
        }
        let captured = counts(pair, width, world, parents);
        for batch in pair {
            let Some(timing) = eager_interval(
                records,
                width,
                world,
                parents,
                batch,
                &captured[&batch.to_string()],
            ) else {
                return Ok(PairTiming::MissingEagerTiming);
            };
            by_batch.insert(batch, timing);
        }
    }
    Ok(PairTiming::Forecast(ReplayForecast {
        kind: (if graph { REPLAY_KIND } else { EAGER_KIND }).into(),
        width,
        world,
        parents_per_rank: parents,
        largest_rank_parents: width.div_ceil(u64::from(world)),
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
    fn graph_probe_budget_uses_noncontiguous_quotas_and_common_repeats() -> Result<()> {
        // At width two only ranks 0 and 2 replay. Their peak alternates
        // across repeats. A spare repeat on one rank supplies no evidence.
        let mut data = json!({"signature":{"world_size":4},"parent_batch":1,"records":[]});
        for (rank, times) in [
            vec![6., 2., 6., 2., 6., 500.],
            vec![200.; 5],
            vec![2., 8., 2., 8., 2.],
            vec![200.; 5],
        ].into_iter().enumerate() {
            data["records"].as_array_mut().unwrap().push(json!({
                "device":rank, "batch":1, "parents":2,
                "executor":"native_cuda_graph", "seconds":times
            }));
        }
        let small = selected_replay(&data, 2)?.unwrap();
        assert_eq!(small.rank_replays_by_rank, [1, 0, 1, 0]);
        assert_eq!((small.low_seconds, small.median_seconds, small.high_seconds), (3., 3., 4.));
        let larger = selected_replay(&data, 6)?.unwrap();
        assert_eq!(larger.rank_replays_by_rank, [2, 1, 2, 1]);
        assert_eq!(larger.median_seconds, 100.);
        data["records"].as_array_mut().unwrap().pop();
        assert!(selected_replay(&data, 2).is_err());
        Ok(())
    }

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
        // Rank 0 is timed directly. Only rank 1's eight rows need new shapes.
        assert_eq!(json!(eager_dispatch_counts(capture.pair, 17, 2, 9)), json!({"3":[2],"5":[3,5]}));
        assert!(!capture.keys_agree(|| Ok(()))?);
        // Devices may round differently. The same rank must
        // reproduce its own control, including repeated rows of a tail.
        for rank in 0..capture.world {
            for b in capture.pair {
                for &n in &capture.counts[&b.to_string()] {
                    let keys: Vec<_> = (0..n)
                        .flat_map(|row| [row as i32 % 2, rank as i32])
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
        let last_key = keys.len() - std::mem::size_of::<i32>();
        keys[last_key] ^= 1;
        fs::write(tail, keys)?;
        assert!(!capture.keys_agree(|| Ok(()))?);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
