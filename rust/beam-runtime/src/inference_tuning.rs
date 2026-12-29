//! Inference calibration control, process lifetime, telemetry and selection.
use crate::{
    inference::{common_repeats, sample_protocol, validate_receipt, Batch, InferencePool},
    inference_comparison::{pair_timing, valid_pair, Capture, PairTiming},
    inference_cost::ProbeCosts,
    telemetry::{Receipt, Telemetry},
    Error, Result,
};
use beam_core::{
    calibration::{Estimate, Measurement},
    inference::{coarse_batches, select_inference, select_observed_inference},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

pub use crate::inference_comparison::{ReplayForecast, ReplayInterval};
pub const INFERENCE_TRIAL_POLICY: &str = "requested-pair-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TuneConfig {
    /// One explicit decision by the caller. Absent means control only.
    #[serde(default)]
    pub probe_pair: Option<[u64; 2]>,
    #[serde(default)]
    pub probe_start: Option<Vec<u8>>,
    #[serde(default)]
    pub probe_width: Option<u64>,
    pub cap: u64,
    pub parents: u64,
    pub world: u32,
    pub capacity_bootstrap: bool,
    pub shared_batch: Option<u64>,
    pub device_indices: Vec<u32>,
    pub gpu_uuids: Vec<String>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ProbeResult {
    pub batch: Batch,
    pub telemetry: Receipt,
}
pub trait InferenceEvaluator {
    fn measure(&mut self, batch: u64, parents: u64, timeout: Duration) -> Result<ProbeResult>;
    fn capacity(&self) -> u64;
    fn starts(&self) -> u64;
    fn resident(&self) -> bool {
        false
    }
    fn prepare_comparison(&mut self, _config: &TuneConfig) -> Result<()> {
        Ok(())
    }
    fn keys_agree(&self, _deadline: Instant) -> Result<bool> {
        Ok(false)
    }
    fn close(&mut self) -> Result<()>;
}
struct PoolEvaluator<'a> {
    pool: &'a mut InferencePool,
    capture: Option<Capture>,
}
impl InferenceEvaluator for PoolEvaluator<'_> {
    fn measure(&mut self, batch: u64, parents: u64, timeout: Duration) -> Result<ProbeResult> {
        let telemetry = Telemetry::start()?;
        let rows = self.pool.measure(batch, parents, timeout);
        let telemetry = telemetry.finish()?;
        let result = ProbeResult {
            batch: rows?,
            telemetry,
        };
        crate::atomic_json(
            &self
                .pool
                .log_directory()
                .join(format!("batch-{batch}-receipt.json")),
            &result,
        )?;
        Ok(result)
    }
    fn capacity(&self) -> u64 {
        self.pool.capacity()
    }
    fn starts(&self) -> u64 {
        self.pool.starts()
    }
    fn resident(&self) -> bool {
        self.pool.resident()
    }
    fn prepare_comparison(&mut self, config: &TuneConfig) -> Result<()> {
        self.capture = self.pool.prepare_comparison(config)?;
        Ok(())
    }
    fn keys_agree(&self, deadline: Instant) -> Result<bool> {
        match &self.capture {
            Some(capture) => capture.keys_agree(|| self.pool.remaining(deadline).map(drop)),
            None => Ok(false),
        }
    }
    fn close(&mut self) -> Result<()> {
        self.pool.close()
    }
}
impl InferencePool {
    pub fn tune(&mut self, config: &TuneConfig, timeout: Duration) -> Result<Selection> {
        self.tune_scope(config, timeout, ProbeScope::Sweep)
    }

    pub(crate) fn tune_scope(
        &mut self,
        config: &TuneConfig,
        timeout: Duration,
        scope: ProbeScope,
    ) -> Result<Selection> {
        if config.parents != self.parents() || config.world != self.world() {
            return Err(Error::Message(
                "tuning workload does not match its inference pool".into(),
            ));
        }
        if let Some(batch) = config.shared_control(scope) {
            self.prefer_initial_workspace(batch);
        }
        let mut evaluator = PoolEvaluator { pool: self, capture: None };
        let mut selection = tune_owned(&mut evaluator, config, timeout, scope)?;
        selection.capacity_limited_search |= self.workspace_limited;
        crate::atomic_json(
            &self.log_directory().join("inference-selection.json"),
            &selection,
        )?;
        Ok(selection)
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Selection {
    pub search_policy: String,
    #[serde(default)]
    pub trial_policy: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_pair: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_forecast: Option<ReplayForecast>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_promoted: Option<bool>,
    pub phase: String,
    pub parent_batch: u64,
    pub reserve_bytes: u64,
    pub estimate: Estimate,
    pub records: Vec<Value>,
    pub measurements: Vec<Measurement>,
    pub rejected: BTreeMap<String, String>,
    pub stat_rejected: BTreeMap<String, String>,
    pub gpu_telemetry: BTreeMap<String, Receipt>,
    pub coarse_candidates: Vec<u64>,
    pub refinement_candidates: Vec<u64>,
    pub calibration_wall_seconds: f64,
    pub probe_process_starts: u64,
    pub capacity_limited_search: bool,
    pub shared_profile_validated: bool,
    pub measured_candidates: Vec<u64>,
    pub pipeline_verified: bool,
    pub cache_hit: bool,
}
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ProbeScope {
    Sweep,
    // A single fresh workspace and measurement. Only capacity errors can
    // advance the outer fixed-width recovery iterator.
    Recovery,
}

impl TuneConfig {
    fn shared_control(&self, scope: ProbeScope) -> Option<u64> {
        self.shared_batch.filter(|b| {
            scope == ProbeScope::Sweep
                && self.probe_pair.is_none()
                && !self.capacity_bootstrap
                && (1..=self.cap).contains(b)
        })
    }
}

pub fn tune_inference(
    evaluator: &mut impl InferenceEvaluator,
    config: &TuneConfig,
    timeout: Duration,
) -> Result<Selection> {
    tune_owned(evaluator, config, timeout, ProbeScope::Sweep)
}

fn tune_owned(
    evaluator: &mut impl InferenceEvaluator,
    config: &TuneConfig,
    timeout: Duration,
    scope: ProbeScope,
) -> Result<Selection> {
    let started = Instant::now();
    let result = tune(evaluator, config, timeout, scope);
    let cleanup = evaluator.close();
    if matches!(result, Err(Error::CapacityRejected(_))) {
        cleanup?;
        return result;
    }
    let mut selection = result?;
    cleanup?;
    selection.probe_process_starts = evaluator.starts();
    selection.calibration_wall_seconds = started.elapsed().as_secs_f64();
    Ok(selection)
}
fn tune(
    evaluator: &mut impl InferenceEvaluator,
    config: &TuneConfig,
    timeout: Duration,
    scope: ProbeScope,
) -> Result<Selection> {
    let recovery = scope == ProbeScope::Recovery;
    if config.cap == 0
        || config.cap > evaluator.capacity()
        || config.cap > beam_core::inference::MAX_PROBE_BATCH
        || config.parents < config.cap
        || config.parents > u32::MAX as u64
        || config.world == 0
        || config.world > 65535
        || config.device_indices.len() != config.world as usize
        || timeout.is_zero()
        || config.device_indices.iter().collect::<BTreeSet<_>>().len() != config.world as usize
    {
        return Err(Error::Message(
            "invalid inference tuning bounds/workload/devices".into(),
        ));
    }
    let pair = config.probe_pair;
    if pair.is_some_and(|p| {
        recovery || config.capacity_bootstrap || !valid_pair(p, config.cap, config.probe_width, config.world)
    }) || config.probe_width == Some(0)
    {
        return Err(Error::Message("invalid requested inference comparison".into()));
    }
    let started = Instant::now();
    let deadline = started
        .checked_add(timeout)
        .ok_or_else(|| Error::Message("inference deadline overflow".into()))?;
    let mut costs = ProbeCosts::default();
    let mut usable = false;
    let shared = config.shared_control(scope);
    let mut proposals = if let Some(batches) = pair {
        evaluator.prepare_comparison(config)?;
        batches.to_vec()
    } else if recovery {
        vec![config.cap]
    } else {
        // These are fallbacks for an unusable control, not paid challengers.
        coarse_batches(config.cap)?
    };
    if let Some(batch) = shared {
        // Only a capacity rejection reaches the next proposal. Visit the
        // smaller part of the descending ladder first. Keep larger shapes
        // as fallbacks because a change of kernel can lower workspace use.
        proposals.retain(|v| *v != batch);
        let larger = proposals.partition_point(|&v| v > batch);
        proposals.rotate_left(larger);
        proposals.insert(0, batch);
    }
    // A successful shared control must not mark an untried cap as rejected.
    let baseline = proposals[0].to_string();
    let mut coarse = Vec::new();
    let mut samples = Vec::new();
    let mut records = Vec::new();
    let mut rejected = BTreeMap::new();
    let mut reserves = BTreeMap::new();
    let mut telemetry_records = BTreeMap::new();
    let mut capacity_limited = false;
    let mut shared_used = false;
    let mut declared = None;
    for (current, batch) in proposals.into_iter().enumerate() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let launches = config.parents.div_ceil(batch);
        if remaining.is_zero()
            || (usable && costs.predict(launches).is_some_and(|t| t > remaining.as_secs_f64()))
        {
            if !usable {
                return Err(Error::ProbeTimeout("inference calibration"));
            }
            rejected.insert(batch.to_string(), "insufficient comparison time".into());
            break;
        }
        coarse.push(batch);
        if batch > evaluator.capacity() {
            rejected.insert(
                batch.to_string(),
                "batch exceeds reduced inference capacity".into(),
            );
            capacity_limited = true;
            continue;
        }
        let starts = evaluator.starts();
        let probe_started = Instant::now();
        let probe = match evaluator.measure(batch, config.parents, remaining) {
            Ok(result) => result,
            Err(error @ Error::ProbeTimeout(_)) if usable => {
                rejected.insert(batch.to_string(), error.to_string());
                break;
            }
            Err(error) => return Err(error),
        };
        let name = batch.to_string();
        for row in &probe.batch.rows {
            let rank = row["device"]
                .as_u64()
                .filter(|r| *r < config.world as u64)
                .ok_or_else(|| Error::Message("invalid inference receipt rank".into()))?;
            validate_receipt(row, rank as u32, batch, config.parents)?;
        }
        let ranks: BTreeSet<_> = probe
            .batch
            .rows
            .iter()
            .filter_map(|r| r["device"].as_u64())
            .collect();
        if ranks.len() != probe.batch.rows.len() {
            return Err(Error::Message("duplicate inference receipt rank".into()));
        }
        let failures = &probe.batch.failures;
        if !failures.is_empty() {
            rejected.insert(
                name.clone(),
                failures
                    .iter()
                    .map(|f| format!("rank {}: {}", f.rank, f.error))
                    .collect::<Vec<_>>()
                    .join("; "),
            );
        }
        capacity_limited |= failures.iter().any(|f| f.capacity);
        let verified = probe
            .telemetry
            .verified(&config.gpu_uuids, &config.device_indices);
        telemetry_records.insert(name.clone(), probe.telemetry);
        let complete = probe.batch.rows.len() == config.world as usize && failures.is_empty();
        if (recovery || pair.is_some()) && !complete {
            let detail = rejected.get(&name).cloned().unwrap_or_else(|| {
                format!("incomplete inference cohort at batch {batch}")
            });
            if usable && !failures.is_empty() && failures.iter().all(|f| f.capacity) {
                break;
            }
            return Err(if !failures.is_empty() && failures.iter().all(|f| f.capacity) {
                Error::CapacityRejected(detail)
            } else {
                Error::Message(detail)
            });
        }
        if recovery && !verified {
            return Err(Error::Message(
                "inference recovery GPU telemetry missing, incomplete or throttled".into(),
            ));
        }
        if complete {
            let sampling = common_repeats(&probe.batch.rows)?;
            if usable && declared != sampling {
                return Err(Error::Message("mixed inference sample protocols or lengths".into()));
            }
            declared = sampling;
            if !verified {
                rejected.insert(
                    name.clone(),
                    "GPU telemetry missing, incomplete or throttled".into(),
                );
            }
            // Raw receipts retain arrival order. Public measurements
            // always index the rank-local times by communicator rank.
            let mut ordered: Vec<_> = probe.batch.rows.iter().collect();
            ordered.sort_unstable_by_key(|r| r["device"].as_u64());
            let repeats = declared.unwrap_or_else(|| {
                ordered.iter().map(|r| r["seconds"].as_array().unwrap().len()).min().unwrap()
            });
            for repeat in 0..repeats {
                samples.push(Measurement {
                    profile: name.clone(),
                    parents: config.parents * config.world as u64,
                    seconds_by_rank: ordered
                        .iter()
                        .map(|r| r["seconds"][repeat].as_f64().unwrap())
                        .collect(),
                    correctness_passed: true,
                    memory_admitted: true,
                    throttled: !verified,
                });
            }
            let peak = probe
                .batch
                .rows
                .iter()
                .map(|r| crate::inference::rank_reserve(r)
                    .ok_or_else(|| Error::Message("invalid inference memory observation".into())))
                .try_fold(0u64, |peak, row| row.map(|value| peak.max(value)))?;
            reserves.insert(name.clone(), peak);
        } else if failures.is_empty() || failures.iter().any(|f| !f.capacity) {
            // Only an identified capacity rejection authorizes descent.
            // Retrying a smaller shape cannot repair a broken rank.
            return Err(Error::Message(format!(
                "inference control failed at batch {batch}, inspect rank logs"
            )));
        }
        records.extend(probe.batch.rows);
        if complete && sample_protocol(declared).estimate(&name, &samples).is_ok() {
            usable = true;
            // Count complete transactions including validation and telemetry.
            // Session setup and restarts do not recur on a warm pool.
            if !evaluator.resident() || evaluator.starts() == starts {
                costs.observe(launches, probe_started.elapsed().as_secs_f64());
            }
            shared_used = current == 0 && shared == Some(batch);
            if pair.is_none() {
                // The caller must price and issue any additional comparison.
                break;
            }
        } else if complete && !usable {
            return Err(Error::Message(format!(
                "inference control at batch {batch} did not pass telemetry and timing checks"
            )));
        }
    }
    let mut comparison_status = None;
    let mut comparison_forecast = None;
    let mut comparison_promoted = None;
    let (estimate, stat_rejected) = if let Some(batches @ [incumbent, challenger]) = pair {
        let protocol = sample_protocol(declared);
        let control = protocol.estimate(&baseline, &samples)?;
        let name = challenger.to_string();
        let candidate = protocol.estimate(&name, &samples);
        let status = if candidate.is_err() {
            "incomplete"
        } else if let (Some(_), Some(width)) = (&config.probe_start, config.probe_width) {
            let timing = pair_timing(batches, width, config.world, config.parents, &records)?;
            if matches!(timing, PairTiming::Incompatible) {
                "executor_mismatch"
            } else if matches!(timing, PairTiming::MissingEagerTiming) {
                "missing_eager_timing"
            } else {
                if let PairTiming::Forecast(forecast) = timing {
                    comparison_forecast = Some(forecast);
                }
                match evaluator.keys_agree(deadline) {
                    Ok(true) if Instant::now() < deadline => "keys_equal",
                    Ok(true) | Err(Error::ProbeTimeout(_)) => "comparison_timeout",
                    Ok(false) => "different_or_missing_keys",
                    Err(error) => return Err(error),
                }
            }
        } else {
            "different_or_missing_keys"
        };
        let separated = match &comparison_forecast {
            Some(f) => f.by_batch[&challenger].high_seconds < f.by_batch[&incumbent].low_seconds,
            None => candidate.as_ref().is_ok_and(|other| other.high < control.low),
        };
        let promote = status == "keys_equal" && separated;
        comparison_promoted = Some(promote);
        comparison_status = Some(status.to_owned());
        if promote {
            (candidate?, BTreeMap::new())
        } else {
            let reason = match status {
                "keys_equal" if comparison_forecast.as_ref()
                    .is_some_and(|f| f.kind == crate::inference_comparison::EAGER_KIND) =>
                    "no separated eager dispatch forecast gain",
                "keys_equal" if comparison_forecast.is_some() => "no separated replay forecast gain",
                "keys_equal" => "no separated measured gain",
                _ => status,
            };
            (control, BTreeMap::from([(name, reason.to_owned())]))
        }
    } else if let Some(repeats) = declared {
        select_observed_inference(&samples, &baseline, repeats)?
    } else {
        select_inference(&samples, &baseline)?
    };
    let parent_batch = estimate
        .profile
        .parse()
        .map_err(|_| Error::Message("invalid selected inference batch".into()))?;
    let reserve_bytes = reserves[&estimate.profile];
    let measured_candidates = samples
        .iter()
        .filter_map(|r| r.profile.parse().ok())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(Selection {
        search_policy: beam_core::inference::INFERENCE_BATCH_POLICY.into(),
        trial_policy: INFERENCE_TRIAL_POLICY.into(),
        probe_pair: pair,
        comparison_status,
        comparison_forecast,
        comparison_promoted,
        phase: "inference_verified".into(),
        parent_batch,
        reserve_bytes,
        estimate,
        records,
        measurements: samples,
        rejected,
        stat_rejected,
        gpu_telemetry: telemetry_records,
        coarse_candidates: coarse,
        refinement_candidates: Vec::new(),
        calibration_wall_seconds: started.elapsed().as_secs_f64(),
        probe_process_starts: 0,
        capacity_limited_search: capacity_limited,
        shared_profile_validated: shared_used,
        measured_candidates,
        pipeline_verified: false,
        cache_hit: false,
    })
}

#[cfg(test)]
#[path = "inference_recovery_tests.rs"]
mod recovery_tests;
