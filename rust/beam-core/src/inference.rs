//! Bounded inference-microbatch policy. Numerical scoring remains native.
use crate::{
    calibration::{select_with_minimum, Estimate, Measurement, SampleProtocol},
    ContractError,
};
use std::collections::{BTreeMap, BTreeSet};
type Result<T> = std::result::Result<T, ContractError>;

/// Public capability for the Python wrappers and the persisted Rust policy.
pub const INFERENCE_BATCH_POLICY: &str = "launch-bisection-v1";

/// One parent generates at least one candidate. A single transaction
/// must fit in either bank and both banks in one signed CUB union.
/// The concrete move count and kernel layout can only tighten this limit.
pub const MAX_PROBE_BATCH: u64 = i32::MAX as u64 / 2;

pub fn coarse_batches(cap: u64) -> Result<Vec<u64>> {
    if !(1..=MAX_PROBE_BATCH).contains(&cap) {
        return Err(ContractError::Invalid("inference cap"));
    }
    // The native cap is a complete workload bound. Cover every smaller
    // scale down to one parent even when no workspace has fitted yet.
    let mut batch = cap;
    let mut batches = vec![batch];
    while batch > 1 {
        batch = batch.div_ceil(2);
        batches.push(batch);
    }
    Ok(batches)
}
pub fn refinement_batches(winner: u64, cap: u64, visited: &BTreeSet<u64>) -> Result<Vec<u64>> {
    if winner == 0 || winner > cap || cap > MAX_PROBE_BATCH {
        return Err(ContractError::Invalid("inference refinement bounds"));
    }
    // Open endpoints make a one-point gap eligible and exclude the
    // winner itself. MAX_PROBE_BATCH leaves room for the upper sentinel.
    let lo = visited.range(1..winner).next_back().copied().unwrap_or(0);
    let hi = visited
        .range(winner + 1..cap + 1)
        .next()
        .copied()
        .unwrap_or(cap + 1);
    Ok([(winner, hi), (lo, winner)]
        .into_iter()
        .filter(|&(a, b)| b - a > 1)
        .map(|(a, b)| a + (b - a) / 2)
        .collect())
}
pub fn capacity_cache_reusable(
    previous: Option<&BTreeMap<String, u64>>,
    current: Option<&BTreeMap<String, u64>>,
) -> bool {
    let (Some(previous), Some(current)) = (previous, current) else {
        return false;
    };
    if previous.is_empty() || current.is_empty() || !previous.keys().eq(current.keys()) {
        return false;
    }
    current
        .iter()
        .all(|(uuid, free_memory)| *free_memory <= previous[uuid])
}

pub fn probe_time_allowance(records: &[Vec<f64>], default: f64) -> Result<f64> {
    if !default.is_finite() {
        return Err(ContractError::Invalid("inference probe default"));
    }
    let mut allowance = default;
    for row in records {
        if row.is_empty() {
            continue;
        }
        if row
            .iter()
            .any(|seconds| !seconds.is_finite() || *seconds <= 0.0)
        {
            return Err(ContractError::Invalid("inference probe timing"));
        }
        let slowest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        allowance = allowance.max(10.0 * slowest + 3.0);
    }
    Ok(allowance)
}

fn compatible_median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[half - 1] + values[half]) / 2.0
    } else {
        values[half]
    }
}

fn compatible_estimate(
    profile: &str,
    samples: &[Measurement],
) -> std::result::Result<Estimate, String> {
    let selected: Vec<_> = samples
        .iter()
        .filter(|sample| sample.profile == profile)
        .collect();
    if selected.len() < SampleProtocol::Legacy.measured_minimum() {
        return Err("insufficient measured repeats".into());
    }
    if selected
        .iter()
        .any(|sample| !sample.correctness_passed || !sample.memory_admitted || sample.throttled)
    {
        return Err("reject incorrect, unadmitted or throttled profile".into());
    }
    let cohorts: BTreeSet<_> = selected
        .iter()
        .map(|sample| (sample.parents, sample.seconds_by_rank.len()))
        .collect();
    if cohorts.len() != 1 {
        return Err("mixed workload or rank cohort".into());
    }

    let mut values = Vec::with_capacity(selected.len());
    for sample in selected {
        if sample.parents == 0 {
            return Err("parent count must be a positive integer".into());
        }
        if sample.seconds_by_rank.is_empty()
            || sample
                .seconds_by_rank
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("all rank timings must be finite and positive".into());
        }
        let slowest = sample
            .seconds_by_rank
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        values.push(slowest / sample.parents as f64);
    }

    let center = compatible_median(&mut values);
    let mut deviations: Vec<_> = values.iter().map(|value| (value - center).abs()).collect();
    let relative_mad = compatible_median(&mut deviations) / center;
    if !relative_mad.is_finite() {
        return Err("nonfinite timing dispersion".into());
    }
    Ok(Estimate {
        profile: profile.into(),
        median: center,
        low: values[0],
        high: values[values.len() - 1],
        relative_mad,
        repeats: values.len(),
    })
}

fn compatible_select(
    samples: &[Measurement],
    baseline: &str,
) -> std::result::Result<(Estimate, BTreeMap<String, String>), String> {
    let cohorts: BTreeSet<_> = samples
        .iter()
        .map(|sample| (sample.parents, sample.seconds_by_rank.len()))
        .collect();
    if cohorts.len() != 1 {
        return Err("all candidates must share workload and rank cohort".into());
    }

    let mut chosen = compatible_estimate(baseline, samples)?;
    let mut rejected = BTreeMap::new();
    let mut valid = Vec::new();
    for profile in samples
        .iter()
        .map(|sample| sample.profile.as_str())
        .collect::<BTreeSet<_>>()
    {
        if profile == baseline {
            continue;
        }
        match compatible_estimate(profile, samples) {
            Ok(estimate) => valid.push(estimate),
            Err(error) => {
                rejected.insert(profile.to_string(), error);
            }
        }
    }
    valid.sort_by(|left, right| {
        left.median
            .total_cmp(&right.median)
            .then_with(|| left.profile.cmp(&right.profile))
    });
    for candidate in valid {
        if candidate.high < chosen.low {
            chosen = candidate;
            break;
        }
        rejected.insert(
            candidate.profile,
            "no statistically separated material gain".into(),
        );
    }
    Ok((chosen, rejected))
}

pub fn select_inference_compatible(
    samples: &[Measurement],
    baseline: &str,
) -> std::result::Result<(Estimate, BTreeMap<String, String>), String> {
    let mut rejected = BTreeMap::new();
    let baseline = match compatible_estimate(baseline, samples) {
        Ok(_) => baseline.to_string(),
        Err(error) => {
            rejected.insert(baseline.to_string(), error);
            let mut valid = Vec::new();
            for profile in samples
                .iter()
                .map(|sample| sample.profile.as_str())
                .collect::<BTreeSet<_>>()
            {
                if profile == baseline {
                    continue;
                }
                match compatible_estimate(profile, samples) {
                    Ok(estimate) => valid.push(estimate),
                    Err(error) => {
                        rejected.insert(profile.to_string(), error);
                    }
                }
            }
            valid.sort_by(|left, right| {
                left.median
                    .total_cmp(&right.median)
                    .then_with(|| left.profile.cmp(&right.profile))
            });
            valid
                .first()
                .ok_or_else(|| "no stable complete inference candidate".to_string())?
                .profile
                .clone()
        }
    };
    let (winner, other_rejected) = compatible_select(samples, &baseline)?;
    rejected.extend(other_rejected);
    Ok((winner, rejected))
}

pub fn select_inference(
    samples: &[Measurement],
    baseline: &str,
) -> Result<(Estimate, BTreeMap<String, String>)> {
    select_by_protocol(samples, baseline, SampleProtocol::Legacy)
}

/// Only the owner of an explicit observed-range receipt may select here.
/// An omitted baseline is possible after OOM. A partial arm is not.
pub fn select_observed_inference(
    samples: &[Measurement],
    baseline: &str,
    repeats: usize,
) -> Result<(Estimate, BTreeMap<String, String>)> {
    let mut counts = BTreeMap::<&str, usize>::new();
    for sample in samples {
        *counts.entry(sample.profile.as_str()).or_default() += 1;
    }
    let protocol = SampleProtocol::ObservedRange;
    if repeats < protocol.measured_minimum() || counts.values().any(|&n| n != repeats) {
        return Err(ContractError::Invalid("incomplete inference timing cohort"));
    }
    select_by_protocol(samples, baseline, protocol)
}

fn select_by_protocol(
    samples: &[Measurement],
    baseline: &str,
    protocol: SampleProtocol,
) -> Result<(Estimate, BTreeMap<String, String>)> {
    let mut rejected = BTreeMap::new();
    let baseline = match protocol.estimate(baseline, samples) {
        Ok(_) => baseline.to_string(),
        Err(error) => {
            rejected.insert(baseline.into(), error.to_string());
            let mut valid = Vec::new();
            for name in samples
                .iter()
                .map(|r| r.profile.as_str())
                .collect::<BTreeSet<_>>()
            {
                if name == baseline {
                    continue;
                }
                match protocol.estimate(name, samples) {
                    Ok(value) => valid.push(value),
                    Err(error) => {
                        rejected.insert(name.into(), error.to_string());
                    }
                }
            }
            valid.sort_by(|a, b| {
                a.median
                    .total_cmp(&b.median)
                    .then_with(|| a.profile.cmp(&b.profile))
            });
            valid
                .first()
                .ok_or(ContractError::Invalid(
                    "no stable complete inference candidate",
                ))?
                .profile
                .clone()
        }
    };
    let (winner, other) =
        select_with_minimum(samples, &baseline, 0.0, protocol.measured_minimum())?;
    rejected.extend(other);
    Ok((winner, rejected))
}
