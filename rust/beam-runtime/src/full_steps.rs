//! The native depth count includes one full warmup. Measurement rows never do.
use crate::{Error, Result};
use beam_core::calibration::{FullStepProtocol, Measurement};
use serde_json::{json, Value};

pub(crate) const WARMUP: usize = 1;
const GROWTH: &str = "caller-or-copy-slots-v2";
const RANGE: &str = "observed-range-v1";

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FullSteps {
    pub(crate) protocol: FullStepProtocol,
    pub(crate) repeats: usize,
}

impl FullSteps {
    pub fn for_runner(grow: bool, depth_protocol: Option<&str>) -> Self {
        let protocol = if grow && depth_protocol == Some(GROWTH) {
            FullStepProtocol::ObservedRange
        } else {
            FullStepProtocol::Legacy
        };
        Self { protocol, repeats: WARMUP + protocol.measured_minimum() }
    }

    pub(crate) fn from_signature(grow: bool, signature: &Value) -> Self {
        Self::for_runner(grow, signature["growth_depth_protocol"].as_str())
    }

    pub fn requested(self, repeats: usize) -> Result<Self> {
        // The fixture and legacy runner have a bounded repeat ABI. A v2
        // standalone pilot uses the caller's uint32 depth and fixed copy slots.
        if repeats < self.repeats || u32::try_from(repeats).is_err()
            || (!self.copy_slots() && repeats > 16)
        {
            return Err(Error::Message("invalid native full-step count".into()));
        }
        Ok(Self { repeats, ..self })
    }

    pub(crate) fn copy_slots(self) -> bool {
        self.protocol == FullStepProtocol::ObservedRange
    }

    pub(crate) fn metadata(self) -> (Option<String>, Option<usize>) {
        if self.copy_slots() {
            (Some(RANGE.into()), Some(self.repeats))
        } else {
            (None, None)
        }
    }

    pub(crate) fn annotate(self, data: &mut Value) {
        if self.copy_slots() {
            data["full_step_sample_protocol"] = json!(RANGE);
            data["full_step_repeats"] = json!(self.repeats);
        }
    }

    pub(crate) fn from_receipt(data: &Value) -> Result<Self> {
        match (data.get("full_step_sample_protocol"), data.get("full_step_repeats")) {
            (None, None) => Ok(Self::for_runner(false, None)),
            (Some(tag), Some(count))
                if tag.as_str() == Some(RANGE) && data["calibration_history"] == "copy_slots" =>
            {
                Self::for_runner(true, Some(GROWTH)).requested(serde_json::from_value(count.clone())?)
            }
            _ => Err(Error::Message("invalid full-step sample protocol".into())),
        }
    }

    pub(crate) fn complete(self, measured: usize) -> bool {
        if self.copy_slots() {
            measured == self.repeats - WARMUP
        } else {
            measured >= self.protocol.measured_minimum()
        }
    }

    // Compare the raw rank seconds, before division by K. Rounding can
    // miss an exclusion but cannot make a losing sample strictly faster.
    pub(crate) fn control(self, rows: &[Measurement]) -> Result<f64> {
        if !self.copy_slots() || !self.complete(rows.len()) {
            return Err(Error::Message("incomplete natural-growth control".into()));
        }
        self.protocol.estimate("baseline", rows)?;
        if rows.iter().any(|row| row.profile != "baseline") {
            return Err(Error::Message("mixed natural-growth control".into()));
        }
        Ok(rows.iter().map(slowest).fold(f64::INFINITY, f64::min))
    }

    // The MAX vote stops at the first post-warmup rank >= the lower
    // endpoint. A prefix can rule out promotion, never supply an estimate.
    pub(crate) fn verify_loss(self, rows: &[Measurement], bound: f64) -> Result<()> {
        if !self.copy_slots() || rows.is_empty() || rows.len() >= self.repeats - WARMUP
            || !bound.is_finite() || bound <= 0.
        {
            return Err(Error::Message("invalid full-step exclusion length or control".into()));
        }
        for (index, row) in rows.iter().enumerate() {
            row.seconds_per_parent()?;
            if !row.correctness_passed || !row.memory_admitted || row.throttled
                || (slowest(row) >= bound) != (index + 1 == rows.len())
            {
                return Err(Error::Message("unverified full-step exclusion".into()));
            }
        }
        Ok(())
    }
}

fn slowest(row: &Measurement) -> f64 {
    row.seconds_by_rank.iter().copied().fold(0., f64::max)
}
