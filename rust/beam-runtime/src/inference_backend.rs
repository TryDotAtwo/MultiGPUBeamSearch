//! Choose the cohort executor before building it. An installed runner is
//! a capability constraint. Its identity is rechecked before execution.
use crate::{Error, Result};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceObservation {
    pub sm: u32,
    // Accepted by the original route API for diagnostics only.
    #[serde(default)]
    pub name: String,
    pub resident_threads: Option<u64>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub requested: String,
    pub model_backend: String,
    pub dtype: Option<String>,
    pub output_dim: u64,
    pub devices: Vec<DeviceObservation>,
    pub compiled: Option<String>,
    pub rows_per_parent: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    LibTorch,
    Cutlass,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LibTorch => "libtorch",
            Self::Cutlass => "cutlass",
        }
    }
}

const Q_ALIGNMENT: &str = "native MLP Q-head output_dim must be a multiple of 8 for CUTLASS row alignment; scalar output_dim=1 is supported";

pub fn resolve(request: &Request) -> Result<Backend> {
    let mut selected = request.requested.as_str();
    if let Some(executor) = request.compiled.as_deref() {
        if !matches!(executor, "libtorch" | "cutlass")
            || (selected != "auto" && selected != executor)
        {
            return Err(Error::Message(
                "existing runner inference backend does not match GPU selection".into(),
            ));
        }
        selected = executor;
    }
    let q_unaligned = request.model_backend == "mlp"
        && request.output_dim != 1
        && request.output_dim % 8 != 0;
    let piece = request.model_backend == "piece_transformer";
    if selected == "cutlass" && q_unaligned {
        return Err(Error::Message(Q_ALIGNMENT.into()));
    }
    if selected == "cutlass" && piece {
        return Err(Error::Message(
            "the standalone piece transformer requires LibTorch".into(),
        ));
    }
    let sm = request
        .devices
        .iter()
        .map(|d| d.sm)
        .min()
        .ok_or_else(|| Error::Message("inference backend selection requires at least one GPU".into()))?;
    if request.dtype.as_deref() == Some("bf16") && sm < 80 {
        return Err(Error::Message(
            "native BF16 Stream1 requires SM80+ on every selected GPU; use FP16 on SM75".into(),
        ));
    }
    if request.dtype.as_deref() == Some("fp16") && sm < 75 {
        return Err(Error::Message(
            "native FP16 Stream1 requires SM75+ on every selected GPU".into(),
        ));
    }
    match selected {
        "cutlass" if request.model_backend == "ensemble" && sm < 80 => Err(Error::Message(
            "ensemble CUTLASS requires SM80+ on every selected GPU".into(),
        )),
        "cutlass" => Ok(Backend::Cutlass),
        "libtorch" => Ok(Backend::LibTorch),
        // Keep the deployed numerical reference where both routes are legal.
        // MLP scalar readout has a separate kernel. The ensemble readout
        // does not use the unpadded standalone MLP Q GEMM.
        "auto" if q_unaligned || piece || sm < 80 => Ok(Backend::LibTorch),
        "auto" => Ok(Backend::Cutlass),
        _ => Err(Error::Message(
            "inference_backend must be auto, libtorch, or cutlass".into(),
        )),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferencePlan {
    pub backend: Backend,
    pub policy: &'static str,
    pub inference_row_limit: u64,
}

pub fn resolve_plan(request: &Request) -> Result<InferencePlan> {
    let backend = resolve(request)?;
    let (policy, inference_row_limit) = if let Some(factor) = request.rows_per_parent {
        if !(1..=u32::MAX as u64).contains(&factor) {
            return Err(Error::Message("invalid rows per parent".into()));
        }
        let mut largest = 0;
        let mut observed = true;
        for device in &request.devices {
            match device.resident_threads {
                Some(0) => return Err(Error::Message("invalid GPU residency".into())),
                Some(n) => largest = largest.max(n),
                None => observed = false,
            }
        }
        if observed {
            // Match the initial parent scale in probe_domain and cold_batch.
            // Neither this proposal nor a legacy row count caps calibration.
            let parents = largest.div_ceil(factor).min(u32::MAX as u64 / factor);
            ("cohort-resident-rows-v2", parents * factor)
        } else {
            // The native ABI reads 8192 rows when BEAM_B_MICRO is absent.
            ("native-row-default-v2", 8192_u64.max(factor))
        }
    } else {
        // Requests from the original route API carry no work geometry.
        // These values are the v1 wire contract only.
        match backend {
            Backend::LibTorch => ("libtorch-conservative-v1", 2048),
            Backend::Cutlass => ("cutlass-default-v1", 8192),
        }
    };
    Ok(InferencePlan {
        backend,
        policy,
        inference_row_limit,
    })
}
