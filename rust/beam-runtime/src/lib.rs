//! Persistent session, rank process and history ownership.
#![forbid(unsafe_code)]
pub mod artifacts;
mod bound_model_file;
pub mod calibration;
pub mod cluster;
#[cfg(target_os = "linux")]
mod cluster_job;
pub mod cnot_exchange;
pub mod cnot_search;
pub mod cnot_selection;
pub mod component_probe;
pub mod component_trials;
pub mod component_tuning;
pub mod cube444_admission;
pub mod cube555_admission;
pub mod depth_control;
pub mod device_selection;
mod downstream_full;
pub mod downstream_job;
pub mod frontier_job;
pub mod frontier_refinement;
mod frontier_native;
pub mod gnn_admission;
pub mod history;
pub mod inference;
pub mod inference_admission;
pub mod inference_backend;
pub mod inference_job;
pub mod inference_tuning;
pub mod managed_library;
pub mod managed_runner;
pub mod maximum_beam;
pub mod microbatch;
pub mod mlp_admission;
pub mod mlp_snapshot;
pub mod native_layout;
pub mod pipeline;
pub mod pipeline_cache;
pub mod planning;
#[cfg(target_os = "linux")]
pub mod prepared_job;
pub mod probes;
pub mod profile_cache;
mod resident;
pub mod resident_image;
#[cfg(target_os = "linux")]
pub mod runtime_bundle;
pub mod search_inputs;
pub mod search_plan;
pub mod search_session;
pub mod shared_profiles;
pub mod telemetry;
mod worker;
pub mod working_capacity;
#[cfg(target_os = "linux")]
pub use resident::watch_resident_owner;
pub use resident::ResidentWorkers;
#[cfg(target_os = "linux")]
pub use worker::run_attested_native_worker;
pub use worker::run_native_worker;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("capacity rejected: {0}")]
    CapacityRejected(String),
    #[error("{0}")]
    Message(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Native(#[from] beam_native_sys::Error),
    #[error(transparent)]
    Contract(#[from] beam_core::ContractError),
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Request {
    pub sequence: u64,
    pub start: Vec<u8>,
    pub run_dir: std::path::PathBuf,
}
#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Receipt {
    pub sequence: u64,
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<resident_image::LoadedImage>,
}
pub(crate) fn atomic_json(path: &std::path::Path, value: &impl serde::Serialize) -> Result<()> {
    atomic_json_checked(path, value, || Ok(()))
}

pub(crate) fn atomic_json_checked(
    path: &std::path::Path,
    value: &impl serde::Serialize,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<()> {
    use std::io::Write;
    let temporary = path.with_extension("tmp");
    let mut file = std::fs::File::create(&temporary)?;
    serde_json::to_writer(&mut file, value)?;
    file.flush()?;
    drop(file);
    if let Err(error) = before_publish() {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    std::fs::rename(temporary, path)?;
    Ok(())
}
