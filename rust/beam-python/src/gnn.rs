use beam_runtime::gnn_admission;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
};

type GnnAdmission = (String, Vec<(String, u64, String)>);

#[pyfunction]
fn admit_gnn_artifact(
    py: Python<'_>,
    directory: PathBuf,
    manifest: &Bound<'_, PyBytes>,
    metadata: &Bound<'_, PyBytes>,
    graph_hash: &str,
    expected: &str,
    record_pins: bool,
) -> PyResult<Option<GnnAdmission>> {
    let manifest = manifest.as_bytes();
    let metadata = metadata.as_bytes();
    let cancel = Arc::new(AtomicBool::new(false));
    let admitted = crate::interrupt::run(py, &cancel, || {
        gnn_admission::admit(
            &directory,
            manifest,
            metadata,
            graph_hash,
            expected,
            record_pins,
            &cancel,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
    })?;
    Ok(admitted.map(|artifact| (artifact.digest, artifact.pins)))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(admit_gnn_artifact, module)?)
}
