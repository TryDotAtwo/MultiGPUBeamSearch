use beam_runtime::cube555_admission;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
};

type Cube555Admission = (
    String,
    Vec<(String, u64, String)>,
    Py<PyBytes>,
    Py<PyBytes>,
    Option<String>,
);

#[pyfunction]
fn admit_cube555_artifact(
    py: Python<'_>,
    path: PathBuf,
    manifest: &Bound<'_, PyBytes>,
    graph_hash: &str,
    width: u32,
    bindings: BTreeMap<String, String>,
    record_pins: bool,
) -> PyResult<Cube555Admission> {
    let bytes = manifest.as_bytes();
    let cancel = Arc::new(AtomicBool::new(false));
    let admitted = crate::interrupt::run(py, &cancel, || {
        cube555_admission::admit(
            &path,
            bytes,
            graph_hash,
            width,
            &bindings,
            record_pins,
            &cancel,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
    })?;
    Ok((
        admitted.digest,
        admitted.pins,
        PyBytes::new_bound(py, &admitted.layout_json).unbind(),
        PyBytes::new_bound(py, &admitted.puzzle_info_json).unbind(),
        admitted.readout_error,
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(admit_cube555_artifact, module)?)
}
