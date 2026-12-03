use beam_runtime::cube444_admission::{self, TensorEncoding};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
};

type Cube444Admission = (
    String,
    Vec<(String, u64, String)>,
    BTreeMap<String, (u64, bool)>,
    Option<Py<PyBytes>>,
);

#[pyfunction]
fn admit_cube444_artifact(
    py: Python<'_>,
    path: PathBuf,
    manifest: &Bound<'_, PyBytes>,
    graph_hash: &str,
    bindings: BTreeMap<String, String>,
    encodings: BTreeMap<String, String>,
    record_pins: bool,
) -> PyResult<Cube444Admission> {
    let mut typed_encodings = BTreeMap::new();
    for (name, encoding) in encodings {
        let encoding = match encoding.as_str() {
            "float32" => TensorEncoding::Float32ToFp16,
            "positions" => TensorEncoding::Positions,
            "piece_types" => TensorEncoding::PieceTypes,
            "offsets" => TensorEncoding::PositionOffsets,
            _ => return Err(PyValueError::new_err("unknown Cube444 tensor encoding")),
        };
        typed_encodings.insert(name, encoding);
    }
    let bytes = manifest.as_bytes();
    let cancel = Arc::new(AtomicBool::new(false));
    let admitted = crate::interrupt::run(py, &cancel, || {
        cube444_admission::admit(
            &path,
            bytes,
            graph_hash,
            &bindings,
            &typed_encodings,
            record_pins,
            &cancel,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
    })?;
    Ok((
        admitted.digest,
        admitted.pins,
        admitted.tensors,
        admitted
            .tsv
            .map(|bytes| PyBytes::new_bound(py, &bytes).unbind()),
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(admit_cube444_artifact, module)?)
}
