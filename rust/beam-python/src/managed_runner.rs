use beam_runtime::managed_runner::{self, Configure};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};

struct BuildError(PyErr);

impl From<beam_runtime::Error> for BuildError {
    fn from(error: beam_runtime::Error) -> Self {
        Self(crate::runtime_error(error))
    }
}

impl From<PyErr> for BuildError {
    fn from(error: PyErr) -> Self {
        Self(error)
    }
}

#[pyfunction]
fn ensure_managed_runner(
    py: Python<'_>,
    request: &str,
    configure: PyObject,
    recheck_inputs: PyObject,
    validate_runner: PyObject,
) -> PyResult<(PathBuf, String)> {
    let request =
        serde_json::from_str(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let cancel = Arc::new(AtomicBool::new(false));
    crate::interrupt::run(py, &cancel, || {
        let (runner, metadata) = managed_runner::ensure(
            request,
            &cancel,
            |path: &Path| {
                Python::with_gil(|py| {
                    let (command, environment) = configure.call1(py, (path,))?.extract(py)?;
                    Ok(Configure { command, environment })
                })
            },
            || Python::with_gil(|py| recheck_inputs.call0(py).map(|_| ()).map_err(BuildError::from)),
            |path: &Path| {
                let encoded: String =
                    Python::with_gil(|py| validate_runner.call1(py, (path,))?.extract(py))?;
                serde_json::from_str(&encoded)
                    .map_err(beam_runtime::Error::from)
                    .map_err(BuildError::from)
            },
        )
        .map_err(|BuildError(error)| error)?;
        Ok((
            runner,
            serde_json::to_string(&metadata).map_err(crate::runtime_error)?,
        ))
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ensure_managed_runner, module)?)
}
