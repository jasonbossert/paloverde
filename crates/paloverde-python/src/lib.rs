//! PyO3 + NumPy bindings for `paloverde`.
//!
//! Exposes data-bound lazy handles (`Raster`, `Scalar`), NumPy conversion
//! (`from_numpy`), structured exceptions (`PaloverdeError`, `ValidationError`,
//! `GridMismatchError`, `ExecutionError`), context-local configuration bridging
//! (`MathMode`), and low-level symbolic IR + compilation (`_paloverde.ir`).

mod config;
mod handles;
mod ir;
mod numpy_io;
mod plan;

use paloverde::error::{PaloverdeError as CoreError, ValidationErrorKind};
use paloverde::ir::semantic::{DataType, Layout};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyType};
use pyo3_stub_gen::define_stub_info_gatherer;

use config::PyMathMode;
use handles::{PyRaster, PyScalar};
use numpy_io::from_numpy;
use plan::{_compile_traced, _symbolic_raster_like, _symbolic_scalar_like};

static VALIDATION_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static GRID_MISMATCH_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static EXECUTION_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

fn import_exception_type<'py>(
    lock: &PyOnceLock<Py<PyType>>,
    py: Python<'py>,
    name: &str,
) -> PyResult<Bound<'py, PyType>> {
    let ty = lock.get_or_try_init(py, || {
        let obj = py.import("paloverde.exceptions")?.getattr(name)?;
        let ty = obj.cast::<PyType>()?.clone();
        Ok::<Py<PyType>, PyErr>(ty.unbind())
    })?;
    Ok(ty.bind(py).clone())
}

pub(crate) fn to_py_err(err: CoreError) -> PyErr {
    let msg = err.to_string();
    let (lock, name) = match &err {
        CoreError::Validation(report) => {
            let all_grid_mismatch = !report.errors.is_empty()
                && report
                    .errors
                    .iter()
                    .all(|(_, e)| matches!(e.kind, ValidationErrorKind::GridMismatch { .. }));
            if all_grid_mismatch {
                (&GRID_MISMATCH_ERROR, "GridMismatchError")
            } else {
                (&VALIDATION_ERROR, "ValidationError")
            }
        }
        CoreError::Lowering(_) | CoreError::Compile(_) | CoreError::Execution(_) => {
            (&EXECUTION_ERROR, "ExecutionError")
        }
    };

    Python::attach(|py| match import_exception_type(lock, py, name) {
        Ok(cls) => PyErr::from_type(cls, (msg,)),
        Err(_) => PyRuntimeError::new_err(msg),
    })
}

/// Extract an `f32` from a Python numeric scalar while rejecting `bool`.
pub(crate) fn extract_f32_non_bool(obj: &Bound<'_, PyAny>) -> Option<f32> {
    if obj.is_instance_of::<PyBool>() {
        return None;
    }
    obj.extract::<f32>().ok()
}

pub(crate) fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::F32 => "float32",
    }
}

pub(crate) fn layout_name(layout: Layout) -> String {
    match layout {
        Layout::RowMajor => "row_major".to_owned(),
        Layout::Tiled {
            shape: (rows, cols),
        } => format!("tiled:{rows}x{cols}"),
    }
}

#[pymodule]
fn _paloverde(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ir::register_ir_submodule(m)?;
    m.add_class::<PyMathMode>()?;
    m.add_class::<PyRaster>()?;
    m.add_class::<PyScalar>()?;
    m.add_function(wrap_pyfunction!(from_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(_symbolic_raster_like, m)?)?;
    m.add_function(wrap_pyfunction!(_symbolic_scalar_like, m)?)?;
    m.add_function(wrap_pyfunction!(_compile_traced, m)?)?;

    Ok(())
}

define_stub_info_gatherer!(stub_info);
