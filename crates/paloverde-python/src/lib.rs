//! PyO3 + NumPy bindings for `paloverde`.
//!
//! Exposes data-bound lazy handles (`Raster`, `Scalar`), NumPy conversion
//! (`from_numpy`), context-local configuration bridging (`MathMode`), and
//! low-level symbolic IR + compilation (`_paloverde.ir`).

mod config;
mod handles;
mod ir;
mod numpy_io;
mod plan;

use paloverde::error::PaloverdeError;
use paloverde::ir::semantic::DataType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::define_stub_info_gatherer;

use config::PyMathMode;
use handles::{PyRaster, PyScalar};
use numpy_io::from_numpy;

pub(crate) fn to_py_err(err: PaloverdeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::F32 => "float32",
    }
}

#[pymodule]
fn _paloverde(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ir::register_ir_submodule(m)?;
    m.add_class::<PyMathMode>()?;
    m.add_class::<PyRaster>()?;
    m.add_class::<PyScalar>()?;
    m.add_function(wrap_pyfunction!(from_numpy, m)?)?;

    Ok(())
}

define_stub_info_gatherer!(stub_info);
