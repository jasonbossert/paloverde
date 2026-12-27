//! PyO3 + NumPy bindings for `paloverde`.
//!
//! Exposes data-bound lazy handles (`Raster`, `Scalar`), NumPy conversion
//! (`from_numpy`), context-local configuration bridging (`MathMode`), compiled
//! plans (`CompiledPlan`, `compile`), and low-level symbolic IR (`_paloverde.ir`).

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

pub use config::PyMathMode;
pub use handles::{PyRaster, PyScalar};
pub use ir::{PyExpr, lit, raster, var};
pub use numpy_io::from_numpy;
pub use plan::{PyCompiledPlan, compile};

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
    m.add_class::<PyCompiledPlan>()?;
    m.add_function(wrap_pyfunction!(from_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;

    Ok(())
}

define_stub_info_gatherer!(stub_info);
