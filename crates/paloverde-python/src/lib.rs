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
use paloverde::ir::semantic::{DataType, Layout};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3_stub_gen::define_stub_info_gatherer;

use config::PyMathMode;
use handles::{PyRaster, PyScalar};
use numpy_io::from_numpy;
use plan::{_compile_traced, _symbolic_raster_like, _symbolic_scalar_like};

pub(crate) fn to_py_err(err: PaloverdeError) -> PyErr {
    PyValueError::new_err(err.to_string())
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
