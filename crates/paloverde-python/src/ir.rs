//! Low-level symbolic AST and plan compilation bindings under `paloverde._paloverde.ir`.

use paloverde::ir::ast::{Expr, lit as rs_lit, raster as rs_raster, var as rs_var};
use paloverde::{Raster, Scalar};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::handles::{PyRaster, PyScalar};
use crate::plan::{PyCompiledPlan, compile};
use crate::{parse_dtype, parse_layout};

fn extract_expr_or_lit(obj: &Bound<'_, PyAny>) -> Option<Expr> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Some(e.inner.clone());
    }
    if let Ok(v) = obj.extract::<f32>() {
        return Some(rs_lit(v));
    }
    None
}

#[gen_stub_pyclass]
#[pyclass(name = "Expr", module = "paloverde._paloverde.ir", from_py_object)]
#[derive(Clone)]
pub struct PyExpr {
    pub(crate) inner: Expr,
}

impl PyExpr {
    fn binary_op(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: fn(Expr, Expr) -> Expr,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let Some(rhs) = extract_expr_or_lit(other) else {
            return Ok(py.NotImplemented());
        };
        let inner = if reversed {
            op(rhs, self.inner.clone())
        } else {
            op(self.inner.clone(), rhs)
        };
        Py::new(py, PyExpr { inner }).map(Py::into_any)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyExpr {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, |a, b| a + b, false)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, |a, b| a + b, true)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, |a, b| a * b, false)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, |a, b| a * b, true)
    }
}

#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
pub fn var(name: String) -> PyExpr {
    PyExpr {
        inner: rs_var(name),
    }
}

#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
pub fn raster(name: String) -> PyExpr {
    PyExpr {
        inner: rs_raster(name),
    }
}

#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
pub fn lit(value: f32) -> PyExpr {
    PyExpr {
        inner: rs_lit(value),
    }
}

/// Construct a symbolic `Raster` handle for tracing inside `@pv.compile`.
#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
#[pyo3(signature = (name, dtype="float32", layout="row_major"))]
pub fn symbolic_raster(name: String, dtype: &str, layout: &str) -> PyResult<PyRaster> {
    let dt = parse_dtype(dtype)?;
    let lay = parse_layout(layout)?;
    Ok(PyRaster {
        inner: Raster::symbolic(name, dt, lay),
    })
}

/// Construct a symbolic `Scalar` handle for tracing inside `@pv.compile`.
#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
#[pyo3(signature = (name, dtype="float32"))]
pub fn symbolic_scalar(name: String, dtype: &str) -> PyResult<PyScalar> {
    let dt = parse_dtype(dtype)?;
    Ok(PyScalar {
        inner: Scalar::symbolic(name, dt),
    })
}

/// Extract the underlying symbolic `Expr` from a `Raster` or `Scalar` handle.
#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
pub fn to_expr(
    #[gen_stub(override_type(
        type_repr = "paloverde._paloverde.Raster | paloverde._paloverde.Scalar",
        imports = ("paloverde._paloverde",)
    ))]
    handle: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    if let Ok(r) = handle.extract::<PyRef<'_, PyRaster>>() {
        return Ok(PyExpr {
            inner: r.inner.expr().clone(),
        });
    }
    if let Ok(s) = handle.extract::<PyRef<'_, PyScalar>>() {
        return Ok(PyExpr {
            inner: s.inner.expr().clone(),
        });
    }
    Err(PyTypeError::new_err(format!(
        "expected a Raster or Scalar handle, got {}",
        handle.get_type().name()?
    )))
}

pub(crate) fn register_ir_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let ir_mod = PyModule::new(py, "ir")?;
    ir_mod.add_class::<PyExpr>()?;
    ir_mod.add_class::<PyCompiledPlan>()?;
    ir_mod.add_function(wrap_pyfunction!(var, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(raster, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(lit, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(symbolic_raster, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(symbolic_scalar, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(to_expr, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(compile, &ir_mod)?)?;
    m.add_submodule(&ir_mod)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("paloverde._paloverde.ir", &ir_mod)?;
    Ok(())
}
