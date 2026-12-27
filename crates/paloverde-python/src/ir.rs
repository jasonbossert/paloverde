//! Low-level symbolic AST bindings exposed under `paloverde._paloverde.ir`.

use paloverde::ir::ast::{Expr, lit as rs_lit, raster as rs_raster, var as rs_var};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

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

#[gen_stub_pymethods]
#[pymethods]
impl PyExpr {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match extract_expr_or_lit(rhs) {
            Some(r) => Py::new(
                py,
                PyExpr {
                    inner: self.inner.clone() + r,
                },
            )
            .map(Py::into_any),
            None => Ok(py.NotImplemented()),
        }
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match extract_expr_or_lit(lhs) {
            Some(l) => Py::new(
                py,
                PyExpr {
                    inner: l + self.inner.clone(),
                },
            )
            .map(Py::into_any),
            None => Ok(py.NotImplemented()),
        }
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match extract_expr_or_lit(rhs) {
            Some(r) => Py::new(
                py,
                PyExpr {
                    inner: self.inner.clone() * r,
                },
            )
            .map(Py::into_any),
            None => Ok(py.NotImplemented()),
        }
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match extract_expr_or_lit(lhs) {
            Some(l) => Py::new(
                py,
                PyExpr {
                    inner: l * self.inner.clone(),
                },
            )
            .map(Py::into_any),
            None => Ok(py.NotImplemented()),
        }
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

pub(crate) fn register_ir_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let ir_mod = PyModule::new(py, "ir")?;
    ir_mod.add_class::<PyExpr>()?;
    ir_mod.add_function(wrap_pyfunction!(var, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(raster, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(lit, &ir_mod)?)?;
    m.add_submodule(&ir_mod)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("paloverde._paloverde.ir", &ir_mod)?;
    Ok(())
}
