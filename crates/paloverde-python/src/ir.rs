//! Low-level symbolic AST and plan compilation bindings under `paloverde._paloverde.ir`.

use paloverde::ir::BinOp;
use paloverde::ir::ast::{Expr, lit as rs_lit, raster as rs_raster, var as rs_var};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::extract_f32_non_bool;
use crate::handles::apply_binop;
use crate::plan::{PyCompiledPlan, compile};

fn extract_expr_or_lit(obj: &Bound<'_, PyAny>) -> Option<Expr> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Some(e.inner.clone());
    }
    extract_f32_non_bool(obj).map(rs_lit)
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
        op: BinOp,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let Some(rhs) = extract_expr_or_lit(other) else {
            return Ok(py.NotImplemented());
        };
        let inner = if reversed {
            apply_binop(op, rhs, self.inner.clone())
        } else {
            apply_binop(op, self.inner.clone(), rhs)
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
        self.binary_op(py, rhs, BinOp::Add, false)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Add, true)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinOp::Mul, false)
    }

    #[gen_stub(override_return_type(type_repr = "Expr"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Mul, true)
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
    ir_mod.add_class::<PyCompiledPlan>()?;
    ir_mod.add_function(wrap_pyfunction!(var, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(raster, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(lit, &ir_mod)?)?;
    ir_mod.add_function(wrap_pyfunction!(compile, &ir_mod)?)?;
    m.add_submodule(&ir_mod)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("paloverde._paloverde.ir", &ir_mod)?;
    Ok(())
}
