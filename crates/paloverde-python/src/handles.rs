//! Data-bound lazy `Raster` and `Scalar` Python handles.

use numpy::PyArray2;
use paloverde::error::SourceSpan;
use paloverde::ir::ast::Expr;
use paloverde::raster::RasterView;
use paloverde::{Raster, Scalar};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::config::active_configs;
use crate::numpy_io::{PyRasterOutput, view_to_numpy_filled, view_to_numpy_parts};
use crate::{dtype_name, layout_name, to_py_err};

#[derive(Clone, Copy)]
enum BinaryOp {
    Add,
    Mul,
}

impl BinaryOp {
    fn expr_fn(self) -> fn(Expr, Expr) -> Expr {
        match self {
            BinaryOp::Add => |a, b| a + b,
            BinaryOp::Mul => |a, b| a * b,
        }
    }
}

fn py_caller_span(py: Python<'_>) -> Option<SourceSpan> {
    let sys = py.import("sys").ok()?;
    let frame = sys.call_method1("_getframe", (0,)).ok()?;
    let code = frame.getattr("f_code").ok()?;
    let file: String = code.getattr("co_filename").ok()?.extract().ok()?;
    let line: u32 = frame.getattr("f_lineno").ok()?.extract().ok()?;
    Some(SourceSpan::new(file, line, 0))
}

/// Lazy typed handle to a scalar value, parameter, or reduction result.
#[gen_stub_pyclass]
#[pyclass(name = "Scalar", module = "paloverde._paloverde", from_py_object)]
#[derive(Clone)]
pub struct PyScalar {
    pub(crate) inner: Scalar,
}

impl PyScalar {
    fn binary_op(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: BinaryOp,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let inner = if let Ok(s) = other.extract::<PyRef<'_, PyScalar>>() {
            match (op, reversed) {
                (BinaryOp::Add, false) => &self.inner + &s.inner,
                (BinaryOp::Add, true) => &s.inner + &self.inner,
                (BinaryOp::Mul, false) => &self.inner * &s.inner,
                (BinaryOp::Mul, true) => &s.inner * &self.inner,
            }
        } else if let Ok(v) = other.extract::<f32>() {
            match (op, reversed) {
                (BinaryOp::Add, false) => &self.inner + v,
                (BinaryOp::Add, true) => v + &self.inner,
                (BinaryOp::Mul, false) => &self.inner * v,
                (BinaryOp::Mul, true) => v * &self.inner,
            }
        } else {
            return Ok(py.NotImplemented());
        };
        Py::new(py, PyScalar { inner }).map(Py::into_any)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyScalar {
    /// Construct a constant `float32` scalar handle.
    #[staticmethod]
    fn constant(value: f32) -> PyScalar {
        PyScalar {
            inner: Scalar::constant(value),
        }
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_name(self.inner.dtype())
    }

    /// Evaluate and return the scalar value using the active `config` / `exec_config`,
    /// or `None` if all inputs are `NoData`.
    fn item(&self, py: Python<'_>) -> PyResult<Option<f32>> {
        let (build_cfg, exec_cfg) = active_configs(py)?;
        py.detach(|| self.inner.item_with_config(&build_cfg, &exec_cfg))
            .map_err(to_py_err)
    }

    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __add__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinaryOp::Add, false)
    }

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinaryOp::Add, true)
    }

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __mul__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinaryOp::Mul, false)
    }

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinaryOp::Mul, true)
    }
}

/// Lazy, immutable, `Arc`-backed 2D raster handle.
#[gen_stub_pyclass]
#[pyclass(name = "Raster", module = "paloverde._paloverde", from_py_object)]
#[derive(Clone)]
pub struct PyRaster {
    pub(crate) inner: Raster,
}

impl PyRaster {
    fn with_view<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(RasterView<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        if let Some(view) = self.inner.as_view() {
            return f(view);
        }
        let materialized = self.compute(py)?;
        let view = materialized.inner.as_view().ok_or_else(|| {
            PyValueError::new_err("compute() did not produce a materialized buffer")
        })?;
        f(view)
    }

    fn binary_op(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: BinaryOp,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let inner = if !reversed && let Ok(r) = other.extract::<PyRef<'_, PyRaster>>() {
            self.inner
                .combine_with_span(&r.inner, op.expr_fn(), py_caller_span(py))
        } else if let Ok(s) = other.extract::<PyRef<'_, PyScalar>>() {
            match (op, reversed) {
                (BinaryOp::Add, false) => &self.inner + &s.inner,
                (BinaryOp::Add, true) => &s.inner + &self.inner,
                (BinaryOp::Mul, false) => &self.inner * &s.inner,
                (BinaryOp::Mul, true) => &s.inner * &self.inner,
            }
        } else if let Ok(v) = other.extract::<f32>() {
            match (op, reversed) {
                (BinaryOp::Add, false) => &self.inner + v,
                (BinaryOp::Add, true) => v + &self.inner,
                (BinaryOp::Mul, false) => &self.inner * v,
                (BinaryOp::Mul, true) => v * &self.inner,
            }
        } else {
            return Ok(py.NotImplemented());
        };
        Py::new(py, PyRaster { inner }).map(Py::into_any)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRaster {
    #[getter]
    fn shape(&self) -> Option<(usize, usize)> {
        self.inner.shape()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_name(self.inner.dtype())
    }

    #[getter]
    fn layout(&self) -> String {
        layout_name(self.inner.layout())
    }

    /// Whether this raster owns a materialized internal buffer (`False` for lazy
    /// expressions and zero-copy external views).
    #[getter]
    fn is_materialized(&self) -> bool {
        self.inner.is_materialized()
    }

    #[getter]
    fn name(&self) -> Option<String> {
        self.inner.label().map(str::to_owned)
    }

    /// Validate metadata compatibility across all reachable nodes in the DAG.
    fn validate(&self) -> PyResult<()> {
        self.inner
            .validate()
            .map_err(|report| PyValueError::new_err(report.to_string()))
    }

    /// Compile and execute this lazy raster using the active `config` / `exec_config`,
    /// releasing the GIL during computation.
    fn compute(&self, py: Python<'_>) -> PyResult<PyRaster> {
        let (build_cfg, exec_cfg) = active_configs(py)?;
        let inner = py
            .detach(|| self.inner.compute_with_config(&build_cfg, &exec_cfg))
            .map_err(to_py_err)?;
        Ok(PyRaster { inner })
    }

    /// Return `(values, valid_mask)` as NumPy arrays, computing first if lazy.
    #[gen_stub(override_return_type(
        type_repr = "tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.bool_] | None]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn to_numpy_parts(&self, py: Python<'_>) -> PyResult<PyRasterOutput> {
        self.with_view(py, |view| view_to_numpy_parts(py, view))
    }

    /// Return a `float32` NumPy array with invalid cells filled with `nodata`
    /// (default `NaN`), computing first if lazy.
    #[pyo3(signature = (nodata=f32::NAN))]
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float32]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn to_numpy(&self, py: Python<'_>, nodata: f32) -> PyResult<Py<PyArray2<f32>>> {
        self.with_view(py, |view| view_to_numpy_filled(py, view, nodata))
    }

    /// Return a `numpy.ma.MaskedArray`, inverting `valid_mask` to NumPy's
    /// `True = masked` convention. Computes first if lazy.
    fn to_masked_array(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (values, valid_mask) = self.to_numpy_parts(py)?;
        let np = py.import("numpy")?;
        let ma = np.getattr("ma")?;
        let kwargs = pyo3::types::PyDict::new(py);
        match valid_mask {
            Some(valid) => {
                let np_mask = np.call_method1("logical_not", (valid,))?;
                kwargs.set_item("mask", np_mask)?;
            }
            None => {
                kwargs.set_item("mask", ma.getattr("nomask")?)?;
            }
        }
        let masked = ma.call_method("array", (values,), Some(&kwargs))?;
        Ok(masked.unbind())
    }

    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinaryOp::Add, false)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinaryOp::Add, true)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinaryOp::Mul, false)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinaryOp::Mul, true)
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "The truth value of a Raster is ambiguous; use .any()/.all() or pv.select(...)",
        ))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (dtype, copy);
        if self.inner.as_view().is_none() {
            return Err(PyTypeError::new_err(
                "Cannot implicitly convert lazy Raster to NumPy; call .compute() or .to_numpy()",
            ));
        }
        Err(PyTypeError::new_err(
            "Use .to_numpy() or .to_numpy_parts() to convert a Raster to NumPy",
        ))
    }
}
