//! Data-bound lazy `Raster` and `Scalar` Python handles.

use numpy::PyArray2;
use paloverde::config::BuildConfig;
use paloverde::error::{PaloverdeError as CoreError, SourceSpan};
use paloverde::ir::BinOp;
use paloverde::ir::ast::Expr;
use paloverde::raster::RasterView;
use paloverde::{Raster, Scalar};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

static SYS_GETFRAME: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

use crate::config::{PyMathMode, active_exec_config, active_math_mode};
use crate::numpy_io::{PyRasterOutput, view_to_numpy_filled, view_to_numpy_parts};
use crate::{extract_f32_non_bool, to_py_err};

pub(crate) fn binop_expr_fn(op: BinOp) -> fn(Expr, Expr) -> Expr {
    match op {
        BinOp::Add => |a, b| a + b,
        BinOp::Mul => |a, b| a * b,
    }
}

pub(crate) fn apply_binop<L, R, O>(op: BinOp, lhs: L, rhs: R) -> O
where
    L: std::ops::Add<R, Output = O> + std::ops::Mul<R, Output = O>,
{
    match op {
        BinOp::Add => lhs + rhs,
        BinOp::Mul => lhs * rhs,
    }
}

fn py_caller_span(py: Python<'_>) -> Option<SourceSpan> {
    let getframe = SYS_GETFRAME.import(py, "sys", "_getframe").ok()?;
    let frame = getframe.call1((0,)).ok()?;
    let code = frame.getattr(intern!(py, "f_code")).ok()?;
    let file: String = code
        .getattr(intern!(py, "co_filename"))
        .ok()?
        .extract()
        .ok()?;
    let line: u32 = frame
        .getattr(intern!(py, "f_lineno"))
        .ok()?
        .extract()
        .ok()?;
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
        op: BinOp,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = active_math_mode(py)?;
        let inner = if let Ok(s) = other.extract::<PyRef<'_, PyScalar>>() {
            if reversed {
                apply_binop(op, &s.inner, &self.inner)
            } else {
                apply_binop(op, &self.inner, &s.inner)
            }
        } else if let Some(v) = extract_f32_non_bool(other) {
            if reversed {
                apply_binop(op, v, &self.inner)
            } else {
                apply_binop(op, &self.inner, v)
            }
        } else {
            return Ok(py.NotImplemented());
        }
        .with_math_mode(mode);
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
        self.inner.dtype().as_str()
    }

    fn __repr__(&self) -> String {
        let dtype = self.inner.dtype().as_str();
        match self.inner.const_value() {
            Some(v) => format!("Scalar(value={v:?}, dtype='{dtype}')"),
            None => format!("Scalar(dtype='{dtype}', lazy=True)"),
        }
    }

    /// Evaluate and return a materialized constant `Scalar` using the captured
    /// build-time `config` and active `exec_config`, releasing the GIL.
    fn compute(&self, py: Python<'_>) -> PyResult<PyScalar> {
        let build_cfg = BuildConfig {
            math_mode: self.inner.math_mode(),
        };
        let exec_cfg = active_exec_config(py)?;
        let inner = py
            .detach(|| self.inner.compute_with_config(&build_cfg, &exec_cfg))
            .map_err(to_py_err)?;
        Ok(PyScalar { inner })
    }

    /// Evaluate and return the scalar value using the captured build-time
    /// `config` and active `exec_config`, or `None` if all inputs are `NoData`.
    fn item(&self, py: Python<'_>) -> PyResult<Option<f32>> {
        let build_cfg = BuildConfig {
            math_mode: self.inner.math_mode(),
        };
        let exec_cfg = active_exec_config(py)?;
        py.detach(|| self.inner.item_with_config(&build_cfg, &exec_cfg))
            .map_err(to_py_err)
    }

    /// Internal: evaluate using an explicit `MathMode` override (used by `@pv.compile`).
    fn _item_with_mode(&self, py: Python<'_>, math_mode: PyMathMode) -> PyResult<Option<f32>> {
        let build_cfg = BuildConfig {
            math_mode: math_mode.into(),
        };
        let exec_cfg = active_exec_config(py)?;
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
        self.binary_op(py, rhs, BinOp::Add, false)
    }

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Add, true)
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
        self.binary_op(py, rhs, BinOp::Mul, false)
    }

    #[gen_stub(override_return_type(type_repr = "Scalar"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Mul, true)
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
        op: BinOp,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = active_math_mode(py)?;
        let inner = if !reversed && let Ok(r) = other.extract::<PyRef<'_, PyRaster>>() {
            self.inner.combine_with_span_and_mode(
                &r.inner,
                binop_expr_fn(op),
                py_caller_span(py),
                mode,
            )
        } else if let Ok(s) = other.extract::<PyRef<'_, PyScalar>>() {
            if reversed {
                apply_binop(op, &s.inner, &self.inner).with_math_mode(mode)
            } else {
                apply_binop(op, &self.inner, &s.inner).with_math_mode(mode)
            }
        } else if let Some(v) = extract_f32_non_bool(other) {
            if reversed {
                apply_binop(op, v, &self.inner).with_math_mode(mode)
            } else {
                apply_binop(op, &self.inner, v).with_math_mode(mode)
            }
        } else {
            return Ok(py.NotImplemented());
        };

        if let Some(err) = inner.error() {
            return Err(to_py_err(err.clone().into()));
        }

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
    fn rows(&self) -> Option<usize> {
        self.inner.rows()
    }

    #[getter]
    fn cols(&self) -> Option<usize> {
        self.inner.cols()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().as_str()
    }

    #[getter]
    fn layout(&self) -> String {
        self.inner.layout().to_string()
    }

    /// Whether this raster holds concrete in-memory data (owned buffer or
    /// zero-copy external view), vs. a lazy expression.
    #[getter]
    fn is_materialized(&self) -> bool {
        self.inner.is_materialized()
    }

    /// Whether this raster is backed by a zero-copy external buffer (e.g. a
    /// read-only NumPy array) rather than an owned internal buffer.
    #[getter]
    fn is_zero_copy(&self) -> bool {
        self.inner.is_zero_copy()
    }

    #[getter]
    fn name(&self) -> Option<String> {
        self.inner.label().map(str::to_owned)
    }

    /// Return a new handle with the given diagnostic label attached.
    fn label(&self, name: String) -> PyRaster {
        PyRaster {
            inner: self.inner.clone().with_name(name),
        }
    }

    /// Alias for `label(name)`.
    fn with_name(&self, name: String) -> PyRaster {
        self.label(name)
    }

    fn __repr__(&self) -> String {
        let mut parts = Vec::with_capacity(5);
        if let Some(name) = self.inner.label() {
            parts.push(format!("name={name:?}"));
        }
        if let Some(shape) = self.inner.shape() {
            parts.push(format!("shape={shape:?}"));
        } else {
            parts.push("shape=symbolic".to_string());
        }
        parts.push(format!("dtype='{}'", self.inner.dtype().as_str()));
        if let Some(view) = self.inner.as_view() {
            parts.push("materialized=True".to_string());
            if view.valid.is_some() {
                parts.push(format!(
                    "valid={}/{}",
                    view.valid_count(),
                    view.values.len()
                ));
            }
        } else {
            parts.push("lazy=True".to_string());
        }
        format!("Raster({})", parts.join(", "))
    }

    /// Validate metadata compatibility across all reachable nodes in the DAG.
    fn validate(&self) -> PyResult<()> {
        self.inner
            .validate()
            .map_err(|report| to_py_err(CoreError::Validation(report)))
    }

    /// Compile and execute this lazy raster using the captured build-time `config`
    /// and active `exec_config`, releasing the GIL during computation.
    fn compute(&self, py: Python<'_>) -> PyResult<PyRaster> {
        let build_cfg = BuildConfig {
            math_mode: self.inner.math_mode(),
        };
        let exec_cfg = active_exec_config(py)?;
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
    #[gen_stub(override_return_type(
        type_repr = "numpy.ma.MaskedArray[typing.Any, numpy.dtype[numpy.float32]]",
        imports = ("numpy", "typing")
    ))]
    fn to_masked_array(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (values, valid_mask) = self.to_numpy_parts(py)?;
        let np = py.import("numpy")?;
        let ma = np.getattr(intern!(py, "ma"))?;
        let mask = match valid_mask {
            Some(valid) => np.call_method1(intern!(py, "logical_not"), (valid,))?,
            None => ma.getattr(intern!(py, "nomask"))?,
        };
        let masked = ma.call_method1(intern!(py, "MaskedArray"), (values, mask))?;
        Ok(masked.unbind())
    }

    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __add__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Raster | Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinOp::Add, false)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __radd__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        lhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Add, true)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __mul__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Raster | Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, rhs, BinOp::Mul, false)
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __rmul__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "Scalar | builtins.float | numpy.number[typing.Any]",
            imports = ("builtins", "numpy", "typing")
        ))]
        lhs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(py, lhs, BinOp::Mul, true)
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "The truth value of a Raster is ambiguous; use .any()/.all() or pv.select(...)",
        ))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let Some(view) = self.inner.as_view() else {
            return Err(PyTypeError::new_err(
                "Cannot implicitly convert lazy Raster to NumPy; call .compute() or .to_numpy()",
            ));
        };
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "Unable to avoid copy while converting Raster to a NumPy array",
            ));
        }
        let arr = view_to_numpy_filled(py, view, f32::NAN)?;
        let Some(dt) = dtype else {
            return Ok(arr.into_any());
        };
        let np = py.import("numpy")?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dtype", dt)?;
        let converted = np.call_method("asarray", (arr,), Some(&kwargs))?;
        Ok(converted.unbind())
    }
}
