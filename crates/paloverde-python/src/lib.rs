//! PyO3 + NumPy bindings for `paloverde`.
//! Drives `bind -> optimize -> lower -> compile` in `py::compile`, and borrows NumPy buffers zero-copy in `CompiledPlan::run`.

use std::collections::HashMap;
use std::sync::Arc;

use numpy::{Element, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use paloverde::bind::bind;
use paloverde::compile::{CompiledPlan, compile_plan};
use paloverde::config::{BuildConfig, ExecConfig};
use paloverde::error::{PaloverdeError, SourceSpan};
use paloverde::execute::execute_compiled;
use paloverde::ir::ast::{Expr, lit as rs_lit, raster as rs_raster, var as rs_var};
use paloverde::ir::physical::OutputTarget;
use paloverde::ir::semantic::{
    DataType, GridSpec, Layout, MathMode, MetadataBinding, ScalarMetadata,
};
use paloverde::lower::lower;
use paloverde::optimize::{OptBudget, optimize};
use paloverde::raster::{RasterBacking, RasterView, RuntimeValue};
use paloverde::{Raster, Scalar};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::define_stub_info_gatherer;
use pyo3_stub_gen::derive::{
    gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pyfunction, gen_stub_pymethods,
};

fn to_py_err(err: PaloverdeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn py_caller_span(py: Python<'_>) -> Option<SourceSpan> {
    let sys = py.import("sys").ok()?;
    let frame = sys.call_method1("_getframe", (0,)).ok()?;
    let code = frame.getattr("f_code").ok()?;
    let file: String = code.getattr("co_filename").ok()?.extract().ok()?;
    let line: u32 = frame.getattr("f_lineno").ok()?.extract().ok()?;
    Some(SourceSpan::new(file, line, 0))
}

fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::F32 => "float32",
    }
}

fn active_build_config(py: Python<'_>) -> PyResult<BuildConfig> {
    let cfg_mod = py.import("paloverde.config")?;
    let cfg = cfg_mod.call_method0("current_build_config")?;
    let math_mode: PyMathMode = cfg.getattr("math_mode")?.extract()?;
    Ok(BuildConfig {
        math_mode: math_mode.into(),
    })
}

fn active_exec_config(py: Python<'_>) -> PyResult<ExecConfig> {
    let cfg_mod = py.import("paloverde.config")?;
    let cfg = cfg_mod.call_method0("current_exec_config")?;
    let tile_size: (usize, usize) = cfg.getattr("tile_size")?.extract()?;
    let threads: Option<usize> = cfg.getattr("threads")?.extract()?;
    let memory_limit: Option<usize> = cfg.getattr("memory_limit")?.extract()?;
    Ok(ExecConfig {
        tile_size,
        threads,
        memory_limit,
    })
}

fn extract_expr_or_lit(obj: &Bound<'_, PyAny>) -> Option<Expr> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Some(e.inner.clone());
    }
    if let Ok(v) = obj.extract::<f32>() {
        return Some(rs_lit(v));
    }
    None
}

fn require_c_contiguous<'py, T: Element>(
    arr: &'py PyReadonlyArray2<'py, T>,
    kind: &str,
    name: &str,
) -> PyResult<&'py [T]> {
    // `as_slice()` also accepts Fortran-contiguous arrays, so check C-order explicitly.
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{kind} `{name}` must be C-contiguous"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{kind} `{name}` must be C-contiguous")))
}

fn borrow_numpy_views<'py>(
    rasters: &'py HashMap<String, PyReadonlyArray2<'py, f32>>,
    masks: &'py HashMap<String, PyReadonlyArray2<'py, bool>>,
) -> PyResult<HashMap<String, RasterView<'py>>> {
    let mut views = HashMap::with_capacity(rasters.len());
    for (name, arr) in rasters {
        let shape = arr.shape();
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (shape[0], shape[1]));
        let values = require_c_contiguous(arr, "raster", name)?;

        let valid = if let Some(mask_arr) = masks.get(name) {
            if mask_arr.shape() != shape {
                return Err(PyValueError::new_err(format!(
                    "mask shape {:?} does not match raster `{name}` shape {:?}",
                    mask_arr.shape(),
                    shape
                )));
            }
            let bools = require_c_contiguous(mask_arr, "mask", name)?;
            // SAFETY: `bool` in Rust/NumPy is 1 byte (`0` or `1`).
            Some(unsafe { std::slice::from_raw_parts(bools.as_ptr().cast::<u8>(), bools.len()) })
        } else {
            None
        };

        views.insert(
            name.clone(),
            RasterView {
                grid,
                values,
                valid,
            },
        );
    }
    Ok(views)
}

type PyRasterOutput = (Py<PyArray2<f32>>, Option<Py<PyArray2<bool>>>);

fn view_to_numpy_parts(py: Python<'_>, view: RasterView<'_>) -> PyResult<PyRasterOutput> {
    let (rows, cols) = view.grid.shape;
    let out_arr = PyArray2::<f32>::zeros(py, [rows, cols], false);
    // SAFETY: `out_arr` was just allocated with shape `[rows, cols]` in C-order
    // and is uniquely owned here with the GIL held, so no other references exist.
    unsafe {
        out_arr
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .copy_from_slice(view.values);
    }

    let out_mask = match view.valid {
        Some(valid_bytes) => {
            let mask_arr = PyArray2::<bool>::zeros(py, [rows, cols], false);
            // SAFETY: `mask_arr` was just allocated with shape `[rows, cols]` in C-order
            // and is uniquely owned here with the GIL held, so no other references exist.
            let dst = unsafe {
                mask_arr
                    .as_slice_mut()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            };
            for (d, s) in dst.iter_mut().zip(valid_bytes.iter()) {
                *d = *s != 0;
            }
            Some(mask_arr.unbind())
        }
        None => None,
    };

    Ok((out_arr.unbind(), out_mask))
}

#[gen_stub_pyclass]
#[pyclass(name = "Expr", module = "paloverde._paloverde.ir", from_py_object)]
#[derive(Clone)]
pub struct PyExpr {
    inner: Expr,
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

#[gen_stub_pyclass_enum]
#[pyclass(
    name = "MathMode",
    module = "paloverde._paloverde",
    eq,
    eq_int,
    frozen,
    hash,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyMathMode {
    Strict,
    Fast,
}

impl From<PyMathMode> for MathMode {
    fn from(mode: PyMathMode) -> Self {
        match mode {
            PyMathMode::Strict => MathMode::Strict,
            PyMathMode::Fast => MathMode::Fast,
        }
    }
}

/// Lazy typed handle to a scalar value, parameter, or reduction result.
#[gen_stub_pyclass]
#[pyclass(name = "Scalar", module = "paloverde._paloverde", from_py_object)]
#[derive(Clone)]
pub struct PyScalar {
    inner: Scalar,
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

    /// Evaluate and return the scalar value, or `None` if all inputs are `NoData`.
    fn item(&self, py: Python<'_>) -> PyResult<Option<f32>> {
        py.detach(|| self.inner.item()).map_err(to_py_err)
    }

    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;

    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(r) = rhs.extract::<PyRef<'_, PyRaster>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner + &r.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(s) = rhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyScalar {
                    inner: &self.inner + &s.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = rhs.extract::<f32>() {
            return Py::new(
                py,
                PyScalar {
                    inner: &self.inner + v,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(v) = lhs.extract::<f32>() {
            return Py::new(
                py,
                PyScalar {
                    inner: v + &self.inner,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(r) = rhs.extract::<PyRef<'_, PyRaster>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner * &r.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(s) = rhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyScalar {
                    inner: &self.inner * &s.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = rhs.extract::<f32>() {
            return Py::new(
                py,
                PyScalar {
                    inner: &self.inner * v,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(v) = lhs.extract::<f32>() {
            return Py::new(
                py,
                PyScalar {
                    inner: v * &self.inner,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }
}

/// Lazy, immutable, `Arc`-backed 2D raster handle.
#[gen_stub_pyclass]
#[pyclass(name = "Raster", module = "paloverde._paloverde", from_py_object)]
#[derive(Clone)]
pub struct PyRaster {
    inner: Raster,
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
    fn is_materialized(&self) -> bool {
        self.inner.is_materialized()
    }

    fn label(&self) -> Option<String> {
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
        let build_cfg = active_build_config(py)?;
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
        if let Some(view) = self.inner.as_view() {
            return view_to_numpy_parts(py, view);
        }
        let materialized = self.compute(py)?;
        let view = materialized.inner.as_view().ok_or_else(|| {
            PyValueError::new_err("compute() did not produce a materialized buffer")
        })?;
        view_to_numpy_parts(py, view)
    }

    /// Return a `float32` NumPy array with invalid cells filled with `nodata`
    /// (default `NaN`), computing first if lazy.
    #[pyo3(signature = (nodata=f32::NAN))]
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float32]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn to_numpy(&self, py: Python<'_>, nodata: f32) -> PyResult<Py<PyArray2<f32>>> {
        let owned;
        let view = if let Some(v) = self.inner.as_view() {
            v
        } else {
            owned = self.compute(py)?;
            owned.inner.as_view().ok_or_else(|| {
                PyValueError::new_err("compute() did not produce a materialized buffer")
            })?
        };
        let (rows, cols) = view.grid.shape;
        let out_arr = PyArray2::<f32>::zeros(py, [rows, cols], false);
        // SAFETY: `out_arr` was just allocated with shape `[rows, cols]` in C-order
        // and is uniquely owned here with the GIL held, so no other references exist.
        let dst = unsafe {
            out_arr
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        };
        match view.valid {
            Some(valid_bytes) => {
                for ((d, &v), &ok) in dst
                    .iter_mut()
                    .zip(view.values.iter())
                    .zip(valid_bytes.iter())
                {
                    *d = if ok != 0 { v } else { nodata };
                }
            }
            None => dst.copy_from_slice(view.values),
        }
        Ok(out_arr.unbind())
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
        if let Ok(r) = rhs.extract::<PyRef<'_, PyRaster>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: self.inner.add_with_span(&r.inner, py_caller_span(py)),
                },
            )
            .map(Py::into_any);
        }
        if let Ok(s) = rhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner + &s.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = rhs.extract::<f32>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner + v,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = lhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &s.inner + &self.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = lhs.extract::<f32>() {
            return Py::new(
                py,
                PyRaster {
                    inner: v + &self.inner,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(r) = rhs.extract::<PyRef<'_, PyRaster>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: self.inner.mul_with_span(&r.inner, py_caller_span(py)),
                },
            )
            .map(Py::into_any);
        }
        if let Ok(s) = rhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner * &s.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = rhs.extract::<f32>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &self.inner * v,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
    }

    #[gen_stub(override_return_type(type_repr = "Raster"))]
    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = lhs.extract::<PyRef<'_, PyScalar>>() {
            return Py::new(
                py,
                PyRaster {
                    inner: &s.inner * &self.inner,
                },
            )
            .map(Py::into_any);
        }
        if let Ok(v) = lhs.extract::<f32>() {
            return Py::new(
                py,
                PyRaster {
                    inner: v * &self.inner,
                },
            )
            .map(Py::into_any);
        }
        Ok(py.NotImplemented())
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

/// Thread-safe compiled native plan; releases the GIL in `run()`.
#[gen_stub_pyclass]
#[pyclass(name = "CompiledPlan", module = "paloverde._paloverde")]
pub struct PyCompiledPlan {
    inner: CompiledPlan,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCompiledPlan {
    /// Executes the compiled plan against C-contiguous float32 NumPy arrays
    /// (zero-copy borrowed inside `py.detach`) and optional boolean validity masks.
    #[pyo3(signature = (rasters, masks=None, scalars=None))]
    #[gen_stub(override_return_type(
        type_repr = "tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.bool_] | None]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        rasters: HashMap<String, PyReadonlyArray2<'py, f32>>,
        #[gen_stub(override_type(
            type_repr = "dict[str, numpy.typing.NDArray[numpy.bool_]] | None",
            imports = ("numpy", "numpy.typing")
        ))]
        masks: Option<HashMap<String, PyReadonlyArray2<'py, bool>>>,
        scalars: Option<HashMap<String, f32>>,
    ) -> PyResult<PyRasterOutput> {
        let masks = masks.unwrap_or_default();
        let scalars = scalars.unwrap_or_default();

        let views = borrow_numpy_views(&rasters, &masks)?;
        let mut rt_inputs: HashMap<String, RuntimeValue<'_>> =
            HashMap::with_capacity(views.len() + scalars.len());
        for (name, view) in &views {
            rt_inputs.insert(name.clone(), RuntimeValue::Raster(*view));
        }
        for (name, val) in &scalars {
            rt_inputs.insert(name.clone(), RuntimeValue::ScalarF32(*val));
        }

        let eval_res = py
            .detach(|| execute_compiled(&self.inner, &rt_inputs))
            .map_err(to_py_err)?;

        let out_buf = eval_res.into_raster().map_err(to_py_err)?;
        view_to_numpy_parts(py, out_buf.as_view())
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyMode {
    Auto,
    Always,
    Never,
}

fn parse_copy_mode(copy: Option<&Bound<'_, PyAny>>) -> PyResult<CopyMode> {
    let Some(copy_obj) = copy else {
        return Ok(CopyMode::Auto);
    };
    if let Ok(s) = copy_obj.extract::<String>() {
        if s == "auto" {
            return Ok(CopyMode::Auto);
        }
        return Err(PyValueError::new_err(format!(
            "invalid copy mode `{s}`; expected \"auto\", True, or False"
        )));
    }
    if let Ok(b) = copy_obj.extract::<bool>() {
        return Ok(if b { CopyMode::Always } else { CopyMode::Never });
    }
    Err(PyValueError::new_err(
        "invalid copy mode; expected \"auto\", True, or False",
    ))
}

/// Zero-copy backing for a read-only, C-contiguous, aligned 2D `float32` NumPy array.
struct NumpyBacking {
    /// Keeps the underlying NumPy array alive for the lifetime of this backing.
    _owner: Py<PyAny>,
    grid: GridSpec,
    ptr: *const f32,
    len: usize,
    valid: Option<Vec<u8>>,
}

impl std::fmt::Debug for NumpyBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumpyBacking")
            .field("grid", &self.grid)
            .field("len", &self.len)
            .field("has_valid", &self.valid.is_some())
            .finish()
    }
}

// SAFETY: `NumpyBacking` is only constructed for C-contiguous, aligned `float32`
// NumPy arrays whose entire `ndarray` base chain is read-only (`!flags.writeable`)
// down to an owning `ndarray`, while holding a strong `Py<PyAny>` owner reference.
// Under the `from_numpy` immutability contract (callers must not re-enable writes
// via `setflags(write=True)` while a zero-copy `Raster` references the buffer),
// the pointer remains valid and immutable for the lifetime of `self`, so sharing
// immutable references across threads is sound.
unsafe impl Send for NumpyBacking {}
// SAFETY: See `Send` impl above.
unsafe impl Sync for NumpyBacking {}

impl RasterBacking for NumpyBacking {
    fn grid(&self) -> GridSpec {
        self.grid
    }

    fn as_view(&self) -> RasterView<'_> {
        // SAFETY: `self.ptr` and `self.len` were obtained from `PyReadonlyArray2::as_slice()`
        // on a C-contiguous, aligned, read-only `float32` NumPy array kept alive by
        // `self._owner`.
        let values = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
        RasterView {
            grid: self.grid,
            values,
            valid: self.valid.as_deref(),
        }
    }
}

/// Walk `arr.base` to verify that `arr` and every backing `ndarray` ancestor are
/// read-only down to an owning `ndarray` (rejecting read-only views of writable
/// arrays or mutable non-`ndarray` buffers such as `bytearray` / `mmap`).
fn is_immutably_backed(arr: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = arr.py();
    let ndarray_type = py.import("numpy")?.getattr("ndarray")?;
    let mut cur = arr.clone();

    for _ in 0..64 {
        let flags = cur.getattr("flags")?;
        let writeable: bool = flags.getattr("writeable")?.extract()?;
        if writeable {
            return Ok(false);
        }
        let owndata: bool = flags.getattr("owndata")?.extract()?;
        let base = cur.getattr("base")?;
        if owndata && base.is_none() {
            return Ok(true);
        }
        if base.is_none() || !base.is_instance(&ndarray_type)? {
            return Ok(false);
        }
        cur = base;
    }

    Ok(false)
}

fn try_build_external_backing(
    arr: &Bound<'_, PyAny>,
    valid_mask: Option<&Bound<'_, PyAny>>,
    strict: bool,
) -> PyResult<Option<Arc<dyn RasterBacking>>> {
    let readonly: PyReadonlyArray2<'_, f32> = match arr.extract() {
        Ok(r) => r,
        Err(_) => {
            if strict {
                return Err(PyValueError::new_err(
                    "copy=False requires a read-only, C-contiguous 2D float32 array; \
                     use copy=\"auto\" or convert with np.ascontiguousarray(arr, dtype=np.float32)",
                ));
            }
            return Ok(None);
        }
    };

    if !readonly.is_c_contiguous() {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires a C-contiguous array; \
                 use copy=\"auto\" or np.ascontiguousarray(arr)",
            ));
        }
        return Ok(None);
    }

    let writeable: bool = arr.getattr("flags")?.getattr("writeable")?.extract()?;
    if writeable {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires a read-only array; \
                 call arr.setflags(write=False) or use copy=\"auto\"",
            ));
        }
        return Ok(None);
    }

    if !is_immutably_backed(arr)? {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires an array whose underlying buffer is read-only \
                 (not a view of a writable base); mark the base array read-only or use copy=\"auto\"",
            ));
        }
        return Ok(None);
    }

    let shape = readonly.shape();
    let expected_shape = (shape[0], shape[1]);
    let slice = match readonly.as_slice() {
        Ok(s) => s,
        Err(_) => {
            if strict {
                return Err(PyValueError::new_err(
                    "copy=False requires a C-contiguous, aligned array; \
                     use copy=\"auto\" or np.ascontiguousarray(arr)",
                ));
            }
            return Ok(None);
        }
    };
    let valid = match valid_mask {
        Some(mask_obj) => Some(extract_valid_mask_vec(mask_obj, expected_shape)?),
        None => None,
    };

    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, expected_shape);
    Ok(Some(Arc::new(NumpyBacking {
        _owner: arr.clone().unbind(),
        grid,
        ptr: slice.as_ptr(),
        len: slice.len(),
        valid,
    })))
}

fn extract_valid_mask_vec(
    mask_obj: &Bound<'_, PyAny>,
    expected_shape: (usize, usize),
) -> PyResult<Vec<u8>> {
    let py = mask_obj.py();
    let np = py.import("numpy")?;
    let mask_arr_obj = np.call_method1("ascontiguousarray", (mask_obj, np.getattr("bool_")?))?;
    let mask_arr: PyReadonlyArray2<'_, bool> = mask_arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("valid_mask must be a 2D boolean array"))?;
    let shape = mask_arr.shape();
    if (shape[0], shape[1]) != expected_shape {
        return Err(PyValueError::new_err(format!(
            "valid_mask shape ({}, {}) does not match array shape {expected_shape:?}",
            shape[0], shape[1]
        )));
    }
    let slice = mask_arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("valid_mask must be C-contiguous"))?;
    Ok(slice.iter().map(|&b| u8::from(b)).collect())
}

/// Construct a data-bound `Raster` from a 2D NumPy array or `MaskedArray`.
///
/// `copy="auto"` (default) zero-copies C-contiguous, aligned `float32` arrays
/// whose underlying `ndarray` buffer is read-only, and copies otherwise.
/// `copy=True` always copies; `copy=False` requires zero-copy eligibility and
/// raises `ValueError` otherwise. Callers using zero-copy must not re-enable
/// mutability via `arr.setflags(write=True)` while the `Raster` is live.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (arr, valid_mask=None, name=None, copy=None))]
pub fn from_numpy(
    py: Python<'_>,
    arr: &Bound<'_, PyAny>,
    valid_mask: Option<&Bound<'_, PyAny>>,
    name: Option<String>,
    #[gen_stub(override_type(
        type_repr = "typing.Literal['auto'] | builtins.bool | None",
        imports = ("builtins", "typing")
    ))]
    copy: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRaster> {
    let copy_mode = parse_copy_mode(copy)?;

    let np = py.import("numpy")?;
    let ma = np.getattr("ma")?;
    let is_masked: bool = ma.call_method1("isMaskedArray", (arr,))?.extract()?;

    if is_masked && valid_mask.is_some() {
        return Err(PyValueError::new_err(
            "cannot pass both a MaskedArray and an explicit valid_mask",
        ));
    }

    if is_masked && copy_mode == CopyMode::Never {
        return Err(PyValueError::new_err(
            "copy=False is not supported for MaskedArray; use copy=\"auto\" or copy=True",
        ));
    }

    if !is_masked
        && copy_mode != CopyMode::Always
        && let Some(backing) =
            try_build_external_backing(arr, valid_mask, copy_mode == CopyMode::Never)?
    {
        let mut raster = Raster::from_backing(backing);
        if let Some(label) = name {
            raster = raster.with_name(label);
        }
        return Ok(PyRaster { inner: raster });
    }

    let data_obj = if is_masked {
        ma.call_method1("getdata", (arr,))?
    } else {
        arr.clone()
    };

    let c_arr_obj = np.call_method1("require", (data_obj, np.getattr("float32")?, ["C", "A"]))?;
    let c_arr: PyReadonlyArray2<'_, f32> = c_arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("from_numpy expects a 2D numeric array"))?;
    let shape = c_arr.shape();
    let expected_shape = (shape[0], shape[1]);
    let values = c_arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be C-contiguous and aligned"))?;

    let mut raster = Raster::from_slice(values, expected_shape).map_err(to_py_err)?;

    let valid_vec = if is_masked {
        let has_masked: bool = ma.call_method1("is_masked", (arr,))?.extract()?;
        if has_masked {
            let np_mask = ma.call_method1("getmaskarray", (arr,))?;
            let inverted = np.call_method1("logical_not", (np_mask,))?;
            Some(extract_valid_mask_vec(&inverted, expected_shape)?)
        } else {
            None
        }
    } else if let Some(mask_obj) = valid_mask {
        Some(extract_valid_mask_vec(mask_obj, expected_shape)?)
    } else {
        None
    };

    if let Some(valid) = valid_vec {
        raster = raster.with_valid_mask(valid).map_err(to_py_err)?;
    }
    if let Some(label) = name {
        raster = raster.with_name(label);
    }

    Ok(PyRaster { inner: raster })
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (expr, rasters, scalars=None, math_mode=PyMathMode::Strict))]
pub fn compile(
    expr: &PyExpr,
    rasters: HashMap<String, (usize, usize)>,
    scalars: Option<Vec<String>>,
    math_mode: PyMathMode,
) -> PyResult<PyCompiledPlan> {
    let mut bindings = HashMap::new();
    for (name, shape) in rasters {
        bindings.insert(
            name,
            MetadataBinding::Grid(GridSpec::new(Layout::RowMajor, DataType::F32, shape)),
        );
    }
    for name in scalars.unwrap_or_default() {
        bindings.insert(
            name,
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        );
    }

    let mode: MathMode = math_mode.into();
    let graph = bind(&expr.inner, &bindings);
    let opt = optimize(&graph, mode, OptBudget::default()).map_err(to_py_err)?;
    let plan = lower(&opt.graph, mode).map_err(to_py_err)?;
    if matches!(plan.output, OutputTarget::Scalar { .. }) {
        return Err(PyValueError::new_err(
            "scalar-only expressions are not supported by Python compile(); expression must produce a raster",
        ));
    }
    let compiled = compile_plan(&plan).map_err(to_py_err)?;

    Ok(PyCompiledPlan { inner: compiled })
}

fn register_ir_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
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

#[pymodule]
fn _paloverde(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_ir_submodule(m)?;
    m.add_class::<PyMathMode>()?;
    m.add_class::<PyRaster>()?;
    m.add_class::<PyScalar>()?;
    m.add_class::<PyCompiledPlan>()?;
    m.add_function(wrap_pyfunction!(from_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;

    Ok(())
}

define_stub_info_gatherer!(stub_info);
