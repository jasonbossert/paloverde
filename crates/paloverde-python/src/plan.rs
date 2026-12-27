//! Compiled plan execution and low-level `compile()` entry point.

use std::collections::HashMap;

use numpy::{Element, PyReadonlyArray2, PyUntypedArrayMethods};
use paloverde::bind::bind_with_sources;
use paloverde::compile::{CompiledPlan, compile_plan};
use paloverde::config::{BuildConfig, ExecConfig};
use paloverde::error::PaloverdeError;
use paloverde::execute::execute_compiled;
use paloverde::ir::ast::Expr;
use paloverde::ir::physical::{BufferRole, OutputTarget};
use paloverde::ir::semantic::{
    DataType, GridSpec, Layout, MathMode, MetadataBinding, ScalarMetadata,
};
use paloverde::lower::lower;
use paloverde::optimize::{OptBudget, optimize};
use paloverde::raster::{RasterView, RuntimeValue};
use paloverde::{Raster, Scalar};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::config::{PyMathMode, active_configs};
use crate::handles::{PyRaster, PyScalar};
use crate::ir::PyExpr;
use crate::numpy_io::{PyRasterOutput, view_to_numpy_parts};
use crate::to_py_err;

const TRACE_SENTINEL_SHAPE: (usize, usize) = (1, 1);

fn compile_expr_to_plan(
    expr: &Expr,
    bindings: &HashMap<String, MetadataBinding>,
    mode: MathMode,
    reject_bound_rasters: bool,
) -> paloverde::error::Result<CompiledPlan> {
    let (graph, bound_sources) = bind_with_sources(expr, bindings);
    if reject_bound_rasters && !bound_sources.is_empty() {
        return Err(PaloverdeError::Execution(
            "cannot capture concrete Raster handles inside @pv.compile; \
             pass them as function arguments instead"
                .to_string(),
        ));
    }
    let opt = optimize(&graph, mode, OptBudget::default())?;
    let plan = lower(&opt.graph, mode)?;
    if matches!(plan.output, OutputTarget::Scalar { .. }) {
        return Err(PaloverdeError::Execution(
            "scalar-only expressions are not supported by Python compile(); \
             expression must produce a raster"
                .to_string(),
        ));
    }
    compile_plan(&plan)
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

/// Thread-safe compiled native plan; releases the GIL in `run()`.
#[gen_stub_pyclass]
#[pyclass(name = "CompiledPlan", module = "paloverde._paloverde.ir")]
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

    /// Internal: executes the compiled plan against `Raster` handles and float scalars,
    /// materializing any lazy input rasters first using the active config.
    #[pyo3(signature = (rasters, scalars=None))]
    fn _run_handles(
        &self,
        py: Python<'_>,
        rasters: HashMap<String, PyRef<'_, PyRaster>>,
        scalars: Option<HashMap<String, f32>>,
    ) -> PyResult<PyRaster> {
        let scalars = scalars.unwrap_or_default();
        let handles: Vec<(String, Raster)> = self
            .inner
            .plan
            .buffers
            .iter()
            .filter_map(|role| match role {
                BufferRole::Input { name, .. } => {
                    rasters.get(name).map(|r| (name.clone(), r.inner.clone()))
                }
                _ => None,
            })
            .collect();

        let needs_compute = handles.iter().any(|(_, r)| r.as_view().is_none());
        let (build_cfg, exec_cfg) = if needs_compute {
            active_configs(py)?
        } else {
            (BuildConfig::default(), ExecConfig::default())
        };

        let inner = py
            .detach(move || {
                let mut materialized = Vec::with_capacity(handles.len());
                for (name, r) in handles {
                    let ready = if r.as_view().is_some() {
                        r
                    } else {
                        r.compute_with_config(&build_cfg, &exec_cfg)?
                    };
                    materialized.push((name, ready));
                }

                let mut rt_inputs: HashMap<String, RuntimeValue<'_>> =
                    HashMap::with_capacity(materialized.len() + scalars.len());
                for (name, r) in &materialized {
                    let view = r.as_view().ok_or_else(|| {
                        PaloverdeError::Execution(format!(
                            "raster `{name}` could not be materialized into a readable buffer"
                        ))
                    })?;
                    rt_inputs.insert(name.clone(), RuntimeValue::Raster(view));
                }
                for (name, val) in &scalars {
                    rt_inputs.insert(name.clone(), RuntimeValue::ScalarF32(*val));
                }

                let out_buf = execute_compiled(&self.inner, &rt_inputs)?.into_raster()?;
                Ok::<Raster, PaloverdeError>(Raster::from_buffer(out_buf))
            })
            .map_err(to_py_err)?;

        Ok(PyRaster { inner })
    }
}

#[gen_stub_pyfunction(module = "paloverde._paloverde.ir")]
#[pyfunction]
#[pyo3(signature = (expr, rasters, scalars=None, math_mode=PyMathMode::Strict))]
pub fn compile(
    py: Python<'_>,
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

    let expr = expr.inner.clone();
    let mode: MathMode = math_mode.into();
    let compiled = py
        .detach(|| compile_expr_to_plan(&expr, &bindings, mode, false))
        .map_err(to_py_err)?;

    Ok(PyCompiledPlan { inner: compiled })
}

/// Internal: construct a symbolic `Raster` matching `template`'s dtype and layout.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn _symbolic_raster_like(template: &PyRaster, name: String) -> PyRaster {
    PyRaster {
        inner: Raster::symbolic(name, template.inner.dtype(), template.inner.layout()),
    }
}

/// Internal: construct a symbolic `Scalar` matching `template`'s dtype (or `float32`).
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (name, template=None))]
pub fn _symbolic_scalar_like(name: String, template: Option<&PyScalar>) -> PyScalar {
    let dtype = template.map_or(DataType::F32, |s| s.inner.dtype());
    PyScalar {
        inner: Scalar::symbolic(name, dtype),
    }
}

/// Internal: compile a traced `Raster` handle using the dtype/layout of its raster inputs.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (traced, rasters, scalars=None, math_mode=PyMathMode::Strict))]
pub fn _compile_traced(
    py: Python<'_>,
    traced: &PyRaster,
    rasters: HashMap<String, PyRef<'_, PyRaster>>,
    scalars: Option<Vec<String>>,
    math_mode: PyMathMode,
) -> PyResult<PyCompiledPlan> {
    let mut bindings = HashMap::with_capacity(rasters.len() + scalars.as_ref().map_or(0, Vec::len));
    for (name, r) in rasters {
        let grid = GridSpec::new(r.inner.layout(), r.inner.dtype(), TRACE_SENTINEL_SHAPE);
        bindings.insert(name, MetadataBinding::Grid(grid));
    }
    for name in scalars.unwrap_or_default() {
        bindings.insert(
            name,
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        );
    }

    let expr = traced.inner.expr().clone();
    let mode: MathMode = math_mode.into();
    let compiled = py
        .detach(|| compile_expr_to_plan(&expr, &bindings, mode, true))
        .map_err(to_py_err)?;

    Ok(PyCompiledPlan { inner: compiled })
}
