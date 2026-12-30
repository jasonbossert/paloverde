//! Compiled plan execution and low-level `compile()` entry point.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use paloverde::compiler::bind::bind_with_sources;
use paloverde::compiler::compile::{CompiledPlan, compile_plan};
use paloverde::compiler::execute::execute_compiled;
use paloverde::compiler::lower::lower;
use paloverde::compiler::optimize::{OptBudget, optimize};
use paloverde::error::PaloverdeError;
use paloverde::ir::ast::Expr;
use paloverde::ir::physical::{OutputTarget, Segment};
use paloverde::ir::semantic::{
    DataType, GridSpec, Layout, MathMode, MetadataBinding, ScalarMetadata,
};
use paloverde::raster::{RasterView, RuntimeValue};
use paloverde::{Raster, Scalar};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::config::PyMathMode;
use crate::handles::{PyRaster, PyScalar};
use crate::ir::PyExpr;
use crate::numpy_io::{
    PyRasterOutput, c_contiguous_slice, check_immutably_backed, view_to_numpy_parts,
};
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

struct DetachedRasterInput<'py> {
    grid: GridSpec,
    values: Cow<'py, [f32]>,
    valid: Option<Cow<'py, [u8]>>,
}

impl DetachedRasterInput<'_> {
    fn as_view(&self) -> RasterView<'_> {
        RasterView {
            grid: self.grid,
            values: self.values.as_ref(),
            valid: self.valid.as_deref(),
        }
    }
}

fn prepare_detached_inputs<'py>(
    py: Python<'py>,
    rasters: &'py HashMap<String, PyReadonlyArray2<'py, f32>>,
    masks: &'py HashMap<String, PyReadonlyArray2<'py, bool>>,
) -> PyResult<HashMap<String, DetachedRasterInput<'py>>> {
    let np = py.import("numpy")?;
    let mut prepared = HashMap::with_capacity(rasters.len());
    for (name, arr) in rasters {
        let shape = arr.shape();
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (shape[0], shape[1]));
        let values_slice = c_contiguous_slice(arr, "raster", name)?;
        // Only zero-copy across `py.detach` when the underlying NumPy buffer is
        // immutably backed; otherwise snapshot into owned memory before releasing the GIL.
        let values = if check_immutably_backed(&np, arr.as_any())?.is_ok() {
            Cow::Borrowed(values_slice)
        } else {
            Cow::Owned(values_slice.to_vec())
        };

        let valid = if let Some(mask_arr) = masks.get(name) {
            if mask_arr.shape() != shape {
                return Err(PyValueError::new_err(format!(
                    "mask shape {:?} does not match raster `{name}` shape {:?}",
                    mask_arr.shape(),
                    shape
                )));
            }
            let bools = c_contiguous_slice(mask_arr, "mask", name)?;
            // SAFETY: `bool` in Rust/NumPy is 1 byte (`0` or `1`).
            let bytes =
                unsafe { std::slice::from_raw_parts(bools.as_ptr().cast::<u8>(), bools.len()) };
            let mask_cow = if check_immutably_backed(&np, mask_arr.as_any())?.is_ok() {
                Cow::Borrowed(bytes)
            } else {
                Cow::Owned(bytes.to_vec())
            };
            Some(mask_cow)
        } else {
            None
        };

        prepared.insert(
            name.clone(),
            DetachedRasterInput {
                grid,
                values,
                valid,
            },
        );
    }
    Ok(prepared)
}

/// Thread-safe compiled native plan; releases the GIL in `run()`.
#[gen_stub_pyclass]
#[pyclass(name = "CompiledPlan", module = "paloverde._paloverde.ir")]
pub struct PyCompiledPlan {
    inner: Arc<CompiledPlan>,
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

        let prepared = prepare_detached_inputs(py, &rasters, &masks)?;
        let mut rt_inputs: HashMap<String, RuntimeValue<'_>> =
            HashMap::with_capacity(prepared.len() + scalars.len());
        for (name, input) in &prepared {
            rt_inputs.insert(name.clone(), RuntimeValue::Raster(input.as_view()));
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

    /// Internal: scalar input names referenced by this compiled plan.
    fn _scalar_input_names(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut names = Vec::new();
        let plan = self.inner.plan();
        for seg in &plan.segments {
            match seg {
                Segment::Jit(jit_seg) => {
                    for name in &jit_seg.scalar_inputs {
                        if seen.insert(name.as_str()) {
                            names.push(name.clone());
                        }
                    }
                }
            }
        }
        if let OutputTarget::Scalar { scalar_inputs, .. } = &plan.output {
            for name in scalar_inputs {
                if seen.insert(name.as_str()) {
                    names.push(name.clone());
                }
            }
        }
        names
    }

    /// Internal: binds the compiled plan to `Raster` handles and float scalars,
    /// returning a lazy `Raster` handle without executing yet.
    #[pyo3(signature = (rasters, scalars=None, math_mode=PyMathMode::Strict))]
    fn _bind_handles(
        &self,
        rasters: HashMap<String, PyRef<'_, PyRaster>>,
        scalars: Option<HashMap<String, f32>>,
        math_mode: PyMathMode,
    ) -> PyResult<PyRaster> {
        let raster_map: HashMap<String, Raster> = rasters
            .into_iter()
            .map(|(k, v)| (k, v.inner.clone()))
            .collect();
        let scalar_vec: Vec<(String, f32)> = scalars.unwrap_or_default().into_iter().collect();
        let inner = Raster::from_compiled_plan(
            Arc::clone(&self.inner),
            raster_map,
            scalar_vec,
            math_mode.into(),
        )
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

    Ok(PyCompiledPlan {
        inner: Arc::new(compiled),
    })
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

    Ok(PyCompiledPlan {
        inner: Arc::new(compiled),
    })
}
