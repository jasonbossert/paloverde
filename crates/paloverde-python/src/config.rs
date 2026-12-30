//! Context-local configuration bridging between Python (`paloverde.config`) and Rust.

use paloverde::config::{BuildConfig, ExecConfig};
use paloverde::ir::semantic::MathMode;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3_stub_gen::derive::gen_stub_pyclass_enum;

static CURRENT_BUILD_CONFIG: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static CURRENT_EXEC_CONFIG: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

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

pub(crate) fn active_math_mode(py: Python<'_>) -> PyResult<MathMode> {
    let build_obj = CURRENT_BUILD_CONFIG
        .import(py, "paloverde.config", "current_build_config")?
        .call0()?;
    let math_mode: PyMathMode = build_obj.getattr(intern!(py, "math_mode"))?.extract()?;
    Ok(math_mode.into())
}

pub(crate) fn active_exec_config(py: Python<'_>) -> PyResult<ExecConfig> {
    let exec_obj = CURRENT_EXEC_CONFIG
        .import(py, "paloverde.config", "current_exec_config")?
        .call0()?;
    Ok(ExecConfig {
        tile_size: exec_obj.getattr(intern!(py, "tile_size"))?.extract()?,
        threads: exec_obj.getattr(intern!(py, "threads"))?.extract()?,
        memory_limit: exec_obj.getattr(intern!(py, "memory_limit"))?.extract()?,
    })
}

#[allow(dead_code)]
pub(crate) fn active_configs(py: Python<'_>) -> PyResult<(BuildConfig, ExecConfig)> {
    let build_cfg = BuildConfig {
        math_mode: active_math_mode(py)?,
    };
    let exec_cfg = active_exec_config(py)?;
    Ok((build_cfg, exec_cfg))
}
