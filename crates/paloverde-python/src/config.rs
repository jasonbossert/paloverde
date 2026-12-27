//! Context-local configuration bridging between Python (`paloverde.config`) and Rust.

use paloverde::config::{BuildConfig, ExecConfig};
use paloverde::ir::semantic::MathMode;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyclass_enum;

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

pub(crate) fn active_build_config(py: Python<'_>) -> PyResult<BuildConfig> {
    let cfg_mod = py.import("paloverde.config")?;
    let cfg = cfg_mod.call_method0("current_build_config")?;
    let math_mode: PyMathMode = cfg.getattr("math_mode")?.extract()?;
    Ok(BuildConfig {
        math_mode: math_mode.into(),
    })
}

pub(crate) fn active_exec_config(py: Python<'_>) -> PyResult<ExecConfig> {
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
