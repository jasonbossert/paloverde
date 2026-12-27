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

pub(crate) fn active_configs(py: Python<'_>) -> PyResult<(BuildConfig, ExecConfig)> {
    let cfg_mod = py.import("paloverde.config")?;

    let build_obj = cfg_mod.call_method0("current_build_config")?;
    let math_mode: PyMathMode = build_obj.getattr("math_mode")?.extract()?;
    let build_cfg = BuildConfig {
        math_mode: math_mode.into(),
    };

    let exec_obj = cfg_mod.call_method0("current_exec_config")?;
    let exec_cfg = ExecConfig {
        tile_size: exec_obj.getattr("tile_size")?.extract()?,
        threads: exec_obj.getattr("threads")?.extract()?,
        memory_limit: exec_obj.getattr("memory_limit")?.extract()?,
    };

    Ok((build_cfg, exec_cfg))
}
