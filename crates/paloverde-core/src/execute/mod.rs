//! Stage 5: Evaluates a `CompiledPlan` (`execute_compiled`) or a `semantic::Graph` directly
//! (`eval_reference`, the ground-truth oracle for testing optimization and JIT parity).

mod compiled;
#[cfg(test)]
mod parity_tests;
mod reference;

use std::collections::HashMap;

use crate::error::{PaloverdeError, Result};
use crate::raster::{RasterBuffer, RuntimeValue};

pub use compiled::{execute_compiled, execute_compiled_handles};
pub use reference::eval_reference;

/// Result of evaluating a validated semantic IR `Graph`.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalResult {
    ScalarF32(f32),
    Raster(RasterBuffer),
}

impl EvalResult {
    pub fn into_raster(self) -> Result<RasterBuffer> {
        match self {
            EvalResult::Raster(buf) => Ok(buf),
            EvalResult::ScalarF32(_) => Err(PaloverdeError::Execution(
                "expected raster result, found scalar".to_string(),
            )),
        }
    }

    pub fn into_scalar_f32(self) -> Result<f32> {
        match self {
            EvalResult::ScalarF32(v) => Ok(v),
            EvalResult::Raster(_) => Err(PaloverdeError::Execution(
                "expected scalar result, found raster".to_string(),
            )),
        }
    }
}

pub(super) fn collect_scalars(
    names: &[String],
    inputs: &HashMap<String, RuntimeValue<'_>>,
) -> Result<Vec<f32>> {
    names
        .iter()
        .map(|name| match inputs.get(name) {
            Some(RuntimeValue::ScalarF32(v)) => Ok(*v),
            _ => Err(PaloverdeError::Execution(format!(
                "missing or mismatched scalar runtime input `{name}`"
            ))),
        })
        .collect()
}
