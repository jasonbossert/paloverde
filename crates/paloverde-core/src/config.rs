//! Semantic build configuration and runtime execution configuration.

use crate::ir::semantic::MathMode;

/// Semantic settings that can change the mathematical result
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct BuildConfig {
    pub math_mode: MathMode,
}

/// Runtime execution settings that must not change the mathematical result
#[derive(Debug, Clone)]
pub struct ExecConfig {
    pub tile_size: (usize, usize),
    pub threads: Option<usize>,
    pub memory_limit: Option<usize>,
}

impl Default for ExecConfig {
    fn default() -> Self {
        Self {
            tile_size: (64, 64),
            threads: None,
            memory_limit: None,
        }
    }
}
