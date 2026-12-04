//! Errors and validation diagnostics for paloverde.

use std::fmt;

use thiserror::Error;

use crate::ir::semantic::{DataType, GridSpec, NodeId};

pub type Result<T> = std::result::Result<T, PaloverdeError>;

#[derive(Error, Debug)]
pub enum PaloverdeError {
    #[error("validation failed: {0}")]
    Validation(#[from] ValidationReport),

    #[error("lowering error: {0}")]
    Lowering(String),

    #[error("optimization error: {0}")]
    Optimize(String),

    #[error("compilation error: {0}")]
    Compile(String),

    #[error("execution error: {0}")]
    Execution(String),
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    #[error("unbound symbol `{0}`")]
    UnboundSymbol(String),

    #[error("metadata kind mismatch for `{name}`: expected {expected}, found {found}")]
    KindMismatch {
        name: String,
        expected: &'static str,
        found: &'static str,
    },

    #[error("grid mismatch: {left:?} vs {right:?}")]
    GridMismatch { left: GridSpec, right: GridSpec },

    #[error("dtype mismatch: {left:?} vs {right:?}")]
    DTypeMismatch { left: DataType, right: DataType },

    #[error("invalid node reference {0}")]
    InvalidNode(NodeId),

    #[error("graph has no root node")]
    EmptyGraph,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub errors: Vec<(NodeId, ValidationError)>,
}

impl fmt::Display for ValidationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "validation failed with {} error(s): ", self.errors.len())?;
        for (i, (id, err)) in self.errors.iter().enumerate() {
            if i > 0 {
                write!(f, "; ")?;
            }
            write!(f, "{id}: {err}")?;
        }
        Ok(())
    }
}
