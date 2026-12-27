//! Errors and validation diagnostics for paloverde.

use std::borrow::Cow;
use std::fmt;

use thiserror::Error;

use crate::ir::semantic::{DataType, GridSpec, NodeId};

pub type Result<T> = std::result::Result<T, PaloverdeError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpan {
    pub file: Cow<'static, str>,
    pub line: u32,
    pub col: u32,
}

impl SourceSpan {
    pub fn new(file: impl Into<Cow<'static, str>>, line: u32, col: u32) -> Self {
        Self {
            file: file.into(),
            line,
            col,
        }
    }

    #[track_caller]
    pub fn caller() -> Self {
        let loc = std::panic::Location::caller();
        Self {
            file: Cow::Borrowed(loc.file()),
            line: loc.line(),
            col: loc.column(),
        }
    }
}

impl fmt::Display for SourceSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.col == 0 {
            write!(f, "{}:{}", self.file, self.line)
        } else {
            write!(f, "{}:{}:{}", self.file, self.line, self.col)
        }
    }
}

#[derive(Error, Debug)]
pub enum PaloverdeError {
    #[error("{0}")]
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub kind: ValidationErrorKind,
    pub span: Option<SourceSpan>,
}

impl ValidationError {
    pub fn new(kind: ValidationErrorKind) -> Self {
        Self { kind, span: None }
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.span {
            Some(span) => write!(f, "{} (at {span})", self.kind),
            None => write!(f, "{}", self.kind),
        }
    }
}

impl std::error::Error for ValidationError {}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum ValidationErrorKind {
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
