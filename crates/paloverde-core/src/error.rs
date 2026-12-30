//! Errors and validation diagnostics for paloverde.

use std::borrow::Cow;
use std::fmt;

use thiserror::Error;

use crate::ir::semantic::{DataType, GridSpec, Layout, NodeId};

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

    pub fn grid_mismatch(
        left: GridSpec,
        right: GridSpec,
        left_name: Option<String>,
        right_name: Option<String>,
        span: Option<SourceSpan>,
    ) -> Self {
        Self {
            kind: ValidationErrorKind::GridMismatch {
                left,
                right,
                left_name,
                right_name,
            },
            span,
        }
    }
}

impl From<ValidationError> for PaloverdeError {
    fn from(err: ValidationError) -> Self {
        PaloverdeError::Validation(ValidationReport::single(err))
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

fn format_operand_label(name: Option<&str>, fallback: &str) -> String {
    match name {
        Some(n) => format!("'{n}'"),
        None => fallback.to_string(),
    }
}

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

    #[error(
        "grid mismatch between {} ({left}) and {} ({right})",
        format_operand_label(left_name.as_deref(), "left"),
        format_operand_label(right_name.as_deref(), "right")
    )]
    GridMismatch {
        left: GridSpec,
        right: GridSpec,
        left_name: Option<String>,
        right_name: Option<String>,
    },

    #[error(
        "dtype mismatch between {} ({left}) and {} ({right})",
        format_operand_label(left_name.as_deref(), "left"),
        format_operand_label(right_name.as_deref(), "right")
    )]
    DTypeMismatch {
        left: DataType,
        right: DataType,
        left_name: Option<String>,
        right_name: Option<String>,
    },

    #[error(
        "layout mismatch between {} ({left}) and {} ({right})",
        format_operand_label(left_name.as_deref(), "left"),
        format_operand_label(right_name.as_deref(), "right")
    )]
    LayoutMismatch {
        left: Layout,
        right: Layout,
        left_name: Option<String>,
        right_name: Option<String>,
    },

    #[error("invalid node reference {0}")]
    InvalidNode(NodeId),

    #[error("graph has no root node")]
    EmptyGraph,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub errors: Vec<(NodeId, ValidationError)>,
}

impl ValidationReport {
    /// Wrap a single `ValidationError` (detached from a specific semantic `NodeId`).
    pub fn single(err: ValidationError) -> Self {
        Self {
            errors: vec![(NodeId(0), err)],
        }
    }
}

impl fmt::Display for ValidationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.errors.len() == 1 {
            write!(f, "validation failed: {}", self.errors[0].1)?;
            return Ok(());
        }
        write!(f, "validation failed with {} error(s): ", self.errors.len())?;
        for (i, (_, err)) in self.errors.iter().enumerate() {
            if i > 0 {
                write!(f, "; ")?;
            }
            write!(f, "{err}")?;
        }
        Ok(())
    }
}
