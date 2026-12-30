//! AST frontend definition.

use std::ops::{Add, Mul};
use std::sync::Arc;

use crate::compile::CompiledPlan;
use crate::error::SourceSpan;
use crate::handle::Raster;
use crate::ir::BinOp;
use crate::ir::semantic::GridSpec;
use crate::raster::DataSource;

/// Variable construction helper for a runtime scalar input.
pub fn var(name: impl Into<String>) -> Expr {
    Expr::new(ExprKind::Var(name.into()))
}

/// Raster construction helper for a runtime raster input.
pub fn raster(name: impl Into<String>) -> Expr {
    Expr::new(ExprKind::Raster(name.into()))
}

/// Literal `f32` scalar construction helper.
pub fn lit(value: f32) -> Expr {
    Expr::new(ExprKind::ConstF32(value))
}

/// Cheaply cloneable handle to a lazy expression DAG node.
///
/// Using `Arc<ExprNode>` preserves DAG sharing when an expression is reused
/// (e.g. `let x = a + b; x.clone() * x`), so downstream binding and optimization
/// can deduplicate shared subexpressions rather than duplicating subtrees.
#[derive(Debug, Clone)]
struct ExprNode {
    kind: ExprKind,
    span: Option<SourceSpan>,
}

#[derive(Debug, Clone)]
pub struct Expr(Arc<ExprNode>);

/// Deferred invocation of a pre-compiled `CompiledPlan` bound to runtime inputs.
#[derive(Debug, Clone)]
pub struct CompiledCall {
    pub plan: Arc<CompiledPlan>,
    pub rasters: Vec<(String, Raster)>,
    pub scalars: Vec<(String, f32)>,
    pub grid: GridSpec,
}

/// Core expression node.
#[derive(Debug, Clone)]
pub enum ExprKind {
    ConstF32(f32),
    Var(String),
    Raster(String),
    BoundRaster(DataSource),
    CompiledCall(Arc<CompiledCall>),
    Binary(BinOp, Expr, Expr),
}

impl Expr {
    pub fn new(kind: ExprKind) -> Self {
        Self(Arc::new(ExprNode { kind, span: None }))
    }

    pub fn new_with_span(kind: ExprKind, span: SourceSpan) -> Self {
        Self(Arc::new(ExprNode {
            kind,
            span: Some(span),
        }))
    }

    pub fn with_span(mut self, span: SourceSpan) -> Self {
        if let Some(node) = Arc::get_mut(&mut self.0) {
            node.span = Some(span);
        } else {
            self.0 = Arc::new(ExprNode {
                kind: self.0.kind.clone(),
                span: Some(span),
            });
        }
        self
    }

    pub fn kind(&self) -> &ExprKind {
        &self.0.kind
    }

    pub fn span(&self) -> Option<&SourceSpan> {
        self.0.span.as_ref()
    }

    /// Stable pointer identity for DAG deduplication during binding.
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

impl Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        Expr::new(ExprKind::Binary(BinOp::Add, self, rhs))
    }
}

impl Add<&Expr> for &Expr {
    type Output = Expr;
    fn add(self, rhs: &Expr) -> Expr {
        Expr::new(ExprKind::Binary(BinOp::Add, self.clone(), rhs.clone()))
    }
}

impl Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        Expr::new(ExprKind::Binary(BinOp::Mul, self, rhs))
    }
}

impl Mul<&Expr> for &Expr {
    type Output = Expr;
    fn mul(self, rhs: &Expr) -> Expr {
        Expr::new(ExprKind::Binary(BinOp::Mul, self.clone(), rhs.clone()))
    }
}
