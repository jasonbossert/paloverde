//! AST frontend definition.

use std::ops::{Add, Mul};
use std::rc::Rc;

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
/// Using `Rc<ExprKind>` preserves DAG sharing when an expression is reused
/// (e.g. `let x = a + b; x.clone() * x`), so downstream binding and `egglog`
/// lowering can emit `(let ...)` bindings rather than duplicating subtrees.
#[derive(Debug, Clone)]
pub struct Expr(Rc<ExprKind>);

/// Core expression node.
#[derive(Debug, Clone)]
pub enum ExprKind {
    ConstF32(f32),
    Var(String),
    Raster(String),
    Add(Expr, Expr),
    Mul(Expr, Expr),
}

impl Expr {
    pub fn new(kind: ExprKind) -> Self {
        Self(Rc::new(kind))
    }

    pub fn kind(&self) -> &ExprKind {
        &self.0
    }

    /// Stable pointer identity for DAG deduplication during binding.
    pub fn ptr_id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
}

impl Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        Expr::new(ExprKind::Add(self, rhs))
    }
}

impl Add<&Expr> for &Expr {
    type Output = Expr;
    fn add(self, rhs: &Expr) -> Expr {
        Expr::new(ExprKind::Add(self.clone(), rhs.clone()))
    }
}

impl Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        Expr::new(ExprKind::Mul(self, rhs))
    }
}

impl Mul<&Expr> for &Expr {
    type Output = Expr;
    fn mul(self, rhs: &Expr) -> Expr {
        Expr::new(ExprKind::Mul(self.clone(), rhs.clone()))
    }
}
