//! Intermediate representations, ordered from frontend to machine-level:
//! - `ast`: Untyped, `Arc`-shared lazy expression DAG (`Expr`).
//! - `semantic`: Grid/dtype-bound `Graph` with `RasterOp::Map` bodies and `MathMode`.
//! - `physical`: Scheduled `PhysicalPlan` with `BufferRole`s and linear SSA `KernelOp`s.

pub mod ast;
pub mod physical;
pub mod semantic;

pub use ast::Expr;

/// Binary arithmetic operation shared across AST, semantic, and physical IR layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Mul,
}

impl BinOp {
    /// Evaluates this binary operation on two `f32` operands using IEEE-754 arithmetic.
    #[inline]
    pub fn eval_f32(self, lhs: f32, rhs: f32) -> f32 {
        match self {
            BinOp::Add => lhs + rhs,
            BinOp::Mul => lhs * rhs,
        }
    }
}
