//! Intermediate representations, ordered from frontend to machine-level:
//! - `ast`: Untyped, `Arc`-shared lazy expression DAG (`Expr`).
//! - `semantic`: Grid/dtype-bound `Graph` with `RasterOp::Map` bodies and `MathMode`.
//! - `physical`: Scheduled `PhysicalPlan` with `BufferRole`s and linear SSA `KernelOp`s.

pub mod ast;
pub mod physical;
pub mod semantic;

pub use ast::Expr;
