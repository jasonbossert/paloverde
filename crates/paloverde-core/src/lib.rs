//! Core compiler and runtime for `paloverde`.
//!
//! Pipeline:
//! ```text
//! ir::ast::Expr
//!   ──▶ bind::bind()              ──▶ ir::semantic::Graph        (bound & deferred-validated)
//!   ──▶ optimize::optimize()      ──▶ ir::semantic::Graph        (direct DAG optimization passes)
//!   ──▶ lower::lower()            ──▶ ir::physical::PhysicalPlan (fused SSA segments)
//!   ──▶ compile::compile_plan()   ──▶ compile::CompiledPlan      (native JIT code)
//!   ──▶ execute::execute_compiled() / eval_reference() ──▶ execute::EvalResult
//! ```

pub mod bind;
pub mod compile;
pub mod config;
pub mod error;
pub mod execute;
pub mod handle;
pub mod ir;
pub mod lower;
pub mod optimize;
pub mod raster;
