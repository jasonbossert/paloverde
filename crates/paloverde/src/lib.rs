//! JIT-compiling geospatial processing engine.
//!
//! This is the primary Rust entry point for `paloverde`, re-exporting the core
//! compiler and execution pipeline from `paloverde-core`.

pub use paloverde_core::{
    bind, 
    compile, 
    error, 
    execute, 
    handle::{Raster, Scalar}, 
    ir::{
        self,
        semantic::MathMode
    }, 
    lower, 
    optimize, 
    raster
};

#[cfg(doctest)]
#[doc = include_str!("../../../docs/reference/rust.md")]
mod docs_rust_reference {}
