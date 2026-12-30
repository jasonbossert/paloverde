//! JIT-compiling geospatial processing engine.
//!
//! This is the primary Rust entry point for `paloverde`, re-exporting user-facing
//! handles, configuration, and error types at the crate root, while keeping
//! low-level compiler pipeline stages under [`compiler`] and [`ir`].

pub use paloverde_core::{
    config::{self, BuildConfig, ExecConfig},
    error::{
        self, PaloverdeError, Result, SourceSpan, ValidationError, ValidationErrorKind,
        ValidationReport,
    },
    handle::{Raster, Scalar},
    ir::{
        self,
        semantic::{DataType, GridMeta, GridSchema, GridSpec, Layout, MathMode},
    },
    raster::{self, RasterBacking, RasterBuffer, RasterView},
};

/// Low-level compiler pipeline stages (`bind -> optimize -> lower -> compile -> execute`).
pub mod compiler {
    pub use paloverde_core::{bind, compile, execute, lower, optimize};
}

#[cfg(doctest)]
#[doc = include_str!("../../../docs/reference/rust.md")]
mod docs_rust_reference {}
