//! Typed handles for user API
//! 

use std::sync::Arc;

use crate::{
    error::ValidationError, 
    ir::{ast::Expr, semantic::{GridSpec, Layout, DataType}}, 
    raster::RasterBuffer
};



pub struct Raster {
    pub(crate) expr: Expr,
    pub(crate) grid: GridMeta,
    pub(crate) label: Option<Arc<str>>,
    pub(crate) error: Option<Arc<ValidationError>>,
    pub(crate) materialized: Option<Arc<RasterBuffer>>
}

// Distinguishes between a concrete, bound Raster and a symbolic tracing raster, where the //
// size is unkown 
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridMeta {
    Concrete(GridSpec),
    Symbolic(GridSchema)
}

/// Metadata for a symbolic raster grid
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridSchema {
    pub layout: Layout,
    pub data_type: DataType,
}

impl GridSchema {
    
}