//! Runtime raster buffers, zero-copy views, and input values.

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{DataType, GridSpec, Layout};

/// A 2D raster buffer with explicit numeric values and an optional validity mask.
///
/// Validity is stored explicitly (`1` = valid, `0` = NoData) rather than using
/// sentinel values (`-9999.0` or `NaN`). When `valid` is `None`, all cells are valid.
#[derive(Debug, Clone, PartialEq)]
pub struct RasterBuffer {
    pub grid: GridSpec,
    pub values: Vec<f32>,
    pub valid: Option<Vec<u8>>,
}

impl RasterBuffer {
    /// Creates a new all-valid `RasterBuffer` from row-major `f32` values.
    pub fn from_vec(grid: GridSpec, values: Vec<f32>) -> Result<Self> {
        let expected = grid.len();
        if values.len() != expected {
            return Err(PaloverdeError::Execution(format!(
                "raster value count {} does not match grid shape {:?} ({expected} cells)",
                values.len(),
                grid.shape
            )));
        }
        Ok(Self {
            grid,
            values,
            valid: None,
        })
    }

    /// Creates a `RasterBuffer` with an explicit validity mask (`1` = valid, `0` = NoData).
    pub fn with_valid(grid: GridSpec, values: Vec<f32>, valid: Vec<u8>) -> Result<Self> {
        let expected = grid.len();
        if values.len() != expected || valid.len() != expected {
            return Err(PaloverdeError::Execution(format!(
                "raster buffer length mismatch: values={}, valid={}, expected={expected}",
                values.len(),
                valid.len()
            )));
        }
        Ok(Self {
            grid,
            values,
            valid: Some(valid),
        })
    }

    /// Creates a zero-filled `RasterBuffer` for `grid`, optionally with an all-valid mask.
    pub fn zeros(grid: GridSpec, with_valid_mask: bool) -> Self {
        let len = grid.len();
        Self {
            grid,
            values: vec![0.0_f32; len],
            valid: with_valid_mask.then(|| vec![1_u8; len]),
        }
    }

    /// Returns `true` if cell `idx` is valid.
    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        match &self.valid {
            Some(mask) => mask[idx] != 0,
            None => true,
        }
    }

    /// Convenience constructor for a row-major `f32` `GridSpec` and buffer.
    pub fn row_major_f32(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self> {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (rows, cols));
        Self::from_vec(grid, values)
    }

    /// Returns a zero-copy borrowed view of this buffer.
    pub fn as_view(&self) -> RasterView<'_> {
        RasterView {
            grid: self.grid,
            values: &self.values,
            valid: self.valid.as_deref(),
        }
    }
}

/// Zero-copy borrowed view of a 2D raster buffer (e.g. from NumPy `PyReadonlyArray2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterView<'a> {
    pub grid: GridSpec,
    pub values: &'a [f32],
    pub valid: Option<&'a [u8]>,
}

impl RasterView<'_> {
    /// Copies this borrowed view into an owned `RasterBuffer`.
    pub fn to_buffer(&self) -> RasterBuffer {
        RasterBuffer {
            grid: self.grid,
            values: self.values.to_vec(),
            valid: self.valid.map(|m| m.to_vec()),
        }
    }
}

/// Runtime input value bound to a named AST parameter (`var` or `raster`).
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeValue<'a> {
    ScalarF32(f32),
    Raster(RasterView<'a>),
}

impl<'a> From<&'a RasterBuffer> for RuntimeValue<'a> {
    fn from(buf: &'a RasterBuffer) -> Self {
        Self::Raster(buf.as_view())
    }
}
