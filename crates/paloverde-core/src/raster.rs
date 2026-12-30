//! Runtime raster buffers, zero-copy views, and input values.

use std::sync::Arc;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{DataType, GridSpec, Layout};

pub trait RasterBacking: Send + Sync + std::fmt::Debug {
    fn grid(&self) -> GridSpec;
    fn as_view(&self) -> RasterView<'_>;
}

#[derive(Debug, Clone)]
pub enum DataSource {
    Owned(Arc<RasterBuffer>),
    External(Arc<dyn RasterBacking>),
}

impl DataSource {
    pub(crate) fn source_id(&self) -> usize {
        match self {
            DataSource::Owned(d) => Arc::as_ptr(d) as *const () as usize,
            DataSource::External(d) => Arc::as_ptr(d) as *const () as usize,
        }
    }

    // Convenience method to have the same API as RasterBacking, but does not
    // impl RasterBacking to prevent nested weirdness
    pub fn grid(&self) -> GridSpec {
        match self {
            DataSource::Owned(buf) => buf.grid,
            DataSource::External(backing) => backing.grid(),
        }
    }

    // Convenience method to have the same API as RasterBacking, but does not
    // impl RasterBacking to prevent nested weirdness
    pub fn as_view(&self) -> RasterView<'_> {
        match self {
            DataSource::Owned(buf) => buf.as_view(),
            DataSource::External(backing) => backing.as_view(),
        }
    }
}

/// A 2D raster buffer with explicit numeric values and an optional validity mask.
///
/// Validity is stored explicitly (`1` = valid, `0` = NoData) rather than using
/// sentinel values (`-9999.0` or `NaN`). When `valid` is `None`, all cells are valid.
#[derive(Debug, Clone, PartialEq)]
pub struct RasterBuffer {
    pub grid: GridSpec,
    pub(crate) values: Vec<f32>,
    pub(crate) valid: Option<Vec<u8>>,
}

impl RasterBuffer {
    fn from_parts(grid: GridSpec, values: Vec<f32>, valid: Option<Vec<u8>>) -> Result<Self> {
        let expected = grid.checked_len().ok_or_else(|| {
            PaloverdeError::Execution(format!("grid shape {:?} overflows cell count", grid.shape))
        })?;
        if values.len() != expected {
            return Err(PaloverdeError::Execution(format!(
                "raster value count {} does not match grid shape {:?} ({expected} cells)",
                values.len(),
                grid.shape
            )));
        }
        if let Some(mask) = &valid
            && mask.len() != expected
        {
            return Err(PaloverdeError::Execution(format!(
                "raster validity mask length mismatch: valid={}, expected={expected}",
                mask.len()
            )));
        }
        Ok(Self {
            grid,
            values,
            valid,
        })
    }

    /// Creates a new all-valid `RasterBuffer` from row-major `f32` values.
    pub fn from_vec(grid: GridSpec, values: Vec<f32>) -> Result<Self> {
        Self::from_parts(grid, values, None)
    }

    /// Creates a `RasterBuffer` with an explicit validity mask (`1` = valid, `0` = NoData).
    pub fn with_valid(grid: GridSpec, values: Vec<f32>, valid: Vec<u8>) -> Result<Self> {
        Self::from_parts(grid, values, Some(valid))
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

    /// Returns the grid metadata for this buffer.
    #[inline]
    pub fn grid(&self) -> GridSpec {
        self.grid
    }

    /// Returns the underlying `f32` values slice.
    #[inline]
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        Ok(&self.values)
    }

    /// Returns the optional explicit validity mask (`1` = valid, `0` = NoData).
    #[inline]
    pub fn valid_mask(&self) -> Option<&[u8]> {
        self.valid.as_deref()
    }

    /// Returns the number of valid cells in this buffer.
    #[inline]
    pub fn valid_count(&self) -> usize {
        self.as_view().valid_count()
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
    /// Validates that this view is row-major, has non-overflowing cell and byte
    /// counts, and has value and optional validity mask lengths matching `self.grid`.
    pub fn validate(&self, name: &str) -> Result<()> {
        self.grid.require_row_major(&format!("`{name}`"))?;
        let expected_len = self.grid.checked_len().ok_or_else(|| {
            PaloverdeError::Execution(format!(
                "runtime grid shape {:?} for `{name}` overflows cell count",
                self.grid.shape
            ))
        })?;
        if expected_len
            .checked_mul(std::mem::size_of::<f32>())
            .is_none()
        {
            return Err(PaloverdeError::Execution(format!(
                "runtime grid shape {:?} for `{name}` overflows byte size",
                self.grid.shape
            )));
        }
        if self.values.len() != expected_len {
            return Err(PaloverdeError::Execution(format!(
                "runtime buffer length mismatch for `{name}`: values len {} != expected {expected_len}",
                self.values.len()
            )));
        }
        if let Some(mask) = self.valid
            && mask.len() != expected_len
        {
            return Err(PaloverdeError::Execution(format!(
                "runtime validity mask length mismatch for `{name}`: mask len {} != expected {expected_len}",
                mask.len()
            )));
        }
        Ok(())
    }

    /// Returns the number of valid cells in this view.
    #[inline]
    pub fn valid_count(&self) -> usize {
        match self.valid {
            Some(mask) => mask.iter().filter(|&&b| b != 0).count(),
            None => self.values.len(),
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raster_view_validate_checks_layout_overflow_and_lengths() {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
        let ok_view = RasterView {
            grid,
            values: &[1.0, 2.0, 3.0, 4.0],
            valid: Some(&[1, 0, 1, 1]),
        };
        assert!(ok_view.validate("dem").is_ok());

        let tiled_view = RasterView {
            grid: GridSpec::new(Layout::Tiled { shape: (2, 2) }, DataType::F32, (2, 2)),
            values: &[1.0, 2.0, 3.0, 4.0],
            valid: None,
        };
        assert!(tiled_view.validate("dem").is_err());

        let overflow_cells = RasterView {
            grid: GridSpec::new(Layout::RowMajor, DataType::F32, (usize::MAX, 2)),
            values: &[],
            valid: None,
        };
        assert!(
            overflow_cells
                .validate("dem")
                .unwrap_err()
                .to_string()
                .contains("overflows cell count")
        );

        let overflow_bytes = RasterView {
            grid: GridSpec::new(Layout::RowMajor, DataType::F32, (usize::MAX / 2, 1)),
            values: &[],
            valid: None,
        };
        assert!(
            overflow_bytes
                .validate("dem")
                .unwrap_err()
                .to_string()
                .contains("overflows byte size")
        );

        let bad_values = RasterView {
            grid,
            values: &[1.0],
            valid: None,
        };
        assert!(
            bad_values
                .validate("dem")
                .unwrap_err()
                .to_string()
                .contains("length mismatch")
        );

        let bad_mask = RasterView {
            grid,
            values: &[1.0, 2.0, 3.0, 4.0],
            valid: Some(&[1, 1]),
        };
        assert!(
            bad_mask
                .validate("dem")
                .unwrap_err()
                .to_string()
                .contains("mask length mismatch")
        );
    }

    #[test]
    fn raster_buffer_valid_count_delegates_to_view() {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
        let all_valid = RasterBuffer::from_vec(grid, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(all_valid.valid_count(), 4);

        let masked =
            RasterBuffer::with_valid(grid, vec![1.0, 2.0, 3.0, 4.0], vec![1, 0, 1, 0]).unwrap();
        assert_eq!(masked.valid_count(), 2);
    }
}
