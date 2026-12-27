//! NumPy conversion, zero-copy `NumpyBacking`, and output array helpers.

use std::sync::Arc;

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use paloverde::Raster;
use paloverde::ir::semantic::{DataType, GridSpec, Layout};
use paloverde::raster::{RasterBacking, RasterView};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::handles::PyRaster;
use crate::to_py_err;

pub(crate) type PyRasterOutput = (Py<PyArray2<f32>>, Option<Py<PyArray2<bool>>>);

pub(crate) fn view_to_numpy_parts(
    py: Python<'_>,
    view: RasterView<'_>,
) -> PyResult<PyRasterOutput> {
    let (rows, cols) = view.grid.shape;
    let out_arr = PyArray2::<f32>::zeros(py, [rows, cols], false);
    // SAFETY: `out_arr` was just allocated with shape `[rows, cols]` in C-order
    // and is uniquely owned here with the GIL held, so no other references exist.
    unsafe {
        out_arr
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .copy_from_slice(view.values);
    }

    let out_mask = match view.valid {
        Some(valid_bytes) => {
            let mask_arr = PyArray2::<bool>::zeros(py, [rows, cols], false);
            // SAFETY: `mask_arr` was just allocated with shape `[rows, cols]` in C-order
            // and is uniquely owned here with the GIL held, so no other references exist.
            let dst = unsafe {
                mask_arr
                    .as_slice_mut()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            };
            for (d, s) in dst.iter_mut().zip(valid_bytes.iter()) {
                *d = *s != 0;
            }
            Some(mask_arr.unbind())
        }
        None => None,
    };

    Ok((out_arr.unbind(), out_mask))
}

pub(crate) fn view_to_numpy_filled(
    py: Python<'_>,
    view: RasterView<'_>,
    nodata: f32,
) -> PyResult<Py<PyArray2<f32>>> {
    let (rows, cols) = view.grid.shape;
    let out_arr = PyArray2::<f32>::zeros(py, [rows, cols], false);
    // SAFETY: `out_arr` was just allocated with shape `[rows, cols]` in C-order
    // and is uniquely owned here with the GIL held, so no other references exist.
    let dst = unsafe {
        out_arr
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
    };
    match view.valid {
        Some(valid_bytes) => {
            for ((d, &v), &ok) in dst
                .iter_mut()
                .zip(view.values.iter())
                .zip(valid_bytes.iter())
            {
                *d = if ok != 0 { v } else { nodata };
            }
        }
        None => dst.copy_from_slice(view.values),
    }
    Ok(out_arr.unbind())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyMode {
    Auto,
    Always,
    Never,
}

fn parse_copy_mode(copy: Option<&Bound<'_, PyAny>>) -> PyResult<CopyMode> {
    let Some(copy_obj) = copy else {
        return Ok(CopyMode::Auto);
    };
    if let Ok(s) = copy_obj.extract::<String>() {
        if s == "auto" {
            return Ok(CopyMode::Auto);
        }
        return Err(PyValueError::new_err(format!(
            "invalid copy mode `{s}`; expected \"auto\", True, or False"
        )));
    }
    if let Ok(b) = copy_obj.extract::<bool>() {
        return Ok(if b { CopyMode::Always } else { CopyMode::Never });
    }
    Err(PyValueError::new_err(
        "invalid copy mode; expected \"auto\", True, or False",
    ))
}

/// Zero-copy backing for a read-only, C-contiguous, aligned 2D `float32` NumPy array.
struct NumpyBacking {
    /// Keeps the underlying NumPy array alive for the lifetime of this backing.
    _owner: Py<PyAny>,
    grid: GridSpec,
    ptr: *const f32,
    len: usize,
    valid: Option<Vec<u8>>,
}

impl std::fmt::Debug for NumpyBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumpyBacking")
            .field("grid", &self.grid)
            .field("len", &self.len)
            .field("has_valid", &self.valid.is_some())
            .finish()
    }
}

// SAFETY: `NumpyBacking` is only constructed for C-contiguous, aligned `float32`
// NumPy arrays whose entire `ndarray` base chain is read-only (`!flags.writeable`)
// down to an owning `ndarray`, while holding a strong `Py<PyAny>` owner reference.
// Under the `from_numpy` immutability contract (callers must not re-enable writes
// via `setflags(write=True)` while a zero-copy `Raster` references the buffer),
// the pointer remains valid and immutable for the lifetime of `self`, so sharing
// immutable references across threads is sound.
unsafe impl Send for NumpyBacking {}
// SAFETY: See `Send` impl above.
unsafe impl Sync for NumpyBacking {}

impl RasterBacking for NumpyBacking {
    fn grid(&self) -> GridSpec {
        self.grid
    }

    fn as_view(&self) -> RasterView<'_> {
        // SAFETY: `self.ptr` and `self.len` were obtained from `PyReadonlyArray2::as_slice()`
        // on a C-contiguous, aligned, read-only `float32` NumPy array kept alive by
        // `self._owner`.
        let values = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
        RasterView {
            grid: self.grid,
            values,
            valid: self.valid.as_deref(),
        }
    }
}

/// Walk `arr.base` to verify that `arr` and every backing `ndarray` ancestor are
/// read-only down to an owning `ndarray` (rejecting read-only views of writable
/// arrays or mutable non-`ndarray` buffers such as `bytearray` / `mmap`).
fn is_immutably_backed(arr: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = arr.py();
    let ndarray_type = py.import("numpy")?.getattr("ndarray")?;
    let mut cur = arr.clone();

    for _ in 0..64 {
        let flags = cur.getattr("flags")?;
        let writeable: bool = flags.getattr("writeable")?.extract()?;
        if writeable {
            return Ok(false);
        }
        let owndata: bool = flags.getattr("owndata")?.extract()?;
        let base = cur.getattr("base")?;
        if owndata && base.is_none() {
            return Ok(true);
        }
        if base.is_none() || !base.is_instance(&ndarray_type)? {
            return Ok(false);
        }
        cur = base;
    }

    Ok(false)
}

fn try_build_external_backing(
    arr: &Bound<'_, PyAny>,
    valid_mask: Option<&Bound<'_, PyAny>>,
    strict: bool,
) -> PyResult<Option<Arc<dyn RasterBacking>>> {
    let readonly: PyReadonlyArray2<'_, f32> = match arr.extract() {
        Ok(r) => r,
        Err(_) => {
            if strict {
                return Err(PyValueError::new_err(
                    "copy=False requires a read-only, C-contiguous 2D float32 array; \
                     use copy=\"auto\" or convert with np.ascontiguousarray(arr, dtype=np.float32)",
                ));
            }
            return Ok(None);
        }
    };

    if !readonly.is_c_contiguous() {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires a C-contiguous array; \
                 use copy=\"auto\" or np.ascontiguousarray(arr)",
            ));
        }
        return Ok(None);
    }

    let writeable: bool = arr.getattr("flags")?.getattr("writeable")?.extract()?;
    if writeable {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires a read-only array; \
                 call arr.setflags(write=False) or use copy=\"auto\"",
            ));
        }
        return Ok(None);
    }

    if !is_immutably_backed(arr)? {
        if strict {
            return Err(PyValueError::new_err(
                "copy=False requires an array whose underlying buffer is read-only \
                 (not a view of a writable base); mark the base array read-only or use copy=\"auto\"",
            ));
        }
        return Ok(None);
    }

    let shape = readonly.shape();
    let expected_shape = (shape[0], shape[1]);
    let slice = match readonly.as_slice() {
        Ok(s) => s,
        Err(_) => {
            if strict {
                return Err(PyValueError::new_err(
                    "copy=False requires a C-contiguous, aligned array; \
                     use copy=\"auto\" or np.ascontiguousarray(arr)",
                ));
            }
            return Ok(None);
        }
    };
    let valid = match valid_mask {
        Some(mask_obj) => Some(extract_valid_mask_vec(mask_obj, expected_shape)?),
        None => None,
    };

    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, expected_shape);
    Ok(Some(Arc::new(NumpyBacking {
        _owner: arr.clone().unbind(),
        grid,
        ptr: slice.as_ptr(),
        len: slice.len(),
        valid,
    })))
}

fn extract_valid_mask_vec(
    mask_obj: &Bound<'_, PyAny>,
    expected_shape: (usize, usize),
) -> PyResult<Vec<u8>> {
    let py = mask_obj.py();
    let np = py.import("numpy")?;
    let mask_arr_obj = np.call_method1("ascontiguousarray", (mask_obj, np.getattr("bool_")?))?;
    let mask_arr: PyReadonlyArray2<'_, bool> = mask_arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("valid_mask must be a 2D boolean array"))?;
    let shape = mask_arr.shape();
    if (shape[0], shape[1]) != expected_shape {
        return Err(PyValueError::new_err(format!(
            "valid_mask shape ({}, {}) does not match array shape {expected_shape:?}",
            shape[0], shape[1]
        )));
    }
    let slice = mask_arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("valid_mask must be C-contiguous"))?;
    Ok(slice.iter().map(|&b| u8::from(b)).collect())
}

/// Construct a data-bound `Raster` from a 2D NumPy array or `MaskedArray`.
///
/// `copy="auto"` (default) zero-copies C-contiguous, aligned `float32` arrays
/// whose underlying `ndarray` buffer is read-only, and copies otherwise.
/// `copy=True` always copies; `copy=False` requires zero-copy eligibility and
/// raises `ValueError` otherwise. Callers using zero-copy must not re-enable
/// mutability via `arr.setflags(write=True)` while the `Raster` is live.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (arr, valid_mask=None, name=None, copy=None))]
pub fn from_numpy(
    py: Python<'_>,
    arr: &Bound<'_, PyAny>,
    valid_mask: Option<&Bound<'_, PyAny>>,
    name: Option<String>,
    #[gen_stub(override_type(
        type_repr = "typing.Literal['auto'] | builtins.bool | None",
        imports = ("builtins", "typing")
    ))]
    copy: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRaster> {
    let copy_mode = parse_copy_mode(copy)?;

    let np = py.import("numpy")?;
    let ma = np.getattr("ma")?;
    let is_masked: bool = ma.call_method1("isMaskedArray", (arr,))?.extract()?;

    if is_masked && valid_mask.is_some() {
        return Err(PyValueError::new_err(
            "cannot pass both a MaskedArray and an explicit valid_mask",
        ));
    }

    if is_masked && copy_mode == CopyMode::Never {
        return Err(PyValueError::new_err(
            "copy=False is not supported for MaskedArray; use copy=\"auto\" or copy=True",
        ));
    }

    if !is_masked
        && copy_mode != CopyMode::Always
        && let Some(backing) =
            try_build_external_backing(arr, valid_mask, copy_mode == CopyMode::Never)?
    {
        let mut raster = Raster::from_backing(backing);
        if let Some(label) = name {
            raster = raster.with_name(label);
        }
        return Ok(PyRaster { inner: raster });
    }

    let data_obj = if is_masked {
        ma.call_method1("getdata", (arr,))?
    } else {
        arr.clone()
    };

    let c_arr_obj = np.call_method1("require", (data_obj, np.getattr("float32")?, ["C", "A"]))?;
    let c_arr: PyReadonlyArray2<'_, f32> = c_arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("from_numpy expects a 2D numeric array"))?;
    let shape = c_arr.shape();
    let expected_shape = (shape[0], shape[1]);
    let values = c_arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be C-contiguous and aligned"))?;

    let mut raster = Raster::from_slice(values, expected_shape).map_err(to_py_err)?;

    let valid_vec = if is_masked {
        let has_masked: bool = ma.call_method1("is_masked", (arr,))?.extract()?;
        if has_masked {
            let np_mask = ma.call_method1("getmaskarray", (arr,))?;
            let inverted = np.call_method1("logical_not", (np_mask,))?;
            Some(extract_valid_mask_vec(&inverted, expected_shape)?)
        } else {
            None
        }
    } else if let Some(mask_obj) = valid_mask {
        Some(extract_valid_mask_vec(mask_obj, expected_shape)?)
    } else {
        None
    };

    if let Some(valid) = valid_vec {
        raster = raster.with_valid_mask(valid).map_err(to_py_err)?;
    }
    if let Some(label) = name {
        raster = raster.with_name(label);
    }

    Ok(PyRaster { inner: raster })
}
