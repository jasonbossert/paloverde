//! NumPy conversion, zero-copy `NumpyBacking`, and output array helpers.

use std::sync::Arc;

use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use paloverde::Raster;
use paloverde::ir::semantic::{DataType, GridSpec, Layout};
use paloverde::raster::{RasterBacking, RasterView};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::handles::PyRaster;
use crate::to_py_err;

pub(crate) type PyRasterOutput = (Py<PyArray2<f32>>, Option<Py<PyArray2<bool>>>);

const READONLY_BASE_ERR: &str = "copy=False requires an array whose underlying buffer is read-only \
     (not a view of a writable base); mark the base array read-only or use copy=\"auto\"";

pub(crate) fn c_contiguous_slice<'py, T: Element>(
    arr: &'py PyReadonlyArray2<'py, T>,
    kind: &str,
    name: &str,
) -> PyResult<&'py [T]> {
    // `as_slice()` also accepts Fortran-contiguous arrays, so check C-order explicitly.
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{kind} `{name}` must be C-contiguous"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{kind} `{name}` must be C-contiguous")))
}

pub(crate) fn view_to_numpy_parts(
    py: Python<'_>,
    view: RasterView<'_>,
) -> PyResult<PyRasterOutput> {
    let (rows, cols) = view.grid.shape;
    let out_arr = PyArray1::from_slice(py, view.values)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out_mask = match view.valid {
        Some(valid_bytes) => {
            let mask_arr = PyArray1::from_iter(py, valid_bytes.iter().map(|&b| b != 0))
                .reshape([rows, cols])
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
    let flat = match view.valid {
        Some(valid_bytes) => PyArray1::from_iter(
            py,
            view.values
                .iter()
                .zip(valid_bytes.iter())
                .map(|(&v, &ok)| if ok != 0 { v } else { nodata }),
        ),
        None => PyArray1::from_slice(py, view.values),
    };
    let out_arr = flat
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
    if let Ok(s) = copy_obj.extract::<&str>() {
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

struct ZeroCopySource {
    shape: (usize, usize),
    ptr: *const f32,
    len: usize,
}

/// Walk `arr.base` to verify that `arr` and every backing `ndarray` ancestor are
/// read-only down to an owning `ndarray` (rejecting read-only views of writable
/// arrays or mutable non-`ndarray` buffers such as `bytearray` / `mmap`).
pub(crate) fn check_immutably_backed(
    np: &Bound<'_, PyModule>,
    arr: &Bound<'_, PyAny>,
) -> PyResult<Result<(), &'static str>> {
    let ndarray_type = np.getattr("ndarray")?;
    let mut cur = arr.clone();

    for depth in 0..64 {
        let flags = cur.getattr("flags")?;
        let writeable: bool = flags.getattr("writeable")?.extract()?;
        if writeable {
            let reason = if depth == 0 {
                "copy=False requires a read-only array; \
                 call arr.setflags(write=False) or use copy=\"auto\""
            } else {
                READONLY_BASE_ERR
            };
            return Ok(Err(reason));
        }
        let owndata: bool = flags.getattr("owndata")?.extract()?;
        let base = cur.getattr("base")?;
        if owndata && base.is_none() {
            return Ok(Ok(()));
        }
        if base.is_none() || !base.is_instance(&ndarray_type)? {
            return Ok(Err(READONLY_BASE_ERR));
        }
        cur = base;
    }

    Ok(Err(READONLY_BASE_ERR))
}

fn check_zero_copy_source(
    np: &Bound<'_, PyModule>,
    arr: &Bound<'_, PyAny>,
) -> PyResult<Result<ZeroCopySource, &'static str>> {
    let Ok(readonly) = arr.extract::<PyReadonlyArray2<'_, f32>>() else {
        return Ok(Err(
            "copy=False requires a read-only, C-contiguous 2D float32 array; \
             use copy=\"auto\" or convert with np.ascontiguousarray(arr, dtype=np.float32)",
        ));
    };

    // `as_slice()` also accepts Fortran-contiguous arrays, so check C-order explicitly.
    if !readonly.is_c_contiguous() {
        return Ok(Err("copy=False requires a C-contiguous array; \
             use copy=\"auto\" or np.ascontiguousarray(arr)"));
    }

    if let Err(reason) = check_immutably_backed(np, arr)? {
        return Ok(Err(reason));
    }

    let Ok(slice) = readonly.as_slice() else {
        return Ok(Err("copy=False requires a C-contiguous, aligned array; \
             use copy=\"auto\" or np.ascontiguousarray(arr)"));
    };

    let shape = readonly.shape();
    Ok(Ok(ZeroCopySource {
        shape: (shape[0], shape[1]),
        ptr: slice.as_ptr(),
        len: slice.len(),
    }))
}

fn extract_valid_mask_vec(
    np: &Bound<'_, PyModule>,
    mask_obj: &Bound<'_, PyAny>,
    expected_shape: (usize, usize),
) -> PyResult<Vec<u8>> {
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

fn build_zero_copy_raster(
    np: &Bound<'_, PyModule>,
    arr: &Bound<'_, PyAny>,
    src: ZeroCopySource,
    valid_mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<Raster> {
    let valid = valid_mask
        .map(|mask_obj| extract_valid_mask_vec(np, mask_obj, src.shape))
        .transpose()?;
    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, src.shape);
    let backing: Arc<dyn RasterBacking> = Arc::new(NumpyBacking {
        _owner: arr.clone().unbind(),
        grid,
        ptr: src.ptr,
        len: src.len,
        valid,
    });
    Ok(Raster::from_backing(backing))
}

fn build_copied_raster(
    np: &Bound<'_, PyModule>,
    ma: &Bound<'_, PyAny>,
    arr: &Bound<'_, PyAny>,
    is_masked: bool,
    valid_mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<Raster> {
    let data_obj = if is_masked {
        ma.call_method1("getdata", (arr,))?
    } else {
        arr.clone()
    };

    let ndim: usize = np.call_method1("ndim", (&data_obj,))?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(
            "from_numpy expects a 2D numeric array",
        ));
    }

    let c_arr_obj = np.call_method1("require", (data_obj, np.getattr("float32")?, ["C", "A"]))?;
    let c_arr: PyReadonlyArray2<'_, f32> = c_arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("from_numpy expects a 2D numeric array"))?;
    let shape = c_arr.shape();
    let expected_shape = (shape[0], shape[1]);
    let values = c_arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be C-contiguous and aligned"))?;

    let mut owned = Raster::from_slice(values, expected_shape).map_err(to_py_err)?;

    let valid_vec = if is_masked {
        let has_masked: bool = ma.call_method1("is_masked", (arr,))?.extract()?;
        if has_masked {
            let np_mask = ma.call_method1("getmaskarray", (arr,))?;
            let inverted = np.call_method1("logical_not", (np_mask,))?;
            Some(extract_valid_mask_vec(np, &inverted, expected_shape)?)
        } else {
            None
        }
    } else {
        valid_mask
            .map(|mask_obj| extract_valid_mask_vec(np, mask_obj, expected_shape))
            .transpose()?
    };

    if let Some(valid) = valid_vec {
        owned = owned.with_valid_mask(valid).map_err(to_py_err)?;
    }
    Ok(owned)
}

/// Construct a data-bound `Raster` from a 2D NumPy array or `MaskedArray`.
///
/// `copy="auto"` (default, or `None`) zero-copies C-contiguous, aligned `float32`
/// arrays whose underlying `ndarray` buffer is read-only, and copies otherwise.
/// `copy=True` always copies; `copy=False` requires zero-copy eligibility and
/// raises `ValueError` otherwise. Callers using zero-copy must not re-enable
/// mutability via `arr.setflags(write=True)` while the `Raster` is live.
///
/// If provided, `valid_mask` is coerced to a 2D C-contiguous `bool` array.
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

    let zero_copy = if !is_masked && copy_mode != CopyMode::Always {
        match check_zero_copy_source(&np, arr)? {
            Ok(src) => Some(src),
            Err(reason) if copy_mode == CopyMode::Never => {
                return Err(PyValueError::new_err(reason));
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let mut raster = match zero_copy {
        Some(src) => build_zero_copy_raster(&np, arr, src, valid_mask)?,
        None => build_copied_raster(&np, &ma, arr, is_masked, valid_mask)?,
    };

    if let Some(label) = name {
        raster = raster.with_name(label);
    }
    Ok(PyRaster { inner: raster })
}
