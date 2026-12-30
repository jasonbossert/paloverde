import math

import numpy as np
import pytest

import paloverde as pv


def test_math_mode_is_hashable() -> None:
    modes = {pv.MathMode.Strict, pv.MathMode.Fast, pv.MathMode.Strict}
    assert len(modes) == 2


def test_scalar_constant_arithmetic_and_item() -> None:
    s = pv.Scalar.constant(2.0)
    assert s.dtype == "float32"
    assert s.item() == 2.0
    assert "Scalar(" in repr(s)
    assert "2.0" in repr(s)

    expr = (2.0 * s + 3.0) * pv.Scalar.constant(4.0)
    assert isinstance(expr, pv.Scalar)
    assert expr.dtype == "float32"
    assert "lazy=True" in repr(expr)
    assert expr.item() == 28.0
    mat = expr.compute()
    assert isinstance(mat, pv.Scalar)
    assert mat.item() == 28.0
    assert "28.0" in repr(mat)

    # Build-time config is captured at expression construction, not at .item()/.compute():
    # Strict evaluates (-0.0) + 0.0 -> +0.0; Fast folds x + 0.0 -> x (-0.0).
    with pv.config(math_mode="strict"):
        strict_zero = pv.Scalar.constant(-0.0) + 0.0
    with pv.config(math_mode="fast"):
        fast_zero = pv.Scalar.constant(-0.0) + 0.0

    strict_val = strict_zero.item()
    assert (
        strict_val is not None
        and strict_val == 0.0
        and math.copysign(1.0, strict_val) == 1.0
    )
    fast_val = fast_zero.item()
    assert (
        fast_val is not None
        and fast_val == 0.0
        and math.copysign(1.0, fast_val) == -1.0
    )

    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = s + "bad"  # ty: ignore[unsupported-operator]


def test_from_numpy_arithmetic_compute_and_exports() -> None:
    dem_arr = np.array([[1.0, 2.0], [99.0, 4.0]], dtype=np.float32)
    dem_mask = np.array([[True, True], [False, True]], dtype=bool)
    bias_arr = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)

    dem = pv.from_numpy(dem_arr, valid_mask=dem_mask, name="dem")
    bias = pv.from_numpy(bias_arr, name="bias")

    assert isinstance(dem, pv.Raster)
    assert dem.shape == (2, 2)
    assert dem.rows == 2
    assert dem.cols == 2
    assert dem.dtype == "float32"
    assert dem.is_materialized
    assert not dem.is_zero_copy
    assert dem.name == "dem"
    assert 'name="dem"' in repr(dem)
    assert "valid=3/4" in repr(dem)

    shared = (dem * 2.0 + bias).label("shared")
    assert shared.name == "shared"
    assert "lazy=True" in repr(shared)
    expr = (shared * shared).with_name("squared")
    assert expr.name == "squared"
    assert not expr.is_materialized

    with pytest.raises(TypeError, match="truth value"):
        _ = bool(expr)

    with pytest.raises(TypeError, match="lazy Raster"):
        _ = np.asarray(expr)

    out = expr.compute()
    assert out.is_materialized
    assert out.shape == (2, 2)

    # Materialized Raster supports np.asarray() (filling NoData with NaN).
    as_arr = np.asarray(out)
    assert as_arr.dtype == np.float32
    assert np.isnan(as_arr[1, 0])
    np.testing.assert_array_equal(
        as_arr[dem_mask], np.array([6.25, 25.0, 49.0], dtype=np.float32)
    )

    vals, valid = out.to_numpy_parts()
    assert vals.dtype == np.float32
    assert valid is not None
    assert valid.dtype == bool
    np.testing.assert_array_equal(
        vals, np.array([[6.25, 25.0], [0.0, 49.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(valid, dem_mask)

    filled = out.to_numpy(nodata=-9999.0)
    np.testing.assert_array_equal(
        filled, np.array([[6.25, 25.0], [-9999.0, 49.0]], dtype=np.float32)
    )


def test_masked_array_round_trip_and_fortran_copy() -> None:
    arr = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    ma_in = np.ma.array(arr, mask=[[False, True], [False, False]])

    r = pv.from_numpy(ma_in, name="masked")
    out = (r * pv.Scalar.constant(3.0)).compute()
    ma_out = out.to_masked_array()

    assert np.ma.isMaskedArray(ma_out)
    np.testing.assert_array_equal(ma_out.mask, [[False, True], [False, False]])
    np.testing.assert_array_equal(
        np.ma.getdata(ma_out)[~ma_out.mask],
        np.array([3.0, 9.0, 12.0], dtype=np.float32),
    )


def test_from_numpy_validation_and_mismatch() -> None:
    a = pv.from_numpy(np.ones((2, 2), dtype=np.float32), name="dem")
    b = pv.from_numpy(np.ones((3, 2), dtype=np.float32), name="bias")

    # Python operators fail fast with structured GridMismatchError naming both operands.
    with pytest.raises(pv.GridMismatchError, match="'dem'.*'bias'") as exc:
        _ = a + b
    assert isinstance(exc.value, pv.ValidationError)
    assert isinstance(exc.value, pv.PaloverdeError)
    assert "test_handles.py:" in str(exc.value)
    assert "crates/paloverde-python" not in str(exc.value)

    with pytest.raises(ValueError, match="2D"):
        pv.from_numpy(np.ones((4,), dtype=np.float32))

    with pytest.raises(ValueError, match="MaskedArray"):
        pv.from_numpy(
            np.ma.array(np.ones((2, 2), dtype=np.float32), mask=False),
            valid_mask=np.ones((2, 2), dtype=bool),
        )

    with pytest.raises(ValueError, match="read-only"):
        pv.from_numpy(np.ones((2, 2), dtype=np.float32), copy=False)


def test_from_numpy_zero_copy_modes() -> None:
    # Read-only C-contiguous float32 array is zero-copied under copy="auto" and copy=False.
    ro = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ro.setflags(write=False)

    r_auto = pv.from_numpy(ro, copy="auto", name="ro_auto")
    assert r_auto.is_materialized
    assert r_auto.is_zero_copy
    assert r_auto.shape == (2, 2)
    assert r_auto.name == "ro_auto"
    np.testing.assert_array_equal((r_auto * 2.0).to_numpy(), ro * 2.0)

    r_nocopy = pv.from_numpy(
        ro,
        valid_mask=np.array([[True, False], [True, True]], dtype=bool),
        copy=False,
    )
    assert r_nocopy.is_materialized
    assert r_nocopy.is_zero_copy
    vals, valid = r_nocopy.to_numpy_parts()
    assert valid is not None
    np.testing.assert_array_equal(vals, ro)
    np.testing.assert_array_equal(valid, [[True, False], [True, True]])
    np.testing.assert_array_equal(
        r_nocopy.to_numpy(nodata=-9999.0),
        np.array([[1.0, -9999.0], [3.0, 4.0]], dtype=np.float32),
    )

    # copy=True forces an owned materialized copy even for read-only C-contiguous inputs.
    r_copy = pv.from_numpy(ro, copy=True)
    assert r_copy.is_materialized
    assert not r_copy.is_zero_copy

    # Writable or Fortran-order arrays fall back to copying under copy="auto",
    # and fail loudly under copy=False.
    rw = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert not pv.from_numpy(rw, copy="auto").is_zero_copy
    with pytest.raises(ValueError, match="setflags"):
        pv.from_numpy(rw, copy=False)

    f_ro = np.asfortranarray(ro)
    f_ro.setflags(write=False)
    assert not pv.from_numpy(f_ro, copy="auto").is_zero_copy
    with pytest.raises(ValueError, match="C-contiguous"):
        pv.from_numpy(f_ro, copy=False)


def test_from_numpy_zero_copy_base_mutability() -> None:
    # Read-only view of a writable base must NOT be zero-copied.
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ro_view_of_rw = base[:]
    ro_view_of_rw.setflags(write=False)

    r_view_auto = pv.from_numpy(ro_view_of_rw, copy="auto")
    assert not r_view_auto.is_zero_copy
    base[0, 0] = 999.0
    np.testing.assert_array_equal(
        r_view_auto.to_numpy(), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    )
    with pytest.raises(ValueError, match="writable base"):
        pv.from_numpy(ro_view_of_rw, copy=False)

    # Read-only view of a read-only base IS safe to zero-copy.
    ro_base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ro_base.setflags(write=False)
    ro_view = ro_base[:]
    assert pv.from_numpy(ro_view, copy="auto").is_zero_copy
    assert pv.from_numpy(ro_view, copy=False).is_zero_copy


def test_from_numpy_zero_copy_alignment_strides_and_dtype() -> None:
    # Misaligned read-only C-contiguous float32 view falls back under copy="auto".
    raw_nd = np.zeros(17, dtype=np.uint8)
    raw_nd.setflags(write=False)
    unaligned = raw_nd[1:].view(np.float32).reshape(2, 2)
    assert unaligned.flags.c_contiguous
    assert not unaligned.flags.aligned
    assert not pv.from_numpy(unaligned, copy="auto").is_zero_copy
    with pytest.raises(ValueError, match="aligned"):
        pv.from_numpy(unaligned, copy=False)

    # Strided / sliced read-only array falls back under copy="auto", fails under copy=False.
    big = np.arange(16, dtype=np.float32).reshape(4, 4)
    big.setflags(write=False)
    strided = big[::2, ::2]
    assert not pv.from_numpy(strided, copy="auto").is_zero_copy
    with pytest.raises(ValueError, match="C-contiguous"):
        pv.from_numpy(strided, copy=False)

    # float64 / int32 arrays coerce cleanly under copy="auto", fail under copy=False.
    for dtype in (np.float64, np.int32):
        arr = np.array([[1, 2], [3, 4]], dtype=dtype)
        arr.setflags(write=False)
        r = pv.from_numpy(arr, copy="auto")
        assert r.is_materialized
        assert not r.is_zero_copy
        assert r.dtype == "float32"
        np.testing.assert_array_equal(
            r.to_numpy(), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        )
        with pytest.raises(ValueError, match="float32"):
            pv.from_numpy(arr, copy=False)


def test_from_numpy_zero_sized_and_unmasked_masked_array() -> None:
    for shape in ((0, 0), (0, 5), (5, 0)):
        z = np.empty(shape, dtype=np.float32)
        z.setflags(write=False)
        rz = pv.from_numpy(z, copy=False)
        assert rz.shape == shape
        out = (rz * 2.0).compute()
        assert out.shape == shape

    ma_nomask = np.ma.array(np.ones((2, 2), dtype=np.float32), mask=np.ma.nomask)
    r_nomask = pv.from_numpy(ma_nomask)
    vals, valid = r_nomask.to_numpy_parts()
    assert valid is None
    np.testing.assert_array_equal(vals, np.ones((2, 2), dtype=np.float32))
    assert r_nomask.to_masked_array().mask is np.ma.nomask


def test_from_numpy_invalid_arguments_and_external_leaf_guards() -> None:
    ro_base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ro_base.setflags(write=False)
    ma_nomask = np.ma.array(np.ones((2, 2), dtype=np.float32), mask=np.ma.nomask)
    r_nomask = pv.from_numpy(ma_nomask)

    with pytest.raises(ValueError, match="invalid copy mode"):
        pv.from_numpy(ro_base, copy="yes")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="invalid copy mode"):
        pv.from_numpy(ro_base, copy=123)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="MaskedArray"):
        pv.from_numpy(ma_nomask, copy=False)
    with pytest.raises(ValueError, match="valid_mask shape"):
        pv.from_numpy(ro_base, valid_mask=np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="2D boolean"):
        pv.from_numpy(ro_base, valid_mask=np.ones((4,), dtype=bool))
    with pytest.raises(TypeError, match="lazy Raster"):
        pv.from_numpy(r_nomask * 2.0)

    # Zero-copy external leaves are concrete: __array__ succeeds and compute() is a no-op.
    r_ext = pv.from_numpy(ro_base, copy=False)
    np.testing.assert_array_equal(np.asarray(r_ext), ro_base)
    with pytest.raises(TypeError, match="lazy Raster"):
        np.asarray(r_ext * 2.0)
    r_ext_mat = r_ext.compute()
    assert r_ext_mat.is_materialized
    assert r_ext_mat.is_zero_copy
    np.testing.assert_array_equal(r_ext_mat.to_numpy(), ro_base)


def test_python_caller_spans_and_fail_fast_validation() -> None:
    a = pv.from_numpy(np.ones((2, 2), dtype=np.float32), name="a")
    b = pv.from_numpy(np.ones((3, 2), dtype=np.float32), name="b")

    with pytest.raises(pv.GridMismatchError) as exc:
        _ = a + b
    msg = str(exc.value)
    assert msg.startswith("validation failed: grid mismatch between 'a'")
    assert "'b'" in msg
    assert "validation failed: validation failed" not in msg
    assert "test_handles.py:" in msg
    assert "crates/paloverde-python" not in msg


def test_numpy_scalar_interop_not_implemented_and_array_kwargs() -> None:
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    r = pv.from_numpy(arr)
    s = pv.Scalar.constant(3.0)

    # Scalar on the left delegates via Raster.__radd__ / __rmul__.
    np.testing.assert_array_equal((s + r).to_numpy(), arr + 3.0)
    np.testing.assert_array_equal((s * r).to_numpy(), arr * 3.0)

    # Reflected NumPy scalars work via __array_ufunc__ = None.
    np.testing.assert_array_equal((np.float32(2.0) + r).to_numpy(), arr + 2.0)
    np.testing.assert_array_equal((np.float64(2.0) * r).to_numpy(), arr * 2.0)
    np.testing.assert_array_equal((2 + r).to_numpy(), arr + 2.0)
    assert (np.float32(2.0) + s).item() == 5.0
    assert (np.float64(2.0) * s).item() == 6.0

    # Returning NotImplemented allows right-hand operands to handle reflected ops.
    class CustomRight:
        def __radd__(self, other: object) -> tuple[str, object]:
            return ("radd", other)

        def __rmul__(self, other: object) -> tuple[str, object]:
            return ("rmul", other)

    assert r + CustomRight() == ("radd", r)
    assert s * CustomRight() == ("rmul", s)

    # Symbolic Expr also raises TypeError (not ValueError) for unsupported operands.
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = pv.ir.raster("x") + "bad"  # type: ignore[operator]

    # Python bool is rejected rather than silently coerced to float.
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = r + True
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = True + r
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = s * False
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = pv.ir.raster("x") + True

    # NumPy 2.x __array__(dtype=..., copy=...) kwargs: lazy fails, materialized succeeds,
    # and copy=False raises ValueError since conversion allocates a new array.
    with pytest.raises(TypeError, match="lazy Raster"):
        np.array(r * 2.0, dtype=np.float32, copy=True)
    with pytest.raises(TypeError, match="lazy Raster"):
        np.array(r * 2.0, copy=False)
    np.testing.assert_array_equal(np.array(r, copy=None), arr)
    np.testing.assert_array_equal(np.array(r, copy=True), arr)
    np.testing.assert_array_equal(np.array(r, dtype=np.float64), arr.astype(np.float64))
    np.testing.assert_array_equal(
        np.array(r, dtype=np.float64, copy=True), arr.astype(np.float64)
    )
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        np.array(r, copy=False)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        np.asarray(r, copy=False)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        np.array(r, dtype=np.float32, copy=False)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        r.__array__(copy=False)
