import numpy as np
import pytest

import paloverde as pv
from paloverde._paloverde import Raster, Scalar, from_numpy


def test_math_mode_is_hashable() -> None:
    modes = {pv.MathMode.Strict, pv.MathMode.Fast, pv.MathMode.Strict}
    assert len(modes) == 2


def test_scalar_constant_arithmetic_and_item() -> None:
    s = Scalar.constant(2.0)
    assert s.dtype == "float32"
    assert s.item() == 2.0

    expr = (2.0 * s + 3.0) * Scalar.constant(4.0)
    assert isinstance(expr, Scalar)
    assert expr.dtype == "float32"
    assert expr.item() == 28.0

    with pytest.raises(TypeError, match="expected Raster, Scalar, or float"):
        _ = s + "bad"  # type: ignore[operator]


def test_from_numpy_arithmetic_compute_and_exports() -> None:
    dem_arr = np.array([[1.0, 2.0], [99.0, 4.0]], dtype=np.float32)
    dem_mask = np.array([[True, True], [False, True]], dtype=bool)
    bias_arr = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)

    dem = from_numpy(dem_arr, valid_mask=dem_mask, name="dem")
    bias = from_numpy(bias_arr, name="bias")

    assert isinstance(dem, Raster)
    assert dem.shape == (2, 2)
    assert dem.dtype == "float32"
    assert dem.is_materialized
    assert dem.label() == "dem"

    shared = dem * 2.0 + bias
    expr = shared * shared
    assert not expr.is_materialized

    with pytest.raises(TypeError, match="truth value"):
        _ = bool(expr)

    with pytest.raises(TypeError, match="lazy Raster"):
        _ = np.asarray(expr)

    out = expr.compute()
    assert out.is_materialized
    assert out.shape == (2, 2)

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

    r = from_numpy(ma_in, name="masked")
    out = (r * Scalar.constant(3.0)).compute()
    ma_out = out.to_masked_array()

    assert np.ma.isMaskedArray(ma_out)
    np.testing.assert_array_equal(ma_out.mask, [[False, True], [False, False]])
    np.testing.assert_array_equal(
        np.ma.getdata(ma_out)[~ma_out.mask],
        np.array([3.0, 9.0, 12.0], dtype=np.float32),
    )


def test_from_numpy_validation_and_mismatch() -> None:
    a = from_numpy(np.ones((2, 2), dtype=np.float32))
    b = from_numpy(np.ones((3, 2), dtype=np.float32))

    bad = a + b
    with pytest.raises(ValueError, match="mismatch"):
        bad.validate()
    with pytest.raises(ValueError, match="mismatch"):
        bad.compute()

    with pytest.raises(ValueError, match="2D"):
        from_numpy(np.ones((4,), dtype=np.float32))

    with pytest.raises(ValueError, match="MaskedArray"):
        from_numpy(
            np.ma.array(np.ones((2, 2), dtype=np.float32), mask=False),
            valid_mask=np.ones((2, 2), dtype=bool),
        )

    with pytest.raises(ValueError, match="read-only"):
        from_numpy(np.ones((2, 2), dtype=np.float32), copy=False)


def test_from_numpy_zero_copy_modes() -> None:
    # Read-only C-contiguous float32 array is zero-copied under copy="auto" and copy=False.
    ro = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ro.setflags(write=False)

    r_auto = from_numpy(ro, copy="auto", name="ro_auto")
    assert not r_auto.is_materialized
    assert r_auto.shape == (2, 2)
    assert r_auto.label() == "ro_auto"
    np.testing.assert_array_equal((r_auto * 2.0).to_numpy(), ro * 2.0)

    r_nocopy = from_numpy(
        ro,
        valid_mask=np.array([[True, False], [True, True]], dtype=bool),
        copy=False,
    )
    assert not r_nocopy.is_materialized
    vals, valid = r_nocopy.to_numpy_parts()
    assert valid is not None
    np.testing.assert_array_equal(
        vals, np.array([[1.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(valid, [[True, False], [True, True]])

    # copy=True forces an owned materialized copy even for read-only C-contiguous inputs.
    r_copy = from_numpy(ro, copy=True)
    assert r_copy.is_materialized

    # Writable or Fortran-order arrays fall back to copying under copy="auto",
    # and fail loudly under copy=False.
    rw = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert from_numpy(rw, copy="auto").is_materialized
    with pytest.raises(ValueError, match="setflags"):
        from_numpy(rw, copy=False)

    f_ro = np.asfortranarray(ro)
    f_ro.setflags(write=False)
    assert from_numpy(f_ro, copy="auto").is_materialized
    with pytest.raises(ValueError, match="C-contiguous"):
        from_numpy(f_ro, copy=False)
