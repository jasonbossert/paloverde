import numpy as np
import pytest

import paloverde as pv


def test_data_bound_raster_pipeline_end_to_end() -> None:
    dem_arr = np.array([[1.0, 2.0], [99.0, 4.0]], dtype=np.float32)
    dem_mask = np.array([[True, True], [False, True]], dtype=bool)
    bias_arr = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)

    dem = pv.from_numpy(dem_arr, valid_mask=dem_mask, name="dem")
    bias = pv.from_numpy(bias_arr, name="bias")

    shared = dem * 2.0 + bias
    expr = shared * shared

    with pv.config(math_mode=pv.MathMode.Strict), pv.exec_config(tile_size=(32, 32)):
        out = expr.compute()

    vals, out_mask = out.to_numpy_parts()
    assert vals.dtype == np.float32
    assert out_mask is not None
    assert out_mask.dtype == bool
    np.testing.assert_array_equal(
        vals, np.array([[6.25, 25.0], [0.0, 49.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(out_mask, dem_mask)

    filled = out.to_numpy(nodata=-9999.0)
    np.testing.assert_array_equal(
        filled, np.array([[6.25, 25.0], [-9999.0, 49.0]], dtype=np.float32)
    )

    nan_filled = out.to_numpy()
    assert np.isnan(nan_filled[1, 0])
    np.testing.assert_array_equal(
        nan_filled[dem_mask], np.array([6.25, 25.0, 49.0], dtype=np.float32)
    )

    masked = out.to_masked_array()
    assert np.ma.isMaskedArray(masked)
    np.testing.assert_array_equal(masked.mask, ~dem_mask)


def test_data_bound_compute_respects_config_math_mode_and_public_surface() -> None:
    assert set(pv.__all__) == {
        "ExecutionError",
        "GridMismatchError",
        "MathMode",
        "PaloverdeError",
        "Raster",
        "Scalar",
        "ValidationError",
        "compile",
        "config",
        "exec_config",
        "from_numpy",
        "ir",
    }

    arr = np.array([[-0.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Build-time config is captured when the expression is constructed and
    # preserved even when .compute() is called outside the `with pv.config(...)` block.
    with pv.config(math_mode="strict"):
        strict_expr = pv.from_numpy(arr) + 0.0
    with pv.config(math_mode="fast"):
        fast_expr = pv.from_numpy(arr) + 0.0

    strict_vals = strict_expr.compute().to_numpy()
    fast_vals = fast_expr.compute().to_numpy()

    assert strict_vals[0, 0] == 0.0 and not np.signbit(strict_vals[0, 0])
    assert fast_vals[0, 0] == 0.0 and np.signbit(fast_vals[0, 0])
    np.testing.assert_array_equal(
        strict_vals[1], np.array([3.0, 4.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(fast_vals[1], np.array([3.0, 4.0], dtype=np.float32))


def test_e2e_raster_pipeline_with_masks_and_polymorphic_shapes() -> None:
    shared = pv.ir.raster("dem") * pv.ir.var("scale") + pv.ir.raster("bias")
    expr = shared * shared

    plan = pv.ir.compile(
        expr,
        rasters={"dem": (2, 2), "bias": (2, 2)},
        scalars=["scale"],
        math_mode=pv.MathMode.Strict,
    )

    dem = np.array([[1.0, 2.0], [99.0, 4.0]], dtype=np.float32)
    dem_mask = np.array([[True, True], [False, True]], dtype=bool)
    bias = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)

    out, out_mask = plan.run(
        rasters={"dem": dem, "bias": bias},
        masks={"dem": dem_mask},
        scalars={"scale": 2.0},
    )
    assert out.dtype == np.float32
    assert out_mask is not None
    assert out_mask.dtype == bool
    np.testing.assert_array_equal(
        out, np.array([[6.25, 25.0], [0.0, 49.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(out_mask, dem_mask)

    # Reuse the same compiled plan on a different shape without recompiling.
    dem2 = np.ones((3, 5), dtype=np.float32) * 3.0
    bias2 = np.ones((3, 5), dtype=np.float32) * 1.0
    out2, out_mask2 = plan.run(
        rasters={"dem": dem2, "bias": bias2},
        scalars={"scale": 2.0},
    )
    assert out_mask2 is None
    np.testing.assert_array_equal(out2, np.full((3, 5), 49.0, dtype=np.float32))


def test_fast_mode_and_error_handling() -> None:
    expr = (pv.ir.raster("a") * 1.0 + 0.0) + pv.ir.lit(2.0)
    plan = pv.ir.compile(expr, rasters={"a": (2, 3)}, math_mode=pv.MathMode.Fast)

    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    out, _ = plan.run(rasters={"a": a})
    np.testing.assert_array_equal(out, a + 2.0)

    # Reject non-C-contiguous arrays (Fortran-order).
    a_f = np.asfortranarray(a)
    with pytest.raises(ValueError, match="C-contiguous"):
        _ = plan.run(rasters={"a": a_f})

    # Deferred validation catches unbound symbols.
    with pytest.raises(pv.ValidationError, match="unbound symbol"):
        _ = pv.ir.compile(pv.ir.raster("missing"), rasters={})

    # Scalar-only expressions are rejected at compile time.
    with pytest.raises(pv.ExecutionError, match="scalar-only"):
        _ = pv.ir.compile(pv.ir.var("x") + 1.0, rasters={}, scalars=["x"])
