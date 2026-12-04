import numpy as np
import pytest

import paloverde as pv


def test_e2e_raster_pipeline_with_masks_and_polymorphic_shapes() -> None:
    shared = pv.raster("dem") * pv.var("scale") + pv.raster("bias")
    expr = shared * shared

    plan = pv.compile(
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
    expr = (pv.raster("a") * 1.0 + 0.0) + pv.lit(2.0)
    plan = pv.compile(expr, rasters={"a": (2, 3)}, math_mode=pv.MathMode.Fast)

    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    out, _ = plan.run(rasters={"a": a})
    np.testing.assert_array_equal(out, a + 2.0)

    # Reject non-C-contiguous arrays (Fortran-order).
    a_f = np.asfortranarray(a)
    with pytest.raises(ValueError, match="C-contiguous"):
        _ = plan.run(rasters={"a": a_f})

    # Deferred validation catches unbound symbols.
    with pytest.raises(ValueError, match="unbound symbol"):
        _ = pv.compile(pv.raster("missing"), rasters={})

    # Scalar-only expressions are rejected at compile time.
    with pytest.raises(ValueError, match="scalar-only"):
        _ = pv.compile(pv.var("x") + 1.0, rasters={}, scalars=["x"])
