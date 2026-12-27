import numpy as np
import pytest

import paloverde as pv


def test_compile_reuses_plan_across_shapes() -> None:
    trace_calls = 0

    @pv.compile
    def pipeline(dem: pv.Raster, bias: pv.Raster, scale: float) -> pv.Raster:
        nonlocal trace_calls
        trace_calls += 1
        shared = dem * scale + bias
        return shared * shared

    assert pipeline.cache_size == 0

    dem1 = pv.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    bias1 = pv.from_numpy(np.array([[0.5, 1.0], [0.0, -1.0]], dtype=np.float32))
    out1 = pipeline(dem1, bias1, 2.0)

    assert isinstance(out1, pv.Raster)
    assert out1.is_materialized
    assert out1.shape == (2, 2)
    assert pipeline.cache_size == 1
    assert trace_calls == 1
    np.testing.assert_allclose(
        out1.to_numpy(),
        np.array([[6.25, 25.0], [36.0, 49.0]], dtype=np.float32),
    )

    dem2 = pv.from_numpy(np.arange(15, dtype=np.float32).reshape(3, 5))
    bias2 = pv.from_numpy(np.ones((3, 5), dtype=np.float32))
    out2 = pipeline(dem2, bias2, 3.0)

    assert out2.shape == (3, 5)
    assert pipeline.cache_size == 1
    assert trace_calls == 1
    expected2 = (np.arange(15, dtype=np.float32).reshape(3, 5) * 3.0 + 1.0) ** 2
    np.testing.assert_allclose(out2.to_numpy(), expected2)

    # Scalar handle shares the same compiled signature as Python floats.
    out3 = pipeline(dem1, bias1, pv.Scalar.constant(2.0))
    assert pipeline.cache_size == 1
    np.testing.assert_allclose(out3.to_numpy(), out1.to_numpy())

    pipeline.cache_clear()
    assert pipeline.cache_size == 0


def test_compile_math_mode_cache_isolation_and_override() -> None:
    @pv.compile
    def times_zero(x: pv.Raster) -> pv.Raster:
        return x * 0.0

    x = pv.from_numpy(np.array([[np.nan, 2.0]], dtype=np.float32))

    strict_out = times_zero(x).to_numpy()
    assert np.isnan(strict_out[0, 0])
    assert strict_out[0, 1] == 0.0
    assert times_zero.cache_size == 1

    with pv.config(math_mode=pv.MathMode.Fast):
        fast_out = times_zero(x).to_numpy()
    assert fast_out[0, 0] == 0.0
    assert fast_out[0, 1] == 0.0
    assert times_zero.cache_size == 2

    @pv.compile(math_mode=pv.MathMode.Fast)
    def always_fast(r: pv.Raster) -> pv.Raster:
        return r * 0.0

    with pv.config(math_mode=pv.MathMode.Strict):
        override_out = always_fast(x).to_numpy()
    assert override_out[0, 0] == 0.0
    assert always_fast.cache_size == 1


def test_compile_runtime_shape_mismatch_raises() -> None:
    @pv.compile
    def add(a: pv.Raster, b: pv.Raster) -> pv.Raster:
        return a + b

    a = pv.from_numpy(np.ones((2, 2), dtype=np.float32))
    b = pv.from_numpy(np.ones((3, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="shape"):
        _ = add(a, b)


def test_compile_materializes_lazy_input_chain() -> None:
    @pv.compile
    def square(r: pv.Raster) -> pv.Raster:
        return r * r

    base = pv.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    lazy_input = (base + 1.0) * 2.0
    assert not lazy_input.is_materialized

    out = square(lazy_input)
    assert out.is_materialized
    np.testing.assert_allclose(
        out.to_numpy(),
        np.array([[16.0, 36.0], [64.0, 100.0]], dtype=np.float32),
    )


def test_compile_cache_disabled_and_invalid_return() -> None:
    trace_calls = 0

    @pv.compile(cache=False)
    def inc(r: pv.Raster) -> pv.Raster:
        nonlocal trace_calls
        trace_calls += 1
        return r + 1.0

    x = pv.from_numpy(np.array([[1.0, 2.0]], dtype=np.float32))
    _ = inc(x)
    _ = inc(x)
    assert inc.cache_size == 0
    assert trace_calls == 2

    @pv.compile
    def bad_return(r: pv.Raster) -> pv.Raster:
        return 1.0  # ty: ignore[invalid-explicit-return]

    with pytest.raises(TypeError, match="must return a Raster"):
        _ = bad_return(x)


def test_symbolic_handles_under_ir() -> None:
    r = pv.ir.symbolic_raster("dem", dtype="float32", layout="row_major")
    s = pv.ir.symbolic_scalar("scale", dtype="float32")
    assert r.shape is None
    assert r.dtype == "float32"
    assert r.layout == "row_major"
    assert s.dtype == "float32"

    expr = pv.ir.to_expr(r * s)
    assert isinstance(expr, pv.ir.Expr)

    with pytest.raises(TypeError, match="expected a Raster or Scalar"):
        _ = pv.ir.to_expr(1.0)  # ty: ignore[invalid-argument-type]
