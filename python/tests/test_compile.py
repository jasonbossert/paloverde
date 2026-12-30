import threading
from typing import Any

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
    lazy_out1 = pipeline(dem1, bias1, 2.0)

    assert isinstance(lazy_out1, pv.Raster)
    assert not lazy_out1.is_materialized
    assert lazy_out1.shape == (2, 2)
    assert pipeline.cache_size == 1
    assert trace_calls == 1

    out1 = lazy_out1.compute()
    assert out1.is_materialized
    assert out1.shape == (2, 2)
    np.testing.assert_allclose(
        out1.to_numpy(),
        np.array([[6.25, 25.0], [36.0, 49.0]], dtype=np.float32),
    )

    # Lazy compiled output composes cleanly in downstream expressions.
    composed = (lazy_out1 + 1.0).compute()
    np.testing.assert_allclose(
        composed.to_numpy(),
        np.array([[7.25, 26.0], [37.0, 50.0]], dtype=np.float32),
    )

    dem2 = pv.from_numpy(np.arange(15, dtype=np.float32).reshape(3, 5))
    bias2 = pv.from_numpy(np.ones((3, 5), dtype=np.float32))
    out2 = pipeline(dem2, bias2, 3.0).compute()

    assert out2.shape == (3, 5)
    assert pipeline.cache_size == 1
    assert trace_calls == 1
    expected2 = (np.arange(15, dtype=np.float32).reshape(3, 5) * 3.0 + 1.0) ** 2
    np.testing.assert_allclose(out2.to_numpy(), expected2)

    # Scalar handle shares the same compiled signature as Python floats.
    out3 = pipeline(dem1, bias1, pv.Scalar.constant(2.0)).compute()
    assert pipeline.cache_size == 1
    np.testing.assert_allclose(out3.to_numpy(), out1.to_numpy())

    pipeline.cache_clear()
    assert pipeline.cache_size == 0


def test_compile_math_mode_cache_isolation_and_override() -> None:
    @pv.compile
    def plus_zero(x: pv.Raster) -> pv.Raster:
        return x + 0.0

    x = pv.from_numpy(np.array([[-0.0, 2.0]], dtype=np.float32))

    # Strict preserves (-0.0) + 0.0 -> +0.0; Fast folds x + 0.0 -> x (-0.0).
    strict_out = plus_zero(x).to_numpy()
    assert strict_out[0, 0] == 0.0 and not np.signbit(strict_out[0, 0])
    assert strict_out[0, 1] == 2.0
    assert plus_zero.cache_size == 1

    with pv.config(math_mode=pv.MathMode.Fast):
        fast_out = plus_zero(x).to_numpy()
    assert fast_out[0, 0] == 0.0 and np.signbit(fast_out[0, 0])
    assert fast_out[0, 1] == 2.0
    assert plus_zero.cache_size == 2

    @pv.compile(math_mode=pv.MathMode.Fast)
    def always_fast(r: pv.Raster) -> pv.Raster:
        return r + 0.0

    with pv.config(math_mode=pv.MathMode.Strict):
        override_out = always_fast(x).to_numpy()
    assert override_out[0, 0] == 0.0 and np.signbit(override_out[0, 0])
    assert always_fast.cache_size == 1


def test_compile_runtime_shape_mismatch_raises() -> None:
    @pv.compile
    def add(a: pv.Raster, b: pv.Raster) -> pv.Raster:
        return a + b

    a = pv.from_numpy(np.ones((2, 2), dtype=np.float32))
    b = pv.from_numpy(np.ones((3, 2), dtype=np.float32))

    with pytest.raises(pv.GridMismatchError, match="grid mismatch"):
        _ = add(a, b)


def test_compile_materializes_lazy_input_chain() -> None:
    @pv.compile
    def square(r: pv.Raster) -> pv.Raster:
        return r * r

    base = pv.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    lazy_input = (base + 1.0) * 2.0
    assert not lazy_input.is_materialized

    lazy_out = square(lazy_input)
    assert not lazy_out.is_materialized
    out = lazy_out.compute()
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


def test_ir_public_surface_and_raster_layout() -> None:
    r = pv.from_numpy(np.ones((2, 2), dtype=np.float32))
    assert r.layout == "row_major"
    assert not hasattr(pv.ir, "symbolic_raster")
    assert not hasattr(pv.ir, "symbolic_scalar")
    assert not hasattr(pv.ir, "to_expr")


def test_compile_numpy_scalars_kwargs_static_args_and_exec_config() -> None:
    @pv.compile
    def scaled(
        x: pv.Raster,
        factor: float | pv.Scalar | np.number[Any],
        *,
        square: bool | np.bool_ = False,
    ) -> pv.Raster:
        out = x * factor
        return out * out if square else out

    x = pv.from_numpy(np.array([[1.0, 2.0]], dtype=np.float32))

    np.testing.assert_allclose(scaled(x, 2.0).to_numpy(), [[2.0, 4.0]])
    assert scaled.cache_size == 1

    # NumPy numeric scalars share the scalar signature with Python floats.
    np.testing.assert_allclose(scaled(x, np.float32(3.0)).to_numpy(), [[3.0, 6.0]])
    np.testing.assert_allclose(scaled(x, np.int32(4)).to_numpy(), [[4.0, 8.0]])
    assert scaled.cache_size == 1

    # exec_config never invalidates compiled plans.
    with pv.exec_config(tile_size=(32, 32), threads=2):
        np.testing.assert_allclose(scaled(x, 5.0).to_numpy(), [[5.0, 10.0]])
    assert scaled.cache_size == 1

    # Static boolean kwarg specializes a separate plan; np.bool_ is also static.
    np.testing.assert_allclose(scaled(x, 2.0, square=True).to_numpy(), [[4.0, 16.0]])
    assert scaled.cache_size == 2
    np.testing.assert_allclose(
        scaled(x, 2.0, square=np.bool_(True)).to_numpy(), [[4.0, 16.0]]
    )
    assert scaled.cache_size == 3

    # Unhashable static argument fails cleanly.
    with pytest.raises(TypeError, match="unhashable static argument"):
        _ = scaled(x, 2.0, square=[True])


def test_compile_method_decorator_and_scalar_math_mode_override() -> None:
    class Model:
        def __init__(self, gain: float) -> None:
            self.gain = gain

        @pv.compile(math_mode=pv.MathMode.Fast)
        def run(self, x: pv.Raster, scale: pv.Scalar) -> pv.Raster:
            return x * scale * self.gain

    model = Model(gain=1.5)
    x = pv.from_numpy(np.array([[2.0, 4.0]], dtype=np.float32))
    signed_zero = pv.Scalar.constant(-0.0) + 0.0

    # Even under Strict context, @pv.compile(math_mode=Fast) evaluates Scalar in Fast mode:
    # (-0.0) + 0.0 folds to -0.0, so x * (-0.0) * 1.5 preserves negative zero.
    with pv.config(math_mode=pv.MathMode.Strict):
        out = model.run(x, signed_zero).to_numpy()
    np.testing.assert_array_equal(out, np.array([[0.0, 0.0]], dtype=np.float32))
    assert np.all(np.signbit(out))
    assert Model.run.cache_size == 1


def test_compile_rejects_captured_raster_and_invalid_decorator_args() -> None:
    captured = pv.from_numpy(np.ones((2, 2), dtype=np.float32))

    @pv.compile
    def uses_captured(x: pv.Raster) -> pv.Raster:
        return x + captured

    x = pv.from_numpy(np.ones((2, 2), dtype=np.float32))
    with pytest.raises(pv.ExecutionError, match="cannot capture concrete Raster"):
        _ = uses_captured(x)

    with pytest.raises(TypeError, match="expected a callable"):
        _ = pv.compile(123)  # ty: ignore[no-matching-overload]

    # String literals "fast" / "strict" are accepted; unknown strings raise ValueError.
    @pv.compile(math_mode="fast")
    def fast_fn(r: pv.Raster) -> pv.Raster:
        return r + 0.0

    neg_zero = pv.from_numpy(np.array([[-0.0, 1.0]], dtype=np.float32))
    assert np.signbit(fast_fn(neg_zero).to_numpy()[0, 0])

    with pytest.raises(ValueError, match="invalid math_mode"):
        _ = pv.compile(math_mode="turbo")  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError, match="math_mode"):
        _ = pv.compile(math_mode=123)  # ty: ignore[invalid-argument-type]


def test_compile_skips_unused_lazy_input() -> None:
    @pv.compile
    def only_first(a: pv.Raster, b: pv.Raster) -> pv.Raster:
        _ = b
        return a * 2.0

    a = pv.from_numpy(np.array([[1.0, 2.0]], dtype=np.float32))
    # Different-shape unused raster is ignored because `b` is not referenced in the plan.
    unused = pv.from_numpy(np.ones((3, 2), dtype=np.float32)) * 2.0

    out = only_first(a, unused)
    np.testing.assert_allclose(out.to_numpy(), [[2.0, 4.0]])


def test_compile_mask_polymorphic_zero_copy_and_aliasing() -> None:
    @pv.compile
    def add(a: pv.Raster, b: pv.Raster) -> pv.Raster:
        return a + b

    raw = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    raw.setflags(write=False)
    a = pv.from_numpy(raw, copy=False)
    b = pv.from_numpy(np.ones((2, 2), dtype=np.float32))

    # Unmasked + zero-copy + aliased inputs share one compiled plan.
    vals_alias, mask_alias = add(a, a).to_numpy_parts()
    assert mask_alias is None
    np.testing.assert_array_equal(vals_alias, raw * 2.0)

    # Masked input reuses the same plan and propagates valid_mask.
    valid = np.array([[True, False], [True, True]], dtype=bool)
    a_masked = pv.from_numpy(raw, valid_mask=valid, copy=False)
    vals_m, mask_m = add(a_masked, b).to_numpy_parts()
    assert mask_m is not None
    np.testing.assert_array_equal(mask_m, valid)
    np.testing.assert_array_equal(vals_m[valid], (raw + 1.0)[valid])

    # Subsequent unmasked call on the same cached plan has no mask.
    _, mask_u = add(a, b).to_numpy_parts()
    assert mask_u is None
    assert add.cache_size == 1


def test_compile_identity_and_zero_sized_shapes() -> None:
    @pv.compile
    def identity(x: pv.Raster) -> pv.Raster:
        return x

    normal = pv.from_numpy(np.array([[1.0, 2.0]], dtype=np.float32))
    np.testing.assert_array_equal(identity(normal).to_numpy(), [[1.0, 2.0]])

    for shape in ((0, 0), (0, 5), (5, 0)):
        empty = pv.from_numpy(np.empty(shape, dtype=np.float32))
        out = identity(empty)
        assert out.shape == shape
        assert out.to_numpy().shape == shape
    assert identity.cache_size == 1


def test_compile_concurrent_threads_and_config_isolation() -> None:
    @pv.compile
    def plus_zero(x: pv.Raster) -> pv.Raster:
        return x + 0.0

    x = pv.from_numpy(np.array([[-0.0, 2.0]], dtype=np.float32))
    barrier = threading.Barrier(2)
    results: dict[str, np.ndarray] = {}

    def worker(name: str, mode: pv.MathMode) -> None:
        with pv.config(math_mode=mode):
            barrier.wait()
            results[name] = plus_zero(x).to_numpy()

    t1 = threading.Thread(target=worker, args=("strict", pv.MathMode.Strict))
    t2 = threading.Thread(target=worker, args=("fast", pv.MathMode.Fast))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results["strict"][0, 0] == 0.0 and not np.signbit(results["strict"][0, 0])
    assert results["fast"][0, 0] == 0.0 and np.signbit(results["fast"][0, 0])
    assert plus_zero.cache_size == 2


def test_compile_skips_unused_scalar_and_bounds_cache() -> None:
    from paloverde._paloverde import _symbolic_scalar_like

    @pv.compile
    def ignore_scalar(x: pv.Raster, unused: pv.Scalar | float, tag: str) -> pv.Raster:
        _ = unused, tag
        return x + 1.0

    x = pv.from_numpy(np.array([[1.0, 2.0]], dtype=np.float32))
    # An unbound symbolic Scalar raises if eagerly evaluated, proving unused Scalars are skipped.
    unbound_scalar = _symbolic_scalar_like("never_bound")
    out = ignore_scalar(x, unbound_scalar, "t0")
    np.testing.assert_allclose(out.to_numpy(), [[2.0, 3.0]])

    # Exceeding the default LRU bound (128) evicts older entries instead of growing unbounded.
    for i in range(140):
        _ = ignore_scalar(x, 0.0, f"t{i}")
    assert ignore_scalar.cache_size <= 128
