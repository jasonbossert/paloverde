import pytest

import paloverde as pv
from paloverde._paloverde import Raster, Scalar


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


def test_raster_class_exposed() -> None:
    assert Raster is not None
    assert hasattr(Raster, "shape")
    assert hasattr(Raster, "dtype")
    assert hasattr(Raster, "is_materialized")
    assert hasattr(Raster, "compute")
    assert hasattr(Raster, "validate")
    assert hasattr(Raster, "__bool__")
    assert hasattr(Raster, "__array__")
