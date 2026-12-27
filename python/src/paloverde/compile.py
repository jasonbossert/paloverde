"""JAX-style ``@pv.compile`` decorator with shape-polymorphic plan caching."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Protocol, TypeVar, overload

from ._paloverde import MathMode, Raster, Scalar, ir
from .config import current_build_config

__all__ = ["compile"]

_SENTINEL_SHAPE: tuple[int, int] = (1, 1)

F = TypeVar("F", bound=Callable[..., Raster])


class CompiledFunction(Protocol):
    """Callable wrapper returned by :func:`compile` with cache inspection helpers."""

    @property
    def cache_size(self) -> int: ...

    def cache_clear(self) -> None: ...

    def __call__(self, *args: Any, **kwargs: Any) -> Raster: ...


def _is_numeric_scalar(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _classify_arg(
    sym_name: str,
    value: Any,
    *,
    rasters: dict[str, Raster],
    scalars: dict[str, float],
    raster_names: list[str],
    scalar_names: list[str],
) -> tuple[tuple[Any, ...], Any]:
    if isinstance(value, Raster):
        key = ("raster", value.dtype, value.layout)
        trace_val = ir.symbolic_raster(sym_name, dtype=value.dtype, layout=value.layout)
        rasters[sym_name] = value
        raster_names.append(sym_name)
        return key, trace_val

    if isinstance(value, Scalar):
        key = ("scalar", value.dtype)
        trace_val = ir.symbolic_scalar(sym_name, dtype=value.dtype)
        evaluated = value.item()
        if evaluated is None:
            raise ValueError(
                f"scalar argument `{sym_name}` evaluated to None (NoData)"
            )
        scalars[sym_name] = float(evaluated)
        scalar_names.append(sym_name)
        return key, trace_val

    if _is_numeric_scalar(value):
        key = ("scalar", "float32")
        trace_val = ir.symbolic_scalar(sym_name, dtype="float32")
        scalars[sym_name] = float(value)
        scalar_names.append(sym_name)
        return key, trace_val

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            f"unhashable static argument `{sym_name}` of type {type(value).__name__}"
        ) from exc
    return ("static", type(value), value), value


def _build_wrapper(
    fn: Callable[..., Raster],
    *,
    cache: bool,
    math_mode: MathMode | None,
) -> CompiledFunction:
    if math_mode is not None and not isinstance(math_mode, MathMode):
        raise TypeError(
            f"math_mode must be a MathMode enum value or None, got {math_mode!r}"
        )

    plan_cache: dict[tuple[Any, ...], ir.CompiledPlan] = {}

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Raster:
        active_mode = (
            current_build_config().math_mode if math_mode is None else math_mode
        )

        rasters: dict[str, Raster] = {}
        scalars: dict[str, float] = {}
        raster_names: list[str] = []
        scalar_names: list[str] = []
        trace_args: list[Any] = []
        trace_kwargs: dict[str, Any] = {}
        arg_keys: list[tuple[Any, ...]] = []
        kwarg_keys: list[tuple[str, tuple[Any, ...]]] = []

        for idx, value in enumerate(args):
            sym_name = f"__arg_{idx}"
            key, trace_val = _classify_arg(
                sym_name,
                value,
                rasters=rasters,
                scalars=scalars,
                raster_names=raster_names,
                scalar_names=scalar_names,
            )
            arg_keys.append(key)
            trace_args.append(trace_val)

        for name in sorted(kwargs):
            sym_name = f"__kw_{name}"
            key, trace_val = _classify_arg(
                sym_name,
                kwargs[name],
                rasters=rasters,
                scalars=scalars,
                raster_names=raster_names,
                scalar_names=scalar_names,
            )
            kwarg_keys.append((name, key))
            trace_kwargs[name] = trace_val

        cache_key = (active_mode, tuple(arg_keys), tuple(kwarg_keys))
        plan = plan_cache.get(cache_key) if cache else None

        if plan is None:
            traced = fn(*trace_args, **trace_kwargs)
            if not isinstance(traced, Raster):
                raise TypeError(
                    f"@pv.compile function must return a Raster, got {type(traced).__name__}"
                )
            traced.validate()
            plan = ir.compile(
                ir.to_expr(traced),
                rasters={name: _SENTINEL_SHAPE for name in raster_names},
                scalars=scalar_names or None,
                math_mode=active_mode,
            )
            if cache:
                plan_cache[cache_key] = plan

        return plan.run_handles(rasters, scalars or None)

    return _CompiledWrapper(wrapper, plan_cache)


class _CompiledWrapper:
    """Wrapper object exposing ``cache_size`` as a live read-only property."""

    def __init__(
        self,
        fn: Callable[..., Raster],
        plan_cache: dict[tuple[Any, ...], ir.CompiledPlan],
    ) -> None:
        self._fn = fn
        self._plan_cache = plan_cache
        functools.update_wrapper(self, fn)

    @property
    def cache_size(self) -> int:
        """Number of shape-polymorphic compiled plans currently cached."""
        return len(self._plan_cache)

    def cache_clear(self) -> None:
        """Discard all cached compiled plans."""
        self._plan_cache.clear()

    def __call__(self, *args: Any, **kwargs: Any) -> Raster:
        return self._fn(*args, **kwargs)


@overload
def compile(fn: F, /) -> CompiledFunction: ...


@overload
def compile(
    fn: None = None,
    /,
    *,
    cache: bool = True,
    math_mode: MathMode | None = None,
) -> Callable[[F], CompiledFunction]: ...


def compile(
    fn: Callable[..., Raster] | None = None,
    /,
    *,
    cache: bool = True,
    math_mode: MathMode | None = None,
) -> CompiledFunction | Callable[[Callable[..., Raster]], CompiledFunction]:
    """Compile a Python function taking ``Raster`` / ``Scalar`` arguments.

    Supports both bare ``@pv.compile`` and parameterized
    ``@pv.compile(cache=True, math_mode=...)``. Compiled plans are keyed on
    ``(math_mode, dtype, layout, static_args)`` and exclude ``(rows, cols)``,
    so calls with different raster shapes reuse the same compiled binary.
    """
    if fn is not None:
        if not callable(fn):
            raise TypeError(f"compile() expected a callable, got {type(fn).__name__}")
        return _build_wrapper(fn, cache=cache, math_mode=math_mode)

    def decorator(target: Callable[..., Raster]) -> CompiledFunction:
        if not callable(target):
            raise TypeError(
                f"compile() expected a callable, got {type(target).__name__}"
            )
        return _build_wrapper(target, cache=cache, math_mode=math_mode)

    return decorator
