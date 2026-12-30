"""JAX-style ``@pv.compile`` decorator with shape-polymorphic plan caching."""

from __future__ import annotations

import functools
import types
from collections.abc import Callable
from typing import Any, Generic, ParamSpec, Protocol, overload

import numpy as np

from ._paloverde import (
    MathMode,
    Raster,
    Scalar,
    _compile_traced,
    _symbolic_raster_like,
    _symbolic_scalar_like,
    ir,
)
from .config import MathModeLike, _normalize_math_mode, current_build_config

__all__ = ["compile"]

P = ParamSpec("P")


class CompiledFunction(Protocol[P]):
    """Callable wrapper returned by :func:`compile` with cache inspection helpers."""

    @property
    def cache_size(self) -> int: ...

    def cache_clear(self) -> None: ...

    @overload
    def __get__(
        self, instance: None, owner: type | None = None
    ) -> CompiledFunction[P]: ...

    @overload
    def __get__(
        self, instance: Any, owner: type | None = None
    ) -> Callable[..., Raster]: ...

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Raster: ...


def _is_numeric_scalar(value: object) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(
        value, (bool, np.bool_)
    )


def _classify_arg(
    sym_name: str,
    value: Any,
    *,
    rasters: dict[str, Raster],
    scalars: dict[str, float],
    math_mode_override: MathMode | None,
) -> tuple[tuple[Any, ...], Any]:
    if isinstance(value, Raster):
        rasters[sym_name] = value
        return ("raster", value.dtype, value.layout), _symbolic_raster_like(
            value, sym_name
        )

    if isinstance(value, Scalar):
        if math_mode_override is not None:
            evaluated = value._item_with_mode(math_mode_override)
        else:
            evaluated = value.item()
        if evaluated is None:
            raise ValueError(f"scalar argument `{sym_name}` evaluated to None (NoData)")
        scalars[sym_name] = float(evaluated)
        return ("scalar", value.dtype), _symbolic_scalar_like(sym_name, value)

    if _is_numeric_scalar(value):
        scalars[sym_name] = float(value)
        return ("scalar", "float32"), _symbolic_scalar_like(sym_name)

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            f"unhashable static argument `{sym_name}` of type {type(value).__name__}"
        ) from exc
    return ("static", type(value), value), value


class _CompiledWrapper(Generic[P]):
    """Callable descriptor caching shape-polymorphic compiled plans."""

    def __init__(
        self,
        fn: Callable[P, Raster],
        *,
        cache: bool,
        math_mode: MathMode | None,
    ) -> None:
        if not callable(fn):
            raise TypeError(f"compile() expected a callable, got {type(fn).__name__}")
        self._fn = fn
        self._cache = cache
        self._math_mode = math_mode
        self._plan_cache: dict[tuple[Any, ...], ir.CompiledPlan] = {}
        functools.update_wrapper(self, fn)

    @property
    def cache_size(self) -> int:
        """Number of shape-polymorphic compiled plans currently cached."""
        return len(self._plan_cache)

    def cache_clear(self) -> None:
        """Discard all cached compiled plans."""
        self._plan_cache.clear()

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return types.MethodType(self, instance)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Raster:
        active_mode = (
            current_build_config().math_mode
            if self._math_mode is None
            else self._math_mode
        )

        rasters: dict[str, Raster] = {}
        scalars: dict[str, float] = {}
        trace_args: list[Any] = []
        trace_kwargs: dict[str, Any] = {}
        arg_keys: list[tuple[Any, ...]] = []
        kwarg_keys: list[tuple[str, tuple[Any, ...]]] = []

        for idx, value in enumerate(args):
            key, trace_val = _classify_arg(
                f"__arg_{idx}",
                value,
                rasters=rasters,
                scalars=scalars,
                math_mode_override=self._math_mode,
            )
            arg_keys.append(key)
            trace_args.append(trace_val)

        for name in sorted(kwargs):
            key, trace_val = _classify_arg(
                f"__kw_{name}",
                kwargs[name],
                rasters=rasters,
                scalars=scalars,
                math_mode_override=self._math_mode,
            )
            kwarg_keys.append((name, key))
            trace_kwargs[name] = trace_val

        cache_key = (active_mode, tuple(arg_keys), tuple(kwarg_keys))
        plan = self._plan_cache.get(cache_key) if self._cache else None

        if plan is None:
            traced = self._fn(*trace_args, **trace_kwargs)
            if not isinstance(traced, Raster):
                raise TypeError(
                    f"@pv.compile function must return a Raster, got {type(traced).__name__}"
                )
            plan = _compile_traced(
                traced,
                rasters=rasters,
                scalars=list(scalars) or None,
                math_mode=active_mode,
            )
            if self._cache:
                self._plan_cache[cache_key] = plan

        return plan._bind_handles(rasters, scalars or None, active_mode)


@overload
def compile(fn: Callable[P, Raster], /) -> CompiledFunction[P]: ...


@overload
def compile(
    fn: None = None,
    /,
    *,
    cache: bool = True,
    math_mode: MathModeLike | None = None,
) -> Callable[[Callable[P, Raster]], CompiledFunction[P]]: ...


def compile(
    fn: Callable[P, Raster] | None = None,
    /,
    *,
    cache: bool = True,
    math_mode: MathModeLike | None = None,
) -> CompiledFunction[P] | Callable[[Callable[P, Raster]], CompiledFunction[P]]:
    """Compile a Python function taking ``Raster`` / ``Scalar`` arguments.

    Supports both bare ``@pv.compile`` and parameterized
    ``@pv.compile(cache=True, math_mode=...)``. Calling a compiled function
    returns a lazy ``Raster`` backed by the cached shape-polymorphic plan
    (call ``.compute()`` or ``.to_numpy()`` to execute). Compiled plans are
    keyed on ``(math_mode, dtype, layout, static_args)`` and exclude
    ``(rows, cols)``, so calls with different raster shapes reuse the same
    compiled binary.
    """
    normalized_mode = None if math_mode is None else _normalize_math_mode(math_mode)

    if fn is not None:
        return _CompiledWrapper(fn, cache=cache, math_mode=normalized_mode)

    def decorator(target: Callable[P, Raster]) -> CompiledFunction[P]:
        return _CompiledWrapper(target, cache=cache, math_mode=normalized_mode)

    return decorator
