"""Context-local build and execution configuration backed by ``contextvars``.

Semantic settings (``config`` / ``BuildConfig``) affect mathematical results
and participate in ``@pv.compile`` cache keys. Execution settings
(``exec_config`` / ``ExecConfig``) only affect how work is scheduled or bounded
and never invalidate compiled plans.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, TypeVar

from ._paloverde import MathMode

__all__ = [
    "BuildConfig",
    "ExecConfig",
    "MathModeLike",
    "config",
    "current_build_config",
    "current_exec_config",
    "exec_config",
]

MathModeLike = MathMode | Literal["strict", "fast"]

T = TypeVar("T")

_DEFAULT_TILE_SIZE: tuple[int, int] = (64, 64)


def _normalize_math_mode(value: object) -> MathMode:
    if isinstance(value, MathMode):
        return value
    if isinstance(value, str):
        if value == "strict":
            return MathMode.Strict
        if value == "fast":
            return MathMode.Fast
        raise ValueError(
            f"invalid math_mode {value!r}; expected 'strict', 'fast', or a MathMode enum value"
        )
    raise TypeError(
        f"math_mode must be 'strict', 'fast', or a MathMode enum value, got {value!r}"
    )


class _UnsetType:
    """Sentinel type distinguishing omitted kwargs from explicit ``None``."""


_UNSET = _UnsetType()


def _validate_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class BuildConfig:
    """Immutable snapshot of semantic settings that can change math results."""

    math_mode: MathMode = MathMode.Strict

    def __post_init__(self) -> None:
        normalized = _normalize_math_mode(self.math_mode)
        object.__setattr__(self, "math_mode", normalized)


@dataclass(frozen=True)
class ExecConfig:
    """Immutable snapshot of runtime execution settings."""

    tile_size: tuple[int, int] = _DEFAULT_TILE_SIZE
    threads: int | None = None
    memory_limit: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tile_size, tuple):
            raise TypeError(
                f"tile_size must be a pair of positive integers, got {self.tile_size!r}"
            )
        if len(self.tile_size) != 2:
            raise ValueError(
                f"tile_size must be a pair of positive integers, got {self.tile_size!r}"
            )
        for dim in self.tile_size:
            _validate_positive_int("tile_size element", dim)
        if self.threads is not None:
            _validate_positive_int("threads", self.threads)
        if self.memory_limit is not None:
            _validate_positive_int("memory_limit", self.memory_limit)


_DEFAULT_BUILD_CONFIG = BuildConfig()
_DEFAULT_EXEC_CONFIG = ExecConfig()

_build_config: ContextVar[BuildConfig] = ContextVar(
    "paloverde_build_config",
    default=_DEFAULT_BUILD_CONFIG,
)
_exec_config: ContextVar[ExecConfig] = ContextVar(
    "paloverde_exec_config",
    default=_DEFAULT_EXEC_CONFIG,
)


def current_build_config() -> BuildConfig:
    """Return the active immutable :class:`BuildConfig` snapshot."""
    return _build_config.get()


def current_exec_config() -> ExecConfig:
    """Return the active immutable :class:`ExecConfig` snapshot."""
    return _exec_config.get()


@contextmanager
def _scoped(var: ContextVar[T], value: T) -> Generator[T, None, None]:
    token = var.set(value)
    try:
        yield value
    finally:
        var.reset(token)


def config(
    *, math_mode: MathModeLike | None = None
) -> AbstractContextManager[BuildConfig]:
    """Temporarily override semantic build settings in the current context."""
    prev = current_build_config()
    nxt = BuildConfig(
        math_mode=(
            prev.math_mode if math_mode is None else _normalize_math_mode(math_mode)
        ),
    )
    return _scoped(_build_config, nxt)


def exec_config(
    *,
    tile_size: tuple[int, int] | None = None,
    threads: int | None | _UnsetType = _UNSET,
    memory_limit: int | None | _UnsetType = _UNSET,
) -> AbstractContextManager[ExecConfig]:
    """Temporarily override runtime execution settings in the current context.

    Omitted parameters inherit from the enclosing ``exec_config``; passing
    ``threads=None`` or ``memory_limit=None`` explicitly resets that knob to
    unbounded for the duration of the block.
    """
    prev = current_exec_config()
    nxt = ExecConfig(
        tile_size=prev.tile_size if tile_size is None else tile_size,
        threads=prev.threads if isinstance(threads, _UnsetType) else threads,
        memory_limit=(
            prev.memory_limit if isinstance(memory_limit, _UnsetType) else memory_limit
        ),
    )
    return _scoped(_exec_config, nxt)
