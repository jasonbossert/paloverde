"""Context-local build and execution configuration backed by ``contextvars``.

Semantic settings (``config`` / ``BuildConfig``) affect mathematical results
and participate in ``@pv.compile`` cache keys. Execution settings
(``exec_config`` / ``ExecConfig``) only affect how work is scheduled or bounded
and never invalidate compiled plans.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from ._paloverde import MathMode

_DEFAULT_TILE_SIZE: tuple[int, int] = (64, 64)


@dataclass(frozen=True)
class BuildConfig:
    """Immutable snapshot of semantic settings that can change math results."""

    math_mode: MathMode = field(default_factory=lambda: MathMode.Strict)


@dataclass(frozen=True)
class ExecConfig:
    """Immutable snapshot of runtime execution settings."""

    tile_size: tuple[int, int] = _DEFAULT_TILE_SIZE
    threads: int | None = None
    memory_limit: int | None = None

    def __post_init__(self) -> None:
        if len(self.tile_size) != 2 or self.tile_size[0] <= 0 or self.tile_size[1] <= 0:
            raise ValueError(
                f"tile_size must be a pair of positive integers, got {self.tile_size!r}"
            )
        if self.threads is not None and self.threads <= 0:
            raise ValueError(
                f"threads must be a positive integer, got {self.threads!r}"
            )
        if self.memory_limit is not None and self.memory_limit <= 0:
            raise ValueError(
                f"memory_limit must be a positive integer, got {self.memory_limit!r}"
            )


_DEFAULT_BUILD_CONFIG = BuildConfig()
_DEFAULT_EXEC_CONFIG = ExecConfig()

_build_config: ContextVar[BuildConfig | None] = ContextVar(
    "paloverde_build_config",
    default=None,
)
_exec_config: ContextVar[ExecConfig | None] = ContextVar(
    "paloverde_exec_config",
    default=None,
)


def current_build_config() -> BuildConfig:
    """Return the active immutable :class:`BuildConfig` snapshot."""
    cfg = _build_config.get()
    return _DEFAULT_BUILD_CONFIG if cfg is None else cfg


def current_exec_config() -> ExecConfig:
    """Return the active immutable :class:`ExecConfig` snapshot."""
    cfg = _exec_config.get()
    return _DEFAULT_EXEC_CONFIG if cfg is None else cfg


@contextmanager
def config(*, math_mode: MathMode | None = None) -> Generator[BuildConfig]:
    """Temporarily override semantic build settings in the current context."""
    prev = current_build_config()
    nxt = BuildConfig(
        math_mode=prev.math_mode if math_mode is None else math_mode,
    )
    token = _build_config.set(nxt)
    try:
        yield nxt
    finally:
        _build_config.reset(token)


@contextmanager
def exec_config(
    *,
    tile_size: tuple[int, int] | None = None,
    threads: int | None = None,
    memory_limit: int | None = None,
) -> Generator[ExecConfig]:
    """Temporarily override runtime execution settings in the current context."""
    prev = current_exec_config()
    nxt = ExecConfig(
        tile_size=prev.tile_size if tile_size is None else tile_size,
        threads=prev.threads if threads is None else threads,
        memory_limit=prev.memory_limit if memory_limit is None else memory_limit,
    )
    token = _exec_config.set(nxt)
    try:
        yield nxt
    finally:
        _exec_config.reset(token)
