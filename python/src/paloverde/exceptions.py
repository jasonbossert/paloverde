"""Structured exception hierarchy for ``paloverde``."""

from __future__ import annotations

__all__ = [
    "ExecutionError",
    "GridMismatchError",
    "PaloverdeError",
    "ValidationError",
]


class PaloverdeError(Exception):
    """Base exception for all paloverde errors."""


class ValidationError(PaloverdeError):
    """Raised when a raster or graph fails metadata or schema validation."""


class GridMismatchError(ValidationError):
    """Raised when rasters with incompatible grids or shapes are combined."""


class ExecutionError(PaloverdeError):
    """Raised when lowering, JIT compilation, or runtime execution fails."""
