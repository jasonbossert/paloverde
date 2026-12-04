# paloverde

> A JIT-compiling geospatial processing engine.

`paloverde` is a geospatial processing engine that eliminates intermediate allocations and interpreter overhead by compiling raster pipelines on the fly.

## Quick Example (Python)

```python
import numpy as np
import paloverde as pv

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
```

## Installation

### Python

```bash
uv add paloverde
# Or with pip:
pip install paloverde
```

### Rust

```bash
cargo add paloverde
```

## Where to Go Next

- [Architecture](architecture.md) — How `paloverde` binds, optimizes, lowers, and JIT-compiles raster expressions.
- [Python API](reference/python.md) — Generated reference for the `paloverde` Python package.
- [Rust API](reference/rust.md) — Overview and links to `docs.rs` for Rust crates.
