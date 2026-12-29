# paloverde

> A JIT-compiling geospatial processing engine.

`paloverde` is a geospatial processing engine that eliminates intermediate allocations and interpreter overhead by compiling raster pipelines on the fly.

## Quick Example (Python)

```python
import numpy as np
import paloverde as pv

dem_arr = np.array([[1.0, 2.0], [99.0, 4.0]], dtype=np.float32)
dem_mask = np.array([[True, True], [False, True]], dtype=bool)
bias_arr = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)

dem = pv.from_numpy(dem_arr, valid_mask=dem_mask, name="dem")
bias = pv.from_numpy(bias_arr, name="bias")

shared = dem * 2.0 + bias
expr = shared * shared

out = expr.compute()
values, out_mask = out.to_numpy_parts()
```

### Reusable Compilation (`@pv.compile`)

```python
@pv.compile
def pipeline(dem, bias, scale):
    s = dem * scale + bias
    return s * s


out1 = pipeline(dem, bias, 2.0).compute()  # Compiles once
out2 = pipeline(dem2, bias2, 2.0).compute()  # Reuses cached plan on a different shape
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
