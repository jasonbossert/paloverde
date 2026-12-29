# paloverde

> A JIT-compiling geospatial processing engine.



`paloverde` is a geospatial processing engine that eliminates intermediate allocations and interpreter overhead by compiling GIS pipelines on the fly.


## Features
- **Fast Core**: Pure Rust implementation (`paloverde-core`).
- **Typed Python API**: Full `.pyi` type stubs included out of the box.

## Quick Example (Python)

```python
import numpy as np
import paloverde as pv

dem = pv.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), name="dem")
bias = pv.from_numpy(np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32), name="bias")

# Immediate data-bound execution:
shared = dem * 2.0 + bias
out = (shared * shared).compute()
values, valid_mask = out.to_numpy_parts()


# Shape-polymorphic reusable compilation:
@pv.compile
def pipeline(dem, bias, scale):
    s = dem * scale + bias
    return s * s


res = pipeline(dem, bias, 2.0).compute()
```

---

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

# With optional features:
cargo add paloverde -F gpu
```

---

## Development

Requires Rust, [`uv`](https://astral.sh/uv/), and [`just`](https://github.com/casey/just).

```bash
# Regenerate .pyi type stubs and build the editable Python extension
just dev
```

---

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.