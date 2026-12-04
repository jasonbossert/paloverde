# Contributing

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (1.85+)
- [`uv`](https://astral.sh/uv/)
- [`just`](https://github.com/casey/just)

## Common Tasks

```bash
# Regenerate .pyi type stubs and rebuild the editable Python extension
just dev

# Run type checks, Rust tests, and Python tests
just check

# Build documentation locally
just docs

# Serve documentation with live reload
just docs-serve
```
