# Rust API Reference

The full Rust API documentation is hosted on **docs.rs**:

- [`paloverde`](https://docs.rs/paloverde) — Primary Rust entry point re-exporting the core compiler and runtime.
- [`paloverde-core`](https://docs.rs/paloverde-core) — Core IR, direct DAG optimizer (`Optimizer` trait), Cranelift JIT backend, and executor.
- [`paloverde-gpu`](https://docs.rs/paloverde-gpu) — Planned GPU execution backend.

## Local Rust Docs

To build and open the Rust documentation locally:

```bash
cargo doc --workspace --no-deps --open
```
