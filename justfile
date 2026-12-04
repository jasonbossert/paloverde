# Default recipe: list available commands
default:
    @just --list

# Regenerate .pyi type stubs from Rust
stubs:
    uv run --no-sync sh -c 'PYTHONHOME=$(python -c "import sys; print(sys.base_prefix)"); export PYTHONHOME; export LD_LIBRARY_PATH="${PYTHONHOME}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; cargo run --bin stub_gen --all-features'

# Rebuild the Rust extension in editable mode via uv
build:
    uv sync --all-groups --reinstall-package paloverde

# Regenerate stubs and rebuild the Python extension
dev: stubs build

# Run type checking and tests
check:
    uv run ty check
    cargo test --workspace
    uv run pytest

# Run full pipeline: stubs -> build -> typecheck -> tests
all: dev check

# Run Rust CI checks (fmt, clippy, tests with -Dwarnings)
ci-rust:
    RUSTFLAGS="-Dwarnings" cargo fmt --all -- --check
    RUSTFLAGS="-Dwarnings" cargo clippy --workspace --all-targets --all-features --exclude paloverde-python
    RUSTFLAGS="-Dwarnings" cargo test --workspace --all-features --exclude paloverde-python

# Run Python CI checks (sync, ruff, stubs diff, ty, pytest)
ci-python:
    uv sync --all-groups --all-extras
    uv run --no-sync ruff check
    uv run --no-sync ruff format --check
    just stubs
    git diff --exit-code -- python/src/paloverde/_paloverde/
    uv run --no-sync ty check
    uv run --no-sync pytest

# Run all CI and documentation checks locally
ci: ci-rust ci-python docs

# Build documentation with Zensical
docs: dev
    uv run --group docs zensical build --clean

# Serve documentation locally with live reload
docs-serve: dev
    uv run --group docs zensical serve

# Dry-run Cargo crates.io packaging and build/verify PyPI wheel + sdist
release-dry-run:
    cargo publish --workspace --dry-run
    rm -rf dist
    uv run --with maturin maturin build --release --out dist --all-features
    uv run --with maturin maturin sdist --out dist
    uv run --with twine twine check dist/*

# Prepare a release via cargo-release (dry-run by default; pass `--execute` to apply)
release level *args:
    cargo release {{level}} {{args}}