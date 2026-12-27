# Default recipe: list available commands
default:
    @just --list

# Configure git to use the repository's hooks
setup-hooks:
    git config core.hooksPath .githooks

# Regenerate .pyi type stubs from Rust
stubs:
    #!/usr/bin/env sh
    set -eu
    PYTHONHOME=$(uv run --no-sync python -c "import sys; print(sys.base_prefix)")
    export PYTHONHOME
    export LD_LIBRARY_PATH="${PYTHONHOME}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    uv run --no-sync cargo run --bin stub_gen --all-features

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

# Check Rust formatting
fmt:
    cargo fmt --all -- --check

# Run Clippy with warnings denied
clippy:
    RUSTFLAGS="-Dwarnings" cargo clippy --workspace --all-targets --all-features --exclude paloverde-python

# Run Rust tests with warnings denied
test-rust:
    RUSTFLAGS="-Dwarnings" cargo test --workspace --all-features --exclude paloverde-python

# Run Rust CI checks (fmt, clippy, tests with -Dwarnings)
ci-rust: fmt clippy test-rust

# Sync Python dependencies and build extension with all groups and extras
sync-python:
    uv sync --all-groups --all-extras

# Run Ruff lint and format checks
lint-python:
    uv run --no-sync ruff check
    uv run --no-sync ruff format --check

# Verify committed .pyi stubs match generated output
check-stubs: stubs
    git diff --exit-code -- python/src/paloverde/_paloverde/

# Run Python type checks and tests
test-python:
    uv run --no-sync ty check
    uv run --no-sync pytest

# Run Python CI checks (sync, ruff, stubs diff, ty, pytest)
ci-python: sync-python lint-python check-stubs test-python

# Build documentation site without rebuilding the extension
docs-build:
    uv run --group docs zensical build --clean

# Run all CI and documentation checks locally (builds extension and stubs once)
ci: ci-rust ci-python docs-build

# Build documentation with Zensical (regenerates stubs and rebuilds extension first)
docs: dev docs-build

# Serve documentation locally with live reload
docs-serve: dev
    uv run --group docs zensical serve

# Dry-run Cargo crates.io packaging and build/verify PyPI wheel + sdist
release-dry-run:
    cargo publish --workspace --dry-run
    rm -rf dist
    uv run --with maturin maturin build --release --out dist
    uv run --with maturin maturin sdist --out dist
    uv run --with twine twine check dist/*

# Prepare a release via cargo-release (dry-run by default; pass `--execute` to apply)
release level *args:
    cargo release {{level}} {{args}}
