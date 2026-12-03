# Default recipe: list available commands
default:
    @just --list

# Regenerate .pyi type stubs from Rust
stubs:
    uv run --no-sync sh -c 'PYTHONHOME=$(python -c "import sys; print(sys.base_prefix)") cargo run --bin stub_gen --no-default-features'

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