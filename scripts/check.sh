#!/usr/bin/env bash
# Every gate CI runs, in order, except ci.yml's msrv job (the minimum Rust) and audit.yml's audits. PYTHONS lists the
# interpreters to test under (default: CI's four); each gets its own environment, built from this checkout, and the
# lint gates run in the first. `--locked` fails on a uv.lock that pyproject.toml has moved past, which `uv sync` would
# quietly re-lock: the release tests with the committed lock.
set -euo pipefail
cargo fmt --check
cargo clippy --workspace --all-targets --locked --release --features fnquant-native/testkit -- -D warnings
# dump-spec's own tests (the names, and the source checks of `reads`); the extension's would need libpython.
cargo test -p dump-spec --release --locked
# The spec is regenerated from the crate's source and must match what is committed.
cargo run -p dump-spec --release --locked -- scripts/spec.json
git diff --exit-code scripts/spec.json
first=1
for py in ${PYTHONS:-3.14 3.14t 3.15 3.15t}; do
    export UV_PROJECT_ENVIRONMENT=".venv-$py"
    uv sync --python "$py" --locked --no-install-project
    # The dev environments build the extension with the test oracle; release wheels do not. Only fnquant takes the
    # feature, so it is built apart from the dependencies (fnloom builds from source and has no such feature).
    MATURIN_PEP517_ARGS="--features testkit" uv sync --python "$py" --locked --reinstall-package fnquant
    if [ "$first" = 1 ]; then
        uv run --no-sync python scripts/gen.py --check
        uv run --no-sync python scripts/notice.py --check
        uv run --no-sync ruff check .
        uv run --no-sync ruff format --check .
        uv run --no-sync ty check
        first=0
    fi
    uv run --no-sync pytest -q
done
