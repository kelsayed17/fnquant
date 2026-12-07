# Contributing

## Setup

fnquant needs Python 3.14 and 3.15 with their free-threaded builds (3.14t, 3.15t), a stable Rust toolchain (the minimum
is 1.88) and [uv](https://docs.astral.sh/uv/).

```bash
bash scripts/check.sh
```

`scripts/check.sh` runs rustfmt, clippy and dump-spec's tests, and regenerates the spec from the crate. Then, for each
Python, it builds an environment from this checkout with the test oracle compiled in (`.venv-3.14` and so on) and runs
pytest; in the first one, it also checks the generated files and `NOTICE` and runs ruff and ty. `PYTHONS=3.14 bash
scripts/check.sh` runs one Python. CI runs all of it, and three jobs besides: the build on the minimum Rust, and audits
of the locked dependencies (`uv audit`, `cargo audit`) and of the workflows (zizmor), which also run daily.

## Rules

- **The crate is the reference.** fnquant passes the numbers of `ta-lib`, TA-Lib's Rust crate, through unchanged. A
  change that moves an output bit is a bug, even if it is more accurate. The tests hold every function and stream to
  the crate's own by-name API and stream types.
- **Generated files are not edited by hand.** `scripts/gen.py` writes the bindings, the Python modules and the stub from
  `scripts/spec.json`, which `dump-spec` reads from the crate's source. Change the generator, then run
  `python scripts/gen.py`; the gates fail while a generated file differs from what it writes.
- **The public API is pinned.** `tests/public_api.json` lists every public name with its signature; a change to it is
  a change to the API, so the pull request says why.
- **No unsafe code.** The workspace lints forbid it.
- **The crate is pinned exactly.** Upgrading it follows the README's "Upgrading TA-Lib" steps.
- **`scripts/costs.json` is measured.** `scripts/costs.py` rewrites it; it sets where each function's calls release
  the GIL, never what they compute.

`scripts/talib_report.py` (numbers) and `scripts/bench.py` (speed) compare fnquant with Python ta-lib. Neither is a
gate.

## Pinned tools

Dependabot updates the dependencies and the actions, but not the tool versions passed to the actions, which are bumped
by hand: uv (0.13.10 in `release.yml`, 0.13.8 for `uv audit` in `audit.yml`, and the `astral/uv:0.13.6-alpine` image
in `ci.yml` and `release.yml`), maturin 1.15.0 and Rust 1.100.1 in `release.yml`, zizmor 1.31.1 in `audit.yml`, and
Python ta-lib 0.8.3.post1, which the comparisons run against and which moves with the crate (README, "Upgrading
TA-Lib"). The Linux build images are maturin-action's defaults.
Rust 1.88.0 in `ci.yml`'s msrv job is the oldest Rust the crates build on, and moves only with a dependency that needs
a newer one.

## Pull requests

Keep a pull request to one change, say what it changes for someone calling fnquant, and add a line to `CHANGELOG.md`
for a change users see.
