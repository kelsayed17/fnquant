# Contributing

## Setup

fnquant needs Python 3.14 and the free-threaded 3.14t, a stable Rust toolchain (the minimum is 1.88) and
[uv](https://docs.astral.sh/uv/).

```bash
bash scripts/check.sh
```

`scripts/check.sh` runs rustfmt and clippy, the spec regenerated from the crate, then for each Python an environment
built from this checkout with the test oracle compiled in (`.venv-3.14`, `.venv-3.14t`), the generated files, `NOTICE`,
ruff, ty and pytest. `PYTHONS=3.14 bash scripts/check.sh` runs one Python. CI runs all of it, and three jobs besides:
the build on the minimum Rust, and audits of the locked dependencies (`uv audit`, `cargo audit`) and of the workflows
(zizmor).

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

`scripts/talib_report.py` (numbers) and `scripts/bench.py` (speed) compare fnquant with Python ta-lib. Neither is a
gate.

## Pull requests

Keep a pull request to one change, say what it changes for someone calling fnquant, and add a line to `CHANGELOG.md`
for a change users see.
