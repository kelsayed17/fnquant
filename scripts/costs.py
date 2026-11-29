"""Measure each function's cost per bar, from which `scripts/gen.py` sets where its calls release the GIL.

Run it in a dev environment built from the current crate (the test oracle is needed) when the crate changes (README,
"Upgrading TA-Lib"):

    uv run --no-sync python scripts/costs.py

It writes `scripts/costs.json`: for each function at its defaults, the nanoseconds per bar of the crate's own
computation, through the test oracle's call, which copies nothing and keeps the GIL. That is the slope between 400 and
20,400 bars of the inputs the tests build, each time the best of five repeats over eight different inputs, since a
branchy function (OBV, a candle pattern) timed on one input over and over is timed on what the branch predictor has
learnt. One machine's figures: what matters is how the functions compare, which moves far less between machines than
the times themselves. A figure within a quarter of the committed one is noise, and the committed one is kept, so a
rerun rewrites only the thresholds that moved. A function the oracle does not know yet (a spec ahead of the build) is
skipped, and `gen.py` gives it a default.
"""

import importlib
import json
import sys
import timeit
from pathlib import Path
from typing import Any

import fnquant as fq
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
cases: Any = importlib.import_module("cases")
SHORT, LONG = 400, 20_400
INPUTS = 8  # different inputs per length, each timed in turn
TARGET = 0.02  # seconds per repeat, so a fast call is timed over many calls
NOISE = 1.25  # a figure within this factor of the committed one keeps the committed one


def walk(n: int, seed: int) -> np.ndarray:
    """A positive random walk of `n` bars, the same for every run."""
    return 100 * np.exp(np.cumsum(0.01 * np.random.default_rng((n, seed)).standard_normal(n)))


def seconds(fn: dict[str, Any], n: int) -> float:
    """The crate's time for one call of `fn` at its defaults on `n` bars, over `INPUTS` different inputs."""
    inputs = [cases.inputs_for(fn, walk(n, seed), seed + 1) for seed in range(INPUTS)]  # walk and noise both differ
    params = cases.defaults(fn)
    testkit = fq._native._testkit  # noqa: SLF001  # the oracle, built into dev environments only

    def call() -> None:
        for series in inputs:
            testkit.call(fn["name"], series, params, [], None)

    once = min(timeit.repeat(call, number=1, repeat=3))
    number = max(1, round(TARGET / max(once, 1e-9)))
    return min(timeit.repeat(call, number=number, repeat=5)) / number / INPUTS


def main() -> None:
    """Measure every function and write `scripts/costs.json`."""
    functions = json.loads((ROOT / "scripts" / "spec.json").read_text())["functions"]
    path = ROOT / "scripts" / "costs.json"
    committed = json.loads(path.read_text()) if path.exists() else {}
    costs: dict[str, float] = {}
    for fn in functions:
        try:
            per_bar = max((seconds(fn, LONG) - seconds(fn, SHORT)) / (LONG - SHORT) * 1e9, 0.01)
        except ValueError as error:  # `unknown function`: the build predates the spec
            print(f"skipped {fn['name']}: {error}", file=sys.stderr)
            continue
        old = committed.get(fn["name"])
        if old is not None and 1 / NOISE <= per_bar / old <= NOISE:
            costs[fn["name"]] = old
        else:
            costs[fn["name"]] = float(f"{per_bar:.2g}")  # two figures: the threshold needs no more
    path.write_text(json.dumps(costs, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
