"""Datasets and parameter cases every plain function is checked on."""

from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

WALK = 100 + np.cumsum(np.random.default_rng(7).standard_normal(500))


def defaults(fn: dict[str, Any]) -> list[int | float]:
    return [p["default"] for p in fn["params"]]


def lookback(fn: dict[str, Any]) -> int:
    """The function's lookback at its default parameters, from the oracle."""
    begin, _ = fq._native._testkit.call(fn["name"], [WALK] * n_series(fn), defaults(fn), [], None)
    return begin


def n_series(fn: dict[str, Any]) -> int:
    return sum(len(i["columns"] or [i["name"]]) for i in fn["inputs"])


def ohlc(x: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    """Open, high, low and close derived from `x` (the close): high >= max(open, close), low <= min(open, close).

    NaN and infinite bars stay where `x` has them. Some bars have open == close, so dojis occur.
    """
    rng = np.random.default_rng(len(x))
    opened = x * (1 + 0.01 * rng.choice([-1.0, 0.0, 0.0, 1.0], len(x)))
    spread = np.where(np.isfinite(x), np.abs(x) * 0.005 * (1 + rng.random(len(x))), 0.0)
    return [opened, np.maximum(opened, x) + spread, np.minimum(opened, x) - spread, x]


def inputs_for(fn: dict[str, Any], x: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    """The function's input series built from `x`: `x` itself for real inputs, `ohlc(x)` for open/high/low/close."""
    if n_series(fn) == 1:
        return [x]
    assert [c for i in fn["inputs"] for c in i["columns"]] == ["open", "high", "low", "close"]
    return ohlc(x)


def datasets(fn: dict[str, Any]) -> Iterator[tuple[str, list[NDArray[np.float64]]]]:
    """Named input series of the function, including the edge cases a wrapper can get wrong."""
    for label, x in real_datasets(fn):
        yield label, inputs_for(fn, x)


def real_datasets(fn: dict[str, Any]) -> Iterator[tuple[str, NDArray[np.float64]]]:
    """Named float64 series, including the edge cases a wrapper can get wrong."""
    rng = np.random.default_rng(11)
    yield "walk", WALK
    lead = WALK.copy()
    lead[:5] = np.nan
    yield "leading_nan", lead
    interior = WALK.copy()
    interior[100] = np.nan
    yield "interior_nan", interior
    inf = WALK.copy()
    inf[50] = np.inf
    inf[51] = -np.inf
    yield "inf", inf
    yield "signed_zeros", np.tile([0.0, -0.0], 100)
    yield "flat", np.full(200, 42.0)
    yield "big", 1e8 + np.cumsum(rng.choice([-1e-3, 1e-3], 500))
    yield "tiny", 1e-300 * (1 + rng.random(500))
    yield "empty", np.empty(0)
    yield "one", WALK[:1]
    n = lookback(fn)
    yield "lookback", WALK[:n]
    yield "lookback_plus_1", WALK[: n + 1]


def param_cases(fn: dict[str, Any]) -> Iterator[list[int | float]]:
    """The defaults, then each int parameter at min, max, min-1 and max+1, then each value of each list parameter."""
    base = defaults(fn)
    yield base
    for i, p in enumerate(fn["params"]):
        if p["kind"] == "int":
            values = [p["min"], p["max"], p["min"] - 1, p["max"] + 1]
        elif p["kind"] in {"int_list", "real_list"}:
            values = [v["value"] for v in p["values"]]
        else:
            continue
        for value in values:
            yield [*base[:i], value, *base[i + 1 :]]
