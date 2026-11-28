"""Property-based fuzzing of every plain function against the oracle, the same comparison as test_matches_crate."""

import dataclasses
from typing import Any

import fnquant as fq
import numpy as np
import pytest
from cases import inputs_for
from fnquant._inputs import candle_tuple
from hypothesis import given
from hypothesis import strategies as st
from support import SPEC, assert_same_bits, expected
from test_functions import SLICE, arrays, call

UNSTABLE_IDS = {u["name"]: u["id"] for u in SPEC["unstable_ids"]}
SPECIAL = [0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, -5e-324, 1.0, 100.0]
TIES = st.sampled_from([99.0, 100.0, 101.0])
# Hostile: finite values up to 1e300, specials, and a small pool so ties occur.
hostile = st.one_of(st.floats(-1e300, 1e300), st.sampled_from(SPECIAL), TIES)
# Moderate: a random walk of steps (some flat, so ties occur) from a high base, so values are computed.
step = st.one_of(st.floats(0.5, 3), st.floats(-3, -0.5), st.just(0.0))


def weighted(*options: tuple[int, st.SearchStrategy[Any]]) -> st.SearchStrategy[Any]:
    """One of the strategies, each as often as its weight says (one_of drops repeated strategies)."""
    return st.sampled_from([s for w, s in options for _ in range(w)]).flatmap(lambda s: s)


@st.composite
def series(draw: st.DrawFn) -> np.ndarray:
    """A series of a drawn length 0-300: hostile, moderate with up to three specials, or clean."""
    n = draw(weighted((1, st.integers(0, 300)), (4, st.integers(120, 300))))
    mode = draw(st.sampled_from(["hostile", "sprinkled", *["clean"] * 6]))
    if mode == "hostile":
        return np.array(draw(st.lists(hostile, min_size=n, max_size=n)), dtype=np.float64)
    x = 1000 + np.cumsum(np.array(draw(st.lists(step, min_size=n, max_size=n)), dtype=np.float64))
    if n and mode == "sprinkled":
        for i in draw(st.lists(st.integers(0, n - 1), max_size=3)):
            x[i] = draw(st.sampled_from(SPECIAL))
    return x


setting = st.builds(
    fq.CandleSetting,
    st.sampled_from(fq.RangeType),
    st.integers(0, 50),
    st.one_of(st.floats(0, 2), st.floats(0, 1e300, allow_nan=False, allow_infinity=False)),
)
candles = st.builds(fq.CandleSettings, **{f.name: setting for f in dataclasses.fields(fq.CandleSettings)})


def param(p: dict[str, Any], *, wide: bool) -> st.SearchStrategy[Any]:
    """A parameter's values: near its minimum (so the lookback fits the series), or `wide`, from below min to max."""
    if p["kind"] == "int":
        if wide:
            return weighted(
                (1, st.integers(p["min"] - 2, p["min"] - 1)), (1, st.integers(p["min"] - 2, min(p["max"], 400)))
            )
        # Seeded randoms, not integers(): they spread evenly instead of piling up on the minimum (fast == slow: all 0).
        return st.randoms(use_true_random=False).map(lambda r: r.randint(p["min"], p["min"] + 10))
    if p["kind"] == "real":
        return st.floats(p["min"] - 1, min(p["max"], 400) + 1, allow_nan=False)
    return st.sampled_from([v["value"] for v in p["values"]])


def _live(w: np.ndarray) -> bool:
    return bool((np.isfinite(w) & (w != 0)).any())


def cases(fn: dict[str, Any]) -> st.SearchStrategy[tuple[Any, ...]]:
    """(series, params, settings) for one function: its parameters and the settings it reads."""
    reads = fn["reads"]
    settings = {}
    if reads["unstable"]:
        settings["unstable"] = st.fixed_dictionaries(
            {}, optional={n: weighted((1, st.integers(0, 50)), (3, st.integers(0, 10))) for n in reads["unstable"]}
        )
    if reads["candles"]:
        settings["candles"] = candles
    # Mostly near-minimum parameters; one call in eight draws every parameter wide, so refusals occur.
    near, wide = (st.tuples(*(param(p, wide=w) for p in fn["params"])) for w in (False, True))
    return st.tuples(series(), weighted((7, near), (1, wide)), st.fixed_dictionaries(settings))


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_fuzz_matches_crate(fn: dict[str, Any]) -> None:
    @given(cases(fn))
    def check(case: tuple[Any, ...]) -> None:
        x, params, kw = case
        xs = inputs_for(fn, x)
        pairs = [(UNSTABLE_IDS[k], v) for k, v in kw.get("unstable", {}).items()]
        numbers = candle_tuple(kw["candles"]) if "candles" in kw else None
        seen["n"] += 1
        try:
            want = expected(fn["name"], xs, list(params), pairs, numbers)
        except fq.TALibError as error:
            refused = error.code
        else:
            seen["live"] += any(_live(w) for w in want)
            got = arrays(call(fn, xs, list(params), **kw))
            assert len(got) == len(want)
            for g, w in zip(got, want, strict=True):
                assert_same_bits(g, w)
            return
        with pytest.raises(fq.TALibError) as caught:
            call(fn, xs, list(params), **kw)
        assert (caught.value.function, caught.value.code) == (fn["name"], refused)

    seen = {"n": 0, "live": 0}
    check()
    # The fuzz is not vacuous: enough examples compare a finite non-zero output.
    assert seen["live"] >= 0.3 * seen["n"], seen
