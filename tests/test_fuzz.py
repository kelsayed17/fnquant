"""Property-based fuzzing of every plain function against the oracle, the same comparison as test_matches_crate."""

import dataclasses
import functools
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pytest
from cases import PATTERNS, RARE_PATTERNS, arrays, columns, inputs_for, probe_candles
from fnquant._inputs import candle_tuple
from hypothesis import given
from hypothesis import strategies as st
from support import SPEC, assert_same_bits, expected
from test_functions import ALL, call

if TYPE_CHECKING:
    from random import Random

UNSTABLE_IDS = {u["name"]: u["id"] for u in SPEC["unstable_ids"]}
SPECIAL = [0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, -5e-324, 1.0, 100.0]
TIES = st.sampled_from([99.0, 100.0, 101.0])
# Hostile: finite values up to 1e300, specials, and a small pool so ties occur.
hostile = st.one_of(st.floats(-1e300, 1e300), st.sampled_from(SPECIAL), TIES)


def weighted(*options: tuple[int, st.SearchStrategy[Any]]) -> st.SearchStrategy[Any]:
    """One of the strategies, each as often as its weight says (one_of drops repeated strategies)."""
    return st.sampled_from([s for w, s in options for _ in range(w)]).flatmap(lambda s: s)


def walk(seed: int, n: int, base: float, scale: float) -> np.ndarray:
    """`base` plus a random walk of steps 0.5-3 up or down, or flat (so ties occur), times `scale`.

    Drawn from a seed rather than step by step: Hypothesis draws hundreds of floats slowly, and the bits compared
    are the same either way.
    """
    rng = np.random.default_rng(seed)
    steps = rng.uniform(0.5, 3, n) * rng.choice([1.0, -1.0, 0.0], n)
    return base + scale * np.cumsum(steps)


# Short runs of candle bars with many patterns in them, and where in them each pattern fires (default settings), so
# a pattern's fuzz can draw runs it fires in. Runs are short because the bars drift: on a long run the candle averages'
# rolling sums cancel catastrophically once prices have fallen by orders of magnitude, and fire on rounding.
CANDLE_RUNS = [
    {k: np.array(v[:250]) for k, v in probe_candles(seed, 250, 0.15, PATTERNS + RARE_PATTERNS).items()}
    for seed in range(200)
]


@functools.cache
def fires(fn: str) -> list[tuple[int, int]]:
    """(run, bar) for every bar where pattern `fn` fires, at least 30 bars into its run."""
    found: list[tuple[int, int]] = []
    for k, run in enumerate(CANDLE_RUNS):
        out = getattr(fq, fn)(*(run[c] for c in ("open", "high", "low", "close")))
        found += [(k, int(bar)) for bar in np.flatnonzero(out) if bar >= 30]
    return found


@st.composite
def inputs(draw: st.DrawFn, fn: dict[str, Any]) -> list[np.ndarray]:
    """The function's inputs, of a drawn length 0-300, from a clean, sprinkled (up to three specials) or hostile series.

    A candle pattern's are more often a run of candle bars it fires in. A clean series walks from 1000, or near 0 in
    steps of a hundredth, so functions of [-1, 1] (ACOS) compute too. Hypothesis favours a choice's first (simplest)
    option, so the long, clean one comes first: a hostile first drew all-zero series again and again.
    """
    n = draw(weighted((4, st.integers(120, 300)), (1, st.integers(0, 300))))
    patterns = ["candles"] * 16 if fn["group"] == "Pattern Recognition" else []
    mode = draw(st.sampled_from([*patterns, *["clean"] * 6, "sprinkled", "hostile"]))
    if mode == "candles":  # a run from up to 30 bars before a bar where the pattern fires, to its end
        run, bar = draw(st.sampled_from(fires(fn["py"]) or [(0, 30)]))
        cut = draw(st.integers(0, bar - 30))
        return [CANDLE_RUNS[run][c][cut:] for c in columns(fn)]
    if mode == "hostile":
        return inputs_for(fn, np.array(draw(st.lists(hostile, min_size=n, max_size=n)), dtype=np.float64))
    base, scale = draw(st.sampled_from([(1000.0, 1.0), (0.0, 0.01)]))
    x = walk(draw(st.integers(0, 2**32 - 1)), n, base, scale)
    if n and mode == "sprinkled":
        for i in draw(st.lists(st.integers(0, n - 1), max_size=3)):
            x[i] = draw(st.sampled_from(SPECIAL))
    return inputs_for(fn, x)


setting = st.builds(
    fq.CandleSetting,
    st.sampled_from(fq.RangeType),
    st.integers(0, 50),
    st.one_of(st.floats(0, 2), st.floats(0, 1e300, allow_nan=False, allow_infinity=False)),
)
# Each setting is mostly its default, so patterns still fire; the rest anywhere the builder allows.
candles = st.builds(
    fq.CandleSettings,
    **{f.name: weighted((7, st.just(f.default)), (1, setting)) for f in dataclasses.fields(fq.CandleSettings)},
)


def param(p: dict[str, Any], *, wide: bool, rnd: Random) -> st.SearchStrategy[Any]:
    """A parameter's values: near its minimum (so the lookback fits the series), or `wide`, from below min to max."""
    if p["kind"] == "int":
        if wide:
            return weighted(
                (1, st.integers(p["min"] - 2, p["min"] - 1)), (1, st.integers(p["min"] - 2, min(p["max"], 400)))
            )
        # From one seeded random for all of a call's: integers() piles up on the minimum, and a random each draws the
        # same numbers, so fast == slow and the output is all 0.
        return st.just(rnd.randint(p["min"], p["min"] + 10))
    if p["kind"] == "real":
        low, high, d = p["min"], p["max"], p["default"]
        if wide:  # below the minimum, NaN, or anywhere allowed
            below = st.floats(low - abs(low) - 1, low, exclude_max=True)
            return weighted((1, below), (1, st.just(float("nan"))), (2, st.floats(low, high)))
        return st.floats(max(low, d - abs(d) / 2 - 0.01), min(high, d + abs(d) / 2 + 0.01))
    return st.sampled_from([v["value"] for v in p["values"]])


def _live(w: np.ndarray) -> bool:
    return bool((np.isfinite(w) & (w != 0)).any())


def cases(fn: dict[str, Any]) -> st.SearchStrategy[tuple[Any, ...]]:
    """(inputs, params, settings) for one function: its parameters and the settings it reads."""
    reads = fn["reads"]
    settings = {}
    if reads["unstable"]:
        settings["unstable"] = st.fixed_dictionaries(
            {}, optional={n: weighted((1, st.integers(0, 50)), (3, st.integers(0, 10))) for n in reads["unstable"]}
        )
    if reads["candles"]:
        settings["candles"] = candles

    # Mostly near-minimum parameters; one call in eight draws every parameter wide, so refusals occur.
    def params(rnd: Random, *, wide: bool) -> st.SearchStrategy[tuple[Any, ...]]:
        return st.tuples(*(param(p, wide=wide, rnd=rnd) for p in fn["params"]))

    seeded = st.randoms(use_true_random=False)
    near, wide = (seeded.flatmap(lambda rnd, w=w: params(rnd, wide=w)) for w in (False, True))
    return st.tuples(inputs(fn), weighted((7, near), (1, wide)), st.fixed_dictionaries(settings))


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_fuzz_matches_crate(fn: dict[str, Any]) -> None:
    @given(cases(fn))
    def check(case: tuple[Any, ...]) -> None:
        xs, params, kw = case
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
