"""Property-based fuzzing of every plain function against the oracle, the same comparison as test_matches_crate."""

import dataclasses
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


# Short runs of candle bars with many patterns in them, end to end, so a pattern's fuzz can draw a run it fires in
# with the drawn parameters and settings. Runs are short because the bars drift: on one long run the candle averages'
# rolling sums cancel catastrophically once prices have fallen by orders of magnitude, and fire on rounding.
RUN = 250
# Bars kept before a fire: more than any drawn lookback (an `avg_period` up to 50, plus the pattern's own bars).
LEAD = 60
CANDLE_BARS = {
    k: np.concatenate(v)
    for k, v in zip(
        ("open", "high", "low", "close"),
        zip(
            *(
                [np.array(b[c][:RUN]) for c in ("open", "high", "low", "close")]
                for b in (probe_candles(seed, RUN, 0.15, PATTERNS + RARE_PATTERNS) for seed in range(200))
            ),
            strict=True,
        ),
        strict=True,
    )
}


def fires(fn: dict[str, Any], params: tuple[Any, ...], settings: dict[str, Any]) -> list[int]:
    """The bars of `CANDLE_BARS` where pattern `fn` fires with these parameters and settings, `LEAD` or more into a run.

    With the defaults if these are refused or it never fires with them.
    """
    f = getattr(fq, fn["py"])
    bars = [CANDLE_BARS[c] for c in ("open", "high", "low", "close")]
    try:
        at = np.flatnonzero(f(*bars, *params, **settings))
    except fq.TALibError:
        at = np.empty(0, dtype=np.int64)
    if not at[at % RUN >= LEAD].size:
        at = np.flatnonzero(f(*bars))
    return [int(bar) for bar in at if bar % RUN >= LEAD]


@st.composite
def inputs(draw: st.DrawFn, fn: dict[str, Any], params: tuple[Any, ...], settings: dict[str, Any]) -> list[np.ndarray]:
    """The function's inputs, of a drawn length 0-300, from a clean, sprinkled (up to three specials) or hostile series.

    A candle pattern's are more often a run of candle bars it fires in with `params` and `settings`. A clean series
    walks from 1000, or near 0 in steps of a hundredth, so functions of [-1, 1] (ACOS) compute too. Hypothesis
    favours a choice's first (simplest) option, so the long, clean one comes first: a hostile first drew all-zero
    series again and again.
    """
    n = draw(weighted((4, st.integers(120, 300)), (1, st.integers(0, 300))))
    # A pattern's: candles 10/18, clean 1/18, sprinkled 3/18, hostile 4/18; any other's: clean 3/4, sprinkled and
    # hostile 1/8 each. Hypothesis draws earlier options more often than their weight, so the later get more.
    if fn["group"] == "Pattern Recognition":
        modes = [*["candles"] * 10, "clean", *["sprinkled"] * 3, *["hostile"] * 4]
    else:
        modes = [*["clean"] * 6, "sprinkled", "hostile"]
    mode = draw(st.sampled_from(modes))
    if mode == "candles":  # from LEAD or more bars before a bar where the pattern fires, to the end of its run
        bar = draw(st.sampled_from(fires(fn, params, settings) or [LEAD]))
        start = bar - draw(st.integers(LEAD, bar % RUN))
        return [CANDLE_BARS[c][start : (bar // RUN + 1) * RUN] for c in columns(fn)]
    if mode == "hostile":
        return inputs_for(fn, np.array(draw(st.lists(hostile, min_size=n, max_size=n)), dtype=np.float64))
    base, scale = draw(st.sampled_from([(1000.0, 1.0), (0.0, 0.01)]))
    x = walk(draw(st.integers(0, 2**32 - 1)), n, base, scale)
    if n and mode == "sprinkled":
        for i in draw(st.lists(st.integers(0, n - 1), max_size=3)):
            x[i] = draw(st.sampled_from(SPECIAL))
    return inputs_for(fn, x)


def setting(default: fq.CandleSetting) -> st.SearchStrategy[fq.CandleSetting]:
    """A candle setting other than `default`, mostly one patterns can still fire at.

    The factor is up to twice the default's (3 in 6), up to 2 (2 in 6), or anything the builder allows; the range
    type and the average period are each the default's half the time, else any.
    """
    huge = st.floats(0, 1e300, allow_nan=False, allow_infinity=False)
    factor = weighted((3, st.floats(0, 2 * default.factor)), (2, st.floats(0, 2)), (1, huge))
    range_type = weighted((1, st.just(default.range_type)), (1, st.sampled_from(fq.RangeType)))
    avg_period = weighted((1, st.just(default.avg_period)), (1, st.integers(0, 50)))
    return st.builds(fq.CandleSetting, range_type, avg_period, factor)


# Each setting is its default half the time, so patterns still fire, and otherwise drawn by `setting`.
candles = st.builds(
    fq.CandleSettings,
    **{
        f.name: weighted((1, st.just(default)), (1, setting(default)))
        for f in dataclasses.fields(fq.CandleSettings)
        for default in [getattr(fq.CandleSettings(), f.name)]
    },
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
    return st.tuples(weighted((7, near), (1, wide)), st.fixed_dictionaries(settings)).flatmap(
        lambda drawn: st.tuples(inputs(fn, *drawn), st.just(drawn[0]), st.just(drawn[1]))
    )


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_fuzz_matches_crate(fn: dict[str, Any]) -> None:
    @given(cases(fn))
    def check(case: tuple[Any, ...]) -> None:
        xs, params, kw = case
        pairs = [(UNSTABLE_IDS[k], v) for k, v in kw.get("unstable", {}).items()]
        numbers = candle_tuple(fn["name"], kw["candles"]) if "candles" in kw else None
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
    # The fuzz is not vacuous: enough examples compare a finite non-zero output. The floor holds random draws too (the
    # nightly's), where CDL3STARSINSOUTH, the lowest, dips to about 0.26.
    assert seen["live"] >= 0.2 * seen["n"], seen
