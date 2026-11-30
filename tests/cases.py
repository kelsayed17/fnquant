"""Datasets and parameter cases every plain function is checked on."""

import dataclasses
import itertools
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
from fnquant._inputs import candle_tuple

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

WALK = 100 + np.cumsum(np.random.default_rng(7).standard_normal(500))


def defaults(fn: dict[str, Any]) -> list[int | float]:
    return [p["default"] for p in fn["params"]]


def lookback(fn: dict[str, Any]) -> int:
    """The function's lookback at its default parameters, from the oracle."""
    return fq._native._testkit.lookback(fn["name"], defaults(fn), [], None)


def columns(fn: dict[str, Any]) -> list[str]:
    """The function's input series in crate order: a price input's columns, else the input itself."""
    return [c for i in fn["inputs"] for c in (i["columns"] or [i["name"]])]


def ohlc(x: NDArray[np.float64], seed: int = 0) -> list[NDArray[np.float64]]:
    """Open, high, low and close derived from `x` (the close): high >= max(open, close), low <= min(open, close).

    NaN and infinite bars stay where `x` has them. Some bars have open == close, so dojis occur. The noise is seeded
    with `x`'s length and `seed`, which `scripts/costs.py` varies.
    """
    rng = np.random.default_rng((len(x), seed) if seed else len(x))
    opened = x * (1 + 0.01 * rng.choice([-1.0, 0.0, 0.0, 1.0], len(x)))
    spread = np.where(np.isfinite(x), np.abs(x) * 0.005 * (1 + rng.random(len(x))), 0.0)
    return [opened, np.maximum(opened, x) + spread, np.minimum(opened, x) - spread, x]


def inputs_for(fn: dict[str, Any], x: NDArray[np.float64], seed: int = 0) -> list[NDArray[np.float64]]:
    """The function's input series built from `x`, all of its length.

    `real` and `real0` are `x`, `real1` is `x` with noise, open/high/low/close are `ohlc(x)`, `volume` is positive and
    NaN or infinite where `x` is, and MAVP's `periods` are whole periods in 2..=30. `seed`, with the length, seeds the
    noise.
    """
    rng = np.random.default_rng((len(x) + 1, seed) if seed else len(x) + 1)
    opened, high, low, close = ohlc(x, seed)
    series = {
        "real": x,
        "real0": x,
        "real1": x * (1 + 0.01 * rng.standard_normal(len(x))),
        "open": opened,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.abs(x) * 1000 * (1 + rng.random(len(x))),
        "periods": rng.integers(2, 31, len(x)).astype(np.float64),
    }
    return [series[c] for c in columns(fn)]


def datasets(fn: dict[str, Any]) -> Iterator[tuple[str, list[NDArray[np.float64]]]]:
    """Named input series of the function, including the edge cases a wrapper can get wrong.

    A function of several series also gets inputs whose leading NaN differ, the most in the last input and then in the
    first: computation starts at the first bar where no input is NaN, which the first input alone does not show.
    """
    for label, x in real_datasets(fn):
        yield label, inputs_for(fn, x)
    if len(columns(fn)) > 1:
        for label, order in (("staggered_nan_last", 1), ("staggered_nan_first", -1)):
            xs = [x.copy() for x in inputs_for(fn, WALK)]  # copies: `real` and `real0` are WALK itself
            for k, x in enumerate(xs[::order]):
                x[: 3 + 4 * k] = np.nan
            yield label, xs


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
    """The defaults, then each parameter at its min, its max and just outside each, or at each of its list values."""
    base = defaults(fn)
    yield base
    for i, p in enumerate(fn["params"]):
        if p["kind"] == "int":
            values = [p["min"], p["max"], p["min"] - 1, p["max"] + 1]
        elif p["kind"] == "real":
            values = [p["min"], p["max"], float(np.nextafter(p["min"], -np.inf)), float(np.nextafter(p["max"], np.inf))]
        else:
            values = [v["value"] for v in p["values"]]
        for value in values:
            yield [*base[:i], value, *base[i + 1 :]]


class SplitMix:
    """dump-spec's probe's generator, `SplitMix64`, so `probe_datasets` are the probe's bars bit for bit."""

    MASK = 2**64 - 1

    def __init__(self, seed: int) -> None:  # noqa: D107
        self.state = seed

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return z ^ (z >> 31)

    def unit(self) -> float:
        return (self.next() >> 11) / float(1 << 53)

    def chance(self, p: float) -> bool:
        return self.unit() < p

    def pick(self, xs: list[float]) -> float:
        return xs[self.next() % len(xs)]


# The probe's rare multi-candle patterns, (open, high, low, close) around 100: abandoned baby, mat hold, three stars
# in the south, rising three methods, upside gap two crows, homing pigeon, three white soldiers.
Bar = tuple[float, float, float, float]
PATTERNS: list[list[Bar]] = [
    [(100.0, 104.2, 99.8, 104.0), (105.5, 105.8, 105.0, 105.65), (103.5, 103.8, 100.3, 100.5)],
    [
        (100.0, 104.2, 99.8, 104.0),
        (106.5, 106.7, 104.4, 104.6),
        (105.5, 105.6, 103.8, 103.9),
        (104.5, 104.6, 103.4, 103.5),
        (103.7, 107.7, 103.6, 107.5),
    ],
    [(104.0, 104.2, 95.5, 100.0), (102.0, 102.2, 99.2, 99.5), (100.5, 100.55, 99.65, 99.7)],
    [
        (100.0, 104.2, 99.8, 104.0),
        (103.5, 103.7, 102.8, 103.0),
        (103.0, 103.2, 102.2, 102.4),
        (102.5, 102.6, 101.6, 101.8),
        (102.0, 106.2, 101.9, 106.0),
    ],
    [(100.0, 104.2, 99.8, 104.0), (106.5, 106.7, 104.9, 105.0), (107.0, 107.1, 104.4, 104.5)],
    [(104.0, 104.2, 99.8, 100.0), (102.5, 102.7, 101.3, 101.5)],
    [(100.0, 102.05, 99.9, 102.0), (101.2, 104.05, 101.1, 104.0), (104.5, 106.05, 104.4, 106.0)],
]


def probe_candles(
    seed: int, n: int, rate: float = 0.03, patterns: list[list[Bar]] = PATTERNS
) -> dict[str, list[float]]:
    """The probe's `candles`: discrete gaps, bodies and shadows, ties to the bar before, at `rate` one of `patterns`.

    The defaults are the probe's; the fuzz draws more patterns.
    """
    r = SplitMix(seed)
    bars = [(100.0, 100.0, 100.0, 100.0)]
    while len(bars) < n:
        po, ph, pl, pc = bars[-1]
        if r.chance(rate):
            pattern = patterns[r.next() % len(patterns)]
            scale = r.pick([0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0])
            mirror = r.chance(0.5)

            def at(x: float, pc: float = pc, scale: float = scale) -> float:
                return pc * (1.0 + scale * (x - 100.0) / 100.0)

            for o, h, lo, c in pattern:
                bars.append(
                    (at(200.0 - o), at(200.0 - lo), at(200.0 - h), at(200.0 - c))
                    if mirror
                    else (at(o), at(h), at(lo), at(c))
                )
            continue
        k = r.next() % 7
        if k in {0, 1}:
            o = pc
        elif k == 2:
            o = po
        elif k == 3:
            o = ph * (1.0 + r.pick([0.002, 0.02]))
        elif k == 4:
            o = pl * (1.0 - r.pick([0.002, 0.02]))
        else:
            o = pc * (1.0 + r.pick([-0.003, 0.003]))
        sign = 1.0 if r.chance(0.5) else -1.0
        c = o * (1.0 + sign * r.pick([0.0, 0.001, 0.004, 0.01, 0.025, 0.05]))
        if r.chance(0.15):
            c = r.pick([po, ph, pl, pc]) * (1.0 + r.pick([0.0, 0.0002, -0.0002, 0.001, -0.001]))
        shadows = [0.0, 0.0, 0.0005, 0.004, 0.015, 0.04]
        bars.append((o, max(o, c) * (1.0 + r.pick(shadows)), min(o, c) * (1.0 - r.pick(shadows)), c))
    volume = [1000.0 + 9000.0 * r.unit() for _ in bars]
    periods = [2.0 + r.next() % 29 for _ in bars]
    opened, high, low, close = (list(column) for column in zip(*bars, strict=True))
    return {"open": opened, "high": high, "low": low, "close": close, "volume": volume, "periods": periods}


def probe_series(seed: int, wick: float, flats: float, step: Any) -> dict[str, list[float]]:  # noqa: ANN401
    """The probe's `series`: 400 bars from `step(rng, previous close) -> (open, close)`, shadows up to `wick`."""
    r = SplitMix(seed)
    b: dict[str, list[float]] = {k: [] for k in ("open", "high", "low", "close", "volume", "periods")}
    prev, vol = 100.0, 5000.0
    for _ in range(400):
        o, c = step(r, prev)
        top, bottom = max(o, c), min(o, c)
        high = top if r.chance(flats) else top * (1.0 + wick * r.unit())
        low = bottom if r.chance(flats) else bottom * (1.0 - wick * r.unit())
        if not r.chance(flats):
            vol = 1000.0 + 9000.0 * r.unit()
        for k, v in zip(b, (o, high, low, c, vol, 2.0 + r.next() % 29), strict=True):
            b[k].append(v)
        prev = c
    return b


def _walk(r: SplitMix, prev: float) -> tuple[float, float]:
    o = prev * (1.0 + 0.004 * (r.unit() - 0.5))
    return o, o * (1.0 + 0.03 * (r.unit() - 0.5))


def _grid(x: float) -> float:
    # Rust rounds halves away from zero and Python to even; no probe value lands on an exact half, so they agree.
    return round(x * 4.0) / 4.0


def _flat(r: SplitMix, prev: float) -> tuple[float, float]:
    if r.chance(0.15):
        return prev, prev
    o = prev if r.chance(0.5) else _grid(prev * (1.0 + 0.01 * (r.unit() - 0.5)))
    c = o if r.chance(0.2) else _grid(o * (1.0 + 0.03 * (r.unit() - 0.5)))
    return o, c


def _swing(r: SplitMix, prev: float) -> tuple[float, float]:
    gap = 0.15 * (r.unit() - 0.5) if r.chance(0.2) else 0.0
    o = prev * (1.0 + gap)
    jump = 0.6 * (r.unit() - 0.5) if r.chance(0.05) else 0.0
    c = o * (1.0 + 0.2 * (r.unit() - 0.5) + jump)
    return o, max(c, 1.0)


def probe_datasets() -> list[dict[str, NDArray[np.float64]]]:
    """dump-spec's probe datasets, which found every function's `reads`: a walk, flats and ties, swings, candles."""
    built = [
        probe_series(1, 0.01, 0.0, _walk),
        probe_series(2, 0.01, 0.3, _flat),
        probe_series(3, 0.08, 0.05, _swing),
        probe_candles(4, 10_000),
    ]
    # The probe's real inputs take close then open.
    return [
        {k: np.array(v) for k, v in b.items()}
        | {"real": np.array(b["close"]), "real0": np.array(b["close"]), "real1": np.array(b["open"])}
        for b in built
    ]


# Patterns no probe dataset forms, as (open, high, low, close) around 100, so their settings show in more than the
# lookback: three black crows, a breakaway, a concealing baby swallow.
RARE_PATTERNS: list[list[Bar]] = [
    [(99.0, 103.0, 98.5, 102.5), (102.4, 102.5, 101.0, 101.0), (101.8, 101.9, 99.5, 99.5), (100.5, 100.6, 98.0, 98.0)],
    [
        (110.0, 110.2, 104.8, 105.0),
        (104.0, 104.2, 102.8, 103.0),
        (102.5, 103.0, 101.8, 102.0),
        (101.5, 102.0, 100.8, 101.0),
        (101.2, 104.6, 101.1, 104.5),
    ],
    [
        (110.0, 110.0, 107.0, 107.0),
        (106.8, 106.8, 104.0, 104.0),
        (103.5, 104.5, 102.9, 103.0),
        (105.0, 105.1, 101.9, 102.0),
    ],
]


def rare_patterns() -> dict[str, NDArray[np.float64]]:
    """Each of `RARE_PATTERNS` after 20 ordinary bars (bodies and shadows near 1), then 20 more."""
    rng = np.random.default_rng(5)
    bars: list[tuple[float, ...]] = []
    for pattern in [*RARE_PATTERNS, []]:
        for _ in range(20):
            o = 100 + rng.uniform(-1, 1)
            c = o + rng.uniform(-1, 1)
            bars.append((o, max(o, c) + rng.uniform(0.2, 1), min(o, c) - rng.uniform(0.2, 1), c))
        bars += pattern
    opened, high, low, close = (np.array(column) for column in zip(*bars, strict=True))
    return {"open": opened, "high": high, "low": low, "close": close, "volume": np.full(len(bars), 5000.0)}


# Where a setting's effect is looked for: the probe's data, then the rare patterns (price inputs only).
SETTING_DATASETS = [*probe_datasets(), rare_patterns()]
# The probe's passes look for a setting's effect also with each integer parameter at this value (or its max).
LARGE = 200


def setting_params(fn: dict[str, Any]) -> Iterator[list[int | float]]:
    """The parameters a setting's effect is looked for at, as the probe's passes.

    The defaults, each list value with the others at their defaults, then each integer parameter at `LARGE` (or its
    max).
    """
    base = defaults(fn)
    yield base
    for i, p in enumerate(fn["params"]):
        if p["kind"] == "int_list":
            values = [v["value"] for v in p["values"]]
        elif p["kind"] == "int" and min(p["max"], LARGE) != p["default"]:
            values = [min(p["max"], LARGE)]
        else:
            continue
        for value in values:
            yield [*base[:i], value, *base[i + 1 :]]


def setting_inputs(fn: dict[str, Any]) -> Iterator[list[NDArray[np.float64]]]:
    """The inputs a setting's effect is looked for on: WALK's, then `SETTING_DATASETS`'."""
    yield inputs_for(fn, WALK)
    for data in SETTING_DATASETS:
        if set(columns(fn)) <= set(data):
            yield [data[c] for c in columns(fn)]


def changed(fn: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """Keywords that change one setting the function reads (`name`), or every one.

    An unstable period goes to 20; a candle setting to the next range type, `avg_period` 3 and 1.7 times its factor
    (the probe's variant).
    """
    reads = fn["reads"]
    kw: dict[str, Any] = {}
    unstable = {u: 20 for u in reads["unstable"] if name in {None, u}}
    if unstable:
        kw["unstable"] = unstable
    candles = {
        c: fq.CandleSetting(fq.RangeType((s.range_type + 1) % 3), 3, s.factor * 1.7)
        for c in reads["candles"]
        if name in {None, c}
        for s in [getattr(fq.CandleSettings(), c)]
    }
    if candles:
        kw["candles"] = dataclasses.replace(fq.CandleSettings(), **candles)
    return kw


def packed(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x` as the float64 field of a packed record array: a byte stride of 12, no whole number of floats."""
    records = np.zeros(len(x), dtype=[("t", "<i4"), ("value", "<f8")])
    records["value"] = x
    return records["value"]


def unaligned(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x` in a contiguous float64 array that starts one byte past an aligned address."""
    view = np.zeros(len(x) * 8 + 1, dtype=np.uint8)[1:].view(np.float64)
    view[:] = x
    return view


def backwards(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x` read backwards from a reversed copy: the same values, at a stride of -8 bytes."""
    return x[::-1].copy()[::-1]


def strided(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x` as every other element of a longer array: the same values, at a stride of 16 bytes."""
    return np.repeat(x, 2)[::2]


def backwards_column(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x` as the column of a newest-first table read backwards: the same values, at a stride of -24 bytes."""
    table = np.zeros((len(x), 3))
    table[::-1, 1] = x
    return table[::-1, 1]


# Layouts that hold the same values as their argument, each read by its own path: numpy's copy first, or a strided read.
LAYOUTS = (packed, unaligned, backwards, strided, backwards_column)


def arrays(out: Any) -> list[Any]:  # noqa: ANN401
    """A call's outputs in crate order: a several-output function returns a NamedTuple."""
    return list(out) if isinstance(out, tuple) else [out]


def oracle_lookback(fn: dict[str, Any], params: list[int | float], settings: dict[str, Any]) -> int:
    """The function's lookback at `params` and the plain function's settings keywords, from the oracle."""
    pairs = [(fq.UnstableId[u].value, period) for u, period in settings.get("unstable", {}).items()]
    return fq._native._testkit.lookback(fn["name"], params, pairs, candle_tuple(fn["name"], settings.get("candles")))


def lookback_edges(
    fn: dict[str, Any], params: list[int | float], settings: dict[str, Any]
) -> Iterator[list[NDArray[np.float64]]]:
    """Inputs where a setting that moves only the lookback shows.

    A pattern's integer output is 0 either way until it fires, so each input is cut to start `lookback` bars before a
    bar where the side with the shorter lookback fires: that bar is computed on that side only.
    """
    sides = [{}, settings]
    try:
        lookbacks = [oracle_lookback(fn, params, side) for side in sides]
    except fq.TALibError:
        return  # refused parameters, skipped as in `moving_case`
    if lookbacks[0] == lookbacks[1]:
        return
    short = int(np.argmin(lookbacks))
    f = getattr(fq, fn["py"])
    for xs in setting_inputs(fn):
        fired = np.flatnonzero(np.any([o != 0 for o in arrays(f(*xs, *params, **sides[short]))], axis=0))
        for bar in fired[fired >= max(lookbacks)][:5]:
            yield [x[bar - lookbacks[short] :] for x in xs]


def moving_case(
    fn: dict[str, Any], settings: dict[str, Any]
) -> tuple[list[int | float], list[NDArray[np.float64]]] | None:
    """The first parameters and inputs at which the plain function's outputs with `settings` differ from without."""
    f = getattr(fq, fn["py"])
    for params in setting_params(fn):
        for xs in itertools.chain(setting_inputs(fn), lookback_edges(fn, params, settings)):
            try:
                default = arrays(f(*xs, *params))
            except fq.TALibError:
                continue  # a large value refused against another parameter's default (MAVP's minperiod)
            moved = arrays(f(*xs, *params, **settings))
            if any(not np.array_equal(m, d, equal_nan=True) for m, d in zip(moved, default, strict=True)):
                return params, xs
    return None
