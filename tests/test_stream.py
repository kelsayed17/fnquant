"""The streams against the crate's own stream types driven by `_testkit.replay`, bit for bit, plus their edges."""

import copy
import itertools
import pickle
import struct
import sys
import threading
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pytest
from cases import (
    LAYOUTS,
    WALK,
    changed,
    columns,
    datasets,
    defaults,
    inputs_for,
    lookback,
    moving_case,
    oracle_lookback,
    param_cases,
)
from fnquant._inputs import candle_tuple
from support import FUNCS, SPEC, expected, replayed, result_name

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray

ALL = list(FUNCS.values())
RUST_FLOAT = {"nan": "NaN", "inf": "inf", "-inf": "-inf"}
UNSTABLE_IDS = {u["name"]: u["id"] for u in SPEC["unstable_ids"]}
# Factor 5.0 moves CDLDOJI on WALK's bars (as in test_graph).
CANDLES = fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.HIGH_LOW, 10, 5.0))


def bars_for(fn: dict[str, Any]) -> list[tuple[float, ...]]:
    """100 update bars continuing WALK, with NaN, +inf and -inf in every input, and NaN in the first input alone."""
    tail = WALK[400:].copy()
    tail[[10, 20, 30]] = [np.nan, np.inf, -np.inf]
    columns = inputs_for(fn, tail)
    columns[0][40] = np.nan
    return list(zip(*(c.tolist() for c in columns), strict=True))


def open_stream(
    stream: ModuleType, fn: dict[str, Any], history: list[Any], params: list[Any], **settings: object
) -> Any:  # noqa: ANN401
    return getattr(stream, fn["py"])(*history, *params, **settings)


def raw(fn: dict[str, Any], out: Any) -> Any:  # noqa: ANN401
    """A stream output as the crate gives it: several outputs are a NamedTuple of the spec's names, in crate order."""
    names = [o["name"] for o in fn["outputs"]]
    if len(names) == 1:
        assert not isinstance(out, tuple)
        return out
    assert type(out).__name__ == result_name(fn)
    assert out._fields == tuple(names)
    return tuple(out)


def attempt(method: Any, fn: dict[str, Any], bar: tuple[float, ...]) -> Any:  # noqa: ANN401
    """`method(*bar)`'s output, or the name of the code it was refused with."""
    try:
        out = method(*bar)
    except fq.TALibError as error:
        if error.function != fn["name"]:
            raise
        return error.code
    return raw(fn, out)


def drive(s: Any, fn: dict[str, Any], bars: list[tuple[float, ...]]) -> list[tuple[Any, Any, Any, tuple[int, int]]]:  # noqa: ANN401
    """Per bar, as the replay records it: `(update, peek, value, out_range)`, the peek taken before the update."""
    steps = []
    for bar in bars:
        peeked = attempt(s.peek, fn, bar)
        updated = attempt(s.update, fn, bar)
        steps.append((updated, peeked, raw(fn, s.value), tuple(s.out_range)))
    return steps


def bits(x: Any) -> Any:  # noqa: ANN401
    """`x` with every float as its bytes, so equality is bit for bit (NaN equals NaN, -0.0 is not 0.0)."""
    if isinstance(x, tuple | list):
        return type(x)(bits(v) for v in x)
    return struct.pack("<d", x) if isinstance(x, float) else x


def shifted(fn: dict[str, Any], value: Any, by: int) -> Any:  # noqa: ANN401
    """A raw output with its index outputs moved `by` bars."""
    if value is None or isinstance(value, str):
        return value
    values = value if isinstance(value, tuple) else (value,)
    moved = tuple(v + by if o["index"] else v for v, o in zip(values, fn["outputs"], strict=True))
    return moved if isinstance(value, tuple) else moved[0]


def without_leading_nan(xs: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
    clean = ~np.isnan(np.stack(xs)).any(axis=0)
    begin = int(clean.argmax()) if clean.any() else len(clean)
    return [x[begin:] for x in xs]


def settings_cases(fn: dict[str, Any]) -> list[tuple[dict[str, Any], list[tuple[int, int]], tuple[float, ...] | None]]:
    """No settings, then each setting the function reads at a non-default value: Python's form and the replay's."""
    cases: list[tuple[dict[str, Any], list[tuple[int, int]], tuple[float, ...] | None]] = [({}, [], None)]
    if fn["reads"]["unstable"]:
        unstable = dict.fromkeys(fn["reads"]["unstable"], 20)
        cases.append(({"unstable": unstable}, [(UNSTABLE_IDS[k], 20) for k in unstable], None))
    if fn["reads"]["candles"]:
        cases.append(({"candles": CANDLES}, [], candle_tuple("CDLDOJI", CANDLES)))
    return cases


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_matches_replay(stream: ModuleType, fn: dict[str, Any]) -> None:
    bars = bars_for(fn)
    cases = [(label, xs, params, {}, [], None) for label, xs in datasets(fn) for params in param_cases(fn)]
    cases += [("settings", inputs_for(fn, WALK), defaults(fn), *case) for case in settings_cases(fn)[1:]]
    for label, xs, params, settings, unstable, candles in cases:
        history = [x[:300] for x in without_leading_nan(xs)]
        try:
            want = replayed(fn["name"], history, params, bars, unstable, candles)
        except fq.TALibError as error:
            refused = error.code
        else:
            got = drive(open_stream(stream, fn, history, params, **settings), fn, bars)
            assert bits(got) == bits(want), (label, params, settings)
            continue
        with pytest.raises(fq.TALibError) as caught:
            open_stream(stream, fn, history, params, **settings)
        assert (caught.value.function, caught.value.code) == (fn["name"], refused), (label, params)


def trajectory(
    stream: ModuleType, fn: dict[str, Any], xs: list[Any], params: list[Any], h: int, **settings: object
) -> Any:  # noqa: ANN401
    """The stream opened on the first `h` bars of `xs` and fed the rest: its value and range, then each step."""
    try:
        s = open_stream(stream, fn, [x[:h] for x in xs], params, **settings)
    except fq.TALibError as error:
        return error.code
    return [
        (raw(fn, s.value), tuple(s.out_range)),
        *drive(s, fn, list(zip(*(x[h:].tolist() for x in xs), strict=True))),
    ]


SETTINGS_FNS = [fn for fn in ALL if fn["reads"]["unstable"] or fn["reads"]["candles"]]


@pytest.mark.parametrize("fn", SETTINGS_FNS, ids=lambda f: f["name"])
def test_settings_move_the_stream(stream: ModuleType, fn: dict[str, Any]) -> None:
    """Every setting the function reads, changed, changes the stream, so dropping one on its way would show.

    The plain function's moving case gives the data; the stream opens on it as soon as either side can.
    """
    settings = changed(fn)
    case = moving_case(fn, settings)
    assert case is not None
    params, xs = case
    h = max(oracle_lookback(fn, params, side) for side in ({}, settings)) + 1
    plain = trajectory(stream, fn, xs, params, h)
    assert bits(trajectory(stream, fn, xs, params, h, **settings)) != bits(plain)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_history_boundary(stream: ModuleType, fn: dict[str, Any]) -> None:
    """At every parameter case the crate opens on lookback + 1 bars and refuses lookback, and the stream agrees.

    The replay oracle's pre-filter is bypassed: the raw crate decides both.
    """
    rng = np.random.default_rng(3)
    for params in param_cases(fn):
        try:
            n = fq._native._testkit.lookback(fn["name"], params, [], None)
        except fq.TALibError:
            continue  # refused parameters: test_matches_replay checks the stream refuses them too
        x = 100 + np.cumsum(rng.standard_normal(n + 1))
        history, bars = inputs_for(fn, x), bars_for(fn)
        want = fq._native._testkit.replay(fn["name"], history, params, [], None, bars)
        assert bits(drive(open_stream(stream, fn, history, params), fn, bars)) == bits(want), params
        with pytest.raises(fq.TALibError):
            fq._native._testkit.replay(fn["name"], [h[:n] for h in history], params, [], None, bars)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_refusal_names_the_input(stream: ModuleType, fn: dict[str, Any]) -> None:
    """A non-finite bar is refused by `update` and `peek` as `BadParam`, the message naming each such input.

    A refused bar changes nothing: afterwards the stream takes the next bars as an untouched twin does.
    """
    history = inputs_for(fn, WALK[:300])
    s, twin = (open_stream(stream, fn, history, defaults(fn)) for _ in range(2))
    bar = bars_for(fn)[0]
    for i, name in enumerate(columns(fn)):
        for x in (np.nan, np.inf, -np.inf):
            bad = (*bar[:i], x, *bar[i + 1 :])
            for method in ("update", "peek"):
                with pytest.raises(fq.TALibError) as caught:
                    getattr(s, method)(*bad)
                assert (caught.value.function, caught.value.code) == (fn["name"], "BadParam")
                assert str(caught.value).startswith(f"{type(s).__name__}.{method}: ")
                assert str(caught.value).endswith(f"; refused {name}={RUST_FLOAT[repr(x)]}, not finite")
    finite = bars_for(fn)[1:10]  # bars_for puts its first non-finite number at bar 10
    assert bits(drive(s, fn, finite)) == bits(drive(twin, fn, finite))


@pytest.mark.parametrize("name", ["STOCH", "MACDEXT"])  # the README names them
def test_gap_in_the_history(stream: ModuleType, name: str) -> None:
    """A NaN inside the history stays in these streams' state.

    The crate refuses every later bar, finite as it is, and the message says why.
    """
    fn = FUNCS[name]
    history = [np.array(column) for column in inputs_for(fn, WALK[:300])]
    history[-1][150] = np.nan
    s = open_stream(stream, fn, history, defaults(fn))
    for bar in bars_for(fn)[:3]:
        for method in ("update", "peek"):
            with pytest.raises(fq.TALibError) as caught:
                getattr(s, method)(*bar)
            assert caught.value.code == "BadParam"
            assert str(caught.value) == (
                f"{type(s).__name__}.{method}: bad parameter; every input is finite, but a value inside the stream is"
                " not (a NaN or an infinity in its history, or an overflow)"
            )


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_peek_does_not_move(stream: ModuleType, fn: dict[str, Any]) -> None:
    history, bar = inputs_for(fn, WALK[:300]), bars_for(fn)[0]
    s, t = open_stream(stream, fn, history, defaults(fn)), open_stream(stream, fn, history, defaults(fn))
    first, second = raw(fn, s.peek(*bar)), raw(fn, s.peek(*bar))
    assert bits(first) == bits(second) == bits(raw(fn, s.update(*bar))) == bits(raw(fn, t.update(*bar)))
    assert bits((raw(fn, s.value), tuple(s.out_range))) == bits((raw(fn, t.value), tuple(t.out_range)))


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_copy_forks(stream: ModuleType, fn: dict[str, Any]) -> None:
    history, bars = inputs_for(fn, WALK[:300]), bars_for(fn)
    s = open_stream(stream, fn, history, defaults(fn))
    before = bits((raw(fn, s.value), tuple(s.out_range)))
    forks = [copy.copy(s), copy.deepcopy(s)]
    ahead = drive(s, fn, bars)
    for fork in forks:
        assert type(fork) is type(s)
        assert bits((raw(fn, fork.value), tuple(fork.out_range))) == before
        assert bits(drive(fork, fn, bars)) == bits(ahead)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_out_range_counts_leading_nan(stream: ModuleType, fn: dict[str, Any]) -> None:
    """A stream opens at the first bar where no input is NaN, and counts its outputs from the history's start.

    Each later input starts later still, so the last one, not the first, decides where the stream opens.
    """
    xs = [x.copy() for x in inputs_for(fn, np.concatenate([np.full(5, np.nan), WALK[:300]]))]
    for k, x in enumerate(xs[1:], start=1):
        x[: 5 + 4 * k] = np.nan
    begin = 5 + 4 * (len(xs) - 1)
    bars = bars_for(fn)
    s = open_stream(stream, fn, xs, defaults(fn))
    assert isinstance(s.out_range, stream.OutRange)
    want = replayed(fn["name"], [x[begin:] for x in xs], defaults(fn), bars)
    got = drive(s, fn, bars)
    for g, (updated, peeked, value, (begidx, nbelement)) in zip(got, want, strict=True):
        moved = (
            shifted(fn, updated, begin),
            shifted(fn, peeked, begin),
            shifted(fn, value, begin),
            (begidx + begin, nbelement),
        )
        assert bits(g) == bits(moved)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_short_history(stream: ModuleType, fn: dict[str, Any]) -> None:
    for x in (WALK[: lookback(fn)], np.full(50, np.nan), np.empty(0)):
        with pytest.raises(fq.TALibError) as caught:
            open_stream(stream, fn, inputs_for(fn, x), defaults(fn))
        assert (caught.value.function, caught.value.code) == (fn["name"], "InsufficientHistory")
        usable = int((~np.isnan(x)).sum())
        assert f"the lookback is {lookback(fn)} and the history has {usable} bars after its leading NaN" in str(
            caught.value
        )


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_not_pickleable(stream: ModuleType, fn: dict[str, Any]) -> None:
    s = open_stream(stream, fn, inputs_for(fn, WALK[:300]), defaults(fn))
    with pytest.raises(TypeError):
        pickle.dumps(s)


def one_per_shape() -> list[dict[str, Any]]:
    """The first function of each class shape (number of inputs, outputs' kinds), and the first slice's five.

    Every class is the same generated code but for those, and the borrow flag is pyo3's, so this subset keeps the
    timing-based test's runtime bounded.
    """
    shapes: dict[tuple[Any, ...], dict[str, Any]] = {}
    for fn in ALL:
        shapes.setdefault((len(columns(fn)), *((o["kind"], o["index"]) for o in fn["outputs"])), fn)
    return [*shapes.values(), *(fn for fn in ALL if fn["name"] in {"EMA", "SIN", "CDLDOJI", "MACD"})]


@pytest.mark.parametrize("fn", one_per_shape(), ids=lambda f: f["name"])
def test_concurrent_use_raises(stream: ModuleType, fn: dict[str, Any]) -> None:
    """Two threads updating one stream: a clash is pyo3's borrow error, never corrupt state.

    Every update feeds the same bar, so whatever order the successful ones ran in, they are a single-thread replay
    of that many copies of the bar. With the GIL a clash needs a thread switch inside an update, which runs no Python
    code, so a clash is only required on a free-threaded build.
    """
    history, bar = inputs_for(fn, WALK[:300]), bars_for(fn)[0]
    s = open_stream(stream, fn, history, defaults(fn))
    results: list[Any] = []
    errors: list[str] = []
    start = threading.Barrier(2)

    def hammer() -> None:
        start.wait()
        for _ in range(200_000):
            try:
                results.append(raw(fn, s.update(*bar)))
            except RuntimeError as error:
                errors.append(str(error))
                if len(errors) >= 10:
                    return

    threads = [threading.Thread(target=hammer) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not sys._is_gil_enabled():
        assert errors
    assert set(errors) <= {"Already borrowed"}
    want = replayed(fn["name"], history, defaults(fn), [bar] * len(results))
    assert sorted(bits(results)) == sorted(bits([updated for updated, _, _, _ in want]))
    assert bits((raw(fn, s.value), tuple(s.out_range))) == bits(want[-1][2:])


def other_values(p: dict[str, Any]) -> list[int | float]:
    """Values for parameter `p` other than its default, inside its range, nearest first."""
    default = p["default"]
    if p["values"] is not None:  # a `matype`: its other members
        return [v["value"] for v in p["values"] if v["value"] != default]
    if p["kind"] == "int":
        near = [default + k for k in (1, 2, -1, 3, 4, -2, 5, 6, -3, 7, 8, 9, 10)]
    else:
        near = [default * f for f in (1.25, 0.8, 1.5, 0.6)] + [default + d for d in (0.1, 0.01, 1.0, -0.01, 0.2)]
    return [v for v in near if p["min"] <= v <= p["max"] and v != default]


def distinct_params(fn: dict[str, Any], n: int) -> tuple[list[int | float], int] | None:
    """The first parameters, among the six nearest values of each, that the crate accepts at distinct values.

    Each value differs from the others and from every default, and the lookback, returned with them, is under
    `n - 20`; None when there is no such set. A search, not a pick: some functions refuse some combinations (FRAMA
    an odd period, SQZMOM factors out of order).
    """
    defaults = {p["default"] for p in fn["params"]}
    choices = [[v for v in other_values(p) if v not in defaults][:6] for p in fn["params"]]
    for params in itertools.product(*choices):
        if len(set(params)) < len(params):
            continue
        try:
            lookback = fq._native._testkit.lookback(fn["name"], list(params), [], None)
        except fq.TALibError:
            continue
        if lookback < n - 20:
            return list(params), lookback
    return None


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_matches_batch(stream: ModuleType, fn: dict[str, Any]) -> None:
    """A stream opened past the lookback and fed the rest equals the batch oracle's tail, bit for bit.

    The replay drives the crate's stream types with the spec's parameter order, as the classes do, so a crate whose
    `*_open` took two same-typed parameters in another order would fool both; the batch oracle binds them by the
    crate's own abstract API. Every parameter differs from the others and from the defaults, so a swap shows.
    """
    xs = inputs_for(fn, WALK)
    found = distinct_params(fn, len(WALK))
    assert found is not None, "no parameter set with distinct values"
    params, lookback = found
    want = expected(fn["name"], xs, params)
    h = lookback + 10
    s = open_stream(stream, fn, [x[:h] for x in xs], params)
    for i in range(h, len(WALK)):
        got = raw(fn, s.update(*(x[i] for x in xs)))
        values = got if isinstance(got, tuple) else (got,)
        row = tuple(float(w[i]) if o["kind"] == "real" else int(w[i]) for w, o in zip(want, fn["outputs"], strict=True))
        assert bits(values) == bits(row), (i, params)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_unaligned_history(stream: ModuleType, fn: dict[str, Any]) -> None:
    """A stream opened on arrays numpy does not flag as aligned, or strided ones, is the stream opened on copies."""
    history = inputs_for(fn, WALK)
    want = open_stream(stream, fn, history, defaults(fn))
    for layout in LAYOUTS:
        got = open_stream(stream, fn, [layout(x) for x in history], defaults(fn))
        assert bits((raw(fn, got.value), tuple(got.out_range))) == bits((raw(fn, want.value), tuple(want.out_range)))


def test_star_import_takes_only_the_streams(stream: ModuleType) -> None:
    """`from fnquant.stream import *` gives the constructors, their classes, their output types and `OutRange`."""
    dicts = [result_name(fn) for fn in ALL if len(fn["outputs"]) > 1]
    classes = [type(open_stream(stream, fn, inputs_for(fn, WALK), defaults(fn))).__name__ for fn in ALL]
    want = {*(fn["py"] for fn in ALL), *classes, *dicts, "OutRange"} - {"max", "min", "sum"}  # the builtins stay
    namespace: dict[str, object] = {}
    exec(f"from {stream.__name__} import *", namespace)  # noqa: S102
    assert set(namespace) - {"__builtins__"} == want
    assert stream.__all__ == sorted(want, key=lambda n: (not n.isupper(), not n[:1].isupper(), n))


def test_bars_take_keywords(stream: ModuleType) -> None:
    """A bar's numbers may be named, in any order, as the plain functions' series may."""
    fn = FUNCS["CDLDOJI"]
    history = inputs_for(fn, WALK[:300])
    bar = dict(zip(columns(fn), bars_for(fn)[0], strict=True))
    by_name, by_position = open_stream(stream, fn, history, []), open_stream(stream, fn, history, [])
    reordered = dict(reversed(bar.items()))
    assert by_name.peek(**reordered) == by_position.peek(*bar.values())
    assert by_name.update(**reordered) == by_position.update(*bar.values())
    assert by_name.value == by_position.value


def test_bar_too_big_for_a_float(stream: ModuleType) -> None:
    """An integer bar too big for a float is refused as not finite, as an infinite one is, and changes nothing."""
    s = stream.sma(WALK[:300], 20)
    before = s.value
    with pytest.raises(fq.TALibError) as caught:
        s.update(10**400)
    assert str(caught.value) == "SmaStream.update: bad parameter; refused real=inf, not finite"
    assert s.value == before
    assert s.update(np.int64(100)) == s.value  # numpy numbers are bars too
