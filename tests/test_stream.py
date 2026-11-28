"""The streams against the crate's own stream types driven by `_testkit.replay`, bit for bit, plus their edges."""

import copy
import pickle
import struct
import sys
import threading
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pytest
from cases import WALK, datasets, defaults, inputs_for, lookback, param_cases
from fnquant._inputs import candle_tuple
from support import FUNCS, SPEC, replayed

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray

# shortcut: the streams generated so far; Task 15 makes this every function.
SLICE = [FUNCS[name] for name in ("EMA", "SIN", "CDLDOJI", "MAXINDEX", "MACD")]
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


def raw(out: Any) -> Any:  # noqa: ANN401
    """A stream output as the crate gives it: several outputs are a tuple in crate order."""
    return tuple(out.values()) if isinstance(out, dict) else out


def attempt(method: Any, fn: dict[str, Any], bar: tuple[float, ...]) -> Any:  # noqa: ANN401
    """`method(*bar)`'s output, or the name of the code it was refused with."""
    try:
        return raw(method(*bar))
    except fq.TALibError as error:
        if error.function != fn["name"]:
            raise
        return error.code


def drive(s: Any, fn: dict[str, Any], bars: list[tuple[float, ...]]) -> list[tuple[Any, Any, Any, tuple[int, int]]]:  # noqa: ANN401
    """Per bar, as the replay records it: `(update, peek, value, out_range)`, the peek taken before the update."""
    steps = []
    for bar in bars:
        peeked = attempt(s.peek, fn, bar)
        updated = attempt(s.update, fn, bar)
        steps.append((updated, peeked, raw(s.value), tuple(s.out_range)))
    return steps


def bits(x: Any) -> Any:  # noqa: ANN401
    """`x` with every float as its bytes, so equality is bit for bit (NaN equals NaN, -0.0 is not 0.0)."""
    if isinstance(x, tuple | list):
        return type(x)(bits(v) for v in x)
    return struct.pack("<d", x) if isinstance(x, float) else x


def shifted(fn: dict[str, Any], value: Any, by: int) -> Any:  # noqa: ANN401
    """A raw output with its index outputs moved `by` bars."""
    if isinstance(value, str):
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


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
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


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_settings_move_the_stream(stream: ModuleType, fn: dict[str, Any]) -> None:
    """Each setting case changes some output, so dropping a setting on the way to the crate would show."""
    history, bars = inputs_for(fn, WALK[:300]), bars_for(fn)
    plain = drive(open_stream(stream, fn, history, defaults(fn)), fn, bars)
    for settings, _, _ in settings_cases(fn)[1:]:
        assert bits(drive(open_stream(stream, fn, history, defaults(fn), **settings), fn, bars)) != bits(plain)


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_peek_does_not_move(stream: ModuleType, fn: dict[str, Any]) -> None:
    history, bar = inputs_for(fn, WALK[:300]), bars_for(fn)[0]
    s, t = open_stream(stream, fn, history, defaults(fn)), open_stream(stream, fn, history, defaults(fn))
    first, second = raw(s.peek(*bar)), raw(s.peek(*bar))
    assert bits(first) == bits(second) == bits(raw(s.update(*bar))) == bits(raw(t.update(*bar)))
    assert bits((raw(s.value), tuple(s.out_range))) == bits((raw(t.value), tuple(t.out_range)))


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_copy_forks(stream: ModuleType, fn: dict[str, Any]) -> None:
    history, bars = inputs_for(fn, WALK[:300]), bars_for(fn)
    s = open_stream(stream, fn, history, defaults(fn))
    before = bits((raw(s.value), tuple(s.out_range)))
    forks = [s.copy(), copy.copy(s), copy.deepcopy(s)]
    ahead = drive(s, fn, bars)
    for fork in forks:
        assert type(fork) is type(s)
        assert bits((raw(fork.value), tuple(fork.out_range))) == before
        assert bits(drive(fork, fn, bars)) == bits(ahead)


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_out_range_counts_leading_nan(stream: ModuleType, fn: dict[str, Any]) -> None:
    xs = inputs_for(fn, np.concatenate([np.full(5, np.nan), WALK[:300]]))
    bars = bars_for(fn)
    s = open_stream(stream, fn, xs, defaults(fn))
    assert isinstance(s.out_range, stream.OutRange)
    want = replayed(fn["name"], [x[5:] for x in xs], defaults(fn), bars)
    got = drive(s, fn, bars)
    for g, (updated, peeked, value, (begidx, nbelement)) in zip(got, want, strict=True):
        moved = (shifted(fn, updated, 5), shifted(fn, peeked, 5), shifted(fn, value, 5), (begidx + 5, nbelement))
        assert bits(g) == bits(moved)
    value, (begidx, nbelement) = raw(s.value), s.out_range
    s.advance()
    assert bits((raw(s.value), s.out_range.begidx, s.out_range.nbelement)) == bits((value, begidx, nbelement + 1))


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_short_history(stream: ModuleType, fn: dict[str, Any]) -> None:
    for x in (WALK[: lookback(fn)], np.full(50, np.nan), np.empty(0)):
        with pytest.raises(fq.TALibError) as caught:
            open_stream(stream, fn, inputs_for(fn, x), defaults(fn))
        assert (caught.value.function, caught.value.code) == (fn["name"], "InsufficientHistory")
        usable = int((~np.isnan(x)).sum())
        assert f"the lookback is {lookback(fn)} and the history has {usable} bars after its leading NaN" in str(
            caught.value
        )


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_not_pickleable(stream: ModuleType, fn: dict[str, Any]) -> None:
    s = open_stream(stream, fn, inputs_for(fn, WALK[:300]), defaults(fn))
    with pytest.raises(TypeError):
        pickle.dumps(s)


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_concurrent_use_raises(stream: ModuleType, fn: dict[str, Any]) -> None:
    """Two threads updating one stream: a clash is pyo3's borrow error, never corrupt state.

    Every update feeds the same bar, so whatever order the successful ones ran in, they are a single-thread replay
    of that many copies of the bar. With the GIL (3.14) the updates cannot overlap, so a clash is only required
    on 3.14t.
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
                results.append(raw(s.update(*bar)))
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
    assert bits((raw(s.value), tuple(s.out_range))) == bits(want[-1][2:])
