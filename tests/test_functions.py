"""The plain functions against the oracle, bit for bit, plus the wrapper's own edges."""

import importlib
import inspect
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pandas as pd
import pytest
from cases import (
    LAYOUTS,
    WALK,
    arrays,
    backwards,
    backwards_column,
    changed,
    datasets,
    defaults,
    inputs_for,
    lookback,
    moving_case,
    ohlc,
    packed,
    param_cases,
    strided,
    unaligned,
)
from fnquant._inputs import candle_tuple
from fnquant._settings import INDEX_MAX
from support import FUNCS, SPEC, assert_same_bits, expected

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from numpy.typing import NDArray

# Every function in the spec: the tests derive from it, not from what fnquant exports.
ALL = list(FUNCS.values())
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
gen: Any = importlib.import_module("gen")  # where the bindings' thresholds come from
UNSTABLE = [f for f in ALL if f["reads"]["unstable"]]
CANDLE = [f for f in ALL if f["reads"]["candles"]]
WITH_MATYPE = [f for f in ALL if any(p["kind"] == "int_list" for p in f["params"])]


def call(fn: dict[str, Any], inputs: list[Any], params: list[int | float], **settings: object) -> Any:  # noqa: ANN401
    return getattr(fq, fn["py"])(*inputs, *params, **settings)


def test_every_function() -> None:
    assert len(ALL) == 237
    assert all(callable(getattr(fq, f["py"], None)) for f in ALL)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_matches_crate(fn: dict[str, Any]) -> None:
    for label, xs in datasets(fn):
        for params in param_cases(fn):
            try:
                want = expected(fn["name"], xs, params)
            except fq.TALibError as error:
                refused = error.code
            else:
                got = arrays(call(fn, xs, params))
                assert len(got) == len(want)
                for g, w in zip(got, want, strict=True):
                    assert_same_bits(g, w)
                continue
            with pytest.raises(fq.TALibError) as caught:
                call(fn, xs, params)
            assert (caught.value.function, caught.value.code) == (fn["name"], refused), (label, params)


UNSTABLE_IDS = {u["name"]: u["id"] for u in SPEC["unstable_ids"]}


@pytest.mark.parametrize("period", [20, fq.AUTO_PREC_4])
@pytest.mark.parametrize("fn", UNSTABLE, ids=lambda f: f["name"])
def test_unstable(fn: dict[str, Any], period: int) -> None:
    unstable = dict.fromkeys(fn["reads"]["unstable"], period)
    case = moving_case(fn, {"unstable": unstable})
    assert case is not None, "the periods move nothing, so dropping them would go unseen"
    params, xs = case
    pairs = [(UNSTABLE_IDS[name], period) for name in unstable]
    got = call(fn, xs, params, unstable=unstable)
    for g, w in zip(arrays(got), expected(fn["name"], xs, params, unstable=pairs), strict=True):
        assert_same_bits(g, w)
    by_enum = call(fn, xs, params, unstable={fq.UnstableId[name]: period for name in unstable})
    for g, w in zip(arrays(by_enum), arrays(got), strict=True):
        assert_same_bits(g, w)


@pytest.mark.parametrize("fn", CANDLE, ids=lambda f: f["name"])
def test_candles(fn: dict[str, Any]) -> None:
    candles = changed(fn)["candles"]
    case = moving_case(fn, {"candles": candles})
    assert case is not None, "the candle settings move nothing, so dropping them would go unseen"
    params, xs = case
    got = call(fn, xs, params, candles=candles)
    want = expected(fn["name"], xs, params, candles=candle_tuple(fn["name"], candles))
    for g, w in zip(arrays(got), want, strict=True):
        assert_same_bits(g, w)
    for g, w in zip(
        arrays(call(fn, xs, params, candles=fq.CandleSettings())), arrays(call(fn, xs, params)), strict=True
    ):
        assert_same_bits(g, w)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_every_reads_setting_moves(fn: dict[str, Any]) -> None:
    """Each setting in `reads` on its own changes the plain function's outputs at some parameters and inputs."""
    for name in fn["reads"]["unstable"] + fn["reads"]["candles"]:
        kw = changed(fn, name)
        case = moving_case(fn, kw)
        assert case is not None, name
        params, xs = case
        pairs = [(UNSTABLE_IDS[u], period) for u, period in kw.get("unstable", {}).items()]
        want = expected(fn["name"], xs, params, pairs, candle_tuple(fn["name"], kw.get("candles")))
        for g, w in zip(arrays(call(fn, xs, params, **kw)), want, strict=True):
            assert_same_bits(g, w)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_refuses_unread_setting(fn: dict[str, Any]) -> None:
    xs = inputs_for(fn, WALK)
    params = [p["default"] for p in fn["params"]]
    unread = sorted(set(UNSTABLE_IDS) - set(fn["reads"]["unstable"]))
    if not fn["reads"]["unstable"]:
        with pytest.raises(TypeError):
            call(fn, xs, params, unstable={})
    elif unread:
        with pytest.raises(ValueError, match=unread[0]):
            call(fn, xs, params, unstable={unread[0]: 3})
    if not fn["reads"]["candles"]:
        with pytest.raises(TypeError):
            call(fn, xs, params, candles=fq.CandleSettings())


@pytest.mark.parametrize("fn", WITH_MATYPE, ids=lambda f: f["name"])
@pytest.mark.parametrize("x", [np.empty(0), WALK], ids=["empty", "walk"])
def test_unknown_matype_refused(fn: dict[str, Any], x: NDArray[np.float64]) -> None:
    """A matype outside 0..=15 is `BadParam`, as the oracle says, whatever the data."""
    defaults = [p["default"] for p in fn["params"]]
    for i, p in enumerate(fn["params"]):
        if p["kind"] != "int_list":
            continue
        for value in (-1, 16):
            params = [*defaults[:i], value, *defaults[i + 1 :]]
            with pytest.raises(fq.TALibError) as caught:
                expected(fn["name"], inputs_for(fn, x), params)
            assert caught.value.code == "BadParam"
            with pytest.raises(fq.TALibError) as caught:
                call(fn, inputs_for(fn, x), params)
            assert (caught.value.function, caught.value.code) == (fn["name"], "BadParam")
            assert f"{p['name']}={value} (allowed 0..=15)" in str(caught.value)


def test_matype_takes_the_enum() -> None:
    assert_same_bits(fq.ma(WALK, 10, fq.MAType.KAMA), fq.ma(WALK, 10, 6))
    assert not np.array_equal(fq.ma(WALK, 10, fq.MAType.KAMA), fq.ma(WALK, 10), equal_nan=True)


def test_real_param_message() -> None:
    with pytest.raises(fq.TALibError) as caught:
        fq.bbands(WALK, nbdevup=4e37)
    assert "nbdevup=4e37 (allowed -3e37..=3e37)" in str(caught.value)
    with pytest.raises(fq.TALibError) as caught:
        fq.mama(WALK, fastlimit=float("nan"))
    assert "fastlimit=NaN (allowed 0.01..=0.99)" in str(caught.value)
    o, h, lo, c = ohlc(WALK)
    with pytest.raises(fq.TALibError) as caught:
        fq.asi(o, h, lo, c, limitmove=0.0)
    assert "limitmove=0 (allowed 1e-8..=3e37)" in str(caught.value)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_all_nan(fn: dict[str, Any]) -> None:
    out = call(fn, inputs_for(fn, np.full(50, np.nan)), [p["default"] for p in fn["params"]])
    for part in arrays(out):
        assert part.shape == (50,)
        assert (np.isnan(part) if part.dtype == np.float64 else part == 0).all()


def test_shorter_than_lookback() -> None:
    out = fq.ema(np.arange(10.0), 30)
    assert out.shape == (10,)
    assert np.isnan(out).all()
    assert fq.ema([]).shape == (0,)


def test_layouts() -> None:
    """The layouts the tests read: a packed record's field and an offset start are unaligned, the others strided.

    A backwards column is reversed and strided at once, which a reversed contiguous view is not. The unaligned ones
    reach the crate through numpy's copy, which an unaligned pointer would otherwise read; the others are read in place.
    """
    assert (packed(WALK).strides, packed(WALK).flags.aligned) == ((12,), False)
    assert (unaligned(WALK).flags.c_contiguous, unaligned(WALK).flags.aligned) == (True, False)
    assert (backwards(WALK).strides, strided(WALK).strides, backwards_column(WALK).strides) == ((-8,), (16,), (-24,))
    for layout in LAYOUTS:
        assert (layout(WALK) == WALK).all()
        before = fq._native._testkit.copies()
        fq.sma(layout(WALK))
        copied = fq._native._testkit.copies() - before
        assert copied == (1 if layout in {packed, unaligned} else 0), (layout.__name__, copied)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_unaligned_inputs(fn: dict[str, Any]) -> None:
    """An array numpy does not flag as aligned, or a strided one, computes as its copy does.

    Such as a field of a packed record, which `DataFrame.to_records()` gives with a bool column, an array that starts
    off an aligned address, a reversed one and a column of a 2-D array.
    """
    xs = inputs_for(fn, WALK)
    want = arrays(call(fn, xs, []))
    for layout in LAYOUTS:
        for got, wanted in zip(arrays(call(fn, [layout(x) for x in xs], [])), want, strict=True):
            assert_same_bits(got, wanted)


def test_foreign_inputs() -> None:
    reference = fq.ema(WALK[::2], 10)
    assert_same_bits(fq.ema(WALK[::2].copy(), 10), reference)  # strided view vs contiguous copy
    assert_same_bits(fq.ema(list(WALK[::2]), 10), reference)
    assert_same_bits(fq.ema(pd.Series(WALK[::2]), 10), reference)
    ints = np.arange(100)
    assert_same_bits(fq.ema(ints, 10), fq.ema(ints.astype(np.float64), 10))
    with pytest.raises(ValueError, match="1-D"):
        fq.ema(np.ones((2, 50)))


def test_int_param_types() -> None:
    reference = fq.ema(WALK, 10)
    assert_same_bits(fq.ema(WALK, np.int64(10)), reference)  # type-checks too: the parameter is `int | np.integer`
    assert_same_bits(fq.ema(WALK, timeperiod=10), reference)
    assert_same_bits(fq.ema(WALK, True), fq.ema(WALK, 1))  # noqa: FBT003  # bool is an int
    with pytest.raises(TypeError):
        fq.ema(WALK, 10.0)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 2**63, -(2**64), 2**2000])
def test_int_param_out_of_i32_is_bad_param(stream: ModuleType, value: int) -> None:
    """An integer past i32 is the crate's `BadParam`, a `ValueError`, not an `OverflowError`; matype too."""
    for run, name in [
        (lambda: fq.ema(WALK, value), "timeperiod"),
        (lambda: fq.ma(WALK, 10, value), "matype"),
        (lambda: stream.ema(WALK, value), "timeperiod"),
    ]:
        with pytest.raises(fq.TALibError) as caught:
            run()
        assert caught.value.code == "BadParam"
        assert f"{name}=" in str(caught.value)
    (p,) = FUNCS["EMA"]["params"]
    with pytest.raises(fq.TALibError) as caught:
        fq.ema(WALK, 2**31)
    assert f"timeperiod=2147483648 (allowed {p['min']}..={p['max']})" in str(caught.value)


@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_real_param_past_f64_is_bad_param(stream: ModuleType, value: int) -> None:
    """An integer too big for a float is the crate's `BadParam`, a `ValueError`, not an `OverflowError`."""
    for run in [lambda: fq.bbands(WALK, nbdevup=value), lambda: stream.bbands(WALK, nbdevup=value)]:
        with pytest.raises(fq.TALibError) as caught:
            run()
        assert caught.value.code == "BadParam"
        assert "nbdevup=" in str(caught.value)


def test_several_outputs_unpack_in_crate_order() -> None:
    """A function with several outputs returns a NamedTuple: it unpacks to the arrays, in the crate's order."""
    got = fq.macd(WALK)
    macd, macdsignal, macdhist = got
    assert type(got) is fq.MacdResult
    assert got._fields == ("macd", "macdsignal", "macdhist")
    for g, w in zip((macd, macdsignal, macdhist), expected("MACD", [WALK], [12, 26, 9]), strict=True):
        assert_same_bits(g, w)
    assert got.macdhist is macdhist


def test_crate_default_sentinels() -> None:
    """The crate reads i32::MIN and -4e37 (C's TA_INTEGER_DEFAULT and TA_REAL_DEFAULT) as "use the default"."""
    assert_same_bits(fq.sma(WALK, -(2**31)), expected("SMA", [WALK], [30])[0])
    assert_same_bits(fq.ma(WALK, 10, -(2**31)), expected("MA", [WALK], [10, fq.MAType.DEFAULT])[0])
    got = fq.bbands(WALK, nbdevup=-4e37)  # outside the documented -3e37..=3e37, and accepted
    for g, w in zip(arrays(got), expected("BBANDS", [WALK], [20, 2.0, 2.0, 0]), strict=True):
        assert_same_bits(g, w)


def test_threads() -> None:
    series = [WALK + k for k in range(8)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda x: [fq.ema(x, 10) for _ in range(50)], series))
    for x, outs in zip(series, results, strict=True):
        want = expected("EMA", [x], [10])[0]
        for out in outs:
            assert_same_bits(out, want)


def test_bad_param_message() -> None:
    (p,) = FUNCS["EMA"]["params"]
    for value in (p["min"] - 1, p["max"] + 1):
        with pytest.raises(fq.TALibError) as caught:
            fq.ema(WALK, value)
        assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
        assert f"timeperiod={value} (allowed {p['min']}..={p['max']})" in str(caught.value)


@pytest.mark.parametrize("x", [np.empty(0), np.full(5, np.nan)], ids=["empty", "all_nan"])
def test_refusal_does_not_depend_on_data(x: NDArray[np.float64]) -> None:
    (p,) = FUNCS["EMA"]["params"]
    for value in (p["min"] - 1, p["max"] + 1):
        for data in (x, WALK):
            with pytest.raises(fq.TALibError) as caught:
                fq.ema(data, value)
            assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
            with pytest.raises(fq.TALibError) as caught:
                expected("EMA", [data], [value])
            assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
    too_long = INDEX_MAX + 1  # neither a period the builder takes nor an auto-precision value
    with pytest.raises(fq.TALibError) as caught:
        fq.ema(x, unstable={"EMA": too_long})
    assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")


def test_settings_refusal_names_the_setting() -> None:
    """The builder's refusal, past the Python checks, names the setting rather than reusing the parameter message."""
    too_long = (fq.UnstableId.EMA.value, INDEX_MAX + 1)
    for run in (
        lambda: fq._native.ema(WALK, 10, [too_long], None),
        lambda: fq._native.ema_stream(WALK, 10, [too_long], None),
    ):
        with pytest.raises(fq.TALibError) as caught:
            run()
        assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
        allowed = f"(allowed 0..={INDEX_MAX}, fnquant.AUTO_PREC_4 or fnquant.AUTO_PREC_8)"
        assert f"unstable EMA={INDEX_MAX + 1} {allowed}" in str(caught.value)
    with pytest.raises(fq.TALibError, match="unknown unstable id 99"):
        fq._native.ema(WALK, 10, [(99, 1)], None)
    candles = list(candle_tuple("CDLDOJI", fq.CandleSettings()) or ())
    candles[1] = -1  # body_long's avg_period
    with pytest.raises(fq.TALibError, match=r"candle BodyLong=\(0, -1, 1\.0\)") as caught:
        fq._native.cdldoji(*ohlc(WALK), [], tuple(candles))
    assert caught.value.code == "BadParam"


def test_signature_and_docstring() -> None:
    (p,) = FUNCS["EMA"]["params"]
    params = inspect.signature(fq.ema).parameters
    assert params["timeperiod"].default == p["default"]
    assert params["unstable"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "unstable" not in inspect.signature(fq.sin).parameters
    doc = fq.ema.__doc__ or ""
    assert "Exponential Moving Average" in doc
    assert "Overlap Studies" in doc
    assert f"{p['min']}..={p['max']}" in doc
    assert f"A period is 0..={INDEX_MAX}, fnquant.AUTO_PREC_4 or fnquant.AUTO_PREC_8" in doc  # an `unstable=` value


def test_exports() -> None:
    names = {"ema", "sin", "cdldoji", "maxindex", "macd", "MacdResult", "TALibError", "CandleSettings"}
    assert names | {"TA_LIB_VERSION", "__version__"} <= set(fq.__all__)
    assert "_native" not in fq.__all__
    assert fq.__all__ == sorted(fq.__all__, key=lambda n: (not n.isupper(), not n[:1].isupper(), n))


def test_int_output_dtype() -> None:
    out = fq.cdldoji(*ohlc(WALK))
    assert out.dtype == np.int32
    assert out.shape == WALK.shape
    lookback = fq._native._testkit.lookback("CDLDOJI", [], [], None)
    assert lookback > 0
    assert (out[:lookback] == 0).all()
    assert out.any()
    lead = WALK.copy()
    lead[:5] = np.nan
    assert (fq.cdldoji(*ohlc(lead))[:5] == 0).all()


def test_unequal_lengths() -> None:
    o, h, lo, c = ohlc(WALK)
    with pytest.raises(ValueError, match="CDLDOJI"):
        fq.cdldoji(o, h, lo, c[:-1])


def test_index_points_into_input() -> None:
    x = WALK.copy()
    x[:5] = np.nan
    got = fq.maxindex(x, 5)
    assert got.dtype == np.int32
    written = np.nonzero(got)[0]
    assert written.size
    for i in written:
        assert x[got[i]] == x[i - 4 : i + 1].max()


def test_macd_unstable_moves() -> None:
    got = fq.macd(WALK, unstable={"EMA": 20})
    assert not np.array_equal(got.macd, fq.macd(WALK).macd, equal_nan=True)


@pytest.mark.parametrize(
    ("x", "error", "says"),
    [
        (None, TypeError, "SMA: real must be a 1-D array of numbers, got None"),
        (5.0, ValueError, "SMA: real must be 1-D, got 0-D"),
        (np.ones((2, 3)), ValueError, "SMA: real must be 1-D, got 2-D"),
        ("abc", ValueError, "SMA: real must be a 1-D array of numbers: could not convert string to float"),
        ({"a": 1}, TypeError, "SMA: real must be a 1-D array of numbers: "),
    ],
    ids=["None", "scalar", "2-D", "str", "dict"],
)
def test_series_errors_name_the_function(x: object, error: type[Exception], says: str) -> None:
    with pytest.raises(error) as caught:
        fq.sma(x)  # ty: ignore[invalid-argument-type]
    assert str(caught.value).startswith(says), str(caught.value)


@pytest.mark.parametrize(
    ("name", "params"),
    [("FRAMA", {"timeperiod": 17}), ("MAVP", {"minperiod": 30, "maxperiod": 2}), ("SQZMOM", {"factorwide": 1.0})],
)
def test_in_range_parameters_refused_together_say_the_rule(
    stream: ModuleType, name: str, params: dict[str, object]
) -> None:
    """The crate refuses these in-range combinations; the message and the docstring both state the rule."""
    fn = FUNCS[name]
    rule = {
        "FRAMA": "timeperiod must be even",
        "MAVP": "minperiod must not exceed maxperiod",
        "SQZMOM": "factorwide >= factornormal >= factornarrow",
    }[name]
    for form in (fq, stream):
        with pytest.raises(fq.TALibError) as caught:
            getattr(form, fn["py"])(*inputs_for(fn, WALK), **params)
        assert caught.value.code == "BadParam"
        assert str(caught.value) == f"{name}: bad parameter; {rule}"
        assert f"Beyond each range: {rule}." in (getattr(form, fn["py"]).__doc__ or "")


def test_default_sentinel_is_never_named_as_out_of_range() -> None:
    """The crate takes `-4e37` as "use the default", so a refusal of another parameter does not list it."""
    with pytest.raises(fq.TALibError) as caught:
        fq.bbands(WALK, 0, nbdevup=-4e37)
    assert str(caught.value) == "BBANDS: bad parameter; timeperiod=0 (allowed 2..=100000)"


@pytest.mark.parametrize(
    ("call", "says"),
    [
        (lambda: fq.alma(WALK, sigma=-(2.0**31)), "ALMA: bad parameter; sigma=-2147483648 (allowed 0.01..=3e37)"),
        (lambda: fq.sma(WALK, timeperiod=-4 * 10**37), "SMA: bad parameter; timeperiod=-4e37 (allowed 1..=100000)"),
    ],
    ids=["integer sentinel for a real", "real sentinel for an integer"],
)
def test_the_other_kinds_sentinel_is_out_of_range(call: Callable[[], object], says: str) -> None:
    """Only a parameter's own kind's sentinel means "use the default"; the other kind's is out of range, and said so."""
    with pytest.raises(fq.TALibError) as caught:
        call()
    assert str(caught.value) == says


def test_series_too_big_for_a_float() -> None:
    with pytest.raises(ValueError, match="SMA: real must be a 1-D array of numbers: int too large to convert to float"):
        fq.sma([1.0, 10**400])


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_releases_the_gil_from_its_threshold(fn: dict[str, Any]) -> None:
    """A computation releases the GIL from the bars `gen.py` sets for its function, plain and opening a stream."""
    threshold = int(gen.detach_from(fn).replace("_", ""))
    rng = np.random.default_rng(threshold)
    plain, opener = getattr(fq, fn["py"]), getattr(fq.stream, fn["py"])

    def released(form: Callable[..., object], n: int) -> int:
        xs = inputs_for(fn, 100 * np.exp(np.cumsum(0.001 * rng.standard_normal(n))))
        before = fq._native._testkit.releases()
        form(*xs, *defaults(fn))
        return fq._native._testkit.releases() - before

    below, at = threshold - 1, max(threshold, lookback(fn) + 1)
    assert released(plain, below) == 0
    assert released(plain, at) == 1
    if below > lookback(fn):  # a history no longer than the lookback does not open
        assert released(opener, below) == 0
    assert released(opener, at) == 1
