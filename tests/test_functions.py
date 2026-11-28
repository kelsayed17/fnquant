"""The plain functions against the oracle, bit for bit, plus the wrapper's own edges."""

import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pandas as pd
import pytest
from cases import WALK, datasets, inputs_for, ohlc, param_cases
from fnquant._inputs import candle_tuple
from fnquant._settings import INDEX_MAX
from support import FUNCS, SPEC, assert_same_bits, expected

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Every generated function.
SLICE = [f for f in FUNCS.values() if hasattr(fq, f["py"])]


def call(fn: dict[str, Any], inputs: list[Any], params: list[int | float], **settings: object) -> Any:  # noqa: ANN401
    return getattr(fq, fn["py"])(*inputs, *params, **settings)


def arrays(out: Any) -> list[Any]:  # noqa: ANN401
    """A call's outputs in crate order: a several-output function returns a dict."""
    return list(out.values()) if isinstance(out, dict) else [out]


def test_slice() -> None:
    assert {f["name"] for f in SLICE} >= {"EMA", "SIN", "CDLDOJI", "MAXINDEX", "MACD"}


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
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
@pytest.mark.parametrize("fn", [f for f in SLICE if f["reads"]["unstable"]], ids=lambda f: f["name"])
def test_unstable(fn: dict[str, Any], period: int) -> None:
    params = [p["default"] for p in fn["params"]]
    pairs = [(UNSTABLE_IDS[name], period) for name in fn["reads"]["unstable"]]
    got = call(fn, [WALK], params, unstable=dict.fromkeys(fn["reads"]["unstable"], period))
    for g, w in zip(arrays(got), expected(fn["name"], [WALK], params, unstable=pairs), strict=True):
        assert_same_bits(g, w)
    by_enum = call(fn, [WALK], params, unstable={fq.UnstableId[name]: period for name in fn["reads"]["unstable"]})
    for g, w in zip(arrays(by_enum), arrays(got), strict=True):
        assert_same_bits(g, w)
    assert any(
        not np.array_equal(g, d, equal_nan=True)
        for g, d in zip(arrays(got), arrays(call(fn, [WALK], params)), strict=True)
    )


def test_refuses_unread_setting() -> None:
    with pytest.raises(ValueError, match="RSI"):
        fq.ema(WALK, unstable={"RSI": 3})
    with pytest.raises(TypeError):
        fq.sin(WALK, unstable={})  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        fq.ema(WALK, candles=fq.CandleSettings())  # ty: ignore[unknown-argument]


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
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
    assert_same_bits(fq.ema(WALK, np.int64(10)), reference)  # ty: ignore[invalid-argument-type]
    assert_same_bits(fq.ema(WALK, timeperiod=10), reference)
    assert_same_bits(fq.ema(WALK, True), fq.ema(WALK, 1))  # noqa: FBT003  # bool is an int
    with pytest.raises(TypeError):
        fq.ema(WALK, 10.0)  # ty: ignore[invalid-argument-type]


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


def test_exports() -> None:
    names = {"ema", "sin", "cdldoji", "maxindex", "macd", "MACD", "TALibError", "CandleSettings"}
    assert names | {"TA_LIB_VERSION", "__version__"} <= set(fq.__all__)
    assert "_native" not in fq.__all__
    assert fq.__all__ == sorted(fq.__all__, key=lambda n: (not n.isupper(), not n[:1].isupper(), n))


def test_cdldoji_matches_default_candles() -> None:
    xs = ohlc(WALK)
    assert_same_bits(fq.cdldoji(*xs, candles=fq.CandleSettings()), fq.cdldoji(*xs))


def test_candles() -> None:
    xs = ohlc(WALK)
    custom = fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.HIGH_LOW, 10, 0.5))
    numbers = candle_tuple(custom)
    got = fq.cdldoji(*xs, candles=custom)
    assert_same_bits(got, expected("CDLDOJI", xs, [], candles=numbers)[0])
    assert not np.array_equal(got, fq.cdldoji(*xs))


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


def test_macd_typeddict() -> None:
    keys = ["macd", "macdsignal", "macdhist"]
    assert list(fq.macd(WALK)) == keys
    assert list(fq.MACD.__annotations__) == keys
    assert_same_bits(fq.macd(WALK)["macdhist"], expected("MACD", [WALK], [12, 26, 9])[2])
    got = fq.macd(WALK, unstable={"EMA": 20})
    assert not np.array_equal(got["macd"], fq.macd(WALK)["macd"], equal_nan=True)
