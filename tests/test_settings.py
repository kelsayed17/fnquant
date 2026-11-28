import math

import fnquant as fq
import numpy as np
import pytest
from fnquant._inputs import candle_tuple, unstable_pairs
from support import expected


def test_ma_type() -> None:
    assert fq.MAType.ALMA == 15
    assert len(fq.MAType) == 16


def test_candle_defaults() -> None:
    assert fq.CandleSettings().body_doji == (fq.RangeType.HIGH_LOW, 10, 0.1)


def test_candle_frozen_and_hashable() -> None:
    settings = fq.CandleSettings()
    assert hash(settings) == hash(fq.CandleSettings())
    with pytest.raises(AttributeError):
        settings.near = fq.CandleSetting(fq.RangeType.HIGH_LOW, 1, 1.0)  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(("avg_period", "factor"), [(-1, 1.0), (1, math.nan), (1, -1.0), (1, math.inf)])
def test_candle_validation(avg_period: int, factor: float) -> None:
    with pytest.raises(ValueError, match="body_long"):
        fq.CandleSettings(body_long=fq.CandleSetting(fq.RangeType.REAL_BODY, avg_period, factor))


def test_candle_zero_factor_accepted() -> None:
    fq.CandleSettings(body_long=fq.CandleSetting(fq.RangeType.REAL_BODY, 0, 0.0))


def test_unstable_pairs() -> None:
    assert unstable_pairs("EMA", frozenset({"EMA"}), {"EMA": 20}) == [(5, 20)]
    assert unstable_pairs("EMA", frozenset({"EMA"}), {fq.UnstableId.EMA: fq.AUTO_PREC_4}) == [(5, fq.AUTO_PREC_4)]
    assert unstable_pairs("EMA", frozenset({"EMA"}), None) == []
    with pytest.raises(ValueError, match=r"(?s)EMA.*RSI"):
        unstable_pairs("EMA", frozenset({"EMA"}), {"RSI": 1})
    with pytest.raises(ValueError, match="NOPE"):
        unstable_pairs("EMA", frozenset({"EMA"}), {"NOPE": 1})


def test_testkit_present() -> None:
    assert hasattr(fq._native, "_testkit"), "fnquant._native._testkit missing: build with --features testkit"


def test_testkit_oracle_sma() -> None:
    beg, outs = fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [3], [], None)
    assert beg == 2
    assert [o.tolist() for o in outs] == [[2.0, 3.0, 4.0]]


def test_testkit_errors() -> None:
    with pytest.raises(fq.TALibError) as caught:
        fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [0], [], None)
    assert (caught.value.function, caught.value.code) == ("SMA", "BadParam")
    with pytest.raises(ValueError, match="NOPE"):
        fq._native._testkit.call("NOPE", [], [], [], None)
    with pytest.raises(ValueError, match="id"):
        fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [3], [(99, 1)], None)


def test_testkit_lookback() -> None:
    assert fq._native._testkit.lookback("SMA", [3], [], None) == 2
    assert fq._native._testkit.lookback("EMA", [10], [(fq.UnstableId.EMA.value, 5)], None) == 14
    with pytest.raises(fq.TALibError) as caught:
        fq._native._testkit.lookback("SMA", [0], [], None)
    assert (caught.value.function, caught.value.code) == ("SMA", "BadParam")
    with pytest.raises(fq.TALibError) as caught:
        fq._native._testkit.lookback("EMA", [10], [(fq.UnstableId.EMA.value, 2**31 - 1)], None)
    assert caught.value.code == "BadParam"


def test_expected_refuses_bad_params_on_empty_input() -> None:
    with pytest.raises(fq.TALibError):
        expected("SMA", [np.empty(0)], [0])


def test_expected_places_leading_nan() -> None:
    (out,) = expected("SMA", [np.array([math.nan, 1.0, 2.0, 3.0, 4.0])], [3])
    assert out.tolist()[3:] == [2.0, 3.0]
    assert all(math.isnan(v) for v in out[:3])


def test_candle_rejects_non_integer_and_bad_range_type() -> None:
    rb = fq.RangeType.REAL_BODY
    with pytest.raises(ValueError, match="body_long"):
        fq.CandleSettings(body_long=fq.CandleSetting(rb, 2.5, 1.0))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="body_long"):
        fq.CandleSettings(body_long=fq.CandleSetting(7, 2, 1.0))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="body_long"):
        fq.CandleSettings(body_long=fq.CandleSetting(1.0, 2, 1.0))  # ty: ignore[invalid-argument-type]
    # a plain int that is a RangeType value, and a numpy integer, are accepted
    fq.CandleSettings(body_long=fq.CandleSetting(1, np.int64(2), 1.0))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(("range_type", "avg_period"), [(0, math.nan), (0, 2.5), (1.5, 2), (math.nan, 2), (0, 3e9)])
def test_testkit_rejects_inexact_candle_numbers(range_type: float, avg_period: float) -> None:
    numbers = (range_type, avg_period, 1.0, *(candle_tuple(fq.CandleSettings()) or ())[3:])
    with pytest.raises(ValueError, match="whole number"):
        fq._native._testkit.call("CDLDOJI", [np.ones(20)] * 4, [], [], numbers)
