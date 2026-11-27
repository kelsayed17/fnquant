import math

import fnquant as fq
import numpy as np
import pytest
from fnquant._inputs import unstable_pairs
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


# absent from release wheels
needs_testkit = pytest.mark.skipif(not hasattr(fq._native, "_testkit"), reason="built without the testkit feature")


@needs_testkit
def test_testkit_oracle_sma() -> None:
    beg, outs = fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [3], [], None)
    assert beg == 2
    assert [o.tolist() for o in outs] == [[2.0, 3.0, 4.0]]


@needs_testkit
def test_testkit_errors() -> None:
    with pytest.raises(fq.TALibError) as caught:
        fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [0], [], None)
    assert (caught.value.function, caught.value.code) == ("SMA", "BadParam")
    with pytest.raises(ValueError, match="NOPE"):
        fq._native._testkit.call("NOPE", [], [], [], None)
    with pytest.raises(ValueError, match="id"):
        fq._native._testkit.call("SMA", [np.arange(1.0, 6.0)], [3], [(99, 1)], None)


@needs_testkit
def test_expected_places_leading_nan() -> None:
    (out,) = expected("SMA", [np.array([math.nan, 1.0, 2.0, 3.0, 4.0])], [3])
    assert out.tolist()[3:] == [2.0, 3.0]
    assert all(math.isnan(v) for v in out[:3])
