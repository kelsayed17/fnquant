import dataclasses
import math
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pytest
from cases import WALK
from fnquant import ta
from fnquant._inputs import candle_tuple, unstable_pairs
from fnquant._settings import INDEX_MAX
from support import SPEC, assert_same_bits, expected

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType


def test_ma_type() -> None:
    assert fq.MAType.ALMA == 15
    assert len(fq.MAType) == 16


def test_candle_defaults() -> None:
    assert fq.CandleSettings().body_doji == (fq.RangeType.HIGH_LOW, 10, 0.1)


def test_candle_numbers_in_crate_order() -> None:
    """`candles=` reaches the crate as 33 numbers: each setting's range type, average period and factor, in order."""
    names = [s["name"] for s in SPEC["candle_settings"]]
    ranges = {"RealBody": 0, "HighLow": 1, "Shadows": 2}
    want = [n for s in SPEC["candle_settings"] for n in (ranges[s["range_type"]], s["avg_period"], s["factor"])]
    assert candle_tuple("CDLDOJI", fq.CandleSettings()) == tuple(want)
    near = names.index("near")
    want[3 * near : 3 * near + 3] = [2, 3, 2.5]
    near_shadows = fq.CandleSettings(near=fq.CandleSetting(fq.RangeType.SHADOWS, 3, 2.5))
    assert candle_tuple("CDLDOJI", near_shadows) == tuple(want)
    assert [field.name for field in dataclasses.fields(fq.CandleSettings)] == names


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
    assert unstable_pairs("EMA", ("EMA",), {"EMA": 20}) == [(5, 20)]
    assert unstable_pairs("EMA", ("EMA",), {fq.UnstableId.EMA: fq.AUTO_PREC_4}) == [(5, fq.AUTO_PREC_4)]
    assert unstable_pairs("EMA", ("EMA",), None) == []
    with pytest.raises(ValueError, match=r"(?s)EMA.*RSI"):
        unstable_pairs("EMA", ("EMA",), {"RSI": 1})
    with pytest.raises(ValueError, match="NOPE"):
        unstable_pairs("EMA", ("EMA",), {"NOPE": 1})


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
    """A wrong type is a `TypeError`, a value the crate refuses a `ValueError`, as for the parameters."""
    rb = fq.RangeType.REAL_BODY
    for bad in [(rb, 2.5, 1.0), (1.0, 2, 1.0), (rb, 2, "1.0"), (rb, "2", 1.0), (rb, 2, None), (rb, 2), 5, "abc"]:
        with pytest.raises(TypeError, match="body_long"):
            fq.CandleSettings(body_long=bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="body_long"):
        fq.CandleSettings(body_long=fq.CandleSetting(7, 2, 1.0))  # ty: ignore[invalid-argument-type]
    # a plain int that is a RangeType value, a numpy integer and a numpy float are accepted
    fq.CandleSettings(body_long=fq.CandleSetting(1, np.int64(2), np.float32(1.0)))  # ty: ignore[invalid-argument-type]


def test_candle_takes_a_plain_tuple() -> None:
    settings = fq.CandleSettings(body_doji=(fq.RangeType.SHADOWS, 3, 2.0))  # ty: ignore[invalid-argument-type]
    assert settings.body_doji == fq.CandleSetting(fq.RangeType.SHADOWS, 3, 2.0)
    assert settings.body_doji.avg_period == 3
    assert settings == fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.SHADOWS, 3, 2.0))
    o, h, lo, c = (WALK + k for k in (0.0, 1.0, -1.0, 0.5))
    want = expected("CDLDOJI", [o, h, lo, c], [], candles=candle_tuple("CDLDOJI", settings))[0]
    assert_same_bits(fq.cdldoji(o, h, lo, c, candles=settings), want)


@pytest.mark.parametrize(("range_type", "avg_period"), [(0, math.nan), (0, 2.5), (1.5, 2), (math.nan, 2), (0, 3e9)])
def test_testkit_rejects_inexact_candle_numbers(range_type: float, avg_period: float) -> None:
    numbers = (range_type, avg_period, 1.0, *(candle_tuple("CDLDOJI", fq.CandleSettings()) or ())[3:])
    with pytest.raises(ValueError, match="whole number"):
        fq._native._testkit.call("CDLDOJI", [np.ones(20)] * 4, [], [], numbers)


def unstable_forms(stream: ModuleType) -> dict[str, Callable[[dict[Any, Any]], object]]:
    """EMA with `unstable=` as a plain function, a graph node (one id, by name only) and a stream."""
    return {
        "plain": lambda unstable: fq.ema(WALK, 10, unstable=unstable),
        "node": lambda unstable: ta.ema(WALK, 10, **{f"ta_unstable_{k.lower()}": v for k, v in unstable.items()}),
        "stream": lambda unstable: stream.ema(WALK, 10, unstable=unstable).value,
    }


@pytest.mark.parametrize("form", ["plain", "node", "stream"])
@pytest.mark.parametrize("period", [20.7, 20.0, "20", None], ids=repr)
def test_unstable_period_must_be_an_integer(stream: ModuleType, form: str, period: object) -> None:
    with pytest.raises(TypeError, match=r"EMA.*integer"):
        unstable_forms(stream)[form]({"EMA": period})


@pytest.mark.parametrize("form", ["plain", "node", "stream"])
@pytest.mark.parametrize("period", [-1, INDEX_MAX + 1, fq.AUTO_PREC_4 - 1, fq.AUTO_PREC_8 + 1, 2**31, 2**64])
def test_unstable_period_must_be_in_range(stream: ModuleType, form: str, period: int) -> None:
    with pytest.raises(fq.TALibError) as caught:
        unstable_forms(stream)[form]({"EMA": period})
    assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
    assert f"EMA={period} (allowed 0..={INDEX_MAX}, fnquant.AUTO_PREC_4 or fnquant.AUTO_PREC_8)" in str(caught.value)


@pytest.mark.parametrize("form", ["plain", "node", "stream"])
def test_unstable_period_integer_types(stream: ModuleType, form: str) -> None:
    """As the integer parameters do, an `unstable` period takes any integer: numpy's, and bool."""
    run = unstable_forms(stream)[form]
    cases = [(np.int64(20), 20), (True, 1), (fq.AUTO_PREC_8, fq.AUTO_PREC_8)]
    if form != "stream":  # a stream needs history past the lookback, and INDEX_MAX's is longer than any
        cases.append((INDEX_MAX, INDEX_MAX))
    for period, same in cases:
        want = expected("EMA", [WALK], [10], [(fq.UnstableId.EMA.value, same)])[0]
        got = np.asarray(run({"EMA": period})).reshape(-1)  # a stream's value is the last bar's
        assert_same_bits(got, want[-1:] if form == "stream" else want)


@pytest.mark.parametrize("form", ["plain", "stream"])
def test_unstable_id_given_twice(stream: ModuleType, form: str) -> None:
    with pytest.raises(ValueError, match="EMA is given twice"):
        unstable_forms(stream)[form]({"EMA": 10, fq.UnstableId.EMA: 20})


@pytest.mark.parametrize("unstable", [[("EMA", 5)], "EMA", 0, [], ""], ids=repr)
def test_unstable_must_be_a_mapping(unstable: object) -> None:
    """Anything but a mapping or `None` is a `TypeError`, a falsy one included: it is not taken as no settings."""
    with pytest.raises(TypeError, match="EMA: unstable must map unstable ids or their names to periods, got"):
        fq.ema(WALK, 30, unstable=unstable)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("candles", [{}, fq.CandleSetting(fq.RangeType(0), 10, 0.1), (0, 10, 0.1)], ids=repr)
def test_candles_must_be_candle_settings(candles: object) -> None:
    with pytest.raises(TypeError, match="CDLDOJI: candles must be a CandleSettings, got"):
        fq.cdldoji(WALK, WALK, WALK, WALK, candles=candles)  # ty: ignore[invalid-argument-type]


def test_candle_settings_store_what_they_checked() -> None:
    """A tuple of an int, a numpy int and a numpy float is stored as a `RangeType`, an int and a float."""
    settings = fq.CandleSettings(body_doji=(1, np.int64(10), np.float32(0.25)))  # ty: ignore[invalid-argument-type]
    setting = settings.body_doji
    assert type(setting) is fq.CandleSetting
    assert setting.range_type is fq.RangeType(1)
    assert setting.range_type.name == fq.RangeType(1).name
    assert (type(setting.avg_period), type(setting.factor)) == (int, float)
    assert setting == (fq.RangeType(1), 10, 0.25)


def test_candle_factor_too_big_for_a_float() -> None:
    """An integer too big for a float is refused as not finite, a `ValueError`, not an `OverflowError`."""
    with pytest.raises(ValueError, match=r"body_doji\.factor must be finite and not negative, got inf"):
        fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType(1), 10, 10**400))


def test_candle_settings_repr_shows_what_differs() -> None:
    """The defaults read `CandleSettings()`, so a signature with them as its default stays short."""
    assert repr(fq.CandleSettings()) == "CandleSettings()"
    loose = fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType(1), 10, 0.2))
    assert repr(loose) == f"CandleSettings(body_doji={fq.CandleSetting(fq.RangeType(1), 10, 0.2)!r})"


def test_unknown_unstable_id_names_the_function() -> None:
    says = r"EMA: unknown unstable id 'ema'; it reads \['EMA'\], each as an UnstableId or its name"
    with pytest.raises(ValueError, match=says):
        fq.ema(WALK, 30, unstable={"ema": 5})
