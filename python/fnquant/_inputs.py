"""Input and settings helpers shared by every generated function."""

import operator
from collections.abc import Mapping
from dataclasses import fields
from typing import TYPE_CHECKING

import numpy as np

from fnquant._errors import TALibError
from fnquant._settings import AUTO_PREC_4, AUTO_PREC_8, DEFAULT_CANDLES, INDEX_MAX, CandleSettings, UnstableId

if TYPE_CHECKING:
    from numpy.typing import NDArray


# numpy's float64 dtype, in native byte order: an array of it has this very object as its dtype.
FLOAT64 = np.dtype(np.float64)


def doubles(x: object, function: str, name: str) -> NDArray[np.float64]:
    """`x` as a 1-D float64 array; numpy's refusal of it, or a shape that is not 1-D, names `function` and `name`."""
    if type(x) is np.ndarray and x.dtype is FLOAT64 and x.ndim == 1:  # already one: what most calls pass
        return x  # ty: ignore[invalid-explicit-return]  # its dtype is checked: a cast would cost a call
    if x is None:
        msg = f"{function}: {name} must be a 1-D array of numbers, got None"
        raise TypeError(msg)
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:  # OverflowError: an integer too big for a float
        msg = f"{function}: {name} must be a 1-D array of numbers: {error}"
        raise (TypeError if isinstance(error, TypeError) else ValueError)(msg) from error
    if a.ndim != 1:
        msg = f"{function}: {name} must be 1-D, got {a.ndim}-D"
        raise ValueError(msg)
    return a


def unstable_pairs(function: str, reads: tuple[str, ...], unstable: object) -> list[tuple[int, int]]:
    """The `(crate id, period)` pairs of an `unstable` mapping, checked as the integer parameters are.

    `None` is no settings, and anything but a mapping a `TypeError`. A key the function does not read, or an id given
    twice (by name and by `UnstableId`), is a `ValueError`; a period that is not an integer (bool is one) a
    `TypeError`; one outside 0..=INDEX_MAX that is not AUTO_PREC_4 or AUTO_PREC_8 a `TALibError` (`BadParam`), as the
    crate would refuse it.
    """
    if unstable is None:
        return []
    if not isinstance(unstable, Mapping):
        msg = f"{function}: unstable must map unstable ids or their names to periods, got {type(unstable).__name__}"
        raise TypeError(msg)
    pairs: dict[str, int] = {}
    for key, period in unstable.items():
        name = key.name if isinstance(key, UnstableId) else key
        if name not in UnstableId.__members__:
            reading = f"it reads {sorted(reads)}, each as an UnstableId or its name"
            msg = f"{function}: unknown unstable id {name!r}; {reading}"
            raise ValueError(msg)
        if name not in reads:
            msg = f"{function} does not read the unstable period {name}; it reads {sorted(reads) or 'none'}"
            raise ValueError(msg)
        if name in pairs:
            msg = f"{function}: the unstable period {name} is given twice"
            raise ValueError(msg)
        try:
            pairs[name] = operator.index(period)
        except TypeError:
            msg = f"{function}: the unstable period {name} must be an integer, got {period!r}"
            raise TypeError(msg) from None
        if not 0 <= pairs[name] <= INDEX_MAX and pairs[name] not in {AUTO_PREC_4, AUTO_PREC_8}:
            allowed = f"allowed 0..={INDEX_MAX}, fnquant.AUTO_PREC_4 or fnquant.AUTO_PREC_8"
            msg = f"{function}: bad parameter; unstable {name}={pairs[name]} ({allowed})"
            raise TALibError(msg, function, "BadParam")
    return [(UnstableId[name].value, period) for name, period in pairs.items()]


# The settings' names in field order. `dataclasses.astuple` would deep-copy each setting first, which took ten times
# as long as the call it configures.
CANDLE_FIELDS = tuple(field.name for field in fields(CandleSettings))


def candle_tuple(function: str, candles: CandleSettings | None) -> tuple[float, ...] | None:
    """The 33 numbers (range type, average period, factor per setting) in crate order.

    None for the defaults: none given, or the shared `DEFAULT_CANDLES` that every graph node defaults to.
    """
    if candles is None or candles is DEFAULT_CANDLES:
        return None
    if not isinstance(candles, CandleSettings):
        msg = f"{function}: candles must be a CandleSettings, got {type(candles).__name__}"
        raise TypeError(msg)
    numbers: list[float] = []
    for name in CANDLE_FIELDS:  # in field order, which is the crate's
        range_type, avg_period, factor = getattr(candles, name)
        numbers += (int(range_type), avg_period, factor)
    return tuple(numbers)
