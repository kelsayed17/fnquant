"""Input and settings helpers shared by every generated function."""

from dataclasses import astuple
from typing import TYPE_CHECKING

import numpy as np

from fnquant._settings import CandleSettings, UnstableId

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


def doubles(x: object, name: str) -> NDArray[np.float64]:
    """`x` as a 1-D float64 array."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        msg = f"{name} must be 1-D, got {a.ndim}-D"
        raise ValueError(msg)
    return a


def unstable_pairs(
    function: str, reads: frozenset[str], unstable: Mapping[str | UnstableId, int] | None
) -> list[tuple[int, int]]:
    """The `(crate id, period)` pairs of an `unstable` mapping; a key the function does not read is an error."""
    pairs = []
    for key, period in (unstable or {}).items():
        name = key.name if isinstance(key, UnstableId) else key
        if name not in UnstableId.__members__:
            msg = f"unknown unstable id {name!r}"
            raise ValueError(msg)
        if name not in reads:
            msg = f"{function} does not read the unstable period {name}; it reads {sorted(reads) or 'none'}"
            raise ValueError(msg)
        pairs.append((UnstableId[name].value, int(period)))
    return pairs


def candle_tuple(candles: CandleSettings | None) -> tuple[float, ...] | None:
    """The 33 numbers (range type, average period, factor per setting) in crate order, or None for the defaults."""
    if candles is None:
        return None
    numbers: list[float] = []
    for range_type, avg_period, factor in astuple(candles):  # in field order, which is the crate's
        numbers += (int(range_type), avg_period, factor)
    return tuple(numbers)
