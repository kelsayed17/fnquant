"""The independent references: `_testkit.call` and the placement for the functions, `_testkit.replay` for streams.

`call` is the crate's abstract API; `replay` drives the crate's stream types by name.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from numpy.typing import NDArray

if not hasattr(fq._native, "_testkit"):
    msg = "fnquant._native._testkit missing: build with --features testkit"
    raise ImportError(msg)

SPEC = json.loads((Path(__file__).parent.parent / "scripts" / "spec.json").read_text())
FUNCS = {f["name"]: f for f in SPEC["functions"]}


def result_name(fn: dict[str, Any]) -> str:
    """The NamedTuple a function with several outputs gives, in `fnquant` and in `fnquant.stream`: `MacdResult`."""
    return "".join(part.capitalize() for part in str(fn["name"]).split("_")) + "Result"


def assert_same_bits(a: NDArray, b: NDArray) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    assert (a.view(np.uint8) == b.view(np.uint8)).all()


def expected(
    name: str,
    inputs: list[NDArray[np.float64]],
    params: list[int | float],
    unstable: Sequence[tuple[int, int]] = (),
    candles: tuple[float, ...] | None = None,
) -> list[NDArray]:
    """The function's outputs at full length: leading bars with a NaN input are NaN (real) or 0 (integer).

    The parameters and settings go to the crate first, so a refusal raises whatever the data.
    """
    fq._native._testkit.lookback(name, params, list(unstable), candles)
    n = len(inputs[0])
    outputs = FUNCS[name]["outputs"]
    results = [np.full(n, np.nan) if o["kind"] == "real" else np.zeros(n, dtype=np.int32) for o in outputs]
    clean = ~np.isnan(np.stack(inputs)).any(axis=0)
    if not clean.any():
        return results
    begin = int(clean.argmax())
    out_beg, computed = fq._native._testkit.call(name, [a[begin:] for a in inputs], params, list(unstable), candles)
    for result, values, o in zip(results, computed, outputs, strict=True):
        first = begin + out_beg
        result[first : first + len(values)] = values + begin if o["index"] else values
    return results


@pytest.fixture
def stream() -> ModuleType:
    """The stream module, `fnquant.stream`."""
    return fq.stream


def replayed(
    name: str,
    history: list[NDArray[np.float64]],
    params: list[int | float],
    bars: Sequence[tuple[float, ...]],
    unstable: Sequence[tuple[int, int]] = (),
    candles: tuple[float, ...] | None = None,
) -> list[tuple[Any, Any, Any, tuple[int, int]]]:
    """The crate's stream opened on `history` (no leading NaN) and fed `bars`, per bar.

    Each bar is `(update, peek, value, out_range)`, a refused update or peek as its code's name. As the stream
    does: parameters and settings are refused first, whatever the data, then a history no longer than the
    lookback is `InsufficientHistory` (the crate says `OutOfRangeStartIndex` for an empty one).
    """
    lookback = fq._native._testkit.lookback(name, params, list(unstable), candles)
    if len(history[0]) <= lookback:
        msg = f"{name}: InsufficientHistory"
        raise fq.TALibError(msg, name, "InsufficientHistory")
    return fq._native._testkit.replay(name, history, params, list(unstable), candles, list(bars))
