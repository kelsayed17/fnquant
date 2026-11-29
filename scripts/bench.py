"""Time fnquant against Python ta-lib, and print a Markdown summary.

A measurement, not a gate. Run it in a dev environment, with ta-lib installed (it is not a dev dependency):

    uv run --no-sync --with ta-lib==0.8.3.post1 python scripts/bench.py [report.md]

Plain functions: every function both libraries have, at its defaults, on inputs built from one random walk per length
(`tests/cases.py` builds them, as for the tests). Streams: one bar into a stream opened on 1,000 bars. Each time is the
best of five repeats, the least disturbed; a ratio is fnquant's time over ta-lib's, so below 1 is faster.

With pandas or polars installed, as in a dev environment, ta-lib wraps each function in Python so that it takes a
Series. That wrapper costs about 0.4 µs a call, so ta-lib's own function, the one inside it, is what is timed.
"""

import importlib
import json
import platform
import statistics
import sys
import timeit
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
inputs_for: Any = importlib.import_module("cases").inputs_for

BARS = (100, 10_000, 1_000_000)
STREAMS = ("SMA", "EMA", "RSI", "MACD", "BBANDS", "STOCH", "ATR", "CDLDOJI", "CDLENGULFING")
REPEATS = 5
TARGET = 0.02  # seconds per repeat, so a fast call is timed over many calls


def per_call(call: Callable[[], object]) -> float:
    """Seconds per call: the best of REPEATS repeats, each of enough calls to take about TARGET seconds."""
    once = min(timeit.repeat(call, number=1, repeat=3))
    number = max(1, round(TARGET / max(once, 1e-9)))
    return min(timeit.repeat(call, number=number, repeat=REPEATS)) / number


def walk(n: int) -> np.ndarray:
    """A positive random walk of `n` bars."""
    return 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(n).standard_normal(n)))


def unwrapped(function: Any) -> Any:  # noqa: ANN401
    """ta-lib's own function, inside the wrapper ta-lib puts around it when pandas or polars is installed."""
    return getattr(function, "__wrapped__", function)


def plain(funcs: list[dict[str, Any]], talib: Any) -> list[str]:  # noqa: ANN401
    """The plain-function section: per length, the spread of ratios and the functions furthest from ta-lib."""
    lines = [
        f"## Plain functions ({len(funcs)} that both have)",
        "",
        "| Bars | Median ratio | Middle 80% | Slowest vs ta-lib | fnquant, all | ta-lib, all |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for n in BARS:
        x = walk(n)
        ratios: dict[str, float] = {}
        ours_total = theirs_total = 0.0
        for fn in funcs:
            series = inputs_for(fn, x)
            ours = per_call(partial(getattr(fq, fn["py"]), *series))
            theirs = per_call(partial(unwrapped(getattr(talib, fn["name"])), *series))
            ratios[fn["name"]] = ours / theirs
            ours_total += ours
            theirs_total += theirs
        ordered = sorted(ratios.values())
        deciles = statistics.quantiles(ordered, n=10)
        slowest = ", ".join(f"{k} {v:.2f}" for k, v in sorted(ratios.items(), key=lambda kv: -kv[1])[:3])
        lines.append(
            f"| {n:,} | {statistics.median(ordered):.2f} | {deciles[0]:.2f}-{deciles[-1]:.2f} | {slowest} "
            f"| {ours_total * 1e3:.3g} ms | {theirs_total * 1e3:.3g} ms |"
        )
    return [*lines, ""]


def streams(by_name: dict[str, dict[str, Any]], talib_stream: Any) -> list[str]:  # noqa: ANN401
    """The stream section: one `update` on a stream opened on 1,000 bars."""
    lines = [
        "## Streams: one `update` on a stream opened on 1,000 bars",
        "",
        "| Function | fnquant | ta-lib | Ratio |",
        "| --- | --- | --- | --- |",
    ]
    x = walk(1001)
    for name in STREAMS:
        fn = by_name[name]
        series = inputs_for(fn, x)
        history = [s[:-1] for s in series]
        bar = [float(s[-1]) for s in series]
        ours = per_call(partial(getattr(fq.stream, fn["py"])(*history).update, *bar))
        theirs = per_call(partial(getattr(talib_stream, name)(*history).update, *bar))
        lines.append(f"| {name} | {ours * 1e9:.0f} ns | {theirs * 1e9:.0f} ns | {ours / theirs:.2f} |")
    return [*lines, ""]


def report() -> str:
    """The whole Markdown report."""
    talib: Any = importlib.import_module("talib")  # absent from the dev group on purpose
    talib_stream: Any = importlib.import_module("talib.stream")
    funcs = json.loads((ROOT / "scripts" / "spec.json").read_text())["functions"]
    both = [f for f in funcs if hasattr(talib, f["name"])]
    gil = "GIL" if sys._is_gil_enabled() else "free-threaded"  # noqa: SLF001  # the documented way to ask
    head = [
        f"# fnquant {fq.__version__} vs Python ta-lib {talib.__version__}: time per call",
        "",
        (
            f"Python {platform.python_version()} ({gil}) on {platform.system()} {platform.machine()}. Best of "
            f"{REPEATS} repeats; a ratio is fnquant's time over ta-lib's, so below 1 is faster. ta-lib's functions are "
            "timed without the wrapper it adds when pandas or polars is installed."
        ),
        "",
    ]
    return "\n".join([*head, *plain(both, talib), *streams({f["name"]: f for f in both}, talib_stream)])


if __name__ == "__main__":
    text = report()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(text)
