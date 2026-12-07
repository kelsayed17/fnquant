# fnquant

TA-Lib's official Rust crate ([`ta-lib` 0.8.3](https://crates.io/crates/ta-lib)) for Python. All 237 functions, in
three forms:

- **Plain functions:** `fnquant.sma(close, 20)`, numpy in and numpy out.
- **An [fnloom](https://github.com/kelsayed17/fnloom) graph:** `fnquant.ta`, a module where every function is a node.
- **Streams:** `fnquant.stream`, one bar at a time.

The crate is the reference: fnquant passes its values through unchanged (index outputs count from the start of your
array).

## Install

```sh
pip install fnquant              # plain functions
pip install "fnquant[graph]"     # adds fnquant.ta, which needs fnloom >= 0.6
```

Python 3.14 and 3.15, each with its free-threaded build (3.14t, 3.15t). Wheels cover Linux (glibc and musl) on x86_64
and arm64, macOS on arm64 and x86_64, and Windows on x86_64 and arm64; elsewhere pip builds from source, which needs
Rust 1.88 or later.

Plain functions, graph nodes and opening a stream release the GIL while the crate computes, when that is long enough to
repay it, so threads run them in parallel on long series; the free-threaded builds run every call in parallel. The
Threads section says when, and what threads gain.

## Plain functions

Each function has Python ta-lib's name in lower case: `fq.sma` for `talib.SMA`. `fq.SMA` raises an `AttributeError`
that names `fnquant.sma`; `from fnquant import SMA` raises Python's own `ImportError`.

Inputs are anything numpy turns into a 1-D float64 array (lists, int arrays, pandas Series). Outputs are always numpy
arrays of the input's length, a pandas Series' too: its index is not kept, and output positions line up with the
input's. Five outputs describe another bar than the one they are written at, as the crate documents: FRACTAL's
`swinghigh` and `swinglow` flag the bar `rightbars` back, ICHIMOKU's `senkouspana` and `senkouspanb` are drawn
`kijunperiod` bars ahead, and DPO's value belongs to the bar `timeperiod // 2 + 1` back. Outputs are NaN (integer
outputs: 0) before the first value, over the function's lookback, and computation starts at the first bar where no input
is NaN. A NaN later on (a gap, such as one `pd.NA` in a nullable column) goes to the crate as it is, and what follows
depends on the function: SMA gives NaN from there on, while RSI gives 50.0 from there on, which hides the gap. Fill or
drop gaps first. A function with several outputs returns a NamedTuple of them in the crate's order (`fq.MacdResult` for
`fq.macd`), so `macd, macdsignal, macdhist = fq.macd(close)` unpacks it and `fq.macd(close).macdhist` reads one.

```python
import numpy as np
import fnquant as fq

rng = np.random.default_rng(0)
close = 100 + np.cumsum(rng.standard_normal(300))
open_, high, low = close * 0.999, close * 1.004, close * 0.996

sma = fq.sma(close, timeperiod=20)  # NDArray[float64]
macd = fq.macd(close)  # fq.MacdResult, a NamedTuple: macd, macdsignal, macdhist
top = fq.maxindex(close, 30)  # NDArray[int32], indices into `close`
assert len(sma) == len(close) and macd._fields == ("macd", "macdsignal", "macdhist")
assert close[top[-1]] == close[-30:].max()
```

Errors are `fnquant.TALibError`, a `ValueError` naming the function and the parameter's range, for any value out of
range (an integer past i32, or too big for a float, included). A parameter of the wrong type, such as a float for an
integer, raises `TypeError`; bool and numpy integers are integers. As in the crate, an integer parameter of `-2**31` and
a real one of `-4e37` (C's `TA_INTEGER_DEFAULT` and `TA_REAL_DEFAULT`) mean "use the default": `fq.sma(x, -2**31)` is
`fq.sma(x)`, and `fq.bbands(x, nbdevup=-4e37)` is accepted though outside the documented range. The crate computes at
most 100,000,001 bars after the leading NaN: a longer series is a `TALibError` with code `OutOfRangeEndIndex`.

## Settings

Every setting the crate has is reachable per call, as keyword-only arguments on the functions that can read them.
Nothing is global.

**Unstable periods.** `unstable=` maps an id (or its name) to a period: an integer in `0..=100_000_000` (the
crate's `INDEX_MAX`), or `AUTO_PREC_4` or `AUTO_PREC_8`, the crate's automatic stabilisation. Another type raises
`TypeError`, another value `TALibError`. An id the function can never read, or one given twice (by name and by
`UnstableId`), raises `ValueError`.

```python
fq.ema(close, 30, unstable={"EMA": 20})
fq.ema(close, 30, unstable={fq.UnstableId.EMA: fq.AUTO_PREC_4})
```

**Candle settings.** `candles=` takes a whole `CandleSettings`, a frozen dataclass of eleven `CandleSetting(range_type,
avg_period, factor)` with the crate's defaults; a plain 3-tuple, or numpy numbers, are taken at run time (type checkers
want a `CandleSetting` of a `RangeType`, an `int` and a `float`), and either is stored as that. A wrong type (an
`avg_period` that is not an integer, a `factor` that is not a number) raises `TypeError`, a value the crate refuses
`ValueError`.

```python
loose = fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.HIGH_LOW, 10, 0.2))
dojis = fq.cdldoji(open_, high, low, close, candles=loose)  # NDArray[int32]
assert len(dojis) == len(close)
```

## Streams

`fnquant.stream` has a constructor per function, with the plain function's arguments, over the crate's own stream
types. A stream opens on a history and then takes one bar at a time.

```python
import copy

s = fq.stream.sma(close[:-1], timeperiod=20)  # opens on the history; leading NaN skipped
assert s.value == fq.sma(close[:-1], 20)[-1]  # the latest output: float, int, or a NamedTuple
forming = s.peek(close[-1])  # what this bar would give; the stream is unchanged
assert s.update(close[-1]) == forming == fq.sma(close, 20)[-1]  # takes the bar, returns the new output
assert s.out_range == (19, len(close) - 19)  # OutRange(begidx, nbelement), begidx into the history

m = fq.stream.macd(close[:-1])
line, signal, hist = m.update(close[-1])  # fq.stream.MacdResult, a NamedTuple of floats
fork = copy.copy(m)  # an independent stream in the same state; copy.deepcopy too
doji = fq.stream.cdldoji(open_[:-1], high[:-1], low[:-1], close[:-1])
doji.update(open_[-1], high[-1], low[-1], close[-1])  # price inputs are separate arguments, in input order
```

- Parameters and settings (`unstable=`, `candles=`) are taken at open and fixed for the stream's life.
- A bar's numbers are Python's or numpy's. A NaN or infinite one (or an integer too big for a float) is refused with
  `TALibError` (code `BadParam`, naming the input) and changes nothing. The stream does not count it, so
  `out_range` and the index outputs (MAXINDEX, MININDEX, MINMAXINDEX, ZIGZAG's `pivotidx`) count the bars it took,
  and after a refusal they run a bar behind a record of the feed that keeps the refused bar. A history no longer
  than the lookback is `InsufficientHistory`.
- A stream counts at most 100,000,001 bars, its history included. Past that, every `update` is refused with code
  `OutOfRangeEndIndex`: open a new stream on recent bars.
- A gap (or an infinity) in the history goes to the crate as it is, and a stream can then part from the plain function,
  as Python ta-lib's stream handles do. So can a value that overflows inside a stream, such as CRSI's on bars hundreds
  of orders of magnitude apart. Some, such as STOCH and MACDEXT, refuse every later bar with `BadParam`. Fill or drop
  gaps first.
- A stream is not for two threads at once: a clash raises `RuntimeError`. Streams do not pickle.

## The graph

`fnquant.ta` has a node per function, so `fnloom.build(ta)` builds with no wiring (build `fnquant.ta`, not the package
`fnquant`, which is no graph module). Series are `open`, `high`, `low`,
`close`, `volume`, the generic `real`, `real0` and `real1` (the functions of two series) and `periods` (`mavp`);
parameters are `<function>_<parameter>`; a multi-output function has one node per output (`macd_macdhist`); settings
are inputs (`ta_unstable_<id>` with the id in lower case, such as `ta_unstable_ema`, and `ta_candles`).

fnloom checks every input against its node's annotation, so the graph takes less than the plain functions do: series
are numpy arrays (not lists or pandas Series), real parameters floats (`2.0`, not `2`), integer parameters Python ints
(not numpy integers), and `ta_candles` a `CandleSettings`; anything else is fnloom's `ValueError`.

```python
import fnloom
from fnloom import source, value
from fnquant import ta

dag = (
    fnloom.Builder()
    .with_modules(ta)
    .with_functions(fnloom.node(ta.sma, name="sma_50", bind={"sma_timeperiod": value(50)}))  # a second SMA
    .with_modules(ta, namespace="fast", bind={"macd_fastperiod": value(5)})  # a second MACD
    .with_modules(ta, namespace="of_sma", bind={"real": source("sma")})  # indicators of the SMA
    .build()
)
out = dag.execute(["sma", "sma_50", "macd_macdhist", "fast.macd_macdhist", "of_sma.sma"], inputs={"real": close})
assert len(out["sma_50"]) == len(close)
```

Rules for more instances:

- An extra instance of a **single-output** node is `fnloom.node(ta.f, name=..., bind=...)`.
- An extra instance of a **multi-output** node is a namespace, which copies its output nodes with it.
- `@parameterize` goes in **your own module, over the plain functions**, never on `ta`'s functions: fnloom records the
  rows on the function itself, so it would change `ta` for everything in the process.
- Inputs are not namespaced, so a namespace shares settings inputs unless `bind=` gives it its own.

Your own module, with your own edge names:

```python
from fnloom import extract_fields, parameterize, value


@parameterize(sma_20={"timeperiod": value(20)}, sma_50={"timeperiod": value(50)})
def close_sma(close: np.ndarray, timeperiod: int) -> np.ndarray:
    """SMA of the close over {timeperiod} bars."""
    return fq.sma(close, timeperiod)


@extract_fields("macd", "macdsignal", "macdhist")  # nodes named by key, so the producer
def macd_lines(close: np.ndarray) -> dict[str, np.ndarray]:  # needs another name than `macd`
    return fq.macd(close)._asdict()
```

## Correctness

Every function matches the crate's own call bit for bit, on tables of edge cases (NaN, infinities, signed zeros, flat
and tiny and huge series, the lookback edge, every parameter's limits and every list value) and under a nightly
Hypothesis run. Every stream matches the crate's own stream type bit for bit, bar by bar, and on a gap-free history
gives the plain function's values, overflows inside it aside. The crate is the reference, so Python `ta-lib` is only
compared against, not held to: a nightly job compares every function at its defaults on the test datasets, and publishes
the differences, on Linux (x86_64 and arm64), macOS (Apple Silicon) and Windows (x86_64). On x86_64 Linux and x86_64
Windows it finds none. On Apple Silicon nine maths functions (ATAN, COS, COSH, EXP, LN, LOG10, SIN, SINH, TAN) differ in
their last bits, because `ta-lib` uses vForce there. On arm64, Linux and macOS alike, `ZIGZAG` can differ by `inf` on a
series with a NaN inside it (not only leading). fnquant gives the crate's answer.

## Threads

- Plain functions, graph nodes and opening a stream release the GIL while the crate computes when the computation is
  expected to outlast, by 5 µs or more, the copies the call makes with the GIL held. The estimate comes from each
  function's cost per bar at its default parameters, measured once (`scripts/costs.json`). That is from 32 to 110 bars
  for the slowest functions, such as the Hilbert transforms, MAMA and PERCENTRANK, about 1,650 bars for RSI and 3,250
  for SMA. The 14 cheapest, such as ADD, DIV and the price transforms, whose computation takes no longer than their
  copies, release it only from 100,000 bars. Shorter calls keep the GIL, as a stream's `update`, `peek` and `value`
  do.
- On the GIL build, threads run the calls that release it in parallel: with four threads, each on its own series,
  HT_PHASOR and MAMA run about 3.3 times as fast as with one at 200 bars, and SMA, RSI and KAMA about 3.5 times at
  10,000 bars. Just past its threshold a call is near the break-even: four threads can run it slower than one, and they
  gain more the longer the series. On a series repeated call after call, as in a benchmark, a function whose branches
  follow the prices (the candle patterns, OBV, WAD, SAR, SIN) computes faster than its cost says, so its threshold comes
  early there. Threads take turns at the calls that keep the GIL. Each call copies its inputs and makes its outputs with
  the GIL held, so the 14 cheapest gain little from threads at any length: from 100,000 bars, four threads ran them at
  0.7 to 1.7 times one thread's speed.
- The threshold is an estimate, at the defaults and on typical prices. Parameters that move a call's cost move the
  length at which releasing pays, and the threshold does not follow them: MAMA as an MA type makes a call 7 to 76
  times dearer, and so do long periods of PERCENTRANK, MEDIAN, PERCENTILE, ALMA, AVGDEV, AROON and CRSI's rank period,
  and MAVP's periods, while short ones make it cheaper. A candlestick pattern's cost follows how often the prices form
  it. So `fq.percentrank(x, 2)`, 30 times cheaper than at its default period, releases the GIL on a 0.2 µs
  computation, where four threads run at a fifth of one thread's speed, and `fq.apo(x, matype=fq.MAType.MAMA)` keeps
  it for about 0.3 ms a call at 3,000 bars.
- On the free-threaded builds, threads run every call in parallel: with four threads at 100 bars, SMA and ADD run
  two to three times as fast as with one, each thread on its own arrays.
- A call copies its inputs before it computes. If another thread writes to an input during the copy, the call can
  see a mix of old and new values, as numpy's own copy would; later writes do not reach it.

## Speed

`scripts/bench.py` times every function, and a few streams, against Python ta-lib on your machine (in a dev
environment, `uv run --no-sync --with ta-lib==0.8.3.post1 python scripts/bench.py`). It times ta-lib's own functions:
with pandas or polars installed, ta-lib wraps each in Python, which adds about 0.4 µs a call. On an Apple Silicon Mac
with Python 3.14:

- A plain function's median time is 1.1 to 1.2 times ta-lib's at 10,000 and 1,000,000 bars, and 1.5 times at 100
  bars. Each input costs a call about 0.12 µs more than in ta-lib, to check and copy it, which shows on short series:
  the cheap functions of four price inputs, such as AVGPRICE, take up to two and a half times ta-lib's time at 100
  bars.
- The copy lets a call release the GIL safely. On long series it takes about as long as the cheapest functions
  compute, so ADD and DIV take two and a half to three times ta-lib's time at a million bars.
- PERCENTRANK, and CRSI, which calls it, take about ten times ta-lib's time. fnquant builds the crate with integer
  overflow checks, and those two slow down most under them.
- On Apple Silicon ta-lib's maths functions use vForce, so they run several times faster there (SIN about five times).
- A stream's `update` takes about half ta-lib's time with one output (about 30 ns), and about 1.5 times with several
  (130 to 145 ns), which build a NamedTuple.
- On the free-threaded 3.14t the same holds from 10,000 bars. At 100 bars the median is 2 times, and a stream's
  `update` takes about ta-lib's time with one output and about 1.9 times with several.

## Known limits

- In an editable install, or any copy outside a `site-packages` or `dist-packages` directory, fnloom walks fnquant as
  your code and runs every graph node uncached. Installed wheels cache normally.
- A call that cannot get the memory for its inputs' copy or its outputs ends the process, as Rust does on a failed
  allocation, where numpy raises `MemoryError`. The crate's own buffers are allocated the same way.

## Stability

The names come from TA-Lib and stay: the functions, their parameters and defaults, and their outputs. Until 1.0, a
minor release (0.x) may change anything else. A test pins every public name (`tests/test_public_api.py`), so no change
to them is an accident. `max`, `min` and `sum` are public but not in the `__all__` of `fnquant` or `fnquant.stream`, so
a star-import leaves the builtins alone; `fnquant.ta` lists them, since fnloom builds only a module's listed functions.

## Licence

Apache-2.0. The crate (BSD-3-Clause) and the crates it and the bindings depend on (ta-lib-dispatch, BSD-3-Clause;
rust-numpy, BSD-2-Clause; PyO3 and others, MIT) are linked into every wheel; their notices are in
[`NOTICE`](https://github.com/kelsayed17/fnquant/blob/main/NOTICE). The musllinux wheels also carry GCC's
`libgcc_s.so.1`, under GPL-3.0-or-later with the GCC Runtime Library Exception.

## Upgrading TA-Lib

For maintainers. The crate is pinned exactly (`ta-lib = "=0.8.3"` in the workspace `Cargo.toml`).

1. Bump the pin and run `cargo update -p ta-lib`. Then bump the `ta_lib` version string in
   `crates/dump-spec/src/main.rs` (it becomes `TA_LIB_VERSION`), the expectation in `tests/test_module.py` and the
   version in this README's first line and at the top of this section, and run `python scripts/notice.py` to
   regenerate `NOTICE` (any linked crate's licence; `scripts/check.sh` fails while it is stale).
2. `dump-spec` carries a hand list of the crate's 33 unstable ids, because `FuncUnstId` is not iterable. Check it
   against `FuncUnstId` in the new version.
3. `scripts/gen.py` carries a hand list, `RULES`, of the functions whose in-range parameters the crate refuses in
   combination (FRAMA, MAVP, SQZMOM); the crate's source marks each such check "a call that cannot run". It carries
   another, `SHIFTS`, of what each output the crate shifts describes (DPO, FRACTAL, ICHIMOKU), from each function's
   `<function>_display_shift`. Check both against the new version.
4. `cargo run -p dump-spec --release -- scripts/spec.json`, then `python scripts/gen.py`. Rebuild the dev environment
   with the two `uv sync` commands of `scripts/check.sh` (check.sh itself stops at the new `spec.json` until it is
   staged). Then run `python scripts/costs.py`, which measures each function's cost per bar (from which `gen.py`
   sets where its calls release the GIL), and `python scripts/gen.py` again.
5. Move the `ta-lib==` pins of the comparisons (`scripts/bench.py`, `scripts/talib_report.py`, `nightly.yml`, this
   README's Speed section and CONTRIBUTING's pinned tools) to the Python ta-lib of the same TA-Lib version.
6. Rewrite the public API snapshot, which holds `TA_LIB_VERSION` and every signature:
   `FNQUANT_UPDATE_API=1 pytest tests/test_public_api.py`. Review the diff (new or changed functions, parameters,
   `reads`, the snapshot), stage the regenerated files (`git add`), and run `scripts/check.sh`.
