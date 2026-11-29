# fnquant: TA-Lib's Rust crate for Python, as plain functions, streams and an fnloom graph

Status: the design that 0.1.0 and 0.2.0 were built from, written on 2026-11-27. It is not kept up to date: the README
describes what shipped, and where the two differ, the README is right. This design replaced the 2026-11-23 "talib
graph mirror" design in fnquant-kernels, which is abandoned.

## Intent

`fnquant` is a public Python library over `ta-lib` 0.8.3, TA-Lib's official Rust crate (crates.io, BSD-3-Clause). It
gives Python all 237 TA-Lib functions in three forms, generated from the crate's own metadata:

- **Plain functions:** `fnquant.sma(real, timeperiod=30)`, numpy in and numpy out.
- **Streams:** `fnquant.stream.sma(history, timeperiod=30)`, opened on history and fed one bar at a time.
- **The fnloom graph:** `fnquant.ta`, a module where every function is a node and `fnloom.build(ta)` builds with no
  wiring.

Decided by the maintainer: a wrapper over the Rust crate 0.8.3, native fnloom design, `@parameterize` for instances
in your own module, a ready-made graph module too, streaming included, the crate as the reference for correctness,
native bindings generated per function, and a new public repo `kelsayed17/fnquant`.

**Why** (proposed reading, not stated): TA-Lib's whole function set in Python without a C library, shaped for fnloom
graphs and for live per-bar use.

## Goals

- All 237 functions of the crate's `abstract_api::FUNCS`, in all three forms.
- Every setting the crate has is reachable per call: every parameter, every `matype` (0-15), the 33 live
  unstable-period ids including the crate's auto-precision values, and the 11 candle settings.
- The numbers are the crate's: for the same inputs and settings, every output bit equals what the crate returns.
- `fnloom.build(fnquant.ta)` builds as-is. Any subset of nodes can be requested. Extra instances and indicators of
  indicators are documented one-liners.
- A crate upgrade is a version bump plus regeneration, with no hand edits per function.

## Non-goals

- A drop-in for Python `talib`: its names, signatures, exception messages, `talib.abstract` and `talib.stream`.
- Matching Python `talib` bit for bit. A nightly report compares with it; nothing gates on it.
- pandas or polars outputs. Anything numpy can turn into a 1-D float64 array is accepted, and outputs are numpy.
- Process-wide settings. Every setting is per call.
- A metadata API (groups, hints, display shift) beyond docstrings. It can come later from the same spec.
- The crate's `*_open_and_fill`. The batch function gives the history's outputs.
- Moving downstream consumers off `fnquant-kernels`. That's a follow-up in each consumer.

## Anti-goals

- The wrapper changing a bit of the crate's output.
- Any per-function code written by hand.
- A setting accepted and quietly ignored: a function refuses a setting it can never read (see "Settings").
- Process-wide settings, or any other global mutable state.

## Constraints

- Public repo, Apache-2.0. The crate is BSD-3-Clause and is statically linked into every wheel, with the crates it and
  the bindings depend on (rust-numpy, BSD-2-Clause; PyO3 and others, MIT), so their notices ship in `NOTICE` in the
  sdist and every wheel. `scripts/notice.py` writes it from the lock file, and CI fails while it is stale.
- Our crates: `#![forbid(unsafe_code)]`, no fast-math, clippy `-D warnings`, every export under a panic guard (a
  panic raises `KernelPanic`). MSRV 1.88, the crate's own. The crate's support crate `ta-lib-dispatch` has one
  `unsafe` (a hardware-FMA call behind `is_x86_feature_detected!("fma")`); it is outside our `forbid`, as pyo3's and
  numpy's code is.
- The crate is pinned exactly (`ta-lib = "=0.8.3"`), because it is the reference.
- Python 3.14 and 3.15, each also free-threaded (3.14t, 3.15t). pyo3 0.30, numpy 0.30 (as in fnquant-kernels).
- No secrets in the repo; publishing uses a PyPI trusted publisher, set up by the maintainer.

## Approaches

**What counts as correct.**
- Python `talib` 0.8.3 as the reference, bit for bit. *Rejected:* `talib` uses Apple's vForce for 12 maths functions on
  Apple Silicon, so the main dev machine could not ship, and mirroring `talib`'s wrapper is most of the work.
- **The crate as the reference.** *Chosen.* The wrapper's job is to pass the crate's numbers through unchanged.

**How Python reaches the crate.**
- One native entry point over the crate's by-name `abstract_api`. *Rejected by the maintainer:* simpler, with no
  generated Rust, but each function's arguments are not checked by the compiler.
- **One generated native binding per function, calling its `Core` method directly.** *Chosen.*
- Pure Python over a C build. *Rejected:* brings back a C toolchain.

**Instances in a graph.**
- `@parameterize` applied to `fnquant.ta`'s functions. *Rejected:* fnloom records the rows on the function itself, so
  it would change `ta` for every user in the process.
- **`@parameterize` in your own module over the plain functions; `fnloom.node` or a namespace over `ta`.** *Chosen.*

**Where it lives.**
- Rename `fnquant-kernels`. *Rejected:* its first release would be its 14 kernels.
- **A new repo `kelsayed17/fnquant`.** *Chosen.* `fnquant-kernels` stays as it is for its existing consumers.

## The design

### Layout

```
Cargo.toml                 workspace: crates/native, crates/dump-spec; rust-version 1.88
crates/native/             cdylib fnquant._native
  src/lib.rs               module init, exception types, the panic guard
  src/convert.rs           Python scalars and arrays to Rust
  src/settings.rs          per-call settings to a `Core`, memoised
  src/call.rs              the batch driver, written once
  src/stream.rs            the stream driver, written once
  src/generated.rs         written by gen.py: 237 batch bindings, 237 stream classes, registration
crates/dump-spec/          a binary, not shipped: walks the crate's FUNCS and probes `reads`, writes spec.json
python/fnquant/
  __init__.py              generated: the 237 functions, the settings types, the errors, __version__,
                           TA_LIB_VERSION = "0.8.3"
  _functions.py            generated: the plain functions, with signatures, defaults, docstrings, TypedDicts
  _settings.py             generated: MAType, UnstableId, CandleSetting, CandleSettings and their defaults,
                           RangeType, AUTO_PREC_4, AUTO_PREC_8
  stream.py                generated: the 237 stream constructors
  ta.py                    generated: the graph module
  py.typed
scripts/spec.json          committed output of dump-spec
scripts/gen.py             writes every generated file above
scripts/notice.py          writes NOTICE from Cargo.lock
NOTICE                     the notice of every crate linked into the extension
```

CI reruns `dump-spec` and `gen.py` and fails if any committed file changes. Generated files are committed so they can
be read, so editors and type checkers see real signatures, and so a crate upgrade is a reviewable diff.

### The spec

`dump-spec` writes, per function, from `FuncInfo`: name, group, hint, inputs (real, integer or price, with the
price columns a price input reads), parameters (name, display name, hint, type, min, max, default, list values),
outputs (name, type, flags), and flags. Names follow Python `talib`'s rule, so they look familiar: `optInFastK_Period`
becomes `fastk_period`, `outMACDSignal` becomes `macdsignal`, an `inPriceHLC` input becomes `high, low, close`.

It also probes two things the metadata lacks:

- **`reads`**, the settings each function can read: the union, over every value of each `matype` parameter taken one
  parameter at a time (others at their defaults), of the unstable ids and candle settings whose change moves an output
  on fixed datasets. The crate's source is the cross-check for candle settings: `dump-spec` fails when the probe and
  the source disagree, until a probe input moves the setting or the source shows it is never read.
- **Index outputs**, which the crate's `OutputFlags` do not mark (ZIGZAG's `outPivotIdx` is one, besides MAXINDEX,
  MININDEX and MINMAXINDEX). Two signals must agree, or `dump-spec` fails: the crate's generated doc for the output
  says "Absolute index", and a probe shows the output shifting by exactly `k` when the crate is called on the same
  bars with `k` extra bars prepended and `startIdx` moved past them, while other integer outputs do not move.

### Plain functions

```python
import fnquant as fq

fq.sma(close, timeperiod=20)  # -> NDArray[float64]
fq.macd(close)  # -> fq.MACD, a TypedDict: macd, macdsignal, macdhist
fq.ema(close, 30, unstable={"EMA": 20})
fq.ema(close, 30, unstable={"EMA": fq.AUTO_PREC_4})  # the crate's auto-stabilisation
fq.cdldoji(o, h, l, c, candles=fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.HIGH_LOW, 10, 0.2)))
fq.maxindex(close, 30)  # -> NDArray[int32], indices into `close`
```

- **Names.** Lower-case crate names. Parameters as above, positional or keyword, with the crate's defaults. `max`,
  `min` and `sum` keep their names; generated code refers to `builtins.max` etc.
- **Settings** are keyword-only and exist only on functions whose `reads` include one: `unstable=` (a mapping from
  `UnstableId` or its name to a period) and `candles=` (a `CandleSettings`, taken whole). An `unstable=` key outside the
  function's `reads` raises `ValueError`. `reads` is the union over the function's `matype` values, so `ma(...,
  matype=SMA, unstable={"EMA": 20})` is accepted, because the same call with `matype=EMA` would read it. A function
  without `candles=` or `unstable=` refuses it as an unexpected keyword. A period is checked as an integer parameter
  is: not an integer (bool is one) raises `TypeError`; outside 0..=`INDEX_MAX` and not `AUTO_PREC_4`/`AUTO_PREC_8`,
  `TALibError` (`BadParam`); an id given twice, by name and by `UnstableId`, `ValueError`. `CandleSettings` is a
  frozen, hashable dataclass of 11 `CandleSetting(range_type, avg_period, factor)` fields with the crate's defaults (a
  plain 3-tuple is taken as one), validated as the crate's builder validates: a wrong type (a range type or
  `avg_period` that is not an integer, a `factor` that is not a real number) raises `TypeError`, a value it refuses (no
  `RangeType`, `avg_period` outside 0..=`INDEX_MAX`, `factor` negative or not finite) `ValueError`.
- **Inputs.** Anything `numpy.asarray(x, dtype=float64)` turns into a 1-D array, so lists, int arrays and pandas
  Series are accepted; 2-D raises `ValueError`. Inputs of one call must have equal lengths.
- **Leading NaN.** Computation starts at the first bar where no input is NaN, as Python `talib` does, so an indicator
  of an indicator works. The crate is called on the slice from there; that is the only thing the wrapper adds.
- **Outputs.** Full input length. Before the first output: NaN for real outputs, 0 for integer outputs (`int32`). Index
  outputs (as the spec finds them) point into the full input. Several outputs return a TypedDict keyed by the crate's
  output name (`fq.MACD`: `macd`, `macdsignal`, `macdhist`). Empty input returns empty outputs.
- **Scalars.** Integer parameters take an `int` or anything with `__index__` (numpy ints); a float raises `TypeError`
  rather than truncating. Real parameters take `int` or `float`. Range checks are the crate's; an integer past i32
  reaches it as a value every range refuses, so it is `BadParam`, not `OverflowError`. As in the crate, `-2**31`
  (integer) and `-4e37` (real) mean "use the default".
- **Errors.** A crate refusal raises `fnquant.TALibError(ValueError)` with `.function`, `.code` (the `RetCode` name)
  and a message naming the parameter and its range from the spec where the code is `BadParam` (or the setting the
  crate's builder refused). It pickles and copies, so it crosses a process pool. `KernelPanic(RuntimeError)` is a bug
  in the extension.
- **Threads.** Inputs are copied into owned buffers, and the GIL is released for a computation long enough to repay
  it (a threshold per function, from `scripts/costs.json`), so long calls run in parallel on the GIL build, and every
  call on the free-threaded builds. The copy is what makes releasing the GIL safe without `unsafe`; dropping it is an
  optimisation for later, if a benchmark asks for it.

### Streams

```python
s = fq.stream.sma(history, timeperiod=20)  # opens on the history; leading NaN skipped
s.value  # the latest output: float, int, or a TypedDict
s.update(101.5)  # takes the bar, returns the new output
s.peek(102.0)  # what the next bar would give; state unchanged
s.out_range  # OutRange(begidx, nbelement), begidx into `history`
t = s.copy()  # an independent stream; copy.copy and deepcopy call it
fq.stream.cdldoji(o, h, l, c).update(o1, h1, l1, c1)
```

- One generated `#[pyclass]` per function over the crate's `*Stream` type (`SmaStream` and so on), with `update`,
  `peek`, `value`, `out_range`, `advance` and `copy`, each forwarding to the crate. Price inputs are separate
  arguments to `update` and `peek`, in the function's input order.
- Parameters and settings are taken at open and fixed for the stream's life, as in the crate.
- Index outputs point into the full stream (history plus updates), counting only the bars fed: as in the crate,
  `advance` moves `out_range` but not the stream's bar position, so index outputs lag one bar per `advance`.
- A stream is not shared between threads at once: concurrent use raises pyo3's borrow error. It does not pickle.
- Errors are the batch layer's `TALibError`: the crate refuses NaN and ±inf into `update` and `peek`, and a history
  shorter than the lookback (`InsufficientHistory`).

### The graph module, `fnquant.ta`

| Thing | Rule | Example |
| --- | --- | --- |
| Price inputs | `open`, `high`, `low`, `close`, `volume` | `stoch(high, low, close, ...)` |
| Generic series | the plain function's names: `real`, `real0`, `real1`, `periods` | `sma(real, ...)` |
| Parameters | `<function>_<parameter>`, with the crate's default | `sma_timeperiod: int = 30` |
| Single-output node | the function's name | `sma`, `cdldoji` |
| Multi-output | a producer `<function>` with `@extract_fields()`, returning `ta`'s own TypedDict keyed `<function>_<output>` (fnloom names each field node by its key) | `macd_macdhist`, `stochf_fastk` |
| Unstable periods | one input per id, `ta_unstable_<id>: int = 0`, only on nodes whose `reads` include it | `ema(real, ema_timeperiod, ta_unstable_ema)` |
| Candle settings | one input, `ta_candle_settings: CandleSettings`, the crate's defaults, only on patterns whose `reads` include one | `cdldoji(open, high, low, close, ta_candle_settings)` |

- A node takes exactly the settings in its function's `reads`, so a node with a `matype` takes the unstable inputs of
  every MA it can dispatch to, and passes them all to its plain function, which accepts them by the same rule.
- Each node calls its plain function and, for several outputs, re-keys its TypedDict, so the two forms cannot drift.
  `ta` has its own 32 TypedDicts (`ta.MACDFields` and so on), separate from `fq.MACD`.
- `__all__` lists every node, `max`, `min` and `sum` included: fnloom narrows a module to its `__all__` when it has one,
  and a star-import then exports only nodes. Users import the module rather than star-import it, since `max`, `min`
  and `sum` would shadow the built-ins.
- fnloom is an optional dependency (`fnquant[graph]`, fnloom >= 0.6). The plain functions and streams import without
  it; importing `fnquant.ta` without it raises `ImportError` naming the extra.
- Plain calls work: `ta.macd(close)["macd_macdhist"]`, `ta.sma(close, sma_timeperiod=20)`.

```python
import fnloom
from fnloom import source, value
from fnquant import ta

dag = (
    fnloom.Builder()
    .with_modules(ta)
    .with_functions(fnloom.node(ta.sma, name="sma_50", bind={"sma_timeperiod": value(50)}))  # a second SMA
    .with_modules(ta, namespace="fast", bind={"macd_fastperiod": value(5)})  # a second MACD
    .with_modules(ta, namespace="of_rsi", bind={"real": source("rsi")})  # indicators of RSI
    .build()
)
dag.execute(
    ["sma", "sma_50", "macd_macdhist", "fast.macd_macdhist", "of_rsi.sma"],
    inputs={"real": close, "ta_unstable_ema": 20},
)
```

Documented rules: an extra instance of a single-output node is `fnloom.node(...)`; of a multi-output node, a
namespace, so its output nodes are copied with it; `@parameterize` belongs in your own module, over the plain
functions, never on `ta`'s functions; inputs are not namespaced, so a namespace shares settings inputs unless `bind=`
gives it its own.

**Your own module**, the fnloom-native way, for when you want your own edge names:

```python
# signals.py
from fnloom import extract_fields, parameterize, source, value
import fnquant as fq


@parameterize(sma_20={"timeperiod": value(20)}, sma_50={"timeperiod": value(50)})
def sma(close: np.ndarray, timeperiod: int) -> np.ndarray:
    """SMA of the close over {timeperiod} bars."""
    return fq.sma(close, timeperiod)


@extract_fields()  # nodes macd, macdsignal, macdhist: fnloom names them by key,
def macd_lines(close: np.ndarray) -> fq.MACD:  # so the producer needs another name than `macd`
    return fq.macd(close)
```

### Rust internals

- **`call.rs`**, the batch driver: convert inputs to owned `Vec<f64>`; check lengths; return empty outputs for empty
  input; find the first bar with no NaN input; get the lookback from `core.<f>_lookback(...)`; allocate full-length
  outputs (NaN or 0); release the GIL past the function's threshold; call
  `core.<f>(0, end, &inputs[begin..], ..., &mut out[begin + lookback..])`; shift index outputs by `begin`; map
  `RetCode` to `TALibError`. Generic over the output count (1-4).
- **Each generated binding** is a `#[pyfunction]` with the real signature (`#[pyo3(signature = ...)]`) that binds its
  arguments into the driver with two closures: the call and the lookback.
- **`settings.rs`** turns `unstable=` and `candles=` into a `Core` through the crate's builder on each call that passes
  settings; building one is a few dozen integer writes, so there is no cache. The default `Core` is built once, as an
  immutable static. The builder's own error becomes `TALibError`.
- **`testkit`**, a cargo feature of `crates/native`, adds a private `_native._testkit` submodule: the crate's by-name
  `abstract_api` call (the fidelity oracle) and a by-name stream replay. Release wheels are built without it; CI builds
  each target once with it to run the suites, then builds the release wheel without it and smoke-tests that.
- **`stream.rs`**, the stream driver: open (with the same leading-NaN skip), and the forwarding methods; the generated
  classes hold the crate's stream type.

### Proof

- **Wrapper fidelity.** For every function, over generated case tables (random walks, leading and interior NaN,
  ±inf, signed zeros, ties, flats, tiny and huge magnitudes, length 0 and 1, the lookback edge; every parameter's
  default, min, max and just outside; every list value; settings crossed with `matype`), the plain function's output
  equals the crate's own `abstract_api` call on the same slice, bit for bit, and refusals match. `abstract_api` is the
  crate's independent by-name path, so it checks our generated bindings without reusing them. Hypothesis fuzzing over
  the same comparison: bounded in CI, long nightly.
- **Streams.** Per-update `update`, `peek` and `value` results equal the crate's stream type driven by `_testkit`'s
  replay, over the same tables plus NaN and ±inf in the updates.
- **Graph.** Every node's inputs equal what the naming rules derive from the spec, with settings inputs from `reads`;
  each node equals its plain function; `fnloom.build(ta)` builds; the usage example runs.
- **Settings.** `reads` re-probed in CI; a setting a function does not read is refused.
- **Generation.** Regenerate and `git diff --exit-code`.
- **Report, not gate.** A nightly job compares every function with Python `ta-lib` 0.8.3.post1 on every platform and
  publishes the differences.

### Platforms and releases

- Wheels for Linux x86_64 and aarch64 (glibc and musl), macOS arm64 and x86_64, and Windows x86_64 and arm64, each
  for 3.14, 3.14t, 3.15 and 3.15t; the release workflow is adapted from fnquant-kernels'. Every wheel runs the
  fidelity suite where it is built.
- `fnquant`'s version is its own. `TA_LIB_VERSION` names the crate. A crate upgrade is a minor bump before 1.0 and its
  release notes list what the crate changed.
- The version lives in `Cargo.toml` only.

### Phases

0. **The repo.** `kelsayed17/fnquant`, public, with CI and the release workflow. Needs the maintainer: creating the repo
   (or approving its creation) and the PyPI trusted publisher.
1. **Vertical slice.** `dump-spec`, `gen.py`, both drivers, settings, and five functions that cover the risks (EMA:
   unstable period; SIN: libm; CDLDOJI: candle settings and `int32`; MAXINDEX: index outputs; MACD: several outputs)
   in all three forms, with the fidelity suite on every wheel target. No release.
2. **All 237** plain functions and the graph. Release **0.1.0**, without `fnquant.stream` (absent, not partial).
3. **All 237 streams.** Release **0.2.0**.

## Calls I made (not the maintainer's; check them)

- numpy only, with anything `numpy.asarray` turns into float64 accepted; a float integer parameter is refused, not
  truncated.
- Leading NaN skipped, as Python `talib` does.
- Inputs copied so the GIL can be released safely; free-threaded wheels.
- `TALibError` subclasses `ValueError`.
- A function's `reads` is the union over its `matype` values; `candles=` is taken whole.
- Index outputs found from the crate's docs plus a probe.
- Test oracles behind a `testkit` feature, not in release wheels.
- No `Core` cache.
- fnloom an optional extra; `ta` has its own TypedDicts.
- 0.1.0 ships without streams.

## Left to the builder

- The format of `spec.json` and how `gen.py` renders it.
- How the case tables and Hypothesis strategies are generated.
- The size and keying of the `Core` cache.
- The order of work within a phase.
