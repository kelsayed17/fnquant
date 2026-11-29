# Changelog

Notable changes to fnquant, newest first. Before 1.0 a minor release may change anything but the names TA-Lib gives
(the README's Stability section says what holds).

## 0.2.0

### Added

- `fnquant.stream`: a stream for each of the 237 functions, over the crate's own stream types. A stream opens on a
  history with the plain function's arguments, then takes one bar at a time (`update`, `peek`, `value`, `out_range`);
  `copy.copy` and `copy.deepcopy` fork it.

### Changed

- A function with several outputs returns a NamedTuple named `MacdResult` (for `macd`), not `MACD`, in `fnquant` and
  in `fnquant.stream`; the graph's output TypedDicts are `MacdFields`, not `MACDFields`. The old names were ta-lib's
  function names, so ta-lib's own call, `fq.ACCBANDS(high, low, close)`, built a tuple of its inputs without an error.
  Each of ta-lib's names now raises an `AttributeError` that names fnquant's function: `fq.SMA` names `fnquant.sma`.
- A call on fewer than 2,000 bars keeps the GIL: releasing it there made four threads slower than one. Calls cost
  less in Python: about 0.05 µs less per input, and about 9 µs less with `candles=`.

## 0.1.0

### Added

- The 237 functions of `ta-lib` 0.8.3, TA-Lib's Rust crate, as plain functions: numpy in, numpy out, matching the
  crate's own call bit for bit, with every setting per call (`unstable=`, `candles=`).
- `fnquant.ta`: every function as an fnloom node (`pip install "fnquant[graph]"`).
- Wheels for Linux (glibc and musl) on x86_64 and arm64, macOS on arm64 and x86_64, and Windows on x86_64, for Python
  3.14 and the free-threaded 3.14t.
