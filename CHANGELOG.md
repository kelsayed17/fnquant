# Changelog

Notable changes to fnquant, newest first. Before 1.0 a minor release may change anything but the names TA-Lib gives
(the README's Stability section says what holds).

## 0.2.0

### Added

- `fnquant.stream`: a stream for each of the 237 functions, over the crate's own stream types. A stream opens on a
  history with the plain function's arguments, then takes one bar at a time (`update`, `peek`, `value`, `out_range`);
  `copy.copy` and `copy.deepcopy` fork it.
- Wheels for Python 3.15 and the free-threaded 3.15t, and for Windows on arm64.

### Changed

- A function with several outputs returns a NamedTuple named `MacdResult` (for `macd`), not `MACD`, and so does its
  stream; the graph's output TypedDicts are `MacdFields`, not `MACDFields`. The old names were ta-lib's
  function names, so ta-lib's own call, `fq.ACCBANDS(high, low, close)`, built a tuple of its inputs without an error.
  Each of ta-lib's names now raises an `AttributeError` that names fnquant's function: `fq.SMA` names `fnquant.sma`
  (`from fnquant import SMA` raises Python's own `ImportError`).
- A call releases the GIL only when its computation is expected to outlast its copies by 5 µs or more, from each
  function's measured cost per bar at its defaults, and the 14 cheapest functions, such as ADD, only from 100,000 bars
  (the README's Threads section). Releasing it on every call made four threads up to five times slower than one on
  short series. Calls cost about 0.1 µs less per input, and about 9 µs less with `candles=`. The inputs' copy no
  longer takes rust-numpy's borrow, whose process-wide lock made four threads on 3.14t run short calls slower than
  one; they now run them two to three times as fast.
- A graph node at its default settings no longer checks them on every call: at 100 bars `ta.cdldoji` takes 0.9 µs,
  as `fq.cdldoji` does, and `ta.ema` 0.8 µs.
- `fnquant.__version__` comes from the extension module, not the package metadata, so a vendored or frozen copy
  that lacks the metadata imports.
- A series past the crate's limit of 100,000,001 bars after the leading NaN is refused with a message that names the
  limit, where it gave only "end index out of range". A stream past the limit says to open a new one.

### Fixed

- A float64 array that numpy does not flag as aligned gave wrong numbers without an error: a field of a packed record
  array, such as `DataFrame.to_records()` gives with a bool column, or `np.genfromtxt(names=True, dtype=None)` with a
  text column. Such an array is now copied first. The bug dates from 0.1.0.

## 0.1.0

### Added

- The 237 functions of `ta-lib` 0.8.3, TA-Lib's Rust crate, as plain functions: numpy in, numpy out, matching the
  crate's own call bit for bit, with every setting per call (`unstable=`, `candles=`).
- `fnquant.ta`: every function as an fnloom node (`pip install "fnquant[graph]"`).
- Wheels for Linux (glibc and musl) on x86_64 and arm64, macOS on arm64 and x86_64, and Windows on x86_64, for Python
  3.14 and the free-threaded 3.14t.
