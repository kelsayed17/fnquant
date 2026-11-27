//! What the crate's metadata does not say, found by calling the crate: which settings move a function's outputs, and
//! which integer outputs are indices into the input.

use std::collections::BTreeSet;

use ta_lib::abstract_api::{FuncInfo, InputType, OptInputType, OutputType};
use ta_lib::{CandleSetting, CandleSettingType, Core, FuncUnstId, OutRange, RangeType, RetCode};

const BARS: usize = 400;
/// Bars prepended by the index probe.
const SHIFT: usize = 7;

/// One fixed OHLCV series, plus the per-bar periods MAVP takes.
pub struct Bars {
    open: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    close: Vec<f64>,
    volume: Vec<f64>,
    periods: Vec<f64>,
}

impl Bars {
    fn len(&self) -> usize {
        self.close.len()
    }

    /// The same bars with `k` others in front (this series' last `k`, so they are plausible prices).
    fn prepend(&self, k: usize) -> Bars {
        let p = |v: &[f64]| [&v[v.len() - k..], v].concat();
        Bars {
            open: p(&self.open),
            high: p(&self.high),
            low: p(&self.low),
            close: p(&self.close),
            volume: p(&self.volume),
            periods: p(&self.periods),
        }
    }
}

/// `SplitMix64`: a fixed seed gives the same bars on every run and platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick(&mut self, xs: &[f64]) -> f64 {
        xs[(self.next() % xs.len() as u64) as usize]
    }
}

/// Multi-candle patterns too rare for random bars to form, as `[open, high, low, close]` around 100: abandoned baby,
/// mat hold, three stars in the south, rising three methods, upside gap two crows, homing pigeon, three white
/// soldiers. They only get the patterns to fire; the threshold tests come from [`candles`] scaling them against random
/// neighbours. Their short bodies and shadows sit near the thresholds, so that some scales cross them.
const PATTERNS: [&[[f64; 4]]; 7] = [
    &[
        [100.0, 104.2, 99.8, 104.0],
        [105.5, 105.8, 105.0, 105.65],
        [103.5, 103.8, 100.3, 100.5],
    ],
    &[
        [100.0, 104.2, 99.8, 104.0],
        [106.5, 106.7, 104.4, 104.6],
        [105.5, 105.6, 103.8, 103.9],
        [104.5, 104.6, 103.4, 103.5],
        [103.7, 107.7, 103.6, 107.5],
    ],
    &[
        [104.0, 104.2, 95.5, 100.0],
        [102.0, 102.2, 99.2, 99.5],
        [100.5, 100.55, 99.65, 99.7],
    ],
    &[
        [100.0, 104.2, 99.8, 104.0],
        [103.5, 103.7, 102.8, 103.0],
        [103.0, 103.2, 102.2, 102.4],
        [102.5, 102.6, 101.6, 101.8],
        [102.0, 106.2, 101.9, 106.0],
    ],
    &[
        [100.0, 104.2, 99.8, 104.0],
        [106.5, 106.7, 104.9, 105.0],
        [107.0, 107.1, 104.4, 104.5],
    ],
    &[[104.0, 104.2, 99.8, 100.0], [102.5, 102.7, 101.3, 101.5]],
    &[
        [100.0, 102.05, 99.9, 102.0],
        [101.2, 104.05, 101.1, 104.0],
        [104.5, 106.05, 104.4, 106.0],
    ],
];

/// Bars built from a few discrete gaps, bodies and shadows, with ties to the bar before, and now and then one of
/// [`PATTERNS`] (scaled and maybe mirrored), so that rare multi-candle patterns occur and every candle setting's
/// threshold has bars on both sides of it.
fn candles(seed: u64, n: usize) -> Bars {
    let mut r = Rng(seed);
    let mut bars: Vec<[f64; 4]> = vec![[100.0; 4]];
    while bars.len() < n {
        let [po, ph, pl, pc] = bars[bars.len() - 1];
        if r.chance(0.03) {
            // Scaling keeps the pattern's order relations and moves its bodies and shadows across the thresholds.
            let pattern = PATTERNS[(r.next() % PATTERNS.len() as u64) as usize];
            let scale = r.pick(&[0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0]);
            let mirror = r.chance(0.5);
            let at = |x: f64| pc * (1.0 + scale * (x - 100.0) / 100.0);
            for &[o, h, l, c] in pattern {
                bars.push(if mirror {
                    [at(200.0 - o), at(200.0 - l), at(200.0 - h), at(200.0 - c)]
                } else {
                    [at(o), at(h), at(l), at(c)]
                });
            }
            continue;
        }
        // Opens at the last close or open, near it, or gapped past the last bar's range.
        let o = match r.next() % 7 {
            0 | 1 => pc,
            2 => po,
            3 => ph * (1.0 + r.pick(&[0.002, 0.02])),
            4 => pl * (1.0 - r.pick(&[0.002, 0.02])),
            _ => pc * (1.0 + r.pick(&[-0.003, 0.003])),
        };
        let sign = if r.chance(0.5) { 1.0 } else { -1.0 };
        let mut c = o * (1.0 + sign * r.pick(&[0.0, 0.001, 0.004, 0.01, 0.025, 0.05]));
        if r.chance(0.15) {
            // Closes at, or just off, a price of the last bar.
            c = r.pick(&[po, ph, pl, pc]) * (1.0 + r.pick(&[0.0, 0.0002, -0.0002, 0.001, -0.001]));
        }
        let shadows = [0.0, 0.0, 0.0005, 0.004, 0.015, 0.04];
        bars.push([
            o,
            o.max(c) * (1.0 + r.pick(&shadows)),
            o.min(c) * (1.0 - r.pick(&shadows)),
            c,
        ]);
    }
    Bars {
        open: bars.iter().map(|b| b[0]).collect(),
        high: bars.iter().map(|b| b[1]).collect(),
        low: bars.iter().map(|b| b[2]).collect(),
        close: bars.iter().map(|b| b[3]).collect(),
        volume: bars.iter().map(|_| 1000.0 + 9000.0 * r.unit()).collect(),
        periods: bars.iter().map(|_| 2.0 + (r.next() % 29) as f64).collect(),
    }
}

/// Builds a series from `step(rng, previous close) -> (open, close)`, with shadows of up to `wick` of the price and
/// high >= max(open, close), low <= min(open, close). `flats` is the chance a shadow, or the volume, repeats exactly.
fn series(
    seed: u64,
    wick: f64,
    flats: f64,
    mut step: impl FnMut(&mut Rng, f64) -> (f64, f64),
) -> Bars {
    let mut r = Rng(seed);
    let mut b = Bars {
        open: vec![],
        high: vec![],
        low: vec![],
        close: vec![],
        volume: vec![],
        periods: vec![],
    };
    let mut prev = 100.0;
    let mut vol = 5000.0;
    for _ in 0..BARS {
        let (o, c) = step(&mut r, prev);
        let top = o.max(c);
        let bottom = o.min(c);
        let high = if r.chance(flats) {
            top
        } else {
            top * (1.0 + wick * r.unit())
        };
        let low = if r.chance(flats) {
            bottom
        } else {
            bottom * (1.0 - wick * r.unit())
        };
        if !r.chance(flats) {
            vol = 1000.0 + 9000.0 * r.unit();
        }
        b.open.push(o);
        b.high.push(high);
        b.low.push(low);
        b.close.push(c);
        b.volume.push(vol);
        b.periods.push(2.0 + (r.next() % 29) as f64);
        prev = c;
    }
    b
}

/// The probe datasets: a random walk, one with flats and ties, one with large swings, and one for candle patterns.
pub fn datasets() -> Vec<Bars> {
    let walk = series(1, 0.01, 0.0, |r, prev| {
        let o = prev * (1.0 + 0.004 * (r.unit() - 0.5));
        (o, o * (1.0 + 0.03 * (r.unit() - 0.5)))
    });
    // Prices on a 0.25 grid; bars that repeat, dojis (open == close) and flat shadows.
    let grid = |x: f64| (x * 4.0).round() / 4.0;
    let flat = series(2, 0.01, 0.3, |r, prev| {
        if r.chance(0.15) {
            return (prev, prev);
        }
        let o = if r.chance(0.5) {
            prev
        } else {
            grid(prev * (1.0 + 0.01 * (r.unit() - 0.5)))
        };
        let c = if r.chance(0.2) {
            o
        } else {
            grid(o * (1.0 + 0.03 * (r.unit() - 0.5)))
        };
        (o, c)
    });
    // Large moves, gaps, and the odd 30% jump, kept positive.
    let swing = series(3, 0.08, 0.05, |r, prev| {
        let gap = if r.chance(0.2) {
            0.15 * (r.unit() - 0.5)
        } else {
            0.0
        };
        let o = prev * (1.0 + gap);
        let jump = if r.chance(0.05) {
            0.6 * (r.unit() - 0.5)
        } else {
            0.0
        };
        let c = o * (1.0 + 0.2 * (r.unit() - 0.5) + jump);
        (o, c.max(1.0))
    });
    vec![walk, flat, swing, candles(4, 10_000)]
}

/// A call's result: its output range and every written value's bits (an `f64`'s `to_bits`, an `i32` widened).
type Run = Result<(OutRange, Vec<Vec<i64>>), RetCode>;

/// Calls `f` through `abstract_api` on `b` from `start` to the last bar, with the optional parameters `opts` set and
/// the rest at their defaults.
fn run(f: &FuncInfo, core: &Core, b: &Bars, opts: &[(usize, i32)], start: usize) -> Run {
    let n = b.len();
    let mut reals: Vec<Vec<f64>> = f.outputs.iter().map(|_| vec![0.0; n]).collect();
    let mut ints: Vec<Vec<i32>> = f.outputs.iter().map(|_| vec![0; n]).collect();
    let range = {
        let mut call = f.id.new_call(core);
        // shortcut: real inputs take close then open, and MAVP's `inPeriods` its own column; a function with a third
        // real input panics here.
        let mut real_inputs = [&b.close, &b.open].into_iter();
        for (slot, i) in f.inputs.iter().enumerate() {
            match i.kind {
                InputType::Real if i.param_name == "inPeriods" => call.set_input(slot, &b.periods),
                InputType::Real => {
                    call.set_input(slot, real_inputs.next().expect("at most two real inputs"))
                }
                InputType::Price => {
                    let v = Some(&b.volume[..]);
                    call.set_price_input(
                        slot,
                        Some(&b.open),
                        Some(&b.high),
                        Some(&b.low),
                        Some(&b.close),
                        v,
                        v,
                    )
                }
                InputType::Integer => panic!(
                    "{}: an integer input, which the probe has no data for",
                    f.name
                ),
            }
            .unwrap_or_else(|e| panic!("{}: binding input {slot}: {e}", f.name));
        }
        for &(idx, v) in opts {
            call.set_opt_input(idx, v)
                .unwrap_or_else(|e| panic!("{}: binding option {idx}: {e}", f.name));
        }
        for (k, (o, (r, i))) in f
            .outputs
            .iter()
            .zip(reals.iter_mut().zip(ints.iter_mut()))
            .enumerate()
        {
            match o.kind {
                OutputType::Real => call.set_output(k, r),
                OutputType::Integer => call.set_int_output(k, i),
            }
            .unwrap_or_else(|e| panic!("{}: binding output {k}: {e}", f.name));
        }
        call.call(start, n - 1)?
    };
    let values = f
        .outputs
        .iter()
        .enumerate()
        .map(|(k, o)| match o.kind {
            OutputType::Real => reals[k][..range.count]
                .iter()
                .map(|x| x.to_bits() as i64)
                .collect(),
            OutputType::Integer => ints[k][..range.count]
                .iter()
                .map(|&x| i64::from(x))
                .collect(),
        })
        .collect();
    Ok((range, values))
}

/// A `Core` per setting, each differing from the default in that one setting only.
pub struct Variants {
    unstable: Vec<(&'static str, Core)>,
    candles: Vec<(&'static str, Core)>,
}

impl Variants {
    /// Unstable periods go from 0 to 15; a candle setting gets `avg_period` 3, 1.7 times its factor and the next
    /// range type.
    pub fn new(
        unstable: &[(&'static str, FuncUnstId)],
        candles: &[(&'static str, &str, CandleSettingType)],
    ) -> Self {
        let build = |b: ta_lib::CoreBuilder| b.build().expect("a valid probe setting");
        let core = Core::new();
        Variants {
            unstable: unstable
                .iter()
                .map(|&(name, id)| (name, build(Core::builder().unstable_period(id, 15))))
                .collect(),
            candles: candles
                .iter()
                .map(|&(name, _, t)| {
                    let s = core.get_candle_setting(t).expect("a single candle setting");
                    let range_type = match s.range_type {
                        RangeType::RealBody => RangeType::HighLow,
                        RangeType::HighLow => RangeType::Shadows,
                        RangeType::Shadows => RangeType::RealBody,
                        _ => panic!("new RangeType"),
                    };
                    let s = CandleSetting {
                        range_type,
                        avg_period: 3,
                        factor: s.factor * 1.7,
                    };
                    (name, build(Core::builder().candle_setting(t, s)))
                })
                .collect(),
        }
    }
}

/// Integer parameters are also probed at this value (or their max, if lower), one at a time: a setting can matter only
/// once a parameter is large, as RSI's warm-up in CRSI only once an RSI leg's lookback passes the rank period's.
const LARGE: i32 = 200;

/// The settings `f` reads: those whose change moves any output on any dataset, in any pass. The passes are one at
/// all defaults, then each value of each list parameter (the `matype`s) with the others at their defaults, then, on
/// the longest dataset only, each integer range parameter at [`LARGE`] with the others at their defaults.
pub fn reads(
    f: &FuncInfo,
    data: &[Bars],
    v: &Variants,
) -> (BTreeSet<&'static str>, BTreeSet<&'static str>) {
    let all: Vec<&Bars> = data.iter().collect();
    let long = vec![data.iter().max_by_key(|b| b.len()).expect("a dataset")];
    let mut passes = vec![(vec![], &all, false)];
    for (idx, p) in f.opt_inputs.iter().enumerate() {
        match p.kind {
            OptInputType::IntegerList { values, .. } => {
                passes.extend(values.iter().map(|&(value, _)| {
                    (
                        vec![(idx, i32::try_from(value).expect("an i32 list value"))],
                        &all,
                        false,
                    )
                }));
            }
            OptInputType::IntegerRange { max, default, .. } if max.min(LARGE) != default => {
                passes.push((vec![(idx, max.min(LARGE))], &long, true));
            }
            _ => {}
        }
    }
    let core = Core::new();
    let mut unstable = BTreeSet::new();
    let mut candles = BTreeSet::new();
    for (opts, bars, large) in passes {
        for b in bars {
            let base = run(f, &core, b, &opts, 0);
            match base {
                // A large value the crate rejects against another parameter's default (MAVP's minperiod above its
                // maxperiod) is no setting the caller can pass, so there is nothing to probe.
                Err(RetCode::BadParam) if large => continue,
                Err(e) => panic!("{}: options {opts:?} fail: {e}", f.name),
                Ok(_) => {}
            }
            for (found, variants) in [(&mut unstable, &v.unstable), (&mut candles, &v.candles)] {
                for (name, c) in variants {
                    if !found.contains(name) && run(f, c, b, &opts, 0) != base {
                        found.insert(*name);
                    }
                }
            }
        }
    }
    (unstable, candles)
}

fn fail(name: &str, dataset: usize, why: &str) -> ! {
    panic!("{name}: index probe on dataset {dataset}: {why}")
}

/// Per output, whether it is an index into the input: called again on the same bars with `SHIFT` others in front and
/// `startIdx` moved past them, an index output moves by exactly `SHIFT` and a plain one not at all. Anything else, on
/// any dataset, fails the run. Real outputs are never indices. The first call starts at the lookback (`startIdx` 0
/// moves up to it) and the second `SHIFT` bars later, so both read the same bars.
pub fn index_outputs(f: &FuncInfo, data: &[Bars]) -> Vec<bool> {
    let core = Core::new();
    let mut seen: Vec<Option<bool>> = vec![None; f.outputs.len()];
    for (d, b) in data.iter().enumerate() {
        let (r0, v0) =
            run(f, &core, b, &[], 0).unwrap_or_else(|e| fail(f.name, d, &format!("{e}")));
        let (r1, v1) = run(f, &core, &b.prepend(SHIFT), &[], r0.beg_idx + SHIFT)
            .unwrap_or_else(|e| fail(f.name, d, &format!("{e}")));
        if r1.beg_idx != r0.beg_idx + SHIFT || r1.count != r0.count {
            fail(f.name, d, &format!("ranges {r0:?} and {r1:?}"));
        }
        for (k, o) in f.outputs.iter().enumerate() {
            if o.kind != OutputType::Integer || r0.count == 0 {
                continue;
            }
            let pairs = || v0[k].iter().zip(&v1[k]);
            let is_index = if pairs().all(|(a, b)| a == b) {
                false
            } else if pairs().all(|(a, b)| b - a == SHIFT as i64) {
                true
            } else {
                fail(
                    f.name,
                    d,
                    &format!("{} neither moves by {SHIFT} nor stays", o.param_name),
                )
            };
            if seen[k].is_some_and(|s| s != is_index) {
                fail(
                    f.name,
                    d,
                    &format!(
                        "{} is an index on one dataset and not on another",
                        o.param_name
                    ),
                );
            }
            seen[k] = Some(is_index);
        }
    }
    f.outputs
        .iter()
        .zip(seen)
        .map(|(o, s)| match o.kind {
            OutputType::Real => false,
            OutputType::Integer => {
                s.unwrap_or_else(|| panic!("{}: {} wrote nothing to probe", f.name, o.param_name))
            }
        })
        .collect()
}
