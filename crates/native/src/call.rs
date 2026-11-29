//! The batch driver every generated function goes through: leading-NaN skip, full-length outputs, the GIL released
//! for a computation long enough to repay it, and the crate's refusals raised as `TALibError`.

use std::fmt::Write;

use numpy::PyArray1;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use ta_lib::{Core, OutRange, RetCode};

use crate::generated;
use crate::settings::Settings;
use crate::talib_error;

/// What an output holds: a real, an integer, or an index into the input (shifted past the skipped leading NaN).
#[derive(Clone, Copy)]
pub enum OutKind {
    Real,
    Integer,
    Index,
}

/// One output's slice from its first computed bar, as the crate writes it.
pub enum Out<'a> {
    Real(&'a mut [f64]),
    Int(&'a mut [i32]),
}

impl Out<'_> {
    /// The slice of a real output.
    pub fn real(&mut self) -> &mut [f64] {
        match self {
            Out::Real(slice) => slice,
            Out::Int(_) => unreachable!("generated code asked a real output of an integer one"),
        }
    }

    /// The slice of an integer or index output.
    pub fn int(&mut self) -> &mut [i32] {
        match self {
            Out::Int(slice) => slice,
            Out::Real(_) => unreachable!("generated code asked an integer output of a real one"),
        }
    }
}

/// An integer parameter: `given` as Python passed it, for the `BadParam` message, and `value` as the crate takes
/// it. Any Python integer is taken (bool and numpy's too, not a float); one past i32 reaches the crate as a value every
/// range refuses, so it is `BadParam` like any other out of range rather than an `OverflowError`.
#[derive(Clone, Copy)]
pub struct Int {
    pub given: f64,
    pub value: i32,
}

impl FromPyObject<'_, '_> for Int {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let wide = match obj.extract::<i64>() {
            Ok(wide) => wide,
            Err(err) if err.is_instance_of::<PyOverflowError>(obj.py()) => {
                let negative = obj.lt(0)?;
                let infinity = if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let given = obj.extract::<f64>().unwrap_or(infinity);
                return Ok(Self {
                    given,
                    value: outside(negative),
                });
            }
            Err(err) => return Err(err),
        };
        let value = i32::try_from(wide).unwrap_or_else(|_| outside(wide < 0));
        Ok(Self {
            given: wide as f64,
            value,
        })
    }
}

/// A real parameter. Any Python float or integer is taken; an integer too big for a float reaches the crate as an
/// infinity, which every range refuses, so it is `BadParam` rather than an `OverflowError`.
#[derive(Clone, Copy)]
pub struct Real(pub f64);

impl FromPyObject<'_, '_> for Real {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        match obj.extract::<f64>() {
            Ok(value) => Ok(Self(value)),
            Err(err) if err.is_instance_of::<PyOverflowError>(obj.py()) => {
                Ok(Self(if obj.lt(0)? {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }))
            }
            Err(err) => Err(err),
        }
    }
}

/// The i32 an integer past i32 reaches the crate as: outside every parameter's range, and never `i32::MIN`, which the
/// crate reads as "use the default".
fn outside(negative: bool) -> i32 {
    if negative { i32::MIN + 1 } else { i32::MAX }
}

/// A parameter as the call got it, with the range the spec allows, for the `BadParam` message.
pub struct ParamDesc {
    pub name: &'static str,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    /// An integer parameter (a list one included), whose "use the default" value is `i32::MIN`; a real one's is
    /// `-4e37`.
    pub integer: bool,
}

enum Buffer {
    Real(Vec<f64>),
    Int(Vec<i32>),
}

/// `function` on `inputs` (one owned series per crate input column, in the crate's order).
///
/// Computation starts at `begin`, the first bar where no input is NaN; outputs are full length, NaN (real) or 0
/// (integer) before `begin + lookback`. `compute` gets the core, the last index of the slices, the inputs from
/// `begin`, and the outputs from `begin + lookback`; it runs with the GIL released from `detach_from` bars on.
pub fn run<const N: usize>(
    py: Python<'_>,
    function: &'static str,
    detach_from: usize,
    inputs: Vec<Vec<f64>>,
    settings: Settings,
    params: &[ParamDesc],
    lookback: impl FnOnce(&Core) -> Result<usize, RetCode>,
    compute: impl FnOnce(&Core, usize, &[&[f64]], &mut [Out<'_>; N]) -> Result<OutRange, RetCode> + Send,
    kinds: [OutKind; N],
) -> PyResult<[Py<PyAny>; N]> {
    let n = equal_lengths(function, &inputs)?;
    // Settings and parameters are checked before the data, so whether a call errors never depends on its inputs.
    let fail = |code| talib_error(py, function, code, message(function, code, params));
    let core = settings.core().map_err(|(code, setting)| {
        talib_error(py, function, code, format!("{function}: {code}; {setting}"))
    })?;
    let lookback = lookback(&core).map_err(fail)?;
    // A slice no longer than the lookback has no output; the crate would refuse the empty output slice.
    let begin = first_clean(&inputs).filter(|&begin| lookback < n - begin);
    // The crate writes every output from `from` on (its range is checked below), so only the bars before are filled.
    let from = begin.map_or(n, |begin| begin + lookback);
    let mut buffers = kinds.map(|kind| match kind {
        OutKind::Real => {
            let mut values = vec![0.0; n];
            values[..from].fill(f64::NAN);
            Buffer::Real(values)
        }
        OutKind::Integer | OutKind::Index => Buffer::Int(vec![0; n]),
    });
    if let Some(begin) = begin {
        let len = n - begin;
        let mut outs = buffers.each_mut().map(|buffer| match buffer {
            Buffer::Real(values) => Out::Real(&mut values[from..]),
            Buffer::Int(values) => Out::Int(&mut values[from..]),
        });
        let slices: Vec<&[f64]> = inputs.iter().map(|series| &series[begin..]).collect();
        let range = detached(py, len, detach_from, || {
            compute(&core, len - 1, &slices, &mut outs)
        })
        .map_err(fail)?;
        assert_eq!(
            (range.beg_idx, range.count),
            (lookback, len - lookback),
            "{function}: the crate's output range disagrees with its lookback"
        );
        for (kind, buffer) in kinds.iter().zip(&mut buffers) {
            if let (OutKind::Index, Buffer::Int(values)) = (kind, buffer) {
                for value in &mut values[from..] {
                    *value += begin as i32;
                }
            }
        }
    }
    Ok(buffers.map(|buffer| match buffer {
        Buffer::Real(values) => PyArray1::from_vec(py, values).into_any().unbind(),
        Buffer::Int(values) => PyArray1::from_vec(py, values).into_any().unbind(),
    }))
}

/// `work` on `bars` bars, with the GIL released (on a free-threaded build, the thread detached) from `from` bars on.
///
/// Each function's `from` is generated from its cost per bar at its defaults (`scripts/costs.json`): the length at which
/// its computation outlasts by about 5 µs the copies a call makes with the GIL held, or 100,000 bars for a function
/// whose computation takes no longer than its copies.
/// A shorter one is over before a release pays: on the GIL build, threads that released the GIL on every short call
/// handed it back and forth, and ran up to five times slower than one thread.
pub fn detached<T: Send>(
    py: Python<'_>,
    bars: usize,
    from: usize,
    work: impl FnOnce() -> T + Send,
) -> T {
    if bars < from {
        work()
    } else {
        #[cfg(feature = "testkit")]
        RELEASES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        py.detach(work)
    }
}

/// How many computations have released the GIL, for the tests to check each function's threshold.
#[cfg(feature = "testkit")]
pub static RELEASES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The inputs' common length, or a `ValueError` naming `function` when they differ.
pub fn equal_lengths(function: &str, inputs: &[Vec<f64>]) -> PyResult<usize> {
    let n = inputs.first().map_or(0, Vec::len);
    if inputs.iter().any(|series| series.len() != n) {
        let lengths: Vec<usize> = inputs.iter().map(Vec::len).collect();
        return Err(PyValueError::new_err(format!(
            "{function}: inputs must have equal lengths, got {lengths:?}"
        )));
    }
    Ok(n)
}

/// The first bar where no input is NaN.
pub fn first_clean(inputs: &[Vec<f64>]) -> Option<usize> {
    let n = inputs.first().map_or(0, Vec::len);
    (0..n).find(|&i| inputs.iter().all(|series| !series[i].is_nan()))
}

/// `EMA: BadParam`, with each parameter outside its range as `name=value (allowed min..=max)` when the code is
/// `BadParam`. With none outside, the crate refused a combination: the message says the function's rule.
pub fn message(function: &str, code: RetCode, params: &[ParamDesc]) -> String {
    let mut text = format!("{function}: {code}");
    if code == RetCode::BadParam {
        let bare = text.len();
        // A parameter's "use the default" value is outside its range, and never the reason.
        let sentinel = |p: &ParamDesc| {
            if p.integer {
                f64::from(Core::INTEGER_DEFAULT)
            } else {
                Core::REAL_DEFAULT
            }
        };
        for p in params
            .iter()
            .filter(|p| !(p.min..=p.max).contains(&p.value) && p.value != sentinel(p))
        {
            let _ = write!(
                text,
                "; {}={} (allowed {}..={})",
                p.name,
                number(p.value),
                number(p.min),
                number(p.max)
            );
        }
        if text.len() == bare {
            let rule = generated::rule(function)
                .unwrap_or("each parameter is in its range, but the crate refuses them together");
            let _ = write!(text, "; {rule}");
        }
    }
    if code == RetCode::OutOfRangeEndIndex {
        let most = Core::INDEX_MAX + 1;
        let _ = write!(
            text,
            "; the crate computes at most {most} bars after the leading NaN"
        );
    }
    text
}

/// `x` as Rust prints it, but in scientific notation once it is large or tiny: `3e37`, not thirty-eight digits, and
/// `1e-8`, not `0.00000001`.
fn number(x: f64) -> String {
    if x == 0.0 || (1e-4..1e16).contains(&x.abs()) {
        format!("{x}")
    } else {
        format!("{x:e}")
    }
}
