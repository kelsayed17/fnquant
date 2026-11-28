//! The stream driver every generated stream class goes through: open on the history with the batch driver's
//! leading-NaN skip and settings, and the crate's values and refusals as Python's outputs and `TALibError`.
//!
//! A class holds the crate's stream and `begin`, the bars skipped at open. It is not frozen: `update` and `advance`
//! take `&mut self`, so `PyO3`'s borrow flag (atomic on free-threaded builds) refuses a second thread with
//! `RuntimeError("Already borrowed")` rather than letting two updates race.

use std::fmt::Write as _;

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use ta_lib::{Core, OutRange, RetCode};

use crate::call::{self, OutKind, ParamDesc};
use crate::generated::STREAM_MODULE;
use crate::settings::Settings;
use crate::talib_error;

/// The crate's stream opened by `open` on `inputs` from `begin`, the first bar where no input is NaN, with `begin`.
///
/// Settings and parameters are refused first (through `lookback`), so whether opening errors never depends on the
/// data; then a history with no more than `lookback` bars from `begin` is `InsufficientHistory`, empty or not.
pub fn open<S: Send>(
    py: Python<'_>,
    function: &'static str,
    inputs: Vec<Vec<f64>>,
    settings: Settings,
    params: &[ParamDesc],
    lookback: impl FnOnce(&Core) -> Result<usize, RetCode>,
    open: impl FnOnce(&Core, &[&[f64]]) -> Result<S, RetCode> + Send,
) -> PyResult<(S, usize)> {
    let n = call::equal_lengths(function, &inputs)?;
    let fail = |code| talib_error(py, function, code, call::message(function, code, params));
    let core = settings.core().map_err(|(code, setting)| {
        talib_error(py, function, code, format!("{function}: {code}; {setting}"))
    })?;
    let lookback = lookback(&core).map_err(fail)?;
    let begin = call::first_clean(&inputs).unwrap_or(n);
    if n - begin <= lookback {
        let short = RetCode::InsufficientHistory;
        let message = format!(
            "{function}: {short}; the lookback is {lookback} and the history has {} bars after its leading NaN",
            n - begin
        );
        return Err(talib_error(py, function, short, message));
    }
    let slices: Vec<&[f64]> = inputs.iter().map(|series| &series[begin..]).collect();
    let stream = py.detach(|| open(&core, &slices)).map_err(fail)?;
    Ok((stream, begin))
}

/// A function's outputs, to turn the crate's values into Python's.
pub struct Outputs {
    pub function: &'static str,
    /// The stream class's name, for refusals.
    pub class: &'static str,
    pub kinds: &'static [OutKind],
    /// The keys of the function's `TypedDict`, for several outputs.
    pub keys: &'static [&'static str],
}

impl Outputs {
    /// The crate's value as Python's output (index outputs moved past the `begin` bars skipped at open), or its
    /// refusal of `method` on `bar` (each input's name and number) as `TALibError`.
    pub fn output<T: Value>(
        &self,
        py: Python<'_>,
        begin: usize,
        method: &str,
        bar: &[(&str, f64)],
        result: Result<T, RetCode>,
    ) -> PyResult<Py<PyAny>> {
        result
            .map_err(|code| self.refused(py, method, code, bar))?
            .output(py, self, begin)
    }

    /// The crate's refusal of a call with no value, as `TALibError`.
    pub fn done(&self, py: Python<'_>, method: &str, result: Result<(), RetCode>) -> PyResult<()> {
        result.map_err(|code| self.refused(py, method, code, &[]))
    }

    /// `EmaStream.update: bad parameter; refused real=NaN, not finite`: a `BadParam` names each input that is not finite,
    /// the crate's only reason for it on a bar.
    fn refused(&self, py: Python<'_>, method: &str, code: RetCode, bar: &[(&str, f64)]) -> PyErr {
        let mut text = format!("{}.{method}: {code}", self.class);
        if code == RetCode::BadParam {
            for (name, x) in bar.iter().filter(|(_, x)| !x.is_finite()) {
                let _ = write!(text, "; refused {name}={x}, not finite");
            }
        }
        talib_error(py, self.function, code, text)
    }
}

/// One output value of the crate's.
pub trait Scalar {
    fn scalar(self, py: Python<'_>, kind: OutKind, begin: usize) -> PyResult<Py<PyAny>>;
}

impl Scalar for f64 {
    fn scalar(self, py: Python<'_>, _: OutKind, _: usize) -> PyResult<Py<PyAny>> {
        self.into_py_any(py)
    }
}

impl Scalar for i32 {
    fn scalar(self, py: Python<'_>, kind: OutKind, begin: usize) -> PyResult<Py<PyAny>> {
        match kind {
            OutKind::Index => (i64::from(self) + begin as i64).into_py_any(py),
            OutKind::Integer | OutKind::Real => self.into_py_any(py),
        }
    }
}

/// What a crate stream's `update`, `peek` and `value` return: one value, or a tuple of them in crate order.
pub trait Value {
    fn output(self, py: Python<'_>, outputs: &Outputs, begin: usize) -> PyResult<Py<PyAny>>;
}

impl<T: Scalar> Value for T {
    fn output(self, py: Python<'_>, outputs: &Outputs, begin: usize) -> PyResult<Py<PyAny>> {
        self.scalar(py, outputs.kinds[0], begin)
    }
}

/// Several outputs, `$v` the `$i`th of `$t`, as the function's `TypedDict`.
macro_rules! tuple_value {
    ($($t:ident $v:ident $i:tt),+) => {
        impl<$($t: Scalar),+> Value for ($($t,)+) {
            fn output(self, py: Python<'_>, outputs: &Outputs, begin: usize) -> PyResult<Py<PyAny>> {
                let ($($v,)+) = self;
                let dict = PyDict::new(py);
                $(dict.set_item(outputs.keys[$i], $v.scalar(py, outputs.kinds[$i], begin)?)?;)+
                Ok(dict.into_any().unbind())
            }
        }
    };
}

tuple_value!(A a 0, B b 1);
tuple_value!(A a 0, B b 1, C c 2);
tuple_value!(A a 0, B b 1, C c 2, D d 3);

/// `OutRange(begidx, nbelement)`, with `begidx` counted from the start of the history, skipped bars included.
pub fn out_range(py: Python<'_>, range: OutRange, begin: usize) -> PyResult<Py<PyAny>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let class = CLASS.get_or_try_init(py, || {
        py.import(STREAM_MODULE)?
            .getattr("OutRange")
            .map(Bound::unbind)
    })?;
    class
        .bind(py)
        .call1((range.beg_idx + begin, range.count))
        .map(Bound::unbind)
}
