//! The test oracles: the crate's by-name `abstract_api` on exactly the inputs given, independent of the per-function
//! bindings, and the crate's stream types driven by name, independent of the stream classes. Built only with the
//! `testkit` feature, never into release wheels.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyInt;
use ta_lib::abstract_api::{FuncId, InputType, OutputType, ParamHolder};
use ta_lib::{CandleSetting, Core, OutRange, RangeType, RetCode};

use crate::generated::{CANDLE_TYPES, unstable_id};
use crate::generated_testkit::{func_id, replay};
use crate::settings::whole;
use crate::{guarded, talib_error};

pub enum Param {
    Int(i32),
    Real(f64),
}

/// Parameter `index` as an integer; a missing or real one is `BadParam`.
pub fn int_param(params: &[Param], index: usize) -> Result<i32, RetCode> {
    match params.get(index) {
        Some(Param::Int(value)) => Ok(*value),
        _ => Err(RetCode::BadParam),
    }
}

/// Parameter `index` as a real; a missing or integer one is `BadParam`.
pub fn real_param(params: &[Param], index: usize) -> Result<f64, RetCode> {
    match params.get(index) {
        Some(Param::Real(value)) => Ok(*value),
        _ => Err(RetCode::BadParam),
    }
}

/// One replayed bar: the update (or its refusal's code name), the peek before it (likewise), then the value and
/// `(beg_idx, count)` after it, all raw.
pub type Step = (Py<PyAny>, Py<PyAny>, Py<PyAny>, (usize, usize));

/// A call's output, or its refusal as the code's name.
fn outcome<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    result: Result<T, RetCode>,
) -> PyResult<Py<PyAny>> {
    match result {
        Ok(out) => out.into_py_any(py),
        Err(code) => format!("{code:?}").into_py_any(py),
    }
}

/// The stream `open` makes from `history` (`series` columns), driven over `bars` of `series` numbers each.
pub fn drive<'py, S, T: IntoPyObject<'py>>(
    py: Python<'py>,
    name: &str,
    series: usize,
    history: &[&[f64]],
    bars: &[Vec<f64>],
    open: impl FnOnce(&[&[f64]]) -> Result<S, RetCode>,
    update: impl Fn(&mut S, &[f64]) -> Result<T, RetCode>,
    peek: impl Fn(&S, &[f64]) -> Result<T, RetCode>,
    value: impl Fn(&S) -> T,
    range: impl Fn(&S) -> OutRange,
) -> PyResult<Vec<Step>> {
    if history.len() != series || bars.iter().any(|bar| bar.len() != series) {
        return Err(value_error(format!(
            "{name} takes {series} series and {series} numbers a bar"
        )));
    }
    let mut stream =
        open(history).map_err(|code| talib_error(py, name, code, format!("{name}: {code}")))?;
    bars.iter()
        .map(|bar| {
            let peeked = outcome(py, peek(&stream, bar))?;
            let updated = outcome(py, update(&mut stream, bar))?;
            let OutRange { beg_idx, count } = range(&stream);
            Ok((
                updated,
                peeked,
                value(&stream).into_py_any(py)?,
                (beg_idx, count),
            ))
        })
        .collect()
}

enum Out {
    Real(Vec<f64>),
    Int(Vec<i32>),
}

/// The whole call, as the crate sees it; any rejection is a `RetCode`.
fn run(
    func: FuncId,
    core: &Core,
    inputs: &[&[f64]],
    params: &[Param],
) -> Result<(usize, Vec<Out>), RetCode> {
    let n = inputs.first().map_or(0, |series| series.len());
    let mut holder = func.new_call(core);
    let mut next = inputs.iter();
    for (slot, input) in func.info().inputs.iter().enumerate() {
        match input.kind {
            InputType::Real => {
                holder.set_input(slot, next.next().ok_or(RetCode::BadParam)?)?;
            }
            InputType::Price => {
                // Bit i of the flags is open, high, low, close, volume, open interest, in that order.
                let mut price: [Option<&[f64]>; 6] = [None; 6];
                for (bit, column) in price.iter_mut().enumerate() {
                    if input.flags.0 & (1 << bit) != 0 {
                        *column = Some(next.next().ok_or(RetCode::BadParam)?);
                    }
                }
                let [o, h, l, c, v, oi] = price;
                holder.set_price_input(slot, o, h, l, c, v, oi)?;
            }
            InputType::Integer => return Err(RetCode::InvalidParamHolderType),
        }
    }
    if next.next().is_some() {
        return Err(RetCode::BadParam);
    }
    bind(&mut holder, params)?;
    let mut outs: Vec<Out> = func
        .info()
        .outputs
        .iter()
        .map(|output| match output.kind {
            OutputType::Real => Out::Real(vec![0.0; n]),
            OutputType::Integer => Out::Int(vec![0; n]),
        })
        .collect();
    for (index, out) in outs.iter_mut().enumerate() {
        match out {
            Out::Real(buffer) => holder.set_output(index, buffer)?,
            Out::Int(buffer) => holder.set_int_output(index, buffer)?,
        };
    }
    let range = holder.call(0, n.saturating_sub(1))?;
    for out in &mut outs {
        match out {
            Out::Real(buffer) => buffer.truncate(range.count),
            Out::Int(buffer) => buffer.truncate(range.count),
        }
    }
    Ok((range.beg_idx, outs))
}

/// Binds the optional parameters, in order.
fn bind(holder: &mut ParamHolder<'_>, params: &[Param]) -> Result<(), RetCode> {
    for (index, param) in params.iter().enumerate() {
        match *param {
            Param::Int(value) => holder.set_opt_input(index, value)?,
            Param::Real(value) => holder.set_opt_input(index, value)?,
        };
    }
    Ok(())
}

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// The function, the `Core` for the settings, and the parameters, as both hooks take them.
fn setup(
    py: Python<'_>,
    name: &str,
    params: &[Bound<'_, PyAny>],
    unstable: Vec<(u32, u32)>,
    candles: Option<Vec<f64>>,
) -> PyResult<(FuncId, Core, Vec<Param>)> {
    let func = func_id(name).ok_or_else(|| value_error(format!("unknown function {name:?}")))?;
    let fail = |code: RetCode| talib_error(py, name, code, format!("{name}: {code}"));
    let mut builder = Core::builder();
    for (id, period) in unstable {
        let id = unstable_id(id).ok_or_else(|| value_error(format!("unknown unstable id {id}")))?;
        builder = builder.unstable_period(id, period);
    }
    if let Some(numbers) = candles {
        if numbers.len() != 3 * CANDLE_TYPES.len() {
            return Err(value_error(format!(
                "candles must hold {} numbers",
                3 * CANDLE_TYPES.len()
            )));
        }
        for (kind, triple) in CANDLE_TYPES.iter().zip(numbers.chunks(3)) {
            let range_type = RangeType::try_from(whole(triple[0], "range type")?).map_err(fail)?;
            let setting = CandleSetting {
                range_type,
                avg_period: whole(triple[1], "average period")?,
                factor: triple[2],
            };
            builder = builder.candle_setting(*kind, setting);
        }
    }
    let core = builder.build().map_err(fail)?;
    let params = params
        .iter()
        .map(|p| {
            if p.is_instance_of::<PyInt>() {
                p.extract().map(Param::Int)
            } else {
                p.extract().map(Param::Real)
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((func, core, params))
}

/// `(out_beg_idx, outputs)` of function `name` on `inputs` (price inputs flattened to their columns in OHLCV order).
#[pyfunction]
#[pyo3(name = "call")]
fn call_hook<'py>(
    py: Python<'py>,
    name: &str,
    inputs: Vec<PyReadonlyArray1<'py, f64>>,
    params: Vec<Bound<'py, PyAny>>,
    unstable: Vec<(u32, u32)>,
    candles: Option<Vec<f64>>,
) -> PyResult<(usize, Vec<Bound<'py, PyAny>>)> {
    guarded(|| {
        let (func, core, params) = setup(py, name, &params, unstable, candles)?;
        let series = inputs
            .iter()
            .map(|array| array.as_slice().map_err(|err| value_error(err.to_string())))
            .collect::<PyResult<Vec<_>>>()?;
        let (begin, outs) = run(func, &core, &series, &params)
            .map_err(|code| talib_error(py, name, code, format!("{name}: {code}")))?;
        let arrays = outs
            .into_iter()
            .map(|out| match out {
                Out::Real(buffer) => PyArray1::from_vec(py, buffer).into_any(),
                Out::Int(buffer) => PyArray1::from_vec(py, buffer).into_any(),
            })
            .collect();
        Ok((begin, arrays))
    })
}

/// The lookback of function `name` at `params` and the settings, with no data: a refusal does not depend on inputs.
#[pyfunction]
#[pyo3(name = "lookback")]
fn lookback_hook(
    py: Python<'_>,
    name: &str,
    params: Vec<Bound<'_, PyAny>>,
    unstable: Vec<(u32, u32)>,
    candles: Option<Vec<f64>>,
) -> PyResult<usize> {
    guarded(|| {
        let (func, core, params) = setup(py, name, &params, unstable, candles)?;
        let mut holder = func.new_call(&core);
        bind(&mut holder, &params)
            .and_then(|()| holder.lookback())
            .map_err(|code| talib_error(py, name, code, format!("{name}: {code}")))
    })
}

/// The crate's stream of function `name` opened on `history` and fed `bars` (one number per series each), raw: per
/// bar, `(update, peek, value, (beg_idx, count))`, a refused update or peek as its code's name.
#[pyfunction]
#[pyo3(name = "replay")]
fn replay_hook<'py>(
    py: Python<'py>,
    name: &str,
    history: Vec<PyReadonlyArray1<'py, f64>>,
    params: Vec<Bound<'py, PyAny>>,
    unstable: Vec<(u32, u32)>,
    candles: Option<Vec<f64>>,
    bars: Vec<Vec<f64>>,
) -> PyResult<Vec<Step>> {
    guarded(|| {
        let (_, core, params) = setup(py, name, &params, unstable, candles)?;
        let series = history
            .iter()
            .map(|array| array.as_slice().map_err(|err| value_error(err.to_string())))
            .collect::<PyResult<Vec<_>>>()?;
        replay(py, &core, name, &series, &params, &bars)
            .unwrap_or_else(|| Err(value_error(format!("{name} has no stream"))))
    })
}

/// How many computations so far have released the GIL (`call::detached`).
#[pyfunction]
#[pyo3(name = "releases")]
fn releases_hook() -> usize {
    crate::call::RELEASES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many inputs so far numpy has copied first (`convert::owned`).
#[pyfunction]
#[pyo3(name = "copies")]
fn copies_hook() -> usize {
    crate::convert::COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Registers `_testkit` on the native module.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = PyModule::new(parent.py(), "_testkit")?;
    module.add_function(wrap_pyfunction!(call_hook, &module)?)?;
    module.add_function(wrap_pyfunction!(lookback_hook, &module)?)?;
    module.add_function(wrap_pyfunction!(replay_hook, &module)?)?;
    module.add_function(wrap_pyfunction!(releases_hook, &module)?)?;
    module.add_function(wrap_pyfunction!(copies_hook, &module)?)?;
    parent.add_submodule(&module)
}
