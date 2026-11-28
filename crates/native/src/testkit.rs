//! The test oracle: the crate's by-name `abstract_api` on exactly the inputs given, independent of the per-function
//! bindings. Built only with the `testkit` feature, never into release wheels.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyInt;
use ta_lib::abstract_api::{FuncId, InputType, OutputType, ParamHolder};
use ta_lib::{CandleSetting, Core, RangeType, RetCode};

use crate::generated::{CANDLE_TYPES, unstable_id};
use crate::generated_testkit::func_id;
use crate::settings::whole;
use crate::{guarded, talib_error};

enum Param {
    Int(i32),
    Real(f64),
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

/// Registers `_testkit` on the native module.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = PyModule::new(parent.py(), "_testkit")?;
    module.add_function(wrap_pyfunction!(call_hook, &module)?)?;
    module.add_function(wrap_pyfunction!(lookback_hook, &module)?)?;
    parent.add_submodule(&module)
}
