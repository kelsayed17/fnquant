//! Per-call settings (`unstable=`, `candles=`) to the `Core` the crate computes with.

use std::borrow::Cow;
use std::sync::LazyLock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ta_lib::{CandleSetting, Core, CoreBuilder, RangeType, RetCode};

use crate::generated::{CANDLE_TYPES, unstable_id};

/// The `Core` of a call that passes no settings: built once, never changed.
static DEFAULT: LazyLock<Core> = LazyLock::new(Core::new);

/// One call's settings, as Python's `_inputs.unstable_pairs` and `_inputs.candle_tuple` give them.
pub struct Settings {
    /// `(unstable id, period)` pairs.
    pub unstable: Vec<(u32, u32)>,
    /// `(range type, average period, factor)` per candle setting, in crate order; `None` keeps the defaults.
    pub candles: Option<[(i32, i32, f64); 11]>,
}

impl Settings {
    /// Settings from the flat 33 numbers `candle_tuple` gives; a number that is not exact raises `ValueError`.
    pub fn new(unstable: Vec<(u32, u32)>, candles: Option<Vec<f64>>) -> PyResult<Self> {
        let candles = match candles {
            None => None,
            Some(numbers) => {
                if numbers.len() != 3 * CANDLE_TYPES.len() {
                    return Err(PyValueError::new_err(format!(
                        "candles must hold {} numbers",
                        3 * CANDLE_TYPES.len()
                    )));
                }
                let mut triples = [(0, 0, 0.0); 11];
                for (triple, chunk) in triples.iter_mut().zip(numbers.chunks(3)) {
                    *triple = (
                        whole(chunk[0], "range type")?,
                        whole(chunk[1], "average period")?,
                        chunk[2],
                    );
                }
                Some(triples)
            }
        };
        Ok(Self { unstable, candles })
    }

    /// The `Core` for these settings, through the crate's builder; the shared default when there are none. A
    /// refusal comes with the setting refused, as `unstable EMA=100000001 (allowed ...)`.
    pub fn core(&self) -> Result<Cow<'static, Core>, (RetCode, String)> {
        if self.unstable.is_empty() && self.candles.is_none() {
            return Ok(Cow::Borrowed(&*DEFAULT));
        }
        // The builder reports one code at `build` for whichever setter refused, so each setting is built as it is
        // added: the first refusal is the setting it names.
        let refused = |builder: &CoreBuilder, what: &dyn Fn() -> String| {
            builder
                .clone()
                .build()
                .map(drop)
                .map_err(|code| (code, what()))
        };
        let mut builder = Core::builder();
        for &(id, period) in &self.unstable {
            let id = unstable_id(id)
                .ok_or_else(|| (RetCode::BadParam, format!("unknown unstable id {id}")))?;
            builder = builder.unstable_period(id, period);
            refused(&builder, &|| {
                format!(
                    "unstable {id:?}={period} (allowed 0..={}, fnquant.AUTO_PREC_4 or fnquant.AUTO_PREC_8)",
                    Core::INDEX_MAX
                )
            })?;
        }
        for (kind, &(range_type, avg_period, factor)) in
            CANDLE_TYPES.iter().zip(self.candles.iter().flatten())
        {
            let what = || format!("candle {kind:?}=({range_type}, {avg_period}, {factor:?})");
            let setting = CandleSetting {
                range_type: RangeType::try_from(range_type).map_err(|code| (code, what()))?,
                avg_period,
                factor,
            };
            builder = builder.candle_setting(*kind, setting);
            refused(&builder, &what)?;
        }
        Ok(Cow::Owned(
            builder
                .build()
                .map_err(|code| (code, "the settings".to_owned()))?,
        ))
    }
}

/// `x` as an `i32`, or a `ValueError` when it is not finite, fractional or out of range.
pub fn whole(x: f64, what: &str) -> PyResult<i32> {
    if x.is_finite() && x.fract() == 0.0 && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x)
    {
        Ok(x as i32)
    } else {
        Err(PyValueError::new_err(format!(
            "candle {what} must be a whole number in the i32 range, got {x}"
        )))
    }
}
