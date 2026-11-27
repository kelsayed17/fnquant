//! The crate's parameter names (`optInTimePeriod`) as the lower-case Python names fnquant uses.

/// A required input's Python-side names: the OHLCV columns of a price input, else the one stripped name.
pub fn input_names(param: &str, price_columns: &[&'static str]) -> Vec<String> {
    if price_columns.is_empty() {
        vec![strip(param, "in")]
    } else {
        price_columns.iter().map(|c| (*c).to_string()).collect()
    }
}

/// `optInFastK_Period` -> `fastk_period`.
pub fn param_name(param: &str) -> String {
    strip(param, "optIn")
}

/// `outRealUpperBand` -> `upperband`; a bare `outReal` / `outInteger` stays `real` / `integer`.
pub fn output_name(param: &str) -> String {
    let s = param.strip_prefix("out").unwrap_or(param);
    for lead in ["Real", "Integer"] {
        if let Some(rest) = s.strip_prefix(lead)
            && !rest.is_empty()
        {
            return rest.to_lowercase();
        }
    }
    s.to_lowercase()
}

/// Drop `prefix` when an upper-case letter follows (so `inReal` loses `in`, but a name like `index` would not).
fn strip(param: &str, prefix: &str) -> String {
    match param.strip_prefix(prefix) {
        Some(rest) if rest.starts_with(|c: char| c.is_ascii_uppercase()) => rest.to_lowercase(),
        _ => param.to_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params() {
        assert_eq!(param_name("optInTimePeriod"), "timeperiod");
        assert_eq!(param_name("optInFastK_Period"), "fastk_period");
        assert_eq!(param_name("optInNbDevUp"), "nbdevup");
        assert_eq!(param_name("optInMAType"), "matype");
    }

    #[test]
    fn inputs() {
        assert_eq!(input_names("inReal", &[]), ["real"]);
        assert_eq!(input_names("inReal1", &[]), ["real1"]);
        assert_eq!(input_names("inPeriods", &[]), ["periods"]);
        let hlcv = ["high", "low", "close", "volume"];
        assert_eq!(input_names("inPriceHLCV", &hlcv), hlcv);
    }

    #[test]
    fn outputs() {
        assert_eq!(output_name("outReal"), "real");
        assert_eq!(output_name("outRealUpperBand"), "upperband");
        assert_eq!(output_name("outMACDSignal"), "macdsignal");
        assert_eq!(output_name("outInteger"), "integer");
        assert_eq!(output_name("outPivotIdx"), "pivotidx");
    }
}
