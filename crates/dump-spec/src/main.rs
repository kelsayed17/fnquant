//! Writes `scripts/spec.json`: the ta-lib crate's own metadata, from which every per-function binding is generated.

mod names;
mod probe;
mod source_check;

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use ta_lib::abstract_api::{FUNCS, FuncInfo, InputType, OptInputInfo, OptInputType, OutputType};
use ta_lib::abstract_api::{FuncFlags, InputFlags, OutputFlags};
use ta_lib::{CandleSettingType, Core, FuncUnstId, RangeType};

/// The set bits of `bits` as sorted lower-case names; a bit missing from `table` is a bug here, not data to drop.
fn flag_names(bits: u32, table: &[(&'static str, u32)]) -> Vec<&'static str> {
    let mut left = bits;
    let mut out = Vec::new();
    for (name, bit) in table {
        if bits & bit == *bit {
            out.push(*name);
            left &= !bit;
        }
    }
    assert_eq!(left, 0, "unnamed flag bits {left:#x} in {bits:#x}");
    out.sort_unstable();
    out
}

#[allow(deprecated)]
fn output_flags(f: OutputFlags) -> Vec<&'static str> {
    flag_names(
        f.bits(),
        &[
            ("line", OutputFlags::LINE.bits()),
            ("dot_line", OutputFlags::DOT_LINE.bits()),
            ("dash_line", OutputFlags::DASH_LINE.bits()),
            ("dot", OutputFlags::DOT.bits()),
            ("histo", OutputFlags::HISTO.bits()),
            ("pattern_bool", OutputFlags::PATTERN_BOOL.bits()),
            ("pattern_bull_bear", OutputFlags::PATTERN_BULL_BEAR.bits()),
            ("pattern_confirm", OutputFlags::PATTERN_CONFIRM.bits()),
            ("positive", OutputFlags::POSITIVE.bits()),
            ("negative", OutputFlags::NEGATIVE.bits()),
            ("zero", OutputFlags::ZERO.bits()),
            ("upper_limit", OutputFlags::UPPER_LIMIT.bits()),
            ("lower_limit", OutputFlags::LOWER_LIMIT.bits()),
            ("nullable", OutputFlags::NULLABLE.bits()),
            ("display_shift", OutputFlags::DISPLAY_SHIFT.bits()),
            ("pattern_weak", OutputFlags::PATTERN_WEAK.bits()),
        ],
    )
}

fn func_flags(f: FuncFlags) -> Vec<&'static str> {
    flag_names(
        f.bits(),
        &[
            ("overlap", FuncFlags::OVERLAP.bits()),
            ("stream", FuncFlags::STREAM.bits()),
            ("volume", FuncFlags::VOLUME.bits()),
            ("unstable_period", FuncFlags::UNSTABLE_PERIOD.bits()),
            ("candlestick", FuncFlags::CANDLESTICK.bits()),
            ("path_dependent", FuncFlags::PATH_DEPENDENT.bits()),
            ("nan_inf_output", FuncFlags::NAN_INF_OUTPUT.bits()),
            ("period1_identity", FuncFlags::PERIOD1_IDENTITY.bits()),
            ("display_shift", FuncFlags::DISPLAY_SHIFT.bits()),
            ("uses_transcendental", FuncFlags::USES_TRANSCENDENTAL.bits()),
            ("positive_input", FuncFlags::POSITIVE_INPUT.bits()),
        ],
    )
}

fn price_columns(f: InputFlags) -> Vec<&'static str> {
    let all = [
        ("open", InputFlags::PRICE_OPEN),
        ("high", InputFlags::PRICE_HIGH),
        ("low", InputFlags::PRICE_LOW),
        ("close", InputFlags::PRICE_CLOSE),
        ("volume", InputFlags::PRICE_VOLUME),
    ];
    let cols: Vec<_> = all
        .iter()
        .filter(|(_, b)| f.contains(*b))
        .map(|(n, _)| *n)
        .collect();
    let known = all.iter().fold(0, |acc, (_, b)| acc | b.bits());
    assert_eq!(
        f.bits() & !known,
        0,
        "price input reads a column fnquant has no name for: {:#x}",
        f.bits()
    );
    cols
}

fn input(i: &ta_lib::abstract_api::InputInfo) -> Value {
    let (kind, columns) = match i.kind {
        InputType::Real => ("real", None),
        InputType::Integer => ("integer", None),
        InputType::Price => ("price", Some(price_columns(i.flags))),
    };
    let name = names::input_names(i.param_name, &[]).remove(0);
    json!({ "name": name, "kind": kind, "columns": columns })
}

fn param(p: &OptInputInfo) -> Value {
    let (kind, min, max, default, values) = match p.kind {
        OptInputType::IntegerRange {
            min, max, default, ..
        } => ("int", json!(min), json!(max), json!(default), Value::Null),
        OptInputType::RealRange {
            min, max, default, ..
        } => ("real", json!(min), json!(max), json!(default), Value::Null),
        OptInputType::IntegerList { values, default } => (
            "int_list",
            Value::Null,
            Value::Null,
            json!(default),
            json!(
                values
                    .iter()
                    .map(|(v, n)| json!({"value": v, "name": n}))
                    .collect::<Vec<_>>()
            ),
        ),
        OptInputType::RealList { values, default } => (
            "real_list",
            Value::Null,
            Value::Null,
            json!(default),
            json!(
                values
                    .iter()
                    .map(|(v, n)| json!({"value": v, "name": n}))
                    .collect::<Vec<_>>()
            ),
        ),
    };
    json!({
        "name": names::param_name(p.param_name), "crate_name": p.param_name, "display": p.display_name, "hint": p.hint,
        "kind": kind, "min": min, "max": max, "default": default, "values": values,
    })
}

fn function(f: &FuncInfo, reads: &(BTreeSet<&str>, BTreeSet<&str>), index: &[bool]) -> Value {
    assert_eq!(
        f.outputs.len(),
        index.len(),
        "{}: one index flag per output",
        f.name
    );
    let outputs: Vec<Value> = f
        .outputs
        .iter()
        .zip(index)
        .map(|(o, index)| {
            let kind = match o.kind {
                OutputType::Real => "real",
                OutputType::Integer => "integer",
            };
            json!({ "name": names::output_name(o.param_name), "crate_name": o.param_name, "kind": kind,
                    "flags": output_flags(o.flags), "index": index })
        })
        .collect();
    json!({
        "name": f.name, "py": f.name.to_lowercase(), "group": f.group.as_str(), "hint": f.hint,
        "flags": func_flags(f.flags),
        "inputs": f.inputs.iter().map(input).collect::<Vec<_>>(),
        "params": f.opt_inputs.iter().map(param).collect::<Vec<_>>(),
        "outputs": outputs,
        "reads": { "unstable": reads.0, "candles": reads.1 },
    })
}

/// The 33 live unstable-period ids. `FuncUnstId` is non-exhaustive and not iterable, so they are listed by hand;
/// `UNUSED_*` and `ALL` are left out.
const UNSTABLE: [(&str, FuncUnstId); 33] = {
    use FuncUnstId as U;
    [
        ("ADX", U::ADX),
        ("ATR", U::ATR),
        ("CMO", U::CMO),
        ("DX", U::DX),
        ("EMA", U::EMA),
        ("HT_DCPERIOD", U::HT_DCPERIOD),
        ("HT_DCPHASE", U::HT_DCPHASE),
        ("HT_PHASOR", U::HT_PHASOR),
        ("HT_SINE", U::HT_SINE),
        ("HT_TRENDLINE", U::HT_TRENDLINE),
        ("HT_TRENDMODE", U::HT_TRENDMODE),
        ("KAMA", U::KAMA),
        ("MAMA", U::MAMA),
        ("MINUS_DI", U::MINUS_DI),
        ("MINUS_DM", U::MINUS_DM),
        ("NATR", U::NATR),
        ("PLUS_DI", U::PLUS_DI),
        ("PLUS_DM", U::PLUS_DM),
        ("RSI", U::RSI),
        ("T3", U::T3),
        ("RMA", U::RMA),
        ("HA", U::HA),
        ("RVI", U::RVI),
        ("FRAMA", U::FRAMA),
        ("MCGD", U::MCGD),
        ("VIDYA", U::VIDYA),
        ("STC", U::STC),
        ("SWAK_GAUSS", U::SWAK_GAUSS),
        ("SWAK_BUTTER", U::SWAK_BUTTER),
        ("SWAK_HP", U::SWAK_HP),
        ("SWAK_2PHP", U::SWAK_2PHP),
        ("SWAK_BP", U::SWAK_BP),
        ("FISHER", U::FISHER),
    ]
};

fn unstable_ids() -> Vec<Value> {
    UNSTABLE
        .iter()
        .map(|(n, id)| json!({ "name": n, "id": *id as u32 }))
        .collect()
}

/// The 11 candle settings in crate order: fnquant's name, the crate's, and its `CandleSettingType`.
const CANDLES: [(&str, &str, CandleSettingType); 11] = {
    use CandleSettingType as C;
    [
        ("body_long", "BodyLong", C::BodyLong),
        ("body_very_long", "BodyVeryLong", C::BodyVeryLong),
        ("body_short", "BodyShort", C::BodyShort),
        ("body_doji", "BodyDoji", C::BodyDoji),
        ("shadow_long", "ShadowLong", C::ShadowLong),
        ("shadow_very_long", "ShadowVeryLong", C::ShadowVeryLong),
        ("shadow_short", "ShadowShort", C::ShadowShort),
        ("shadow_very_short", "ShadowVeryShort", C::ShadowVeryShort),
        ("near", "Near", C::Near),
        ("far", "Far", C::Far),
        ("equal", "Equal", C::Equal),
    ]
};

fn candle_settings() -> Vec<Value> {
    let core = Core::new();
    CANDLES
        .iter()
        .map(|(name, crate_name, t)| {
            let s = core.get_candle_setting(*t).expect("a single candle setting");
            let range = match s.range_type {
                RangeType::RealBody => "RealBody",
                RangeType::HighLow => "HighLow",
                RangeType::Shadows => "Shadows",
                _ => panic!("new RangeType"),
            };
            json!({ "name": name, "crate": crate_name, "range_type": range, "avg_period": s.avg_period, "factor": s.factor })
        })
        .collect()
}

fn ma_types() -> Vec<Value> {
    let ma = FUNCS
        .iter()
        .flat_map(|f| f.opt_inputs)
        .find(|p| p.param_name == "optInMAType")
        .expect("a matype parameter");
    let OptInputType::IntegerList { values, .. } = ma.kind else {
        panic!("matype is not an integer list")
    };
    values
        .iter()
        .map(|(v, n)| json!({ "value": v, "name": n }))
        .collect()
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: dump-spec <spec.json>");
    let mut funcs: Vec<&FuncInfo> = FUNCS.iter().collect();
    funcs.sort_by_key(|f| f.name);
    let data = probe::datasets();
    let variants = probe::Variants::new(&UNSTABLE, &CANDLES);
    let dir = source_check::ta_func_dir();
    let candle_names = CANDLES.map(|(n, c, _)| (n, c));
    let files: BTreeMap<String, String> = funcs
        .iter()
        .map(|f| {
            let file = dir.join(format!("{}.rs", f.name.to_lowercase()));
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|e| panic!("reading {}: {e}", file.display()));
            (f.name.to_lowercase(), text)
        })
        .collect();
    let reach = source_check::unstable_closure(&files);
    let mut unreachable_used = BTreeSet::new();
    let mut disagree = Vec::new();
    let mut entries = Vec::new();
    for f in funcs {
        let reads = probe::reads(f, &data, &variants);
        let index = probe::index_outputs(f, &data);
        let lower = f.name.to_lowercase();
        let src = source_check::parse(&files[&lower], &candle_names);
        let reachable = &reach[&lower];
        for id in &reads.0 {
            if !reachable.contains(*id) {
                disagree.push(format!(
                    "{}: unstable {id} probed but not in the source",
                    f.name
                ));
            }
        }
        for id in reachable {
            if reads.0.contains(id.as_str()) {
                continue;
            }
            match source_check::UNREACHABLE
                .iter()
                .find(|(n, i, _)| *n == f.name && i == id)
            {
                Some(entry) => {
                    unreachable_used.insert(*entry);
                }
                None => disagree.push(format!(
                    "{}: unstable {id} in the source but never probed",
                    f.name
                )),
            }
        }
        let probed: BTreeSet<String> = reads.1.iter().map(|s| (*s).to_string()).collect();
        if probed != src.candles {
            disagree.push(format!(
                "{}: candles probed {probed:?}, source {:?}",
                f.name, src.candles
            ));
        }
        for (o, &i) in f.outputs.iter().zip(&index) {
            if i != src.index.contains(o.param_name) {
                disagree.push(format!(
                    "{} {}: index probed {i}, source {}",
                    f.name, o.param_name, !i
                ));
            }
        }
        entries.push(function(f, &reads, &index));
    }
    for entry in source_check::UNREACHABLE {
        if !unreachable_used.contains(&entry) {
            disagree.push(format!("stale unreachable entry {entry:?}"));
        }
    }
    assert!(
        disagree.is_empty(),
        "the probe and the crate's source disagree:\n{}",
        disagree.join("\n")
    );
    let spec = json!({
        "ta_lib": "0.8.3",
        "functions": entries,
        "unstable_ids": unstable_ids(),
        "candle_settings": candle_settings(),
        "ma_types": ma_types(),
        "index_max": Core::INDEX_MAX,
        "auto_prec": { "AUTO_PREC_4": Core::UNSTABLE_AUTO_PREC_4, "AUTO_PREC_8": Core::UNSTABLE_AUTO_PREC_8 },
    });
    // serde_json's default map is a BTreeMap, so keys come out sorted.
    let text = serde_json::to_string_pretty(&spec).expect("spec serializes") + "\n";
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("writing {path}: {e}"));
}
