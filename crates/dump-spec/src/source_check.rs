//! The crate's own source, read as a second signal for what the probe finds: the candle settings each function names,
//! the unstable ids it can reach, and the outputs its docs call an absolute index.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

/// `src/ta_func` of the `ta-lib` package Cargo resolved for this workspace.
pub fn ta_func_dir() -> PathBuf {
    let out = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args(["metadata", "--format-version", "1", "--locked"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("running cargo metadata");
    assert!(
        out.status.success(),
        "cargo metadata: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("cargo metadata's JSON");
    let manifest = meta["packages"]
        .as_array()
        .expect("a package list")
        .iter()
        .find(|p| p["name"] == "ta-lib")
        .and_then(|p| p["manifest_path"].as_str())
        .expect("the ta-lib package's manifest_path");
    PathBuf::from(manifest)
        .with_file_name("src")
        .join("ta_func")
}

/// What one function's source file says.
pub struct Source {
    /// Candle settings by fnquant's name (`body_doji`).
    pub candles: BTreeSet<String>,
    /// Outputs by the crate's name (`outPivotIdx`) whose doc bullet says "Absolute index".
    pub index: BTreeSet<String>,
}

/// Each identifier that follows `lead` in `text`, with its byte offset and the text after it.
fn words_after<'a>(
    text: &'a str,
    lead: &'a str,
) -> impl Iterator<Item = (usize, &'a str, &'a str)> {
    text.match_indices(lead).map(move |(at, _)| {
        let rest = &text[at + lead.len()..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        (at, &rest[..end], &rest[end..])
    })
}

/// `candles` maps the crate's `CandleSettingType` names to fnquant's: `("body_doji", "BodyDoji")`.
pub fn parse(text: &str, candles: &[(&str, &str)]) -> Source {
    let mut found = BTreeSet::new();
    for (lead, crate_side) in [("candle_settings.", false), ("CandleSettingType::", true)] {
        for (_, word, _) in words_after(text, lead) {
            let name = if crate_side {
                candles.iter().find(|(_, c)| *c == word).map(|(n, _)| *n)
            } else {
                candles.iter().find(|(n, _)| *n == word).map(|(n, _)| *n)
            };
            found.insert(
                name.unwrap_or_else(|| panic!("unknown candle setting {lead}{word}"))
                    .to_string(),
            );
        }
    }
    // An output's doc bullet is `/// * `outX` — text`, continued on lines indented past the `*`.
    let mut index = BTreeSet::new();
    let lines: Vec<&str> = text.lines().map(str::trim_start).collect();
    for (i, line) in lines.iter().enumerate() {
        let Some(rest) = line.strip_prefix("/// * `out") else {
            continue;
        };
        let Some(end) = rest.find('`') else {
            continue;
        };
        let mut bullet = rest[end..].to_string();
        for more in lines[i + 1..].iter().take_while(|l| l.starts_with("///  ")) {
            bullet.push(' ');
            bullet.push_str(more.trim_start_matches('/').trim());
        }
        if bullet.contains("Absolute index") {
            index.insert(format!("out{}", &rest[..end]));
        }
    }
    Source {
        candles: found,
        index,
    }
}

/// Unstable ids no input can make a function read although its source reaches them, each with the crate lines that
/// show why. `main` fails on an entry that no longer matches.
pub const UNREACHABLE: [(&str, &str, &str); 2] = [
    (
        "SAR",
        "MINUS_DM",
        "sar.rs:276 and sar.rs:814 call minus_dm(.., 1, ..); minus_dm.rs:88-92 gives period 1 a fixed lookback of 1",
    ),
    (
        "SAREXT",
        "MINUS_DM",
        "sarext.rs:408 and sarext.rs:1062 call minus_dm(.., 1, ..); minus_dm.rs:88-92 gives period 1 a fixed lookback of 1",
    ),
];

/// The unstable ids each function can reach by its source: the `FuncUnstId::X` its own file names, and those of every
/// function file it calls into with `self.<method>(`, transitively. `files` maps each function's lower-case name to
/// its source; comment lines are ignored.
pub fn unstable_closure(files: &BTreeMap<String, String>) -> BTreeMap<String, BTreeSet<String>> {
    let code: BTreeMap<&str, String> = files
        .iter()
        .map(|(name, text)| {
            let lines = text.lines().filter(|l| !l.trim_start().starts_with("//"));
            (name.as_str(), lines.collect::<Vec<_>>().join("\n"))
        })
        .collect();
    let mut defined: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (&name, text) in &code {
        for (at, word, rest) in words_after(text, "fn ") {
            let after_ident = text[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
            if !after_ident && rest.starts_with(['(', '<']) {
                defined.entry(word).or_default().insert(name);
            }
        }
    }
    let mut calls: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut reach: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for (&name, text) in &code {
        let mut to = BTreeSet::new();
        for (_, method, rest) in words_after(text, "self.") {
            let Some(owners) = defined.get(method) else {
                continue;
            };
            if !rest.starts_with('(') || owners.contains(name) {
                continue;
            }
            assert!(
                owners.len() == 1,
                "{name}: self.{method}( could be any of {owners:?}"
            );
            to.extend(owners);
        }
        calls.insert(name, to);
        let ids = words_after(text, "FuncUnstId::").map(|(_, id, _)| id);
        reach.insert(
            name,
            ids.filter(|id| !["ALL", "COUNT"].contains(id))
                .map(str::to_string)
                .collect(),
        );
    }
    loop {
        let mut grew = false;
        for (name, to) in &calls {
            let more: BTreeSet<String> = to.iter().flat_map(|t| reach[t].clone()).collect();
            let own = reach.get_mut(name).expect("every file has a set");
            let before = own.len();
            own.extend(more);
            grew |= own.len() > before;
        }
        if !grew {
            break;
        }
    }
    reach
        .into_iter()
        .map(|(n, ids)| (n.to_string(), ids))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_settings_and_index_bullets() {
        let text = "
            let p = self.candle_settings.body_doji.avg_period;
            let t = CandleSettingType::Near;
            /// * `outReal` — The average.
            /// * `outMinIdx` — Absolute
            ///   index of the minimum.
            /// * `outMaxIdx` — Absolute index (into inReal) of the maximum.
        ";
        let s = parse(text, &[("body_doji", "BodyDoji"), ("near", "Near")]);
        assert_eq!(
            s.candles.into_iter().collect::<Vec<_>>(),
            ["body_doji", "near"]
        );
        assert_eq!(
            s.index.into_iter().collect::<Vec<_>>(),
            ["outMaxIdx", "outMinIdx"]
        );
    }

    #[test]
    fn unstable_through_calls() {
        let files: BTreeMap<String, String> = [
            (
                "ema",
                "pub fn ema_lookback(&self) { self.unstable_count(FuncUnstId::EMA) }",
            ),
            (
                "macd",
                "fn macd(&self) { self.ema_lookback() }\n// self.rsi_lookback() in a comment",
            ),
            (
                "rsi",
                "pub fn rsi_lookback(&self) { FuncUnstId::RSI; FuncUnstId::ALL }",
            ),
        ]
        .map(|(n, t)| (n.to_string(), t.to_string()))
        .into_iter()
        .collect();
        let r = unstable_closure(&files);
        assert_eq!(r["macd"].iter().collect::<Vec<_>>(), ["EMA"]);
        assert_eq!(r["rsi"].iter().collect::<Vec<_>>(), ["RSI"]);
    }
}
