//! The crate's own source, read as a second signal for what the probe finds: the candle settings each function names,
//! and the outputs its docs call an absolute index.

use std::collections::BTreeSet;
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

/// `candles` maps the crate's `CandleSettingType` names to fnquant's: `("body_doji", "BodyDoji")`.
pub fn parse(text: &str, candles: &[(&str, &str)]) -> Source {
    let mut found = BTreeSet::new();
    for (lead, crate_side) in [("candle_settings.", false), ("CandleSettingType::", true)] {
        for (at, _) in text.match_indices(lead) {
            let rest = &text[at + lead.len()..];
            let word = &rest[..rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len())];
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
}
