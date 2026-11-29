import json
import keyword
from pathlib import Path

SPEC = json.loads((Path(__file__).parent.parent / "scripts" / "spec.json").read_text())
FUNCS = {f["py"]: f for f in SPEC["functions"]}


def test_costs_cover_every_function() -> None:
    """`scripts/costs.json` has each function's cost per bar, from which gen.py sets where its calls release the GIL."""
    costs = json.loads((Path(__file__).parent.parent / "scripts" / "costs.json").read_text())
    assert set(costs) == {f["name"] for f in SPEC["functions"]}
    assert all(cost > 0 for cost in costs.values())


def test_count() -> None:
    assert len(SPEC["functions"]) == 237
    assert len(FUNCS) == 237


def test_sma_entry() -> None:
    sma = FUNCS["sma"]
    assert [(i["name"], i["kind"]) for i in sma["inputs"]] == [("real", "real")]
    (p,) = sma["params"]
    assert (p["name"], p["kind"], p["min"], p["max"], p["default"]) == ("timeperiod", "int", 1, 100000, 30)
    assert [(o["name"], o["kind"]) for o in sma["outputs"]] == [("real", "real")]


def test_macd_outputs() -> None:
    assert [o["name"] for o in FUNCS["macd"]["outputs"]] == ["macd", "macdsignal", "macdhist"]


def test_ma_types() -> None:
    assert len(SPEC["ma_types"]) == 16
    assert SPEC["ma_types"][15] == {"value": 15, "name": "ALMA"}


def test_unstable_ids() -> None:
    names = {u["name"] for u in SPEC["unstable_ids"]}
    assert len(SPEC["unstable_ids"]) == 33
    assert {"EMA", "FISHER"} <= names
    assert "UNUSED_1" not in names


def test_candle_defaults() -> None:
    doji = next(c for c in SPEC["candle_settings"] if c["name"] == "body_doji")
    assert (doji["range_type"], doji["avg_period"], doji["factor"]) == ("HighLow", 10, 0.1)
    assert len(SPEC["candle_settings"]) == 11


def test_no_python_keyword_or_dupe_params() -> None:
    for f in SPEC["functions"]:
        names = [i["name"] for i in f["inputs"]] + [p["name"] for p in f["params"]]
        assert not [n for n in names if keyword.iskeyword(n)], f["name"]
        assert len(names) == len(set(names)), f["name"]


def test_reads_examples() -> None:
    reads = {name: f["reads"] for name, f in FUNCS.items()}
    assert reads["sma"] == {"unstable": [], "candles": []}
    assert reads["ema"] == {"unstable": ["EMA"], "candles": []}
    assert reads["macd"] == {"unstable": ["EMA"], "candles": []}
    assert {"EMA", "KAMA", "MAMA", "T3", "VIDYA"} <= set(reads["ma"]["unstable"])
    assert reads["ma"]["candles"] == []
    assert reads["cdldoji"] == {"unstable": [], "candles": ["body_doji"]}
    assert reads["sin"] == {"unstable": [], "candles": []}
    # CRSI reads RSI only once an RSI leg's lookback dominates (ta-lib 0.8.3 crsi.rs:101-103).
    assert reads["crsi"]["unstable"] == ["RSI"]
    for f in SPEC["functions"]:
        for kind in ("unstable", "candles"):
            assert f["reads"][kind] == sorted(set(f["reads"][kind])), f["name"]


def test_index_outputs() -> None:
    index = {(f["name"], o["name"]) for f in SPEC["functions"] for o in f["outputs"] if o["index"]}
    assert index == {
        ("MAXINDEX", "integer"),
        ("MININDEX", "integer"),
        ("MINMAXINDEX", "minidx"),
        ("MINMAXINDEX", "maxidx"),
        ("ZIGZAG", "pivotidx"),
    }
