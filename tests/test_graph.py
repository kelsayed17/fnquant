"""`fnquant.ta`: the plain functions as fnloom nodes, held to the plain functions with the same settings."""

import inspect
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import fnloom
import fnquant as fq
import numpy as np
import pytest
from cases import WALK, inputs_for
from fnloom import source, value
from fnquant import ta
from support import FUNCS, assert_same_bits

# Every generated plain function, each of which must have a node.
SLICE = [f for f in FUNCS.values() if hasattr(fq, f["py"])]
# Factor 5.0 moves CDLDOJI on WALK's bars; at 0.2 the result is the default's, so dropping it would go unseen.
CANDLES = fq.CandleSettings(body_doji=fq.CandleSetting(fq.RangeType.HIGH_LOW, 10, 5.0))


def field_names(fn: dict[str, Any]) -> list[str]:
    """The graph's names for the function's outputs: the node itself, or one field node per output."""
    if len(fn["outputs"]) == 1:
        return [fn["py"]]
    return [f"{fn['py']}_{o['name']}" for o in fn["outputs"]]


def plain_arrays(out: Any) -> list[Any]:  # noqa: ANN401
    return list(out.values()) if isinstance(out, dict) else [out]


def expected_parameters(fn: dict[str, Any]) -> list[tuple[str, object]]:
    """The node's parameters by the rules: series, `<py>_<param>`, then the settings in `reads`."""
    params: list[tuple[str, object]] = [
        (column, inspect.Parameter.empty) for i in fn["inputs"] for column in (i["columns"] or [i["name"]])
    ]
    params += [(f"{fn['py']}_{p['name']}", p["default"]) for p in fn["params"]]
    params += [(f"ta_unstable_{u.lower()}", 0) for u in fn["reads"]["unstable"]]
    if fn["reads"]["candles"]:
        params.append(("ta_candle_settings", fq.CandleSettings()))
    return params


def test_slice() -> None:
    assert {f["name"] for f in SLICE} >= {"EMA", "SIN", "CDLDOJI", "MAXINDEX", "MACD"}


def test_builds() -> None:
    names = set(fnloom.build(ta).node_names())
    assert names >= {"ema", "sin", "cdldoji", "maxindex", "macd", "macd_macd", "macd_macdsignal", "macd_macdhist"}
    assert names >= {name for fn in SLICE for name in field_names(fn)}
    assert set(ta.__all__) == {fn["py"] for fn in SLICE}


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_node_inputs_follow_rules(fn: dict[str, Any]) -> None:
    signature = inspect.signature(getattr(ta, fn["py"]))
    assert [(p.name, p.default) for p in signature.parameters.values()] == expected_parameters(fn)


def settings_for(fn: dict[str, Any]) -> tuple[dict[str, object], dict[str, object]]:
    """Non-default settings: as the node's inputs, and as the plain function's keywords."""
    node: dict[str, object] = {f"ta_unstable_{u.lower()}": 20 for u in fn["reads"]["unstable"]}
    plain: dict[str, object] = {"unstable": dict.fromkeys(fn["reads"]["unstable"], 20)} if node else {}
    if fn["reads"]["candles"]:
        node["ta_candle_settings"] = CANDLES
        plain["candles"] = CANDLES
    return node, plain


FORWARDING = [(fn, False) for fn in SLICE] + [
    (fn, True) for fn in SLICE if fn["reads"]["unstable"] or fn["reads"]["candles"]
]


@pytest.mark.parametrize(
    ("fn", "with_settings"),
    FORWARDING,
    ids=lambda case: case["name"] if isinstance(case, dict) else ("settings" if case else "defaults"),
)
def test_forwarding(fn: dict[str, Any], with_settings: bool) -> None:  # noqa: FBT001
    xs = inputs_for(fn, WALK)
    node_settings, plain_settings = settings_for(fn) if with_settings else ({}, {})
    want = plain_arrays(getattr(fq, fn["py"])(*xs, **plain_settings))
    if with_settings:  # a setting that moves nothing would let a node drop it unseen
        default = plain_arrays(getattr(fq, fn["py"])(*xs))
        assert any(not np.array_equal(w, d, equal_nan=True) for w, d in zip(want, default, strict=True))
    got = getattr(ta, fn["py"])(*xs, **node_settings)
    for g, w in zip(plain_arrays(got), want, strict=True):
        assert_same_bits(g, w)
    if isinstance(got, dict):
        assert list(got) == field_names(fn)
    columns = [c for i in fn["inputs"] for c in (i["columns"] or [i["name"]])]
    run: dict[str, Any] = fnloom.build(ta).execute(
        field_names(fn), inputs=dict(zip(columns, xs, strict=True)) | node_settings
    )
    for name, w in zip(field_names(fn), want, strict=True):
        assert_same_bits(run[name], w)


def test_ema_unstable_forwarded() -> None:
    assert_same_bits(ta.ema(WALK, ta_unstable_ema=20), fq.ema(WALK, unstable={"EMA": 20}))


def test_usage_example() -> None:
    dag = (
        fnloom.Builder()
        .with_modules(ta)
        .with_functions(fnloom.node(ta.ema, name="ema_50", bind={"ema_timeperiod": value(50)}))  # a second EMA
        .with_modules(ta, namespace="fast", bind={"macd_fastperiod": value(5)})  # a second MACD
        .with_modules(ta, namespace="of_ema", bind={"real": source("ema")})  # indicators of EMA
        .build()
    )
    assert dag.nodes["of_ema.ema"].dependencies[0] == "ema"
    run: dict[str, Any] = dag.execute(
        ["ema", "ema_50", "macd_macdhist", "fast.macd_macdhist", "of_ema.ema"],
        inputs={"real": WALK, "ta_unstable_ema": 20},
    )
    unstable: dict[str | fq.UnstableId, int] = {"EMA": 20}
    ema = fq.ema(WALK, unstable=unstable)
    assert_same_bits(run["ema"], ema)
    assert_same_bits(run["ema_50"], fq.ema(WALK, 50, unstable=unstable))
    assert_same_bits(run["macd_macdhist"], fq.macd(WALK, unstable=unstable)["macdhist"])
    assert_same_bits(run["fast.macd_macdhist"], fq.macd(WALK, 5, unstable=unstable)["macdhist"])
    assert_same_bits(run["of_ema.ema"], fq.ema(ema, unstable=unstable))


def run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, check=False
    )


def test_without_fnloom() -> None:
    done = run_python("""
        import sys

        sys.modules["fnloom"] = None
        import fnquant

        assert "fnloom" not in {m for m, v in sys.modules.items() if v is not None}
        try:
            import fnquant.ta
        except ImportError as error:
            print(error)
        """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "fnquant.ta needs fnloom: pip install 'fnquant[graph]'"


def test_candle_settings_default_fingerprints(tmp_path: Path) -> None:
    """A cached graph keys `cdldoji` on `CandleSettings`, default or supplied, when fnquant is installed.

    Editable (as in this checkout), fnloom walks fnquant as the user's code and refuses the dataclass's
    `CandleSetting` class attributes, so the node runs uncached; copied under `site-packages` it is a library.
    """
    site = tmp_path / "site-packages"
    shutil.copytree(Path(fq.__file__).parent, site / "fnquant", ignore=shutil.ignore_patterns("__pycache__"))
    # A repaired wheel (musllinux) bundles shared libraries in a sibling `fnquant.libs` that the extension needs.
    libs = Path(fq.__file__).parent.parent / "fnquant.libs"
    if libs.is_dir():
        shutil.copytree(libs, site / "fnquant.libs")
    done = run_python(
        f"""
        import sys

        sys.path.insert(0, {str(site)!r})
        import fnloom
        import fnquant
        import numpy as np
        from fnquant import ta

        assert fnquant.__file__.startswith({str(site)!r})
        dag = fnloom.Builder().with_modules(ta).with_cache(fnloom.MemoryCache()).build()
        inputs = {{column: np.array([1.0, 2.0, 3.0]) for column in ["open", "high", "low", "close"]}}
        for settings in ({{}}, {{"ta_candle_settings": fnquant.CandleSettings()}}):
            dag.execute(["cdldoji"], inputs=inputs | settings)
            assert dag.explain_cache(["cdldoji"], inputs=inputs | settings)["cdldoji"].status == "hit"
        print("ok")
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
