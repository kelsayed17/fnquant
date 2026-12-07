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
from cases import WALK, changed, columns, inputs_for, moving_case
from fnloom import source, value
from fnquant import ta
from numpy.typing import NDArray
from support import FUNCS, assert_same_bits

# Every function in the spec, each of which must have a node.
ALL = list(FUNCS.values())
PY_TYPES = {"int": int, "real": float, "int_list": int}


def field_names(fn: dict[str, Any]) -> list[str]:
    """The graph's names for the function's outputs: the node itself, or one field node per output."""
    if len(fn["outputs"]) == 1:
        return [fn["py"]]
    return [f"{fn['py']}_{o['name']}" for o in fn["outputs"]]


def plain_arrays(out: Any) -> list[Any]:  # noqa: ANN401
    """A plain call's (a NamedTuple) or a node's (a dict of fields) outputs in crate order."""
    if isinstance(out, dict):
        return list(out.values())
    return list(out) if isinstance(out, tuple) else [out]


def expected_parameters(fn: dict[str, Any]) -> list[tuple[str, object, object]]:
    """The node's parameters by the rules, with their annotations.

    Series, `<py>_<param>`, then the settings in `reads`. fnloom refuses an int for a float input at run time, so a
    real parameter must say `float`.
    """
    params: list[tuple[str, object, object]] = [(c, inspect.Parameter.empty, NDArray[np.float64]) for c in columns(fn)]
    params += [(f"{fn['py']}_{p['name']}", p["default"], PY_TYPES[p["kind"]]) for p in fn["params"]]
    params += [(f"ta_unstable_{u.lower()}", 0, int) for u in fn["reads"]["unstable"]]
    if fn["reads"]["candles"]:
        params.append(("ta_candles", fq.CandleSettings(), fq.CandleSettings))
    return params


def test_builds() -> None:
    names = set(fnloom.build(ta).node_names())
    assert names >= {"ema", "sin", "cdldoji", "maxindex", "macd", "macd_macd", "macd_macdsignal", "macd_macdhist"}
    assert names >= {name for fn in ALL for name in field_names(fn)}
    assert ta.__all__ == sorted(fn["py"] for fn in ALL)
    assert {"max", "min", "sum"} <= set(ta.__all__)


@pytest.mark.parametrize("fn", ALL, ids=lambda f: f["name"])
def test_node_inputs_follow_rules(fn: dict[str, Any]) -> None:
    parameters = inspect.signature(getattr(ta, fn["py"])).parameters.values()
    assert [(p.name, p.default, p.annotation) for p in parameters] == expected_parameters(fn)
    for p in parameters:  # a default of another type than its annotation (`0` for a float) would not pass fnloom
        assert p.default is inspect.Parameter.empty or type(p.default) is p.annotation, p.name


def settings_for(fn: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Non-default settings, every one the function reads: as the node's inputs, and as the plain function's."""
    plain = changed(fn)
    node: dict[str, Any] = {f"ta_unstable_{u.lower()}": v for u, v in plain.get("unstable", {}).items()}
    if "candles" in plain:
        node["ta_candles"] = plain["candles"]
    return node, plain


FORWARDING = [(fn, False) for fn in ALL] + [
    (fn, True) for fn in ALL if fn["reads"]["unstable"] or fn["reads"]["candles"]
]


DAG = fnloom.build(ta)


@pytest.mark.parametrize(
    ("fn", "with_settings"),
    FORWARDING,
    ids=lambda case: case["name"] if isinstance(case, dict) else ("settings" if case else "defaults"),
)
def test_forwarding(fn: dict[str, Any], with_settings: bool) -> None:  # noqa: FBT001
    node_settings, plain_settings = settings_for(fn) if with_settings else ({}, {})
    xs, params = inputs_for(fn, WALK), [p["default"] for p in fn["params"]]
    if with_settings:  # a setting that moves nothing would let a node drop it unseen
        case = moving_case(fn, plain_settings)
        assert case is not None
        params, xs = case
    want = plain_arrays(getattr(fq, fn["py"])(*xs, *params, **plain_settings))
    node_params = {f"{fn['py']}_{p['name']}": v for p, v in zip(fn["params"], params, strict=True)}
    got = getattr(ta, fn["py"])(*xs, **node_params, **node_settings)
    for g, w in zip(plain_arrays(got), want, strict=True):
        assert_same_bits(g, w)
    if isinstance(got, dict):
        assert list(got) == field_names(fn)
    run: dict[str, Any] = DAG.execute(
        field_names(fn), inputs=dict(zip(columns(fn), xs, strict=True)) | node_params | node_settings
    )
    for name, w in zip(field_names(fn), want, strict=True):
        assert_same_bits(run[name], w)


ONE_OF_SEVERAL = [(fn, u) for fn in ALL if len(fn["reads"]["unstable"]) > 1 for u in fn["reads"]["unstable"]]


@pytest.mark.parametrize(
    ("fn", "unstable"), ONE_OF_SEVERAL, ids=lambda case: case["name"] if isinstance(case, dict) else case
)
def test_one_unstable_period_of_several(fn: dict[str, Any], unstable: str) -> None:
    """One unstable period of those a node reads, set alone (the others at 0), reaches the plain call as given."""
    plain_settings = changed(fn, unstable)
    case = moving_case(fn, plain_settings)
    assert case is not None, "the period moves nothing, so a node that dropped it would go unseen"
    params, xs = case
    want = plain_arrays(getattr(fq, fn["py"])(*xs, *params, **plain_settings))
    node_params = {f"{fn['py']}_{p['name']}": v for p, v in zip(fn["params"], params, strict=True)}
    got = getattr(ta, fn["py"])(*xs, **node_params, **{f"ta_unstable_{unstable.lower()}": 20})
    for g, w in zip(plain_arrays(got), want, strict=True):
        assert_same_bits(g, w)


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
    assert_same_bits(run["macd_macdhist"], fq.macd(WALK, unstable=unstable).macdhist)
    assert_same_bits(run["fast.macd_macdhist"], fq.macd(WALK, 5, unstable=unstable).macdhist)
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
        for settings in ({{}}, {{"ta_candles": fnquant.CandleSettings()}}):
            dag.execute(["cdldoji"], inputs=inputs | settings)
            assert dag.explain_cache(["cdldoji"], inputs=inputs | settings)["cdldoji"].status == "hit"
        print("ok")
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
