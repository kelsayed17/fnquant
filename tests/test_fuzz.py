"""Property-based fuzzing of every plain function against the oracle, the same comparison as test_matches_crate."""

import dataclasses
from typing import Any

import fnquant as fq
import numpy as np
import pytest
from cases import inputs_for
from fnquant._inputs import candle_tuple
from hypothesis import given
from hypothesis import strategies as st
from support import SPEC, assert_same_bits, expected
from test_functions import SLICE, arrays, call

UNSTABLE_IDS = {u["name"]: u["id"] for u in SPEC["unstable_ids"]}
SPECIAL = [0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, -5e-324, 1.0, 100.0]
# Finite values up to 1e300, specials, and a small pool so ties occur.
element = st.one_of(st.floats(-1e300, 1e300), st.sampled_from(SPECIAL), st.sampled_from([99.0, 100.0, 101.0]))
series = st.lists(element, max_size=300).map(lambda v: np.array(v, dtype=np.float64))

setting = st.builds(
    fq.CandleSetting,
    st.sampled_from(fq.RangeType),
    st.integers(0, 50),
    st.floats(0, 1e300, allow_nan=False, allow_infinity=False),
)
candles = st.builds(fq.CandleSettings, **{f.name: setting for f in dataclasses.fields(fq.CandleSettings)})


def param(p: dict[str, Any]) -> st.SearchStrategy[Any]:
    if p["kind"] == "int":
        return st.integers(p["min"] - 2, min(p["max"], 400))
    if p["kind"] == "real":
        return st.floats(p["min"] - 1, min(p["max"], 400) + 1, allow_nan=False)
    return st.sampled_from([v["value"] for v in p["values"]])


@pytest.mark.parametrize("fn", SLICE, ids=lambda f: f["name"])
def test_fuzz_matches_crate(fn: dict[str, Any]) -> None:
    reads = fn["reads"]
    unstable = st.fixed_dictionaries({}, optional={n: st.integers(0, 50) for n in reads["unstable"]})
    settings = {}
    if reads["unstable"]:
        settings["unstable"] = unstable
    if reads["candles"]:
        settings["candles"] = candles

    @given(x=series, params=st.tuples(*map(param, fn["params"])), kw=st.fixed_dictionaries(settings))
    def check(x: Any, params: tuple[int | float, ...], kw: dict[str, Any]) -> None:  # noqa: ANN401
        xs = inputs_for(fn, x)
        pairs = [(UNSTABLE_IDS[k], v) for k, v in kw.get("unstable", {}).items()]
        numbers = candle_tuple(kw["candles"]) if "candles" in kw else None
        try:
            want = expected(fn["name"], xs, list(params), pairs, numbers)
        except fq.TALibError as error:
            refused = error.code
        else:
            got = arrays(call(fn, xs, list(params), **kw))
            assert len(got) == len(want)
            for g, w in zip(got, want, strict=True):
                assert_same_bits(g, w)
            return
        with pytest.raises(fq.TALibError) as caught:
            call(fn, xs, list(params), **kw)
        assert (caught.value.function, caught.value.code) == (fn["name"], refused)

    check()
