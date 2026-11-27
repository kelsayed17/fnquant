"""Smoke test run against an installed release wheel: it imports, computes, carries NOTICE, and has no testkit."""

from importlib.metadata import distribution

import fnquant as fq
import numpy as np
from fnquant import _native

# Task 13 adds fq.sma: delete the ty ignore below then (ty flags an unused one).
out = fq.sma(np.arange(40.0), 30)  # ty: ignore[missing-attribute]
assert out.shape == (40,)
assert np.isnan(out[:29]).all(), "sma(30) must have 29 leading NaN"
assert not np.isnan(out[29:]).any()
assert out[29] == 14.5, out[29]

notices = [f for f in distribution("fnquant").files or [] if f.name == "NOTICE" and "dist-info" in str(f)]
assert notices, "NOTICE is not in the wheel's dist-info"

# The test build adds _testkit; a release wheel must not.
assert not hasattr(_native, "_testkit"), "the wheel was built with the testkit feature"
print("smoke ok")
