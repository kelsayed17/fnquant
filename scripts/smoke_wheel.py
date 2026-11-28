"""Smoke test run against an installed release wheel: it imports, computes, carries NOTICE, and has no testkit."""

from importlib.metadata import distribution

import fnquant as fq
import numpy as np
from fnquant import _native

out = fq.sma(np.arange(40.0), 30)
assert out.shape == (40,)
assert np.isnan(out[:29]).all(), "sma(30) must have 29 leading NaN"
assert not np.isnan(out[29:]).any()
assert out[29] == 14.5, out[29]

files = distribution("fnquant").files or []
notices = [f for f in files if f.name == "NOTICE" and "dist-info" in str(f)]
assert notices, "NOTICE is not in the wheel's dist-info"
# Everything installs under the package or its dist-info: nothing at the top of site-packages.
stray = sorted({str(f) for f in files if f.parts[0] != "fnquant" and not f.parts[0].endswith(".dist-info")})
assert not stray, f"the wheel installs files outside fnquant/: {stray}"

# The test build adds _testkit; a release wheel must not.
assert not hasattr(_native, "_testkit"), "the wheel was built with the testkit feature"
print("smoke ok")
