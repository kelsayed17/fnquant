"""Hypothesis profiles: `ci` (the default) and `nightly`, chosen by HYPOTHESIS_PROFILE."""

import os

from hypothesis import settings

# deadline=None: the first call builds things and timing varies on CI.
settings.register_profile("ci", max_examples=200, deadline=None)
settings.register_profile("nightly", max_examples=20000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

from support import stream  # noqa: E402, F401  # the `stream` fixture, for every test module
