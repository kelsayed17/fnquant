import numpy as np
from numpy.typing import NDArray

def _panic() -> None: ...
def _bad_param() -> None: ...

class _Testkit:
    def call(
        self,
        name: str,
        inputs: list[NDArray[np.float64]],
        params: list[int | float],
        unstable: list[tuple[int, int]],
        candles: tuple[float, ...] | None,
    ) -> tuple[int, list[NDArray]]: ...

_testkit: _Testkit  # only in builds with the testkit feature
