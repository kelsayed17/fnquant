"""fnquant: TA-Lib's official Rust crate for Python."""

from importlib.metadata import version

from fnquant import _native
from fnquant._errors import KernelPanic, TALibError
from fnquant._settings import (
    AUTO_PREC_4,
    AUTO_PREC_8,
    CandleSetting,
    CandleSettings,
    MAType,
    RangeType,
    UnstableId,
)

__version__ = version("fnquant")
TA_LIB_VERSION = "0.8.3"

__all__ = [
    "AUTO_PREC_4",
    "AUTO_PREC_8",
    "TA_LIB_VERSION",
    "CandleSetting",
    "CandleSettings",
    "KernelPanic",
    "MAType",
    "RangeType",
    "TALibError",
    "UnstableId",
    "__version__",
    "_native",
]
