"""fnquant: TA-Lib's official Rust crate for Python."""

from importlib.metadata import version

from fnquant import _native
from fnquant._errors import KernelPanic, TALibError

__version__ = version("fnquant")
TA_LIB_VERSION = "0.8.3"

__all__ = ["TA_LIB_VERSION", "KernelPanic", "TALibError", "__version__", "_native"]
