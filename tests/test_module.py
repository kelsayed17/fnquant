import importlib.metadata
import importlib.util
import sys
import sysconfig

import fnquant
import pytest


def test_versions() -> None:
    assert fnquant.TA_LIB_VERSION == "0.8.3"
    assert fnquant.__version__ == importlib.metadata.version("fnquant")


def test_talib_error_is_value_error() -> None:
    assert issubclass(fnquant.TALibError, ValueError)
    error = fnquant.TALibError("bad", "SMA", "BadParam")
    assert (error.function, error.code, str(error)) == ("SMA", "BadParam", "bad")


def test_panic_becomes_kernel_panic() -> None:
    assert issubclass(fnquant.KernelPanic, RuntimeError)
    with pytest.raises(fnquant.KernelPanic):
        fnquant._native._panic()


def test_native_error_is_talib_error() -> None:
    with pytest.raises(fnquant.TALibError) as caught:
        fnquant._native._bad_param()
    assert (caught.value.function, caught.value.code) == ("TEST", "BadParam")


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs a free-threaded build")
def test_free_threading_declared() -> None:
    assert not sys._is_gil_enabled()


def test_public_stream() -> None:
    """Every function has a stream, public as `fnquant.stream` and exported from `fnquant`."""
    assert "stream" in fnquant.__all__
    assert fnquant.stream is importlib.import_module("fnquant.stream")
    assert not importlib.util.find_spec("fnquant._stream")
    classes = [v for k, v in vars(fnquant.stream).items() if k.endswith("Stream")]
    assert len(classes) == 237
    assert all(c.__module__ == "fnquant.stream" for c in classes)
