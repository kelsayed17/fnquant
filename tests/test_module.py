import copy
import importlib.metadata
import importlib.util
import pickle
import sys
import sysconfig
import typing
from concurrent.futures import ProcessPoolExecutor

import fnquant
import numpy as np
import pytest


def test_versions() -> None:
    assert fnquant.TA_LIB_VERSION == "0.8.3"
    assert fnquant.__version__ == importlib.metadata.version("fnquant")


def test_talib_error_is_value_error() -> None:
    assert issubclass(fnquant.TALibError, ValueError)
    error = fnquant.TALibError("bad", "SMA", "BadParam")
    assert (error.function, error.code, str(error)) == ("SMA", "BadParam", "bad")


def test_talib_error_pickles_and_copies() -> None:
    error = fnquant.TALibError("bad", "SMA", "BadParam")
    twins = [pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)]  # noqa: S301  # our own bytes
    for twin in twins:
        assert type(twin) is fnquant.TALibError
        assert (twin.function, twin.code, str(twin)) == ("SMA", "BadParam", "bad")


def test_talib_error_crosses_processes() -> None:
    """A refusal in a worker process reaches the parent as itself, not as `BrokenProcessPool`."""
    with ProcessPoolExecutor(1) as pool:
        future = pool.submit(fnquant.ema, np.arange(50.0), 0)
        with pytest.raises(fnquant.TALibError) as caught:
            future.result()
    assert (caught.value.function, caught.value.code) == ("EMA", "BadParam")
    assert "timeperiod=0" in str(caught.value)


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


def test_public_names_report_the_package() -> None:
    """Pickles, tracebacks and `help` name `fnquant.X`, never the private module that defines X."""
    public = [getattr(fnquant, name) for name in [*fnquant.__all__, "max", "min", "sum"]]
    for obj in public:
        if callable(obj):
            assert obj.__module__ == "fnquant", obj
            if isinstance(obj, type):
                typing.get_type_hints(obj)  # annotations still resolve
    things = [fnquant.macd(np.arange(40.0)), fnquant.CandleSettings(), fnquant.MAType.EMA, fnquant.sma]
    blob = pickle.dumps(things)
    assert b"fnquant._" not in blob
    back = pickle.loads(blob)  # noqa: S301  # our own bytes
    assert back[1:] == things[1:]
    assert type(back[0]) is fnquant.MACD


def test_star_import_leaves_the_builtins() -> None:
    namespace: dict[str, object] = {}
    exec("from fnquant import *", namespace)  # noqa: S102  # a fixed string
    assert "sma" in namespace
    assert not {"max", "min", "sum"} & namespace.keys()
    functions = fnquant._functions
    assert (fnquant.max, fnquant.min, fnquant.sum) == (functions.max, functions.min, functions.sum)
