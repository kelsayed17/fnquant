import copy
import importlib.metadata
import importlib.util
import inspect
import pickle
import re
import subprocess
import sys
import sysconfig
import typing
from concurrent.futures import ProcessPoolExecutor

import fnquant
import fnquant.stream
import numpy as np
import pytest
from support import SPEC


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


@pytest.mark.parametrize("module", [fnquant, fnquant.stream], ids=lambda m: m.__name__)
def test_talib_names_say_the_lower_case_function(module: object) -> None:
    """ta-lib's name of each function, `SMA`, is an error naming fnquant's, `sma`, and no class answers to it.

    A function with several outputs gives a `MacdResult`, so ta-lib's call, `fq.ACCBANDS(high, low, close)`, cannot
    build a tuple of the inputs.
    """
    name = getattr(module, "__name__", "")
    for fn in SPEC["functions"]:
        hint = f"module '{name}' has no attribute '{fn['name']}'; its functions are lower case: {name}.{fn['py']}"
        with pytest.raises(AttributeError, match=f"^{re.escape(hint)}$"):
            getattr(module, fn["name"])
        assert not hasattr(module, fn["name"])


@pytest.mark.skipif(sys.version_info < (3, 15), reason="lazy imports are new in 3.15")
def test_talib_names_under_lazy_imports() -> None:
    """Under 3.15's lazy imports (PEP 810), where an import is a proxy until used, calls work and `SMA` names `sma`."""
    code = (
        "import fnquant, fnquant.stream, fnquant.ta\n"
        "for m in (fnquant, fnquant.stream):\n try: m.SMA\n except AttributeError as e: print(e)\n"
        "x = [1.0, 2.0, 3.0]\n"
        "print(fnquant.sma(x, 2)[-1], fnquant.stream.sma(x, 2).value, fnquant.ta.sma(x, 2)[-1], fnquant.sma.__module__)"
    )
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "lazy_imports=all", "-c", code], capture_output=True, text=True, check=False
    )
    assert run.stdout.splitlines() == [
        "module 'fnquant' has no attribute 'SMA'; its functions are lower case: fnquant.sma",
        "module 'fnquant.stream' has no attribute 'SMA'; its functions are lower case: fnquant.stream.sma",
        "2.5 2.5 2.5 fnquant",
    ], run.stderr


def test_graph_module_before_its_import() -> None:
    """`fnquant.ta`, not yet imported, says how to import it, where a traceback would suggest `ha`."""
    code = "import fnquant\nfnquant.ta"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert run.stderr.splitlines()[-1] == (
        "AttributeError: module 'fnquant' has no attribute 'ta'; import it with `from fnquant import ta` (it needs"
        " fnloom)"
    ), run.stderr


def test_other_missing_names_keep_pythons_error() -> None:
    """A misspelt name is Python's own AttributeError, which tracebacks complete with a suggestion."""
    with pytest.raises(AttributeError) as caught:
        fnquant.smaa  # noqa: B018  # ty: ignore[missing-attribute]  # as type checkers still say
    assert str(caught.value) == "module 'fnquant' has no attribute 'smaa'"
    assert (caught.value.name, caught.value.obj) == ("smaa", fnquant)
    with pytest.raises(AttributeError, match=r"^module 'fnquant\.stream' has no attribute 'Sma_Stream'$"):
        fnquant.stream.Sma_Stream  # noqa: B018  # ty: ignore[missing-attribute]
    assert fnquant.stream.SmaStream.__name__ == "SmaStream"


def test_missing_names_outside_sys_modules() -> None:
    """A module that has left `sys.modules`, as a re-import leaves one, still answers `hasattr` and `getattr`."""
    saved = sys.modules.pop("fnquant")
    try:
        assert not hasattr(saved, "smaa")
        assert getattr(saved, "SMA", None) is None
    finally:
        sys.modules["fnquant"] = saved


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


def test_public_functions_report_the_package() -> None:
    """A public function names `fnquant` as its module, so pickles and `help` never show the private one."""
    public = [getattr(fnquant, name) for name in [*fnquant.__all__, "max", "min", "sum"]]
    functions = [obj for obj in public if callable(obj) and not isinstance(obj, type)]
    assert len(functions) == 237
    assert {f.__module__ for f in functions} == {"fnquant"}
    assert b"fnquant._" not in pickle.dumps(functions)
    assert inspect.getsource(fnquant.sma).startswith("def sma(")


def test_public_classes_keep_their_source() -> None:
    """A class keeps its defining module, through which `inspect.getsource` finds its file; its pickles work."""
    classes = [obj for name in fnquant.__all__ if isinstance(obj := getattr(fnquant, name), type)]
    for cls in classes:
        assert re.search(rf"^class {cls.__name__}\b", inspect.getsource(cls), re.MULTILINE), cls
        typing.get_type_hints(cls)
    things = [
        fnquant.macd(np.arange(40.0)),
        fnquant.CandleSettings(),
        fnquant.MAType.EMA,
        fnquant.TALibError("x", "SMA", "BadParam"),
    ]
    back = pickle.loads(pickle.dumps(things))  # noqa: S301  # our own bytes
    assert back[1:3] == things[1:3]
    assert (type(back[0]), type(back[3])) == (fnquant.MacdResult, fnquant.TALibError)


def test_star_import_leaves_the_builtins() -> None:
    namespace: dict[str, object] = {}
    exec("from fnquant import *", namespace)  # noqa: S102  # a fixed string
    assert "sma" in namespace
    assert not {"max", "min", "sum"} & namespace.keys()
    functions = fnquant._functions
    assert (fnquant.max, fnquant.min, fnquant.sum) == (functions.max, functions.min, functions.sum)
