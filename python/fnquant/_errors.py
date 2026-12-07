"""Exceptions raised by fnquant."""

import types
from typing import TYPE_CHECKING, NoReturn, override

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

# PEP 810 (3.15): under lazy imports, an imported name's global holds a proxy until the name is first used.
_LAZY = getattr(types, "LazyImportType", ())


class TALibError(ValueError):
    """TA-Lib rejected a call: `function` is the TA-Lib function, `code` the name of its return code."""

    def __init__(self, message: str, function: str, code: str) -> None:
        # Every argument goes to `args`, so pickling and copying rebuild the error, as a process pool needs.
        super().__init__(message, function, code)
        self.function = function
        self.code = code

    @override
    def __str__(self) -> str:
        """The message alone."""
        return str(self.args[0])


class KernelPanic(RuntimeError):
    """A panic inside the native extension: a bug in fnquant, never an input error."""


def missing_name(module: str, names: Mapping[str, object]) -> Callable[[str], NoReturn]:
    """A `__getattr__` for `module`, whose globals are `names`: ta-lib's upper-case name of a function says so.

    `fnquant.SMA` is an AttributeError that names `fnquant.sma`; any other missing name is Python's own error, with its
    suggestions.
    """

    def missing(name: str) -> NoReturn:
        """ta-lib's name of a function (`SMA`) is an AttributeError that names this module's (`sma`)."""
        # Only ta-lib's upper-case names: the import system asks for a lower-case `_native` while resolving its proxy.
        upper = name != name.lower()
        candidate = names.get(name.lower()) if upper else None
        if isinstance(candidate, _LAZY):
            candidate = candidate.resolve()
        if upper and isinstance(candidate, types.FunctionType):
            hint = f"its functions are lower case: {module}.{name.lower()}"
            msg = f"module {module!r} has no attribute {name!r}; {hint}"
            raise AttributeError(msg)
        if (module, name) == ("fnquant", "ta"):  # a module of its own, which a traceback would answer with `ha`
            msg = "module 'fnquant' has no attribute 'ta'; import it with `from fnquant import ta` (it needs fnloom)"
            raise AttributeError(msg, name=None)  # a name set, though None, keeps Python from suggesting one
        msg = f"module {module!r} has no attribute {name!r}"
        raise AttributeError(msg)  # Python sets its `name` and `obj`, from which a traceback suggests a name

    missing.__name__ = missing.__qualname__ = "__getattr__"  # as `help()` lists it
    return missing
