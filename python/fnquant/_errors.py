"""Exceptions raised by fnquant."""

from typing import override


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
