"""Exceptions raised by fnquant."""


class TALibError(ValueError):
    """TA-Lib rejected a call: `function` is the TA-Lib function, `code` the name of its return code."""

    def __init__(self, message: str, function: str, code: str) -> None:
        super().__init__(message)
        self.function = function
        self.code = code


class KernelPanic(RuntimeError):
    """A panic inside the native extension: a bug in fnquant, never an input error."""
