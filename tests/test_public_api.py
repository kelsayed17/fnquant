"""Every public name, and the shape of each, against `public_api.json`: no change to the public API is an accident.

After a deliberate change, rewrite the snapshot with `FNQUANT_UPDATE_API=1 pytest tests/test_public_api.py` and
commit it with the change.
"""

import enum
import inspect
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import fnquant as fq
import fnquant.stream
import fnquant.ta

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

SNAPSHOT = Path(__file__).with_name("public_api.json")
MODULES = [fq, fnquant.stream, fnquant.ta]
# Public, but kept out of `__all__` so that a star-import leaves the builtins alone.
UNLISTED = ["max", "min", "sum"]
# Submodules, reachable once imported.
SUBMODULES = {"ta"}  # `stream` is in `__all__`


def signature(obj: Callable[..., object]) -> str:
    try:
        text = str(inspect.signature(obj))
    except ValueError:  # no text signature
        return "(no signature)"
    # 3.15 prints numpy's NDArray[...] with its module, numpy._typing._array_like.NDArray[...]; 3.14 does not.
    return text.replace("numpy._typing._array_like.NDArray[", "NDArray[")


def member(value: object) -> str:
    """A class member's shape: a property, a method's signature, or a value's repr."""
    if inspect.isdatadescriptor(value):
        return "property"
    return signature(value) if callable(value) else repr(value)


def shape(obj: object) -> str | dict[str, str]:
    """A public name's shape: what a change to it would change.

    A module's name, a callable's signature, a NamedTuple's fields, an enum's names and values, a class's signature and
    each public member's shape, a constant's value.
    """
    if inspect.ismodule(obj):  # its repr holds the install path
        return f"module {obj.__name__}"
    if isinstance(obj, type) and issubclass(obj, enum.Enum):
        return f"enum {[(m.name, m.value) for m in obj]}"
    if isinstance(obj, type) and issubclass(obj, tuple) and (fields := vars(obj).get("_fields")):
        return f"namedtuple {list(fields)}"
    if isinstance(obj, type):
        members = {name: member(value) for name, value in sorted(vars(obj).items()) if not name.startswith("_")}
        return {"(class)": signature(obj), **members}
    return signature(obj) if callable(obj) else repr(obj)


def surface(module: ModuleType) -> dict[str, object]:
    """The module's `__all__` and the public names it leaves out of it, each with its shape.

    The version is left out, since every release moves it.
    """
    listed = [name for name in module.__all__ if name != "__version__"]
    unlisted = [name for name in UNLISTED if hasattr(module, name) and name not in listed]
    return {
        **{name: shape(getattr(module, name)) for name in listed},
        **{f"{name} (not in __all__)": shape(getattr(module, name)) for name in unlisted},
    }


def test_public_api_matches_snapshot() -> None:
    got = {m.__name__: surface(m) for m in MODULES}
    if os.environ.get("FNQUANT_UPDATE_API") == "1":
        SNAPSHOT.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    assert got == json.loads(SNAPSHOT.read_text())


def test_no_helper_under_a_public_name() -> None:
    """No module shows one of fnquant's own functions under a public name it does not list."""
    for module in MODULES:
        for name in dir(module):
            obj = getattr(module, name)
            if name.startswith("_") or name in module.__all__ or name in UNLISTED or not inspect.isroutine(obj):
                continue
            assert not obj.__module__.startswith("fnquant"), (module.__name__, name)


def test_no_stray_public_names() -> None:
    """The top-level namespace holds the API and its submodules, and no helper it imported."""
    stray = {n for n in dir(fq) if not n.startswith("_")} - set(fq.__all__) - set(UNLISTED) - SUBMODULES
    assert not stray
