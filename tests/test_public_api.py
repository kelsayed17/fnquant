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
import fnquant.ta

if TYPE_CHECKING:
    from types import ModuleType

SNAPSHOT = Path(__file__).with_name("public_api.json")
MODULES = [fq, fnquant.ta]


def shape(obj: object) -> str:
    """A public name's shape: a callable's signature, a NamedTuple's fields, an enum's members, a constant's value."""
    if isinstance(obj, type) and issubclass(obj, enum.Enum):
        return f"enum {[m.name for m in obj]}"
    if isinstance(obj, type) and issubclass(obj, tuple) and (fields := vars(obj).get("_fields")):
        return f"namedtuple {list(fields)}"
    if isinstance(obj, type):
        try:
            return f"class {inspect.signature(obj)}"
        except ValueError:  # a native class with no text signature
            return "class"
    if callable(obj):
        return str(inspect.signature(obj))
    return repr(obj)


def surface(module: ModuleType) -> dict[str, str]:
    """The module's `__all__` and each name's shape; the version is left out, since every release moves it."""
    return {name: shape(getattr(module, name)) for name in module.__all__ if name != "__version__"}


def test_public_api_matches_snapshot() -> None:
    got = {m.__name__: surface(m) for m in MODULES}
    if os.environ.get("FNQUANT_UPDATE_API") == "1":
        SNAPSHOT.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    assert got == json.loads(SNAPSHOT.read_text())
