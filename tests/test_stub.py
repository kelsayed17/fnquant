"""The native module's stub against the runtime.

So a stub cannot promise what the runtime refuses, or refuse what it takes: every stub function and public method has
the runtime's parameters, by name and kind, and each side has the other's names. Editors read the stub's docstrings and
help() the runtime's, so the stream classes' say the same in both.
"""

import ast
import inspect
from pathlib import Path

import fnquant
from fnquant import _native

TREE = ast.parse(Path(fnquant.__file__).with_name("_native.pyi").read_text())
CLASSES = {node.name: node for node in TREE.body if isinstance(node, ast.ClassDef) and not node.name.startswith("_")}
FUNCTIONS = {node.name: node for node in TREE.body if isinstance(node, ast.FunctionDef)}


def stub_parameters(node: ast.FunctionDef) -> list[tuple[str, str]]:
    """The stub's parameters as `(name, kind)`, `self` left out."""
    a = node.args
    params = [(p.arg, "POSITIONAL_ONLY") for p in a.posonlyargs] + [(p.arg, "POSITIONAL_OR_KEYWORD") for p in a.args]
    params += [(a.vararg.arg, "VAR_POSITIONAL")] if a.vararg else []
    params += [(p.arg, "KEYWORD_ONLY") for p in a.kwonlyargs] + ([(a.kwarg.arg, "VAR_KEYWORD")] if a.kwarg else [])
    return [p for p in params if p[0] != "self"]


def runtime_parameters(obj: object) -> list[tuple[str, str]]:
    """The runtime's parameters as `(name, kind)`, `self` left out."""
    parameters = inspect.signature(obj).parameters.values()  # ty: ignore[invalid-argument-type]
    return [(p.name, p.kind.name) for p in parameters if p.name != "self"]


def methods(node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    return {
        item.name: item for item in node.body if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
    }


def test_names_match() -> None:
    runtime = {name for name in dir(_native) if not name.startswith("__")} - {"_testkit"}  # in test builds only
    assert set(FUNCTIONS) | set(CLASSES) == runtime
    for name, node in CLASSES.items():
        assert set(methods(node)) == {m for m in vars(getattr(_native, name)) if not m.startswith("_")}, name


def test_parameters_match() -> None:
    pairs = [(name, node, getattr(_native, name)) for name, node in FUNCTIONS.items()]
    for cls, node in CLASSES.items():
        for name, method in methods(node).items():
            runtime = vars(getattr(_native, cls))[name]
            if any(isinstance(d, ast.Name) and d.id == "property" for d in method.decorator_list):
                assert inspect.isdatadescriptor(runtime), f"{cls}.{name}"
            else:
                pairs.append((f"{cls}.{name}", method, runtime))
    wrong = [(name, stub_parameters(node), runtime_parameters(obj)) for name, node, obj in pairs]
    assert len(pairs) > 237
    assert [w for w in wrong if w[1] != w[2]] == []


def test_stream_docstrings_match() -> None:
    streams = {name: node for name, node in CLASSES.items() if name.endswith("Stream")}
    assert len(streams) == 237
    for name, node in streams.items():
        runtime = getattr(_native, name)
        assert ast.get_docstring(node) == inspect.getdoc(runtime), name
        for member, item in methods(node).items():
            assert ast.get_docstring(item) == inspect.getdoc(vars(runtime)[member]), f"{name}.{member}"
