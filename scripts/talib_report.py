"""Compare fnquant with Python ta-lib on the test datasets at defaults, and write a Markdown report.

A report, not a gate: it always exits 0. Run it in a dev environment, since the datasets need the testkit build, with
`ta-lib` installed (it is not a dev dependency):

    uv pip install ta-lib==0.8.3.post1 && python scripts/talib_report.py [report.md]
"""

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fnquant as fq
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
datasets: Any = importlib.import_module("cases").datasets


def as_arrays(out: Any) -> list[np.ndarray]:  # noqa: ANN401
    """The outputs of either library as float64 arrays, in output order."""
    parts = list(out.values()) if isinstance(out, dict) else list(out) if isinstance(out, tuple) else [out]
    return [np.asarray(p, dtype=np.float64) for p in parts]


def run(call: Callable[..., Any], series: list[np.ndarray]) -> tuple[list[np.ndarray], str]:
    """The call's outputs and an empty error, or no outputs and the exception's name."""
    try:
        return as_arrays(call(*series)), ""
    except Exception as e:  # noqa: BLE001  # any refusal counts
        return [], type(e).__name__


def compare(fn: dict[str, Any], talib_fn: Callable[..., Any]) -> dict[str, Any] | None:
    """None when identical on every dataset, else the worst differences and the first differing bar."""
    mine = getattr(fq, fn["py"])
    worst_abs = worst_rel = 0.0
    first: tuple[int, str] | None = None
    notes: list[str] = []
    for label, series in datasets(fn):
        ours, our_error = run(mine, series)
        theirs, their_error = run(talib_fn, series)
        if our_error or their_error:
            if bool(our_error) != bool(their_error):
                notes.append(f"{label}: fnquant {our_error or 'ok'}, talib {their_error or 'ok'}")
            continue
        if len(ours) != len(theirs) or any(a.shape != b.shape for a, b in zip(ours, theirs, strict=True)):
            notes.append(f"{label}: output shapes differ")
            continue
        for a, b in zip(ours, theirs, strict=True):
            bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            if not bad.any():
                continue
            with np.errstate(all="ignore"):
                diff = np.where(np.isfinite(a) & np.isfinite(b), np.abs(a - b), np.inf)[bad]
                rel = diff / np.maximum(np.abs(b[bad]), np.finfo(np.float64).tiny)
            rel[np.isnan(rel)] = np.inf  # inf / inf, where b is infinite and a is not: `max` would skip the NaN
            worst_abs = max(worst_abs, float(diff.max()))
            worst_rel = max(worst_rel, float(rel.max()))
            bar = int(np.flatnonzero(bad)[0])
            if first is None or bar < first[0]:
                first = (bar, str(label))
    if first is None and not notes:
        return None
    return {"abs": worst_abs, "rel": worst_rel, "first": first, "notes": notes}


def report() -> str:
    """The whole Markdown report."""
    talib: Any = importlib.import_module("talib")  # absent from the dev group on purpose

    funcs = json.loads((ROOT / "scripts" / "spec.json").read_text())["functions"]
    both = [(f, getattr(talib, f["name"])) for f in funcs if hasattr(talib, f["name"])]
    only_fq = [f["name"] for f in funcs if not hasattr(talib, f["name"])]
    only_talib = sorted(n for n in talib.get_functions() if n not in {f["name"] for f in funcs})
    differing = {f["name"]: d for f, t in both if (d := compare(f, t)) is not None}
    lines = [
        f"# fnquant {fq.__version__} vs Python ta-lib {talib.__version__}",
        "",
        (
            f"Compared {len(both)} functions: {len(both) - len(differing)} identical, {len(differing)} differing; "
            f"{len(only_fq)} only in fnquant, {len(only_talib)} only in ta-lib."
        ),
        "",
    ]
    if differing:
        lines += [
            "| Function | Max abs diff | Max rel diff | First differing bar | Notes |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, d in sorted(differing.items()):
            first = f"{d['first'][0]} ({d['first'][1]})" if d["first"] else ""
            lines.append(f"| {name} | {d['abs']:.3g} | {d['rel']:.3g} | {first} | {'; '.join(d['notes'][:3])} |")
        lines.append("")
    if only_fq:
        lines += ["Only in fnquant: " + ", ".join(only_fq), ""]
    if only_talib:
        lines += ["Only in ta-lib: " + ", ".join(only_talib), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        text = report()
    except Exception as e:  # noqa: BLE001  # a report never fails the job
        text = f"# Report failed\n\n{type(e).__name__}: {e}\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(text)
