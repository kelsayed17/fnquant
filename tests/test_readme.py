"""Every Python block in the README runs, in order, in one namespace, so the examples cannot rot."""

import re
from pathlib import Path


def test_readme_examples() -> None:
    text = (Path(__file__).parent.parent / "README.md").read_text()
    namespace: dict[str, object] = {"__name__": "readme"}
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert len(blocks) >= 5
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)  # noqa: S102
