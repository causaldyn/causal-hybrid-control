"""Run the README's quickstart block as a new user copies it, and check what it promises.

The block is taken from ``README.md`` unchanged. It reads a ``logs`` table it does not define; the
quickstart page's logs are given to it, built by ``docs/quickstart.py``'s ``logs`` snippet. The run
fails unless the results the block's comments state hold (``trustworthy_steps`` and the
schedule's shape) and its record, through JSON text, replays to itself with
``Prescription.from_json``.

Run it with ``-I`` against an installed wheel, so that it reads the package and not ``src/``:
``python -I scripts/readme_quickstart.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from chc import Panel
from chc.decision import Prescription

ROOT = Path(__file__).resolve().parent.parent


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else None]


def readme_block() -> str:
    """The first Python block of the README's quickstart section, verbatim."""
    found = re.search(
        r"```python\n(.*?)```", _section((ROOT / "README.md").read_text(), "Quickstart"), re.DOTALL
    )
    if found is None:
        raise LookupError("README.md's quickstart section has no Python block")
    return found[1]


def logs_snippet() -> str:
    """``docs/quickstart.py``'s ``logs`` snippet, which defines ``simulate_logs``."""
    text = (ROOT / "docs" / "quickstart.py").read_text()
    return text[text.index("# --8<-- [start:logs]") : text.index("# --8<-- [end:logs]")]


def promised(block: str) -> tuple[int, tuple[int, ...]]:
    """What the block's comments say it gives: ``trustworthy_steps`` and the schedule's shape."""
    steps = re.search(r"\.trustworthy_steps\s+#\s*(\d+)", block)
    shape = re.search(r"\.magnitudes\s+#\s*\(([\d, ]+)\)", block)
    if steps is None or shape is None:
        raise LookupError("the block no longer comments its trustworthy_steps and its shape")
    return int(steps[1]), tuple(int(n) for n in shape[1].split(","))


def main() -> None:
    block = readme_block()
    steps, shape = promised(block)
    snippet: dict[str, Any] = {"np": np, "Panel": Panel}
    exec(logs_snippet(), snippet)
    namespace: dict[str, Any] = {"logs": snippet["simulate_logs"]()}  # and the block's own imports
    exec(block, namespace)
    out, panel = namespace["out"], namespace["panel"]
    if not isinstance(out, Prescription) or not isinstance(panel, Panel):
        raise SystemExit("the block no longer binds `out` to a Prescription and `panel` to a Panel")
    if out.certificate.trustworthy_steps != steps:
        raise SystemExit(f"trustworthy_steps is {out.certificate.trustworthy_steps}, not {steps}")
    if out.schedule.magnitudes.shape != shape:
        raise SystemExit(f"the schedule's shape is {out.schedule.magnitudes.shape}, not {shape}")
    record = json.loads(json.dumps(out.to_json(), allow_nan=False))
    if Prescription.from_json(record, panel).to_json() != record:
        raise SystemExit("the record does not replay to itself")
    print(f"README quickstart: trustworthy_steps {steps}, schedule {shape}, the record replays")


if __name__ == "__main__":
    main()
