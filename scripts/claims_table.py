"""Write the Scopes table of ``docs/concepts/certificates.md`` from the claims' fixed halves.

Every class with a ``claim()`` read states the half of its claims that all its instances share
once, as a class-level :class:`chc.claim.ClaimForm` (ADR 0175): what they bound, on what object,
each premise with what it says, and the files the argument rests on. Each row of the table is one
such class, so the table has no hand-written row. The classes are found on the library's syntax
tree, as those whose body assigns ``_claim_form``, outside ``chc.research``; they come in the order
of the tier table of ``docs/api/index.md``, the stable modules in its order, then the evolving ones
by name, then the experimental ones in its order, and within a module in the order of its source.
The forms are read off the imported classes. A class is returned by the module-level functions of
the library, outside ``chc.research``, whose return annotation names it.

The table stands between two comment lines of the page, and nothing else of the page is written.

Run: uv run python scripts/claims_table.py
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "src" / "chc"
INDEX = ROOT / "docs" / "api" / "index.md"
PAGE = ROOT / "docs" / "concepts" / "certificates.md"
BEGIN = "<!-- The table is written by scripts/claims_table.py; a test fails when it is stale. -->"
END = "<!-- The end of the written table. -->"

# What each value of chc.claim.ClaimObject says, as its docstring says it.
OBJECTS = {
    "mean_path": "the model's predicted path",
    "realisation": "one realised path of the plant, with its noise",
    "population": "an expectation over a population or a law",
    "estimate": "a fitted quantity",
}

HEADER = "| certificate | what it bounds | on what | its premises | basis |\n|---|---|---|---|---|"


def tiers(index: Path = INDEX) -> dict[str, list[str]]:
    """Each tier's row of the tier table: the module names in backticks in its middle column."""
    rows = {}
    for line in index.read_text().splitlines():
        found = re.match(r"\| \*\*(\w+)\*\* \| (.+?) \| [^|]+ \|$", line)
        if found:
            rows[found[1]] = re.findall(r"`([\w.]+)`", found[2])
    return rows


def _module(path: Path, library: Path) -> str:
    parts = path.relative_to(library).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _assigns_form(node: ast.ClassDef) -> bool:
    return any(
        isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and statement.target.id == "_claim_form"
        for statement in node.body
    )


def claimed(library: Path = LIBRARY, index: Path = INDEX) -> list[tuple[str, str, list[str]]]:
    """(module, class, the functions that return it) for every class with a claim form, in the
    table's order."""
    table = tiers(index)
    found, makers = [], {}
    for path in sorted(library.rglob("*.py")):
        module = _module(path, library)
        if module.split(".")[0] == "research":
            continue
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and _assigns_form(node):
                found.append((module, node.name, node.lineno))
            elif isinstance(node, ast.FunctionDef) and node.returns and node.name[0] != "_":
                makers.setdefault(ast.unparse(node.returns).strip("'\""), []).append(node.name)

    def order(entry: tuple[str, str, int]) -> tuple[int, int, str, int]:
        module, _, line = entry
        head = module.split(".")[0]
        if head in table["stable"]:
            return (0, table["stable"].index(head), module, line)
        if head in table["experimental"]:
            return (2, table["experimental"].index(head), module, line)
        return (1, 0, module, line)

    return [(module, name, makers.get(name, [])) for module, name, _ in sorted(found, key=order)]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", r"\|")


def render(library: Path = LIBRARY, index: Path = INDEX) -> str:
    """The table, its header and one row per class with a claim form."""
    lines = [HEADER]
    for module, name, makers in claimed(library, index):
        form = getattr(importlib.import_module(f"chc.{module}"), name)._claim_form
        certificate = f"[`{name}`](../api/{module}.md#chc.{module}.{name})"
        if makers:
            certificate += ", from " + ", ".join(f"`{maker}`" for maker in makers)
        premises = "; ".join(f"`{premise}`: {meaning}" for premise, meaning in form.premises)
        basis = ", ".join(f"`{path}`" for path in form.basis) or "no file yet"
        cells = [
            certificate,
            _cell(form.what),
            f"{OBJECTS[form.object]} (`{form.object}`)",
            _cell(premises),
            basis,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _span(page: str) -> tuple[int, int]:
    start = page.index(BEGIN + "\n") + len(BEGIN) + 1
    return start, page.index(END, start)


def written(page: str) -> str:
    """The part of ``page`` between the two comment lines."""
    start, end = _span(page)
    return page[start:end]


if __name__ == "__main__":
    text = PAGE.read_text()
    start, end = _span(text)
    PAGE.write_text(text[:start] + render() + text[end:])
