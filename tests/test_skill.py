"""`SKILL.md` is an Agent Skill whose commands run: its front matter names it and says when to use
it, and its Python blocks, run in order in one namespace, read the panel, state the graph,
prescribe, read both certificate axes, evaluate from later logs and write the record, which
replays. Its report conforms to `docs/schema/decision-record-v3.schema.json`.

Then seven refusals, each set against the library's own verdict: a confounder declared latent, a
lever the log never moved, a lever whose `lo` is above its `hi`, a panel the reader refuses, a
replay under the other precision, an evaluation the later logs cannot support, and an asserted
adjustment. Where the library makes no plan or raises, the skill's report holds no schedule and
the library's reason. An asserted adjustment gets a plan from the library; the skill's gate, which
asks for `identified`, does not pass it on, and its record says `asserted`.

The schema is checked by the structural checker below, not by a validator: `jsonschema` is not a
dependency of the tests. The checker reads the subset the schema keeps to, and fails on any other
keyword, so the schema cannot leave it unnoticed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from chc import Lever, Panel
from chc.decision import DecisionError, Prescription
from chc.evaluation import InfeasibleEvaluation
from chc.panel import PanelError

ROOT = Path(__file__).resolve().parent.parent
SKILL = (ROOT / "SKILL.md").read_text(encoding="utf-8")
SCHEMA = json.loads(
    (ROOT / "docs" / "schema" / "decision-record-v3.schema.json").read_text(encoding="utf-8")
)
STEPS = (
    "Read the panel",
    "State the causal assumption",
    "Prescribe",
    "Read both certificate axes",
    "Evaluate from later logs",
    "Record",
)


# ---- the schema's checker ----

KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "$ref",
        "title",
        "description",
        "type",
        "enum",
        "oneOf",
        "properties",
        "required",
        "additionalProperties",
        "items",
    }
)
TYPES = {
    "null": lambda v: v is None,
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}

Seen = set[tuple[str, str]]


def _resolve(ref: str) -> dict[str, Any]:
    assert ref.startswith("#/$defs/"), f"{ref}: the schema refers to its own $defs alone"
    return SCHEMA["$defs"][ref.removeprefix("#/$defs/")]


def _subset(schema: dict[str, Any], at: str) -> None:
    unknown = set(schema) - KEYWORDS
    assert not unknown, f"{at} uses {sorted(unknown)}, outside the subset the checker reads"
    assert "$ref" not in schema or set(schema) <= {"$ref", "description"}, at


def check(
    value: Any, schema: dict[str, Any] = SCHEMA, path: str = "", at: str = "#"
) -> tuple[list[str], Seen]:
    """Where ``value`` breaks ``schema``, each as ``path: what``, and the declared keys it holds,
    each as the location of the object schema that declares it and the key."""
    _subset(schema, at)
    where = path or "the report"
    if "$ref" in schema:
        return check(value, _resolve(schema["$ref"]), path, schema["$ref"])
    if "oneOf" in schema:
        results = [
            check(value, branch, path, f"{at}/oneOf/{index}")
            for index, branch in enumerate(schema["oneOf"])
        ]
        passed = [result for result in results if not result[0]]
        if len(passed) == 1:
            return passed[0]
        return [f"{where}: matches {len(passed)} of {len(results)} branches"], set()
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(TYPES[name](value) for name in types):
            return [f"{where}: {type(value).__name__} {value!r} is not {types}"], set()
    if "enum" in schema and not any(
        type(value) is type(option) and value == option for option in schema["enum"]
    ):
        return [f"{where}: {value!r} is not one of {schema['enum']}"], set()
    return _members(value, schema, path, at)


def _members(value: Any, schema: dict[str, Any], path: str, at: str) -> tuple[list[str], Seen]:
    """What ``value``'s keys or items break of ``schema``, and the declared keys they hold."""
    problems: list[str] = []
    seen: Seen = set()
    children: list[tuple[Any, dict[str, Any], str, str]] = []
    if isinstance(value, list) and "items" in schema:
        children = [
            (item, schema["items"], f"{path}[{index}]", f"{at}/items")
            for index, item in enumerate(value)
        ]
    elif isinstance(value, dict):
        declared = schema.get("properties", {})
        other = schema.get("additionalProperties", True)
        where = path or "the report"
        problems = [
            f"{where}.{key}: absent" for key in schema.get("required", ()) if key not in value
        ]
        problems += [
            f"{where}.{key}: not declared"
            for key in value
            if key not in declared and other is False
        ]
        seen = {(at, key) for key in value if key in declared}
        for key, item in value.items():
            inner = f"{path}.{key}" if path else key
            if key in declared:
                children.append((item, declared[key], inner, f"{at}/properties/{key}"))
            elif isinstance(other, dict):
                children.append((item, other, inner, f"{at}/additionalProperties"))
    for item, below, inner, location in children:
        found, held = check(item, below, inner, location)
        problems += found
        seen |= held
    return problems, seen


def declared(ref: str) -> Seen:
    """Every key the schema declares below ``ref``, each as :func:`check` names one it holds."""
    keys: Seen = set()
    visited: set[str] = set()

    def walk(schema: dict[str, Any], at: str) -> None:
        _subset(schema, at)
        if "$ref" in schema:
            if schema["$ref"] not in visited:
                visited.add(schema["$ref"])
                walk(_resolve(schema["$ref"]), schema["$ref"])
            return
        for index, branch in enumerate(schema.get("oneOf", ())):
            walk(branch, f"{at}/oneOf/{index}")
        for key, item in schema.get("properties", {}).items():
            keys.add((at, key))
            walk(item, f"{at}/properties/{key}")
        if isinstance(schema.get("additionalProperties"), dict):
            walk(schema["additionalProperties"], f"{at}/additionalProperties")
        if "items" in schema:
            walk(schema["items"], f"{at}/items")

    walk({"$ref": ref}, "#")
    return keys


def _text(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


# ---- the skill, run ----


def front_matter() -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", SKILL, flags=re.DOTALL)
    assert match is not None
    return dict(line.split(": ", 1) for line in match.group(1).splitlines())


CODE = re.findall(r"^```python\n(.*?)^```$", SKILL, flags=re.DOTALL | re.MULTILINE)
EVALUATE = next(index for index, block in enumerate(CODE) if "prescription.evaluate(" in block)
REFUSAL = next(index for index, block in enumerate(CODE) if "def refusal(" in block)
RECORD = len(CODE) - 1


def run(namespace: dict[str, Any], code: Sequence[str]) -> dict[str, Any]:
    """The skill's report: ``code``'s blocks in order in ``namespace``; where one raises, the
    refusal block and ``refusal(stage, error, inputs)``, as step 6 says, through JSON text."""
    for block in code:
        try:
            exec(compile(block, "SKILL.md", "exec"), namespace)
        except Exception as error:  # step 6's boundary, which raises again what is no refusal
            exec(compile(CODE[REFUSAL], "SKILL.md", "exec"), namespace)
            return _text(namespace["refusal"](namespace["stage"], error, namespace["inputs"]))
    return _text(namespace["report"])


def edited(code: Sequence[str], *edits: tuple[str, str]) -> list[str]:
    """``code`` with each ``(old, new)`` made, ``old`` read once in the blocks."""
    blocks = list(code)
    for old, new in edits:
        assert sum(block.count(old) for block in blocks) == 1, f"the skill no longer reads {old!r}"
        blocks = [block.replace(old, new) for block in blocks]
    return blocks


def stand_in() -> dict[str, Any]:
    """A namespace that has run the skill's stand-in block alone."""
    namespace: dict[str, Any] = {"__name__": "skill"}
    exec(compile(CODE[0], "SKILL.md", "exec"), namespace)
    return namespace


def quickstart_logs() -> dict[str, np.ndarray]:
    """``docs/quickstart.py``'s ``simulate_logs()``: the driver pool whose incentive chased the
    week's demand, read from the section the quickstart page includes."""
    text = (ROOT / "docs" / "quickstart.py").read_text(encoding="utf-8")
    section = text.split("# --8<-- [start:logs]")[1].split("# --8<-- [end:logs]")[0]
    namespace: dict[str, Any] = {"np": np, "Panel": Panel}
    exec(compile(section, "docs/quickstart.py", "exec"), namespace)
    return namespace["simulate_logs"]()


@pytest.fixture(scope="module")
def walked() -> tuple[dict[str, Any], dict[str, Any]]:
    namespace: dict[str, Any] = {"__name__": "skill"}
    return run(namespace, CODE), namespace


def test_the_front_matter_names_the_skill_and_when_to_use_it() -> None:
    meta = front_matter()
    assert set(meta) == {"name", "description"}
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"])
    assert len(meta["description"]) <= 1024
    assert "Use when" in meta["description"]


def test_the_steps_come_in_order_each_with_its_gate() -> None:
    headings = re.findall(r"^## \d\. (.+)$", SKILL, flags=re.MULTILINE)
    assert headings == list(STEPS)
    assert SKILL.count("**Gate") >= len(STEPS)
    assert SKILL.count("--8<-- [start:walkthrough]") == SKILL.count("--8<-- [end:walkthrough]") == 1


def test_its_blocks_run_in_order_to_a_record_that_conforms_and_replays(
    walked: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    report, namespace = walked
    problems, _ = check(report)
    assert problems == []
    prescription = namespace["prescription"]
    assert report == _text(prescription.to_json())
    assert report["schedule"] == np.asarray(prescription.schedule.magnitudes).tolist()
    assert namespace["usable"](namespace["claims"])
    assert set(namespace["claims"]) == {"decision", "plan", "logger", "evaluation"}
    assert {"graph", "noise"} <= set(namespace["rests_on"])
    assert "identified" not in namespace["rests_on"]
    assert Prescription.from_json(_text(report), namespace["panel"]).to_json() == report


# ---- the seven refusals, each against the library's verdict ----


@pytest.fixture(scope="module")
def latent() -> tuple[dict[str, Any], dict[str, Any]]:
    """The quickstart's logs, whose incentive chased demand, with demand declared latent."""
    namespace = stand_in()
    namespace["logs"] = quickstart_logs()
    code = edited(
        CODE[1:],
        ("latent = ()", 'latent = ("demand",)'),
        (
            '    ("demand", "supply"),\n',
            '    ("demand", "incentive"),\n    ("demand", "supply"),\n',
        ),
    )
    return run(namespace, code), namespace


def test_a_confounder_declared_latent_ends_in_a_record_without_a_schedule(
    latent: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    report, namespace = latent
    prescription = namespace["prescription"]
    assert (prescription.plan, prescription.certificate.identification) == (None, "not_identified")
    assert report == _text(prescription.to_json())
    assert report["schedule"] is None
    assert report["certificate"]["reason"] == prescription.certificate.adjustment.reason
    assert namespace["claims"]["decision"].decision_use == "refused"
    assert not namespace["usable"](namespace["claims"])
    assert "evaluation" not in namespace["claims"]  # step 5 skipped
    assert check(report)[0] == []


def test_a_lever_the_log_never_moved_ends_in_a_record_without_a_schedule() -> None:
    namespace = stand_in()
    namespace["logs"]["incentive"][:] = 0.0
    report = run(namespace, CODE[1:])
    prescription = namespace["prescription"]
    certificate = prescription.certificate
    assert prescription.plan is None
    assert (certificate.unmoved_levers, certificate.estimability) == (
        ("incentive",),
        "not_estimable",
    )
    assert report == _text(prescription.to_json())
    assert report["schedule"] is None
    assert report["certificate"]["unmoved_levers"] == ["incentive"]
    assert report["certificate"]["reason"] == certificate.adjustment.reason
    assert not namespace["usable"](namespace["claims"])
    assert check(report)[0] == []


def _refused(report: dict[str, Any], stage: str, error: Exception) -> None:
    """``report`` is the refusal at ``stage`` of the library's ``error``, in its own words."""
    assert check(report)[0] == []
    assert {key: report[key] for key in report if key != "inputs"} == {
        "refused": True,
        "stage": stage,
        "error_type": type(error).__name__,
        "reason": str(error),
        "schedule": None,
    }


@pytest.fixture(scope="module")
def refusals(walked: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """The five refusals the library raises, each as ``(report, the library's error)``."""
    out: dict[str, Any] = {}
    _, made = walked

    code = edited(CODE[1:], ('"lo": -2.0, "hi": 2.0', '"lo": 3.0, "hi": 2.0'))
    with pytest.raises(DecisionError) as lever:
        Lever("incentive", lo=3.0, hi=2.0, unit_cost=0.05)
    out["lever"] = run(stand_in(), code), lever.value

    namespace = stand_in()
    namespace["logs"] = {
        name: np.append(column, column[:1]) for name, column in namespace["logs"].items()
    }
    with pytest.raises(PanelError) as panel:
        Panel.from_frame(namespace["logs"], unit="region", time="week", seed=0)
    out["panel"] = run(namespace, CODE[1:]), panel.value

    namespace = dict(made)
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(DecisionError) as precision:
            Prescription.from_json(made["record"], made["panel"])
        out["precision"] = run(namespace, CODE[RECORD:]), precision.value
    finally:
        jax.config.update("jax_enable_x64", True)

    namespace = dict(made)
    namespace["claims"] = {k: v for k, v in made["claims"].items() if k != "evaluation"}
    namespace["later"] = made["stand_in"](seed=1, regions=20)
    few = Panel.from_frame(namespace["later"], unit="region", time="week", seed=1)
    with pytest.raises(InfeasibleEvaluation) as evaluation:
        made["prescription"].evaluate(few)
    out["evaluation"] = run(namespace, CODE[EVALUATE:]), evaluation.value

    namespace = stand_in()
    report = run(namespace, edited(CODE[1:], ("adjustment=graph,", 'adjustment=["demand"],')))
    out["asserted"] = report, None, namespace
    return out


def test_a_lever_whose_lo_is_above_its_hi_is_refused_where_it_is_made(
    refusals: dict[str, Any],
) -> None:
    report, error = refusals["lever"]
    _refused(report, "prescribe", error)
    assert report["inputs"]["levers"][0]["lo"] == 3.0


def test_a_panel_the_reader_refuses_is_refused_at_the_panel(refusals: dict[str, Any]) -> None:
    report, error = refusals["panel"]
    _refused(report, "panel", error)
    assert report["inputs"]["unit"] == "region"


def test_a_replay_under_the_other_precision_is_refused_naming_run_x64(
    refusals: dict[str, Any], walked: tuple[dict[str, Any], dict[str, Any]]
) -> None:
    report, error = refusals["precision"]
    _refused(report, "replay", error)
    assert report["reason"].startswith("run.x64: ")
    assert report["inputs"] == walked[0]["inputs"]


def test_an_evaluation_the_later_logs_cannot_support_is_refused(refusals: dict[str, Any]) -> None:
    report, error = refusals["evaluation"]
    _refused(report, "evaluate", error)
    assert report["inputs"]["columns"] == sorted(
        ["region", "week", "supply", "wait", "incentive", "demand"]
    )


def test_an_asserted_adjustment_reads_asserted_and_fails_the_gate(
    refusals: dict[str, Any],
) -> None:
    """The set the graph derives, asserted: the decision claim is only ``conditional`` on
    ``identified``, and the gate, which asks for ``identified``, does not pass it to evaluation.
    The library made a plan, so the record keeps its schedule and says ``asserted``."""
    report, _, namespace = refusals["asserted"]
    certificate = namespace["prescription"].certificate
    assert (certificate.identification, certificate.adjustment.covariates) == (
        "asserted",
        ("demand",),
    )
    decision = namespace["claims"]["decision"]
    assert decision.decision_use == "conditional"
    assert "identified" in decision.unchecked
    assert "identified" in namespace["rests_on"]
    assert not namespace["usable"](namespace["claims"])
    assert "evaluation" not in namespace["claims"]
    assert report["certificate"]["identification"] == "asserted"
    assert check(report)[0] == []


def test_the_refusals_hold_each_key_the_refusal_declares(refusals: dict[str, Any]) -> None:
    held: Seen = set()
    for report, *_ in refusals.values():
        held |= check(report)[1]
    assert declared("#/$defs/refusal") <= held


def test_the_checker_names_a_key_and_a_type_the_schema_does_not_declare(
    walked: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    report = walked[0]
    extra = {**report, "certificate": {**report["certificate"], "claim": "conditional"}}
    assert check(extra)[0] == ["the report: matches 0 of 2 branches"]
    assert check(extra, SCHEMA["$defs"]["record"], at="#/$defs/record")[0] == [
        "certificate.claim: not declared"
    ]
    worded = {**report, "schedule": "none"}
    assert check(worded, SCHEMA["$defs"]["record"], at="#/$defs/record")[0] == [
        "schedule: str 'none' is not ['array', 'null']"
    ]
    lacking = {key: value for key, value in report.items() if key != "run"}
    assert check(lacking, SCHEMA["$defs"]["record"], at="#/$defs/record")[0] == [
        "the report.run: absent"
    ]
    # one record alone holds no selection, which the schema declares
    assert ("#/$defs/selection", "steps") in declared("#/$defs/record") - check(report)[1]
