---
name: chc-decision
description: Plan interventions from logs with causal-hybrid-control (chc), one gate at each step. Use when asked to set levers such as incentives, prices or set points from a panel of observational logs under a causal assumption, to certify or evaluate such a plan before it is deployed, or to replay a decision record. Walks the panel, the causal graph, prescribe, both certificate axes, an evaluation from later logs and the record, and stops where the library's own checks refuse.
---

<!-- --8<-- [start:walkthrough] -->
# A decision from logs with chc, gated at every step

**Identified is not certified.** Whether the logs pin down what a lever does is a question about
the data and the graph. Whether the plan holds is a question about the model's error and the
bounds. `prescribe` answers both and merges neither. Each step below ends in a gate, the library's
own check. A gate that fails stops the work and goes into the report; it is never worked around.
The skill composes the library: it adds no estimator, no solver and no guarantee.

The blocks run in order in one Python session. `tests/test_skill.py` runs them on the stand-in
below, and compares seven refusals with the library's own verdicts. The report is the decision
record, `Prescription.to_json()`, which `Prescription.from_json()` replays. Where a step raises
instead of returning, the report is the refusal that step 6 builds. Both shapes are declared in
[`docs/schema/decision-record-v3.schema.json`](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/schema/decision-record-v3.schema.json).
`schedule` is null in a refusal, and in a record where no plan was made. A number that is not
finite is null, except in the record's `inputs`, where an infinite one is the text `"inf"` or
`"-inf"` and null means not given.

| Task | Call | API |
|---|---|---|
| Identify an effect | `prescribe(panel, adjustment=CausalGraph.from_edges(edges), ...)`, then `certificate.identification` | [`chc.decision`](https://causaldyn.github.io/causal-hybrid-control/api/decision/), [`chc.graph`](https://causaldyn.github.io/causal-hybrid-control/api/graph/) |
| Plan under a budget | `prescribe(..., budgets=[PeriodBudget(...)])`, then `Prescription.budget_prices()` | [`chc.mpc`](https://causaldyn.github.io/causal-hybrid-control/api/mpc/) |
| Bound a state | `prescribe(..., constraints=[Constraint(state, lo=..., hi=...)])`; `hold_constraints=True` holds it in the solve | [`chc.decision`](https://causaldyn.github.io/causal-hybrid-control/api/decision/) |
| Certify | `prescription.certificate` and the `claim()` of each certificate it carries | [`chc.claim`](https://causaldyn.github.io/causal-hybrid-control/api/claim/) |
| Evaluate from later logs | `prescription.evaluate(later_panel)` | [`chc.evaluation`](https://causaldyn.github.io/causal-hybrid-control/api/evaluation/) |
| Design a test | `design_experiment` for a one-shot decision over zones; `design_switchback` for a lever whose effect carries over | [`chc.experiment`](https://causaldyn.github.io/causal-hybrid-control/api/experiment/), [`chc.switchback`](https://causaldyn.github.io/causal-hybrid-control/api/switchback/) |
| Gate a deploy | `DeploymentGate`; on a plant with memory, in blocks (`GateConfig(block_length=..., burn_in=...)`) | [`chc.gate`](https://causaldyn.github.io/causal-hybrid-control/api/gate/) |
| Replay a record | `Prescription.from_json(record, panel)` | [`chc.decision`](https://causaldyn.github.io/causal-hybrid-control/api/decision/) |

## 1. Read the panel

One row per unit and period, each lever and each state a column of real numbers. The run is in
double precision: set the flag before any array exists.

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)


def stand_in(seed: int, regions: int = 400, weeks: int = 12) -> dict[str, np.ndarray]:
    """A stand-in for the user's logs: a driver pool, logged weekly per region, whose incentive
    was set from the week's supply and a draw of its own; demand moves supply alone."""
    rng = np.random.default_rng(seed)
    rows: dict[str, list[float]] = {
        name: [] for name in ("region", "week", "supply", "wait", "incentive", "demand")
    }
    for region in range(regions):
        supply, wait = rng.normal(0.0, 0.2, 2)
        for week in range(weeks):
            demand, incentive = rng.normal(), -0.8 * supply + rng.normal(0.0, 1.5)
            logged = (region, week, supply, wait, incentive, demand)
            for name, value in zip(rows, logged, strict=True):
                rows[name].append(value)
            supply, wait = (
                supply
                + 0.1 * (-0.6 * supply + 0.3 * wait + 0.8 * incentive + 1.5 * demand)
                + rng.normal(0.0, 0.01),
                wait + 0.1 * (0.25 * wait - 0.4 * incentive) + rng.normal(0.0, 0.01),
            )
    return {name: np.asarray(values) for name, values in rows.items()}


logs, later = stand_in(seed=0), stand_in(seed=1)  # the decision's logs, and logs from after them
```

```python
from chc import Panel

stage, inputs = "panel", {"unit": "region", "time": "week", "seed": 0, "columns": sorted(logs)}
panel = Panel.from_frame(logs, unit="region", time="week", seed=0)
```

**Gate.** `Panel.from_frame` raises `PanelError`, naming the column and the entity, on a frame it
cannot read: a `(unit, time)` pair twice, a column that is not real numbers. Fix the data, never
the check. `stage` and `inputs` name the step for step 6, should it raise.

## 2. State the causal assumption

The graph is the causal assumption, and `prescribe` requires one. Each edge is a cause the user
asserts; a column the logs do not hold is declared latent. The fit conditions on the states at
each period's start, so a policy that read them needs no edge.

```python
from chc import CausalGraph

edges = [
    ("demand", "supply"),
    ("incentive", "supply"),
    ("incentive", "wait"),
    ("wait", "supply"),
]
latent = ()  # columns the graph names and the logs do not hold
graph = CausalGraph.from_edges(edges, latent=latent)
```

**Gate.** `CausalGraph.from_edges` refuses a cycle. Whether the graph identifies the levers'
effect is `prescribe`'s call, read in step 4. A list of columns in place of the graph *asserts*
the adjustment set: nothing checks it, and the certificate says `asserted`, not `identified`.

## 3. Prescribe

```python
from chc import Constraint, Lever, Target, prescribe

asked = {
    "levers": [{"name": "incentive", "lo": -2.0, "hi": 2.0, "unit_cost": 0.05}],
    "target": {"name": "supply", "value": 0.3},
    "constraints": [{"state": "wait", "hi": 0.5}],
    "horizon": 3,
    "dt": 0.1,
    "tolerance": 0.5,
    "integrator": "rk4",
}
stage, inputs = "prescribe", {**asked, "edges": edges, "latent": list(latent)}
prescription = prescribe(
    panel,
    adjustment=graph,
    levers=[Lever(**lever) for lever in asked["levers"]],
    target=Target(**asked["target"]),
    constraints=[Constraint(**bound) for bound in asked["constraints"]],
    horizon=asked["horizon"],
    dt=asked["dt"],
    tolerance=asked["tolerance"],
    integrator=asked["integrator"],
)
```

**Gate.** `prescribe` and the objects it takes raise `DecisionError` on a decision set up wrong,
naming the argument: a lever whose `lo` is above its `hi`, a price below zero. A column the panel
lacks raises `KeyError`, a lookup that failed: fix the name. A graph that does not identify the
effect, or a lever the log never moved, raises nothing: the prescription holds no plan, and step
4 reads why.

## 4. Read both certificate axes

Identification is about the data and the graph: `certificate.identification`. Certification is
about the model's error and the bounds: `certificate.certificate_status` and
`certificate.trustworthy_steps`, the prefix that survives both. Each certificate the prescription
carries reads as one claim (ADR 0175): what it may do for the decision, its refusals, and the
premises nothing here checked.

```python
certificate = prescription.certificate
plan = prescription.plan
carried = {
    "decision": certificate,
    "plan": plan,
    "barrier": None if plan is None else plan.safety,
    "logger": prescription.logger_check,
    "dither": prescription.dither_check,
}
claims = {name: held.claim() for name, held in carried.items() if held is not None}


def usable(claims: dict) -> bool:
    """Usable for a decision: the graph identifies the effect, no claim refused, the descent
    converged, double precision."""
    run = prescription.run
    return (
        certificate.identification == "identified"
        and all(claim.decision_use != "refused" for claim in claims.values())
        and run.solver_status == "converged"
        and run.x64
    )


rests_on = sorted({premise for claim in claims.values() for premise in claim.unchecked})
print(certificate.identification, certificate.certificate_status, certificate.trustworthy_steps)
for name, claim in claims.items():
    print(f"{name}: {claim.decision_use}", *claim.refusals)
print("usable:", usable(claims), "rests on:", rests_on)
```

**Gate: usable for a decision.** `usable(claims)` is the one gate. A claim is `refused` where
the graph does not identify the effect, no tube was read or no step is certified, the log does
not determine the plan's path, or a test of a premise rejects. The claims derive that, and the
gate adds nothing to it. Beside the claims it reads what no claim covers: the solver's status in
`run.solver_status`, and the precision in `run.x64`. It also asks for `identified`: an asserted
adjustment set leaves the decision claim `conditional`, since nothing checked the set, and a
decision does not rest on a set nothing checked. Where the gate fails, skip step 5 and write
the record: where no plan was made, its `schedule` is null and `certificate.reason` says why.
Where it passes, the decision is `conditional`, never more: `rests_on` names the premises it rests
on that nothing here checked, as `graph` and `noise`, and the report states them.

## 5. Evaluate from later logs

The plan's expected cost, read from logs the plan was not chosen on, before it is deployed:
per-decision importance sampling over windows of the later panel, beside the cost of the policy
that logged them.

```python
if usable(claims):
    stage = "evaluate"
    inputs = {"unit": "region", "time": "week", "seed": 1, "columns": sorted(later)}
    evaluation = prescription.evaluate(Panel.from_frame(later, unit="region", time="week", seed=1))
    claims["evaluation"] = evaluation.claim()
    print(f"cost {evaluation.value:.4g}, interval {evaluation.interval}")
    print("usable:", usable(claims))
```

**Gate.** `evaluate` raises `InfeasibleEvaluation` where the logs cannot support the estimate:
too few effective windows, or a weight of infinite variance. It raises `DecisionError` where the
levers were logged on a column outside the plan's states: a parent in the graph, or a column of
an asserted adjustment set. A returned evaluation's claim joins the others, and `usable(claims)`
reads it. `evaluation.to_json()` is its own record, which names the plan it read by
`settings.plan_sha256`.

## 6. Record

Where a step raised one of the library's refusals, the walk ends there: run the first block below,
and the report is `refusal(stage, error, inputs)`, with the `stage` and `inputs` that step set.
`NotIdentifiedError` is a `DecisionError`, and `error_type` names it.

```python
import json

from chc.decision import DecisionError, Prescription
from chc.evaluation import InfeasibleEvaluation
from chc.panel import PanelError

REFUSALS = (PanelError, DecisionError, InfeasibleEvaluation)


def refusal(stage: str, error: Exception, inputs: dict) -> dict:
    """The report of a step the library refused by raising: no schedule, and its own words."""
    if not isinstance(error, REFUSALS):
        raise error  # not one of the library's refusals: it stops the walk as it is
    return {
        "refused": True,
        "stage": stage,
        "error_type": type(error).__name__,
        "reason": str(error),
        "schedule": None,
        "inputs": inputs,
    }
```

Otherwise the report is the record, written as JSON text and replayed from it.

```python
text = json.dumps(prescription.to_json(), allow_nan=False)
record = json.loads(text)
stage, inputs = "replay", record["inputs"]
Prescription.from_json(record, panel)
report = record
print(record["certificate"]["identification"], "schedule:", record["schedule"])
```

**Gate.** `Prescription.from_json` makes the decision again from the record's `inputs` and gives
the record back, every number to the bit, on the release and the precision that wrote it. It
raises `DecisionError` naming the first field that differs, or a record of another release or
precision (`run.x64`), or a panel of other data. Beside the record, state what the library
measured and no more: whether the gate passed, the premises in `rests_on`, and, where the
evaluation ran, its value and interval. The record does not carry the claims; a replay reads them
again (ADR 0175). Never call the plan causal or validated: a claim that passes is `conditional`
on the premises it names.
<!-- --8<-- [end:walkthrough] -->
