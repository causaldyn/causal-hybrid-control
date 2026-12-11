"""An incentive budget by zone and day-part, from a confounded log to a certified plan.

Run: uv run python scripts/zone_budget_demo.py

The vertical case of :func:`chc.prescribe`, on the marketplace plant of :mod:`chc.zones`: four zones
on a ring, each with idle supply, open requests and an incentive stock, and an incentive and a price
per zone. The logged operator raised both levers with each zone's demand shock, which raises demand
and takes supply off the road, so a fit that ignores the shock misreads both levers (ADR 0017). The
decision holds every price at the list price and asks how to spend the incentive money the operator
spent on zone 0, zone by zone and step by step, to bring zone 0's open requests down a schedule over
the day.

The decision, in ``prescribe``'s own vocabulary, with no keyword added for it:

* levers: each zone's incentive on ``[0, 1]`` at the quadratic price ``UNIT_COST``, and each zone's
  price held at the list price, a lever whose box is the point 0;
* target: zone 0's open requests, a schedule over the plan's ``PARTS`` day-parts, ``TARGET_SHARES``
  of where they are at the start;
* constraints: each neighbour of zone 0 keeps at least the idle supply it has with no lever moved,
  since an incentive in zone 0 draws drivers out of both; every other state enters with no bound,
  ``lo=-inf``, since a state reaches the fit only as the target or a constraint;
* budgets: one :class:`chc.mpc.PeriodBudget` over the four incentives whose period is a day-part,
  so one row per day-part, each at what the log shows the operator spent on zone 0 in a day-part;
* ``adjustment=system.graph()``, ``known=system.stock_dynamics()`` and ``integrator="euler"``,
  ``prescribe``'s default, which fits the one-step map the log shows and plans by it.

Six arms on each of ``SEEDS`` seeded logs under each matching law, every schedule run on the true
plant at the expected shock, zero, since the plan is made for an average day:

* ``adjusted``: the graph, which derives the adjustment for every zone's shock;
* ``unadjusted``: an empty adjustment set asserted, which is what fitting the log as it stands is;
* ``blind``: the graph with the shocks declared latent, so that nothing identifies the channel and
  ``prescribe`` returns no schedule;
* ``even split``: the same budget spent evenly over the zones and the steps;
* ``logged``: the logged operator, each lever held at its mean over the log, prices included: the
  status quo, at its own spend;
* ``oracle``: :func:`chc.causal_plan` on the true plant, with the same cost, box and budget rows.

HONEST SCOPE:

* **By construction.** CHC wrote this plant, and wrote it to put the confounding in the levers'
  effects (ADR 0017), so whatever the adjusted arm wins over the unadjusted one is the mechanism the
  plant was built to show. No claim about a market follows from it.
* Under linear matching the plant is affine and the oracle's plan is a convex quadratic program
  with a closed form, which ``tests/test_zone_budget_demo.py`` holds it to. Under harmonic matching
  there is no closed form, and the oracle, a local optimum on the true plant, is the reference.
* The floors are audited, not held: :meth:`chc.decision.Prescription.budget_prices` prices the
  budget on a plan the barrier does not hold. The certificate prices the floors, and the audit
  counts where the true plant crosses them.
* The cost prices zone 0's open requests and the incentives, not the riders a price turns away: the
  logged operator's price rise lowers the queue by turning riders away, which the decision rules
  out. Its row says how many.
* The fit and the plan step by Euler's map, not by RK4's, which
  :meth:`chc.zones.ZoneMarketSystem.sample` steps the log by. Under linear matching the log's
  one-step map is affine, so an Euler step of an affine field can be it; under harmonic matching
  neither map's class holds it. ``integrator="rk4"`` did not run here: its fit's Newton matrix
  carries one forward-mode tangent per coefficient, 1404 at four zones, and outgrew 4 GB on a log of
  16 days. ``prescribe`` has no keyword that shrinks the channel's basis, and it fits before it
  checks identification, so the blind arm pays the fit too.
* The log's shocks are independent from period to period, so the plan, made for the expected shock,
  is audited at it, and the certificate's tube reads the shock as the plant's own noise.

Precision: the arms run in float64. The last table runs the adjusted arm of one log at float32 and
at float64 on one panel built in NumPy, and prints every certificate field that differs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import ArrayLike, NDArray  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

from chc import (  # noqa: E402
    CausalGraph,
    CausalPlan,
    Constraint,
    Lever,
    LinearConstraint,
    Panel,
    PeriodBudget,
    QuadraticCost,
    Target,
    causal_plan,
    prescribe,
)
from chc.cost import total_cost  # noqa: E402
from chc.decision import DecisionCertificate, DecisionError, Prescription  # noqa: E402
from chc.integrate import rollout  # noqa: E402
from chc.plan import RowPrice  # noqa: E402
from chc.zones import Matching, ZoneMarketSystem  # noqa: E402

SHORTAGE = 0  # the zone whose open requests are steered
DT = 1.0
DAYS = 40  # days in each log, of 48 periods: the plant's default
DAY_PART = 6  # steps in a day-part
PARTS = 4
HORIZON = DAY_PART * PARTS
TARGET_SHARES = (1.0, 0.95, 0.9, 0.85)  # zone 0's open requests by day-part, of the start's
UNIT_COST = 0.05  # the quadratic price of an incentive, per step
SEEDS = 20
LAWS: tuple[Matching, ...] = ("harmonic", "linear")
ARMS = ("adjusted", "unadjusted", "blind", "even split", "logged", "oracle")
PLANNED = ("adjusted", "unadjusted", "oracle")  # the arms that price the budget
LEVEL = 0.95  # of every interval over the logs


@dataclass(frozen=True)
class Audit:
    """A schedule run on the true plant at the expected shock."""

    cost: float  # the decision's cost on the true plant
    spend: NDArray[np.float64]  # (PARTS,) the incentives spent in each day-part
    floor_gap: float  # the least margin over the floors along the path: negative where crossed
    turned_away: float  # the riders the prices turned away over the horizon
    zone_share: float  # the shortage zone's share of the incentives spent


@dataclass(frozen=True)
class Arm:
    audit: Audit | None  # None where no schedule was made
    planned: float | None = None  # the cost the arm's own model forecast; None for a fixed rule
    certificate: DecisionCertificate | None = None  # the arms prescribe made
    prices: tuple[RowPrice, ...] = ()  # each day-part's budget price, where the arm priced it


@dataclass(frozen=True)
class Case:
    """One seeded log and the decision stated on it."""

    system: ZoneMarketSystem
    panel: Panel
    start: NDArray[np.float64]  # each day's last state, averaged, in the plant's state order
    logged: NDArray[np.float64]  # each lever's mean over the log, in the plant's lever order
    seed: int

    @property
    def zones(self) -> int:
        return self.system.zones

    @property
    def amount(self) -> float:
        """The budget per day-part: what the log shows the operator spent on the shortage zone."""
        return DAY_PART * float(self.logged[SHORTAGE])

    @property
    def neighbours(self) -> tuple[int, ...]:
        return ((SHORTAGE - 1) % self.zones, (SHORTAGE + 1) % self.zones)

    @property
    def floors(self) -> dict[str, float]:
        """Each neighbour's idle supply with no lever moved: the least it may keep."""
        return {f"supply_{zone}": self.system.supply[zone] for zone in self.neighbours}

    @property
    def target_column(self) -> str:
        return f"queue_{SHORTAGE}"

    @property
    def target(self) -> NDArray[np.float64]:
        level = self.start[self.system.state_columns.index(self.target_column)]
        return np.repeat(level * np.asarray(TARGET_SHARES), DAY_PART)

    @property
    def states(self) -> tuple[str, ...]:
        """``prescribe``'s order: the target, then every other state in the plant's order, which
        keeps each stock where :meth:`ZoneMarketSystem.stock_dynamics` has it."""
        rest = (name for name in self.system.state_columns if name != self.target_column)
        return (self.target_column, *rest)

    @property
    def tolerance(self) -> float:
        """One driver or one request of error in each zone's supply and queue, root mean square."""
        return math.sqrt(2 * self.zones)

    def levers(self) -> list[Lever]:
        return [
            replace(lever, hi=0.0) if lever.name.startswith("price") else lever
            for lever in self.system.levers(incentive_cost=UNIT_COST)
        ]

    def constraints(self) -> list[Constraint]:
        floors = self.floors
        return [Constraint(name, lo=floors.get(name, -math.inf)) for name in self.states[1:]]

    def budget(self) -> PeriodBudget:
        weights = np.r_[np.ones(self.zones), np.zeros(self.zones)]
        return PeriodBudget(weights, self.amount, DAY_PART)

    def decide(self, adjustment: CausalGraph | Sequence[str]) -> Prescription:
        order = self.system.state_columns
        return prescribe(
            self.panel,
            levers=self.levers(),
            target=Target(self.target_column, value=self.target),
            constraints=self.constraints(),
            budgets=(self.budget(),),
            adjustment=adjustment,
            known=self.system.stock_dynamics(),
            horizon=HORIZON,
            dt=DT,
            tolerance=self.tolerance,
            x0=np.array([self.start[order.index(name)] for name in self.states]),
            seed=self.seed,
            integrator="euler",
        )

    def cost(self) -> QuadraticCost:
        """The decision's cost in the plant's order, as ``prescribe`` builds it in its own."""
        k, n = self.zones, 3 * self.zones
        index = self.system.state_columns.index(self.target_column)
        weight = jnp.zeros(n).at[index].set(1.0)
        path = jnp.asarray(np.r_[self.target[:1], self.target])
        prices = jnp.concatenate([jnp.full(k, UNIT_COST), jnp.zeros(k)])
        return QuadraticCost(
            Q=jnp.diag(weight),
            R=jnp.diag(prices),
            Qf=jnp.diag(weight),
            x_target=jnp.zeros((HORIZON + 1, n)).at[:, index].set(path),
        )

    def box(self) -> tuple[jax.Array, jax.Array]:
        k = self.zones
        return jnp.zeros(2 * k), jnp.concatenate([jnp.ones(k), jnp.zeros(k)])

    def budget_rows(self) -> LinearConstraint:
        """The budget as ``prescribe`` holds it: a row per day-part over that part's incentives."""
        k, m = self.zones, 2 * self.zones
        matrix = np.zeros((PARTS, HORIZON * m))
        for part in range(PARTS):
            for step in range(part * DAY_PART, (part + 1) * DAY_PART):
                matrix[part, step * m : step * m + k] = 1.0
        return LinearConstraint(matrix, np.full(PARTS, -np.inf), np.full(PARTS, self.amount))

    def oracle(self) -> CausalPlan:
        return causal_plan(
            self.system.plant(),
            jnp.asarray(self.start),
            self.cost(),
            DT,
            HORIZON,
            *self.box(),
            constraints=(self.budget_rows(),),
        )

    def audit(self, actions: ArrayLike) -> Audit:
        plant, k = self.system.plant(), self.zones
        u = np.asarray(actions, dtype=np.float64)
        path = np.asarray(rollout(plant, jnp.asarray(self.start), jnp.asarray(u), DT))
        floors = self.floors
        gap = min(
            float(np.min(path[:, zone] - floors[f"supply_{zone}"])) for zone in self.neighbours
        )
        # a price's rate is demand * elasticity * price, which no state moves: exact over a step
        turned = np.asarray(plant.demand * plant.elasticity)
        return Audit(
            cost=float(total_cost(plant, jnp.asarray(self.start), jnp.asarray(u), DT, self.cost())),
            spend=u[:, :k].reshape(PARTS, DAY_PART, k).sum(axis=(1, 2)),
            floor_gap=gap,
            turned_away=float(DT * (u[:, k:] * turned).sum()),
            zone_share=float(u[:, SHORTAGE].sum() / u[:, :k].sum()),
        )


def make_case(law: Matching, seed: int) -> Case:
    system = ZoneMarketSystem(matching=law)
    logs = system.sample(n_days=DAYS, seed=seed)
    panel = Panel.from_frame(logs, unit="day", time="period", seed=seed)
    last = logs["period"] == logs["period"].max()
    start = np.array([logs[name][last].mean() for name in system.state_columns])
    logged = np.array([logs[name].mean() for name in system.lever_columns])
    return Case(system, panel, start, logged, seed)


def blind_graph(system: ZoneMarketSystem) -> CausalGraph:
    return CausalGraph.from_edges(system.graph().edges, latent=system.shock_columns)


def run_case(case: Case) -> tuple[dict[str, Arm], Prescription]:
    """Every arm on one log, and the adjusted arm's prescription, which is kept for one log alone:
    each holds its fit, whose arrays grow with the log."""
    arms: dict[str, Arm] = {}
    kept: Prescription | None = None
    for name, adjustment in (
        ("adjusted", case.system.graph()),
        ("unadjusted", ()),
        ("blind", blind_graph(case.system)),
    ):
        decided = case.decide(adjustment)
        if decided.plan is None:
            arms[name] = Arm(None, certificate=decided.certificate)
            continue
        arms[name] = Arm(
            case.audit(decided.schedule.magnitudes),
            decided.plan.task_cost,
            decided.certificate,
            decided.budget_prices()[0],
        )
        if name == "adjusted":
            kept = decided
    assert kept is not None
    k = case.zones
    even = np.r_[np.full(k, case.amount / (k * DAY_PART)), np.zeros(k)]
    arms["even split"] = Arm(case.audit(np.tile(even, (HORIZON, 1))))
    arms["logged"] = Arm(case.audit(np.tile(case.logged, (HORIZON, 1))))
    oracle = case.oracle()
    arms["oracle"] = Arm(
        case.audit(oracle.actions), oracle.task_cost, prices=oracle.shadow_prices().rows
    )
    return arms, kept


# ---- reading the runs ---------------------------------------------------------------------------


def interval(values: Sequence[float]) -> tuple[float, float, float]:
    """The mean over the logs and its two-sided ``LEVEL`` interval, Student's."""
    data = np.asarray(values, dtype=np.float64)
    mean = float(data.mean())
    half = float(student_t.ppf(0.5 + LEVEL / 2, data.size - 1)) * float(data.std(ddof=1))
    return mean, mean - half / math.sqrt(data.size), mean + half / math.sqrt(data.size)


def show(values: Sequence[float], digits: int = 3) -> str:
    mean, lo, hi = interval(values)
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def show_gamma(certificates: Sequence[DecisionCertificate]) -> str:
    """``gamma_star`` over the logs, by what it reads (:attr:`gamma_star_status`)."""
    finite = [g for c in certificates if (g := c.gamma_star) is not None and math.isfinite(g)]
    parts = [f"median {float(np.median(finite)):.3f} on {len(finite)}"] if finite else []
    for status in ("every_level", "no_level", None):
        count = sum(1 for c in certificates if c.gamma_star_status == status)
        if count:
            parts.append(f"{status or 'not audited'} on {count}")
    return ", ".join(parts)


def outcome_table(
    law: Matching, logs: Sequence[dict[str, Arm]], cases: Sequence[Case]
) -> list[str]:
    """What each arm's schedule did on the true plant, against the adjusted arm's log by log."""
    lines = [
        f"{law} matching, {len(logs)} logs, on the true plant: means [{LEVEL:.0%} interval]",
        "",
        "| arm | realised cost | less the adjusted arm's | planned less realised "
        "| spent / budget, least to most | zone 0's share of spend | logs below a floor "
        "| riders turned away |",
        "|---|---|---|---|---|---|---|---|",
    ]
    adjusted = [log["adjusted"].audit for log in logs]
    for name in ARMS:
        arms = [log[name] for log in logs]
        audits = [arm.audit for arm in arms if arm.audit is not None]
        if len(audits) < len(arms):
            refused = f"no schedule on {len(arms) - len(audits)} of {len(arms)} logs"
            lines.append(f"| {name} | {refused} | - | - | - | - | - | - |")
            continue
        costs = [audit.cost for audit in audits]
        less = show([c - a.cost for c, a in zip(costs, adjusted, strict=True) if a])
        planned = [
            arm.planned - arm.audit.cost for arm in arms if arm.planned is not None and arm.audit
        ]
        spent = [float(x) / c.amount for a, c in zip(audits, cases, strict=True) for x in a.spend]
        gaps = [audit.floor_gap for audit in audits]
        below = sum(gap < 0.0 for gap in gaps)
        floor = f"{below}, deepest {min(gaps):.3f}" if below else "0"
        lines.append(
            f"| {name} | {show(costs)} | {less if name != 'adjusted' else '-'} "
            f"| {show(planned) if planned else '-'} | {min(spent):.4f} to {max(spent):.4f} "
            f"| {show([audit.zone_share for audit in audits])} | {floor} "
            f"| {show([audit.turned_away for audit in audits], 2)} |"
        )
    return lines


def certificate_table(logs: Sequence[dict[str, Arm]]) -> list[str]:
    """What each arm ``prescribe`` made certifies, read before any schedule meets the plant."""
    lines = [
        "| arm | identification | trusted steps | none trusted | certified by the tube "
        "| by the barrier | Gamma* |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("adjusted", "unadjusted", "blind"):
        certificates = [c for log in logs if (c := log[name].certificate) is not None]
        steps = [c.trustworthy_steps for c in certificates]
        status = ", ".join(sorted({c.identification for c in certificates}))
        tube = [c.certified_horizon for c in certificates if c.certified_horizon is not None]
        barrier = [
            c.barrier_certified_steps for c in certificates if c.barrier_certified_steps is not None
        ]
        lines.append(
            f"| {name} | {status} | {show(steps, 1)} | {steps.count(0)} of {len(steps)} "
            f"| {show(tube, 1) if len(tube) > 1 else '-'} "
            f"| {show(barrier, 1) if len(barrier) > 1 else '-'} | {show_gamma(certificates)} |"
        )
    return lines


def price_table(logs: Sequence[dict[str, Arm]]) -> list[str]:
    """Each day-part's budget price: how much the planned cost falls per unit more it may spend."""
    lines = [
        "| arm | " + " | ".join(f"day-part {part + 1}" for part in range(PARTS)) + " | statuses |",
        "|---|" + "---|" * (PARTS + 1),
    ]
    for name in PLANNED:
        rows = [log[name].prices for log in logs]
        cells = []
        for part in range(PARTS):
            priced = [price for row in rows if (price := row[part].price) is not None]
            cells.append(show(priced, 4) if len(priced) > 1 else "-")
        statuses = sorted({row.status for prices in rows for row in prices})
        counts = ", ".join(
            f"{status} {sum(row.status == status for prices in rows for row in prices)}"
            for status in statuses
        )
        lines.append(f"| {name} | {' | '.join(cells)} | {counts} |")
    return lines


def lost_where(law: Matching, logs: Sequence[dict[str, Arm]]) -> list[str]:
    """The adjusted arm against each other arm with a schedule, log by log on the true plant."""
    lines = []
    for name in ("unadjusted", "even split", "logged", "oracle"):
        pairs = [
            (adjusted.cost, other.cost)
            for log in logs
            if (adjusted := log["adjusted"].audit) and (other := log[name].audit)
        ]
        cheaper = sum(a < b for a, b in pairs)
        lines.append(
            f"{law}: the adjusted arm cost less than the {name} arm on {cheaper} of {len(pairs)} "
            f"logs and more on {len(pairs) - cheaper}"
        )
    return lines


def precision_table(case: Case, double: Prescription) -> list[str]:
    """The adjusted arm at float32 against float64 on the same panel: every certificate field that
    differs, the numbers by their largest difference as a share of float64's largest magnitude,
    which reads a field with entries near zero without dividing by them."""
    try:
        with jax.enable_x64(False):
            single = case.decide(case.system.graph())
    except (DecisionError, ValueError) as refusal:  # the library's refusal is the finding
        return [f"float32: prescribe refused, in its words: {refusal}"]
    lines = [
        "| certificate field | float32 | float64 | largest difference, of float64's largest |",
        "|---|---|---|---|",
    ]
    same = 0
    for field in fields(DecisionCertificate):
        a, b = getattr(single.certificate, field.name), getattr(double.certificate, field.name)
        if _equal(a, b):
            same += 1
            continue
        lines.append(f"| {field.name} | {_text(a)} | {_text(b)} | {_relative(a, b)} |")
    trusted = single.certificate.trustworthy_steps, double.certificate.trustworthy_steps
    lines += [
        "",
        f"{same} of {len(fields(DecisionCertificate))} fields are equal; trusted steps"
        f" {trusted[0]} in float32 and {trusted[1]} in float64.",
    ]
    return lines


def _equal(a: Any, b: Any) -> bool:
    x, y = _floats(a), _floats(b)
    if x is not None and y is not None and x.shape == y.shape:
        return bool(np.array_equal(x, y, equal_nan=True))
    return repr(a) == repr(b)


def _text(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.9g}"
    text = repr(value)
    return text if len(text) <= 48 else text[:45] + "..."


def _relative(a: Any, b: Any) -> str:
    x, y = _floats(a), _floats(b)
    if x is None or y is None or x.shape != y.shape:
        return "-"
    both = np.isfinite(x) & np.isfinite(y)
    scale = float(np.abs(y[both]).max()) if both.any() else 0.0
    if scale == 0.0:
        return "-"
    return f"{float(np.abs(x - y)[both].max()) / scale:.2e}"


def _floats(value: Any) -> NDArray[np.float64] | None:
    if value is None or isinstance(value, str | bool):
        return None
    try:
        return np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None


def replay_lines(case: Case, decided: Prescription) -> list[str]:
    text = json.dumps(decided.to_json())
    record = json.loads(text)
    # from_json raises where the replay does not give the record back, naming the field
    replayed = Prescription.from_json(record, case.panel, model=case.system.stock_dynamics())
    same = np.array_equal(
        np.asarray(replayed.schedule.magnitudes), np.asarray(decided.schedule.magnitudes)
    )
    return [
        f"record: to_json() wrote {len(text)} bytes of JSON at schema version"
        f" {record['schema_version']}; Prescription.from_json(record, panel, model=known) made the"
        f" decision again and gave the record back; the schedules are identical: {same}"
    ]


def main() -> None:
    logs: dict[Matching, list[dict[str, Arm]]] = {}
    cases: dict[Matching, list[Case]] = {}
    kept: Prescription | None = None
    for law in LAWS:
        cases[law] = [make_case(law, seed) for seed in range(SEEDS)]
        logs[law] = []
        for case in cases[law]:
            arms, decided = run_case(case)
            logs[law].append(arms)
            kept = decided if kept is None else kept
    assert kept is not None
    case = cases[LAWS[0]][0]
    print(
        "== An incentive budget by zone and day-part, on CHC's own zone plant (by construction):"
        f" {SEEDS} logs of {DAYS} days under each matching law, in float64 ==\n"
    )
    print(
        f"log 0, {LAWS[0]} matching: zone {SHORTAGE}'s open requests start at"
        f" {case.target[0]:.3f} and are steered to"
        f" {', '.join(f'{v:.3f}' for v in case.target[::DAY_PART])} over {PARTS} day-parts of"
        f" {DAY_PART} steps; the budget is {case.amount:.3f} a day-part over the four incentives;"
        f" prices at list; floors {', '.join(f'{k} >= {v:g}' for k, v in case.floors.items())}\n"
    )
    for law in LAWS:
        print("\n".join(outcome_table(law, logs[law], cases[law])))
        print("\nwhat the certificate trusts, read off the log alone:\n")
        print("\n".join(certificate_table(logs[law])))
        print("\nbudget prices by day-part, the planned cost's fall per unit more to spend:\n")
        print("\n".join(price_table(logs[law])))
        print()
    refused = {law: sum(log["blind"].audit is None for log in logs[law]) for law in LAWS}
    blind = logs[LAWS[0]][0]["blind"].certificate
    assert blind is not None
    print(
        "blind: "
        + "; ".join(f"no schedule on {refused[law]} of {SEEDS} logs under {law}" for law in LAWS)
        + f". The certificate's words: {blind.adjustment.reason}\n"
    )
    for law in LAWS:
        print("\n".join(lost_where(law, logs[law])))
    print()
    print("\n".join(replay_lines(case, kept)))
    print(f"\nfloat32 against float64, the adjusted arm of log 0 under {LAWS[0]} matching:\n")
    print("\n".join(precision_table(case, kept)))


if __name__ == "__main__":
    main()
