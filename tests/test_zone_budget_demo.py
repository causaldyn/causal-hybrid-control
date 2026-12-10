"""The incentive-budget case study held to its closed form under linear matching.

Under linear matching the zone plant is affine, so one RK4 period is exactly the affine map
:meth:`chc.zones.ZoneMarketSystem.linear_gaussian` differentiates, and the decision's cost is a
convex quadratic in the plan's incentives, strictly so at a positive unit cost. With the levers' box
and one budget row per day-part, the oracle arm's plan is the optimum of a strictly convex quadratic
program: the KKT conditions on its active set give it, and checking them here certifies it the
optimum whatever found the active set. That optimum is the closed form.

The oracle arm solves the same program by :func:`chc.causal_plan`'s descent, which stops where its
first-order residual, read in its own variables ``v = sigma u`` as a share of the cost at its guess,
is at most ``stationarity_tolerance``. On a ``mu``-strongly convex program a feasible point whose
residual is ``r`` is within ``r^2 / (2 mu)`` of the optimum in cost and ``r / mu`` in ``v``. The
tolerance below is that bound, with ``mu`` read off the closed form's Hessian in the descent's
variables, and the constraints the descent reads as binding within its slack met exactly by a
projection whose length the bound carries: computed from the descent's guarantee on the machine
that runs the test, rather than set from this machine's numbers.

The script is the deliverable, so the test drives the file itself rather than a copy of it.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from chc import CausalPlan
from chc.decision import NotIdentifiedError
from chc.plan import _descent_units

if TYPE_CHECKING:
    from scripts.zone_budget_demo import Case


def _load_script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "zone_budget_demo.py"
    spec = importlib.util.spec_from_file_location("zone_budget_demo", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


demo = _load_script()


@dataclass(frozen=True)
class Program:
    """The oracle's program over every action, ``J(u) = u'Hu/2 + g'u + c``, and its constraints."""

    hessian: NDArray[np.float64]  # (H m, H m)
    gradient: NDArray[np.float64]  # (H m,) at u = 0
    constant: float
    rows: NDArray[np.float64]  # (parts, H m): each day-part's spend
    amount: float
    lo: NDArray[np.float64]  # (H m,)
    hi: NDArray[np.float64]

    def value(self, u: NDArray[np.float64]) -> float:
        return float(0.5 * u @ self.hessian @ u + self.gradient @ u + self.constant)

    def slope(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.hessian @ u + self.gradient


def _program(case: Case) -> Program:
    """The decision's cost as a quadratic in the flattened actions, through the exact affine map."""
    system, k = case.system, case.zones
    n, m, horizon = 3 * k, 2 * k, demo.HORIZON
    step = system.linear_gaussian(demo.DT)
    a, b, offset = step.a, step.b, step.offset
    row = np.zeros(n)
    row[system.state_columns.index(case.target_column)] = 1.0
    # response[s] = row a^s, so that the target's state after k steps reads
    # row a^k x0 + sum_{j<k} row a^(k-1-j) (b u_j + offset)
    response = [row]
    for _ in range(horizon):
        response.append(response[-1] @ a)
    lift = np.zeros((horizon + 1, horizon * m))
    free = np.zeros(horizon + 1)
    for later in range(horizon + 1):
        free[later] = response[later] @ case.start + sum(
            response[later - 1 - j] @ offset for j in range(later)
        )
        for j in range(later):
            lift[later, j * m : (j + 1) * m] = response[later - 1 - j] @ b
    goal = np.r_[case.target[:1], case.target]
    prices = np.tile(np.r_[np.full(k, demo.UNIT_COST), np.zeros(k)], horizon)
    miss = free - goal
    lo, hi = (np.tile(np.asarray(side, dtype=np.float64), horizon) for side in case.box())
    return Program(
        hessian=lift.T @ lift + np.diag(prices),
        gradient=lift.T @ miss,
        constant=0.5 * float(miss @ miss),
        rows=np.asarray(case.budget_rows().matrix, dtype=np.float64),
        amount=case.amount,
        lo=lo,
        hi=hi,
    )


@dataclass(frozen=True)
class Optimum:
    actions: NDArray[np.float64]  # (H m,)
    row_prices: NDArray[np.float64]  # (parts,) the budget rows' multipliers, >= 0
    # (H m,) the box's multipliers, the slope less the rows' push on a held action: <= 0 on its
    # lower bound, >= 0 on its upper, either sign on a box of zero width, 0 on a free action
    box_prices: NDArray[np.float64]


def _closed_form(program: Program, guess: NDArray[np.float64]) -> Optimum:
    """The KKT point of the program on the active set ``guess`` points to, corrected by a
    primal-dual active-set step until no bound is crossed and no multiplier has the wrong sign."""
    lo, hi, rows, amount = program.lo, program.hi, program.rows, program.amount
    fixed = hi <= lo
    slack = 1e-9
    at_lo = (guess <= lo + slack) & ~fixed
    at_hi = (guess >= hi - slack) & ~fixed
    binding = rows @ guess >= amount - slack * (1.0 + amount)
    wrong = slack * max(1.0, float(np.abs(program.gradient).max()))
    for _ in range(50):
        held = at_lo | at_hi | fixed
        free = ~held
        u = np.where(at_hi, hi, lo)
        local = rows[binding][:, free]
        size = int(free.sum())
        system = np.block(
            [
                [program.hessian[np.ix_(free, free)], local.T],
                [local, np.zeros((local.shape[0], local.shape[0]))],
            ]
        )
        rhs = np.r_[
            -(program.gradient[free] + program.hessian[np.ix_(free, held)] @ u[held]),
            amount - rows[binding][:, held] @ u[held],
        ]
        solution = np.linalg.solve(system, rhs)
        u[free] = solution[:size]
        row_prices = np.zeros(rows.shape[0])
        row_prices[binding] = solution[size:]
        box_prices = -(program.slope(u) + rows.T @ row_prices)
        box_prices[free] = 0.0
        released = (at_lo & (box_prices > wrong)) | (at_hi & (box_prices < -wrong))
        to_lo, to_hi = free & (u < lo - slack), free & (u > hi + slack)
        added = ~binding & (rows @ u > amount + slack * (1.0 + amount))
        dropped = binding & (row_prices < -wrong)
        if not any(mask.any() for mask in (released, to_lo, to_hi, added, dropped)):
            return Optimum(u, row_prices, box_prices)
        at_lo = (at_lo & ~released) | to_lo
        at_hi = (at_hi & ~released) | to_hi
        binding = (binding | added) & ~dropped
    raise AssertionError("the active-set step did not settle in 50 corrections")


@pytest.fixture(scope="module")
def case() -> Case:
    return demo.make_case("linear", seed=0)


@pytest.fixture(scope="module")
def program(case: Case) -> Program:
    return _program(case)


@pytest.fixture(scope="module")
def oracle(case: Case) -> CausalPlan:
    return case.oracle()


@pytest.fixture(scope="module")
def optimum(program: Program, oracle: CausalPlan) -> Optimum:
    return _closed_form(program, np.asarray(oracle.actions, dtype=np.float64).ravel())


def test_the_affine_map_is_the_plant_s_rk4_period(
    case: Case, program: Program, oracle: CausalPlan
) -> None:
    """The closed form's premise: on the oracle's schedule, the quadratic model of the cost is the
    cost of the plan rolled out on the true plant, to rounding."""
    actions = np.asarray(oracle.actions, dtype=np.float64)
    realised = case.audit(actions).cost
    assert realised == pytest.approx(program.value(actions.ravel()), rel=1e-12, abs=1e-12)


def test_the_closed_form_meets_the_kkt_conditions(program: Program, optimum: Optimum) -> None:
    u, prices, box = optimum.actions, optimum.row_prices, optimum.box_prices
    eps = float(np.finfo(np.float64).eps)
    size = max(1.0, float(np.abs(program.gradient).max()))
    assert np.all(u >= program.lo)
    assert np.all(u <= program.hi)
    assert np.all(program.rows @ u <= program.amount * (1.0 + 1e3 * eps))
    assert np.all(prices >= 0.0)
    assert np.abs(prices * (program.amount - program.rows @ u)).max() <= 1e3 * eps * size
    stationary = program.slope(u) + program.rows.T @ prices + box
    assert float(np.abs(stationary).max()) <= 1e3 * eps * size
    moving = program.hi > program.lo
    assert np.all(box[moving & (u == program.lo)] <= 0.0)
    assert np.all(box[moving & (u == program.hi)] >= 0.0)
    assert np.all(box[moving & (u > program.lo) & (u < program.hi)] == 0.0)
    # strictly convex on the incentives: the optimum is unique
    assert float(np.linalg.eigvalsh(program.hessian[np.ix_(moving, moving)]).min()) > 0.0


def test_every_day_part_s_budget_binds_at_the_optimum(program: Program, optimum: Optimum) -> None:
    """So that every arm planned under it spends the same money: the comparison is at matched
    spend, and each day-part's price is a real one."""
    assert np.allclose(program.rows @ optimum.actions, program.amount, rtol=1e-12)
    assert np.all(optimum.row_prices > 0.0)


def _bound(
    case: Case, program: Program, plan: CausalPlan
) -> tuple[float, float, float, NDArray[np.float64]]:
    """``(below, above, reach, sigma)``: the descent's guarantee read as how far below and above the
    optimum its plan's cost can be, and how far, in its variables, its actions can be from it."""
    m, horizon = 2 * case.zones, demo.HORIZON
    lo_box, hi_box = case.box()
    shape = (horizon, m)
    box_lo, box_hi = jnp.broadcast_to(lo_box, shape), jnp.broadcast_to(hi_box, shape)
    guess = jnp.clip(jnp.zeros(shape), box_lo, box_hi)
    sigma, scale, _ = _descent_units(
        case.system.plant(), jnp.asarray(case.start), guess, demo.DT, case.cost(), box_lo, box_hi
    )
    sigma = np.asarray(sigma, dtype=np.float64).ravel()
    scale = float(scale)
    actions = np.asarray(plan.actions, dtype=np.float64).ravel()
    v = sigma * actions
    # the program in v, as a share of the cost at the guess
    curvature = program.hessian / np.outer(sigma, sigma) / scale
    pull = program.slope(actions) / (sigma * scale)
    eps = float(np.finfo(np.float64).eps)
    near = max(1e-6, 1e3 * eps)  # what the descent's check reads as binding
    lo, hi = sigma * program.lo, sigma * program.hi
    rows = program.rows / sigma
    norms = np.linalg.norm(rows, axis=1)
    rows, amount = rows / norms[:, None], program.amount / norms
    faces = [np.eye(v.size)[i] for i in np.flatnonzero(v <= lo + near * (1.0 + np.abs(lo)))]
    faces += [np.eye(v.size)[i] for i in np.flatnonzero(v >= hi - near * (1.0 + np.abs(hi)))]
    levels = [float(lo[i]) for i in np.flatnonzero(v <= lo + near * (1.0 + np.abs(lo)))]
    levels += [float(hi[i]) for i in np.flatnonzero(v >= hi - near * (1.0 + np.abs(hi)))]
    for row, level in zip(rows, amount, strict=True):
        if row @ v >= level - near * (1.0 + abs(level)):
            faces.append(row)
            levels.append(float(level))
    on = np.vstack(faces)
    # the nearest point on every face the check reads as binding: how far the plan is from it
    step = np.linalg.lstsq(on, on @ v - np.asarray(levels), rcond=None)[0]
    distance = float(np.linalg.norm(step))
    incentives = program.hi > program.lo
    mu = float(np.linalg.eigvalsh(curvature[np.ix_(incentives, incentives)]).min())
    largest = float(np.linalg.eigvalsh(curvature).max())
    tolerance = plan.stationarity_tolerance
    assert tolerance is not None
    residual = tolerance * max(1.0, float(np.linalg.norm(pull)))
    residual += largest * distance
    slope = float(np.linalg.norm(pull)) + largest * distance
    above = scale * (residual**2 / (2.0 * mu) + slope * distance + 0.5 * largest * distance**2)
    below = scale * slope * distance
    reach = distance + residual / mu
    return below, above, reach, sigma


def test_the_oracle_is_the_closed_form_within_its_descent_s_guarantee(
    case: Case, program: Program, oracle: CausalPlan, optimum: Optimum
) -> None:
    assert oracle.solver_status == "converged"
    assert oracle.stationarity_status == "within"
    assert oracle.violation_status == "within"
    below, above, reach, sigma = _bound(case, program, oracle)
    actions = np.asarray(oracle.actions, dtype=np.float64).ravel()
    change = actions - optimum.actions
    # the cost's gap as the quadratic's own expansion about the optimum, free of the cancellation a
    # difference of the two costs carries
    gap = float(program.slope(optimum.actions) @ change + 0.5 * change @ program.hessian @ change)
    assert -below <= gap <= above
    assert float(np.linalg.norm(sigma * change)) <= reach
    # and the page's number, the plan rolled out on the true plant, is that cost
    realised = case.audit(oracle.actions).cost
    assert realised == pytest.approx(program.value(optimum.actions) + gap, rel=1e-12)


def test_no_arm_held_to_the_budget_beats_the_closed_form(
    case: Case, program: Program, optimum: Optimum
) -> None:
    """The even split spends the same budget inside the same box: a point of the program."""
    best = program.value(optimum.actions)
    k = case.zones
    even = np.r_[np.full(k, case.amount / (k * demo.DAY_PART)), np.zeros(k)]
    assert case.audit(np.tile(even, (demo.HORIZON, 1))).cost >= best


def test_the_blind_arm_returns_no_schedule(case: Case) -> None:
    blind = case.decide(demo.blind_graph(case.system))
    assert blind.plan is None
    assert blind.certificate.identification == "not_identified"
    assert blind.certificate.trustworthy_steps == 0
    with pytest.raises(NotIdentifiedError):
        _ = blind.schedule
