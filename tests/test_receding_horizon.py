"""A receding horizon warm-started from its last plan: the answers of cold solves, for less work.

The reference is :func:`causal_plan` solved cold at every state the controller visits, which
``test_held_barrier.py`` holds to an exact QP oracle. What the warm start may change is the number
of descent steps, never the plan beyond the solver's tolerance.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from chc import (
    BarrierConstraint,
    CausalPlan,
    LinearConstraint,
    QuadraticCost,
    RecedingHorizon,
    SupportModel,
    causal_plan,
)
from chc.dynamics import DampedOscillator
from chc.integrate import rk4_step
from chc.mpc import PeriodBudget
from chc.plan import _plan
from chc.uncertainty import ConfoundingRobustPenalty

# Public as jax.enable_x64 from jax 0.8.0; the floor, 0.4.30, has only jax.experimental.enable_x64,
# which jax 0.11 no longer has.
if hasattr(jax, "enable_x64"):
    enable_x64 = jax.enable_x64
else:
    enable_x64 = importlib.import_module("jax.experimental").enable_x64

DT = 0.1
OSCILLATOR = DampedOscillator(omega=1.0, zeta=0.1)
X0 = jnp.array([1.0, 0.0])
COST = QuadraticCost(
    Q=jnp.diag(jnp.array([1.0, 0.0])),
    R=jnp.array([[0.01]]),
    Qf=jnp.diag(jnp.array([10.0, 1.0])),
    x_target=jnp.zeros(2),
)
HORIZON = 12
U_MAX = 5.0
LOOP = 10
# At this floor the condition binds on every step of the first plan, so each step needs the rounds.
FLOOR, ALPHA = 0.3, 2.0
# Relative task-cost gap between two solves of one problem; measured at 1.0e-6 at worst.
GAP = 1e-4


def _velocity_floor(x: Array) -> Array:
    return x[1] + FLOOR


BARRIER = BarrierConstraint(_velocity_floor, alpha=ALPHA)
# ``_plan`` takes every argument by keyword and defaults none of them: these are causal_plan's own.
DEFAULTS: dict[str, Any] = {
    name: parameter.default
    for name, parameter in inspect.signature(causal_plan).parameters.items()
    if parameter.default is not inspect.Parameter.empty and name != "warm_start"
}


def _shifted(actions: Array) -> np.ndarray:
    held = np.asarray(actions)
    return np.concatenate([held[1:], held[-1:]])


class Loop(NamedTuple):
    states: list[Array]  # every state the controller planned from, and the one it ended in
    plans: list[CausalPlan]  # the controller's
    cold: list[CausalPlan]  # causal_plan from zeros at the same states
    actions_only: list[CausalPlan]  # causal_plan from the controller's own warm actions, no more


@pytest.fixture(scope="module")
def loop() -> Loop:
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, barrier=BARRIER)
    states, plans, cold, actions_only = [X0], [], [], []
    for _ in range(LOOP):
        x = states[-1]
        plan = controller.step(x)
        warm = None if not plans else _shifted(plans[-1].actions)
        cold.append(causal_plan(OSCILLATOR, x, COST, DT, HORIZON, -U_MAX, U_MAX, barrier=BARRIER))
        actions_only.append(
            causal_plan(
                OSCILLATOR, x, COST, DT, HORIZON, -U_MAX, U_MAX, barrier=BARRIER, warm_start=warm
            )
        )
        plans.append(plan)
        states.append(rk4_step(OSCILLATOR, 0.0, x, plan.actions[0], DT))
    return Loop(states, plans, cold, actions_only)


def test_the_controller_refuses_a_target_that_would_not_move_with_it() -> None:
    rows = jnp.zeros((HORIZON + 1, 2))
    cost = QuadraticCost(Q=COST.Q, R=COST.R, Qf=COST.Qf, x_target=rows)
    controller = RecedingHorizon(OSCILLATOR, cost, dt=DT, horizon=HORIZON, u_lo=-U_MAX, u_hi=U_MAX)
    with pytest.raises(ValueError, match="same window at every step"):
        controller.step(X0)


def test_the_controller_takes_every_argument_causal_plan_does() -> None:
    """A new ``causal_plan`` argument the controller does not carry would be silently unusable.

    ``budget`` is the one field beyond them: a budget per period is what only a loop can hold.
    """
    planned = {
        name: parameter.default
        for name, parameter in inspect.signature(causal_plan).parameters.items()
        if name not in ("x0", "warm_start")
    }
    carried = {
        field.name: field.default
        for field in dataclasses.fields(RecedingHorizon)
        if field.init and field.name != "budget"
    }
    assert carried.keys() == planned.keys()
    assert {
        name: default for name, default in carried.items() if default is not dataclasses.MISSING
    } == {
        name: default for name, default in planned.items() if default is not inspect.Parameter.empty
    }


def test_each_step_is_the_plan_causal_plan_makes_from_that_state(loop: Loop) -> None:
    gaps = [
        abs(plan.task_cost - cold.task_cost) / abs(cold.task_cost)
        for plan, cold in zip(loop.plans, loop.cold, strict=True)
    ]
    assert max(gaps) <= GAP
    assert all(plan.solver_status == "converged" for plan in loop.plans)


def test_the_warm_start_takes_no_more_descent_steps_than_a_cold_one(loop: Loop) -> None:
    """Measured at 4 271 steps warm, 4 362 from the warm actions alone, 4 396 cold. Rounds that
    stepped in the caller's units took 32 083, 48 286 and 48 240, and the warm multipliers saved a
    third; stepping in units of their own curvature, the rounds leave them little to save."""
    warm = sum(plan.solver_iterations for plan in loop.plans)
    actions_only = sum(plan.solver_iterations for plan in loop.actions_only)
    cold = sum(plan.solver_iterations for plan in loop.cold)
    assert warm <= cold
    assert warm <= actions_only


def test_the_closed_loop_stays_safe_and_every_applied_action_is_certified(loop: Loop) -> None:
    assert min(float(_velocity_floor(x)) for x in loop.states) > 0.0
    for plan in loop.plans:
        assert plan.safety is not None
        assert bool(plan.safety.planned_certified[0])


def _rounds(caplog: pytest.LogCaptureFixture) -> list[int]:
    return [
        int(getattr(record, "rounds", -1))
        for record in caplog.records
        if getattr(record, "chc_event", None) == "barrier"
    ]


def test_handed_its_own_multipliers_back_the_rounds_finish_sooner(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The multipliers go in and come out of the solve: seeded with its own, it needs fewer rounds.

    Not one round, because the penalty starts afresh and the inner descents are inexact: measured
    at 6 rounds against 13 from zero.
    """
    arguments = {**DEFAULTS, "barrier": BARRIER, "warm_start": None}
    with caplog.at_level(logging.INFO, logger="chc.plan"):
        plan, multipliers = _plan(
            OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX, multipliers=None, **arguments
        )
        again, _ = _plan(
            OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX, multipliers=multipliers, **arguments
        )
    cold_rounds, warm_rounds = _rounds(caplog)
    assert multipliers is not None
    assert int(np.sum(multipliers > 0.0)) > 0
    assert warm_rounds < cold_rounds
    assert abs(again.task_cost - plan.task_cost) <= GAP * abs(plan.task_cost)


def test_a_step_allowed_no_descent_returns_the_last_plan_moved_one_step_on() -> None:
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX)
    first = controller.step(X0)
    controller.steps = 0
    second = controller.step(rk4_step(OSCILLATOR, 0.0, X0, first.actions[0], DT))
    np.testing.assert_array_equal(np.asarray(second.actions), _shifted(first.actions))


def test_a_step_hands_the_next_its_plan_and_multipliers_moved_one_step_on() -> None:
    """Bit for bit: the second step is ``_plan`` from the first's actions and multipliers, shifted.

    Solves land on the same plan from nearby starts, so only the exact starts can tell a shifted
    hand-over from an unshifted one.
    """
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, barrier=BARRIER)
    first = controller.step(X0)
    x = rk4_step(OSCILLATOR, 0.0, X0, first.actions[0], DT)
    second = controller.step(x)
    arguments = {**DEFAULTS, "barrier": BARRIER}
    _, multipliers = _plan(
        OSCILLATOR,
        X0,
        COST,
        DT,
        HORIZON,
        -U_MAX,
        U_MAX,
        warm_start=None,
        multipliers=None,
        **arguments,
    )
    assert multipliers is not None
    expected, _ = _plan(
        OSCILLATOR,
        x,
        COST,
        DT,
        HORIZON,
        -U_MAX,
        U_MAX,
        warm_start=_shifted(first.actions),
        multipliers=_shifted(multipliers),
        **arguments,
    )
    np.testing.assert_array_equal(np.asarray(second.actions), np.asarray(expected.actions))
    assert second.solver_iterations == expected.solver_iterations


def test_a_slack_barrier_hands_on_no_multipliers() -> None:
    """A step the barrier-free plan already makes safe passes zeros on, whatever it was handed."""
    arguments = {**DEFAULTS, "barrier": BarrierConstraint(lambda x: x[1] + 10.0, alpha=ALPHA)}
    plan, multipliers = _plan(
        OSCILLATOR,
        X0,
        COST,
        DT,
        HORIZON,
        -U_MAX,
        U_MAX,
        warm_start=None,
        multipliers=np.ones((HORIZON, 2)),
        **arguments,
    )
    assert plan.safety is not None
    assert plan.safety.certified_steps == HORIZON
    np.testing.assert_array_equal(multipliers, np.zeros((HORIZON, 2)))


def test_a_warm_start_moves_the_start_not_the_answer() -> None:
    cold = causal_plan(OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX)
    start = np.random.default_rng(0).uniform(-U_MAX, U_MAX, (HORIZON, 1))
    elsewhere = causal_plan(OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX, warm_start=start)
    at_the_answer = causal_plan(
        OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX, warm_start=cold.actions
    )
    assert cold.solver_status == elsewhere.solver_status == "converged"
    assert abs(elsewhere.task_cost - cold.task_cost) <= GAP * abs(cold.task_cost)
    assert at_the_answer.solver_iterations < cold.solver_iterations // 10


def test_a_warm_start_need_not_be_admissible() -> None:
    budget = LinearConstraint(np.ones((1, HORIZON)), -np.inf, 3.0)
    plan = causal_plan(
        OSCILLATOR,
        X0,
        COST,
        DT,
        HORIZON,
        -U_MAX,
        U_MAX,
        steps=0,
        constraints=(budget,),
        warm_start=np.full((HORIZON, 1), 2.0 * U_MAX),
    )
    actions = np.asarray(plan.actions)
    assert np.all(np.abs(actions) <= U_MAX)
    assert float(np.sum(actions)) <= 3.0 + 1e-9


@pytest.mark.parametrize(
    "start",
    [
        np.zeros((HORIZON - 1, 1)),
        np.zeros(HORIZON),
        np.where(np.arange(HORIZON)[:, None] == 3, np.nan, 0.0),
        np.full((HORIZON, 1), np.inf),
    ],
    ids=["short", "flat", "nan", "inf"],
)
def test_a_warm_start_that_is_not_a_finite_plan_is_refused(start: np.ndarray) -> None:
    with pytest.raises(ValueError, match="warm_start"):
        causal_plan(OSCILLATOR, X0, COST, DT, HORIZON, -U_MAX, U_MAX, warm_start=start)


@contextmanager
def _compilations() -> Iterator[list[str]]:
    compiled: list[str] = []

    class Record(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("Compiling "):
                compiled.append(record.getMessage().split(" ")[1])

    handler, logger = Record(), logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles(True):
            yield compiled
    finally:
        logger.removeHandler(handler)


SUPPORT = SupportModel.fit(
    jax.random.normal(jax.random.PRNGKey(0), (200, 2)),
    jax.random.normal(jax.random.PRNGKey(1), (200, 1)),
)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"barrier": BARRIER, "lipschitz": 0.5, "model_error": 0.01, "tolerance": 1.0},
        {
            "barrier": BARRIER,
            "support": SUPPORT,
            "lam_supp": 0.1,
            "constraints": (
                LinearConstraint.rate_limit(HORIZON, [1.0]),
                LinearConstraint(np.ones((1, HORIZON)), -np.inf, 30.0),
            ),
        },
    ],
    ids=["free", "barrier-and-tube", "barrier-support-and-rows"],
)
def test_a_step_compiles_nothing_once_its_programs_exist(arguments: dict[str, Any]) -> None:
    """Every program the first step compiled is reused: a replan costs no compilation.

    The caches are cleared first, so nothing an earlier test compiled can stand in for the first
    step. That step runs every path here -- the barrier binds from ``X0`` -- so the steps after it
    have nothing left to compile; what would compile again is a new shape, dtype or function.
    """
    jax.clear_caches()
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, **arguments)
    plan = controller.step(X0)
    x = rk4_step(OSCILLATOR, 0.0, X0, plan.actions[0], DT)
    with _compilations() as compiled:
        for k in range(1, 4):  # the clock moves too: a new window start is a value, not a program
            plan = controller.step(x, t=k * DT)
            x = rk4_step(OSCILLATOR, k * DT, x, plan.actions[0], DT)
    assert compiled == []


def test_a_budgeted_loop_compiles_nothing_after_its_first_two_steps() -> None:
    """A window inside one period has one budget row and a window across two has two: two
    programs, both built by the first two steps, and every step after reuses one of them."""
    jax.clear_caches()
    budget = PeriodBudget(np.ones(1), 3.0, period=HORIZON)
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, budget=budget)
    x, spent = X0, 0.0
    for k in range(HORIZON + 2):
        if k % HORIZON == 0:
            spent = 0.0
        if k == 2:
            with _compilations() as compiled:
                plan = controller.step(x, t=k * DT, spent=spent)
        else:
            plan = controller.step(x, t=k * DT, spent=spent)
        spent += abs(float(plan.actions[0, 0]))
        x = rk4_step(OSCILLATOR, k * DT, x, plan.actions[0], DT)
    assert compiled == []


# Each scalar field, the fields it needs to be read, and the Python floats it is set to.
SCALARS: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {
    "lam_supp": ({"support": SUPPORT}, (0.1, 0.2, 0.3, 0.4, 0.5)),
    "lam_unc": (
        {"support": SUPPORT, "uncertainty": ConfoundingRobustPenalty(radius=0.5)},
        (0.1, 0.2, 0.3, 0.4, 0.5),
    ),
    "lipschitz": ({"barrier": BARRIER, "model_error": 0.01}, (0.5, 0.6, 0.7, 0.8, 0.9)),
    "model_error": ({"barrier": BARRIER, "lipschitz": 0.5}, (0.01, 0.02, 0.03, 0.04, 0.05)),
    "noise": ({"barrier": BARRIER}, (0.01, 0.02, 0.03, 0.04, 0.05)),
    "noise_persistence": ({"barrier": BARRIER, "noise": 0.01}, (0.1, 0.2, 0.3, 0.4, 0.5)),
    "tolerance": ({"barrier": BARRIER, "lipschitz": 0.5}, (0.5, 0.6, 0.7, 0.8, 0.9)),
}


@pytest.mark.parametrize("name", SCALARS)
def test_a_scalar_set_anew_before_each_step_compiles_nothing_after_the_second(name: str) -> None:
    """A caller may set a scalar field to a new Python float before each step, as
    ``ConformalHorizon`` sets ``lam_unc``. ``equinox.filter_jit`` makes a Python float a constant
    of the program, so each new value compiled the descent again; :meth:`RecedingHorizon.step`
    hands each over as a numpy float64, an input of the program, and only the first two steps
    compile."""
    jax.clear_caches()
    needs, values = SCALARS[name]
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, **needs)
    x, later = X0, []
    for k, value in enumerate(values):
        setattr(controller, name, value)
        with _compilations() as compiled:
            plan = controller.step(x, t=k * DT)
        if k >= 2:
            later += compiled
        x = rk4_step(OSCILLATOR, k * DT, x, plan.actions[0], DT)
    assert later == []


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("barrier", [None, BARRIER], ids=["free", "barrier"])
def test_a_weight_handed_over_as_numpy_plans_the_python_float_s_plan_bit_for_bit(
    barrier: BarrierConstraint | None, x64: bool
) -> None:
    """The weights :meth:`RecedingHorizon.step` hands over as numpy floats give the plan that
    :func:`causal_plan` gives at the same Python floats, to the last bit, in either precision."""
    with enable_x64(x64):
        cost = QuadraticCost(
            Q=np.diag([1.0, 0.0]),
            R=np.array([[0.01]]),
            Qf=np.diag([10.0, 1.0]),
            x_target=np.zeros(2),
        )
        rng = np.random.default_rng(0)
        support = SupportModel.fit(rng.normal(size=(200, 2)), rng.normal(size=(200, 1)))
        common: dict[str, Any] = {
            "support": support,
            "lam_supp": 0.1,
            "uncertainty": ConfoundingRobustPenalty(radius=0.5),
            "lam_unc": 0.3,
            "barrier": barrier,
        }
        start = np.array([1.0, 0.0])
        controller = RecedingHorizon(OSCILLATOR, cost, DT, HORIZON, -U_MAX, U_MAX, **common)
        stepped = controller.step(start)
        direct = causal_plan(OSCILLATOR, start, cost, DT, HORIZON, -U_MAX, U_MAX, **common)
    assert np.asarray(stepped.actions).dtype == (np.float64 if x64 else np.float32)
    np.testing.assert_array_equal(np.asarray(stepped.actions), np.asarray(direct.actions))


@pytest.mark.parametrize("budgeted", [True, False])
@pytest.mark.parametrize("t", [np.nan, np.inf, jnp.asarray(np.nan)])
def test_a_clock_that_is_no_number_is_refused(t: float, budgeted: bool) -> None:
    """A JAX nan rounded to step 0 of the period, so a budgeted step read that step's rows; a
    Python nan failed inside ``round``, and an unbudgeted step planned from it."""
    budget = PeriodBudget(np.ones(1), 3.0, period=HORIZON) if budgeted else None
    controller = RecedingHorizon(OSCILLATOR, COST, DT, HORIZON, -U_MAX, U_MAX, budget=budget)
    with pytest.raises(ValueError, match="clock and must be finite"):
        controller.step(X0, t=t, spent=0.0 if budgeted else None)


class _Onset(eqx.Module):
    """``x' = u + p(t)``, a push rising from 0 to 5 around ``t = 1``."""

    def __call__(self, t: float | Array, x: Array, u: Array) -> Array:
        return u + 2.5 * (1.0 + jnp.tanh((t - 1.0) / 0.05)) * jnp.ones_like(x)


def test_a_window_started_at_t_is_the_tail_of_the_plan_started_at_zero() -> None:
    """Bellman on a plant that moves in time: from the full plan's own state at step ``j``, the
    window over the remaining steps, started at ``t = j * dt``, is the full plan's tail. Read from
    the default ``t = 0`` it plans for the push a second early and is off by 2.7."""
    cost = QuadraticCost(Q=jnp.eye(1), R=jnp.array([[0.01]]), Qf=jnp.eye(1), x_target=jnp.zeros(1))
    steps, j = 12, 5
    full = causal_plan(_Onset(), jnp.zeros(1), cost, DT, steps, -50.0, 50.0)
    window = RecedingHorizon(_Onset(), cost, DT, steps - j, -50.0, 50.0)
    tail = window.step(full.trajectory[j], t=j * DT)
    assert float(jnp.max(jnp.abs(tail.actions - full.actions[j:]))) < 1e-4
    unclocked = RecedingHorizon(_Onset(), cost, DT, steps - j, -50.0, 50.0).step(full.trajectory[j])
    assert float(jnp.max(jnp.abs(unclocked.actions - full.actions[j:]))) > 1.0
