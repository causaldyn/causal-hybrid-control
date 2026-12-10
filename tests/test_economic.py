"""The economic planner against Maxima's closed forms, against two independent solves of random
concave instances, and on a synthetic day of Track R's shape.

``validation/economic_plan.mac`` condenses a period's value into a quadratic in the levers
(STEP 1), solves one zone (STEP 2), two coupled zones (STEP 3) and the same zones under a guardrail
that binds (STEP 4), names the largest eigenvalues the planner refuses by (STEP 5), and evaluates
the gap its certificate reads (STEP 6). Random instances, strictly concave by construction, are
solved twice more: on every face of the box and the rows, where the best feasible stationary point
is the optimum, and by SLSQP. Track R's decision, a day's revenue with its accepted share held
within a point of the status quo's and every factor on [0.6, 2], is planned on 96 periods of 8
zones: against a Lagrangian bisection where the zones and periods do not interact, and against its
optimality conditions where they do.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy import optimize
from scipy.stats import norm

from chc import economic
from chc.control import LinearConstraint
from chc.economic import (
    AffineResponse,
    BilinearValue,
    EconomicPlan,
    OutcomeSum,
    _condense,
    _gap,
    _rows,
    economic_plan,
)
from chc.evaluation import LinearGaussianPlant

LO, HI = 0.6, 2.0  # the box of validation/economic_plan.mac, 3/5 to 2, and of Track R
EXACT = 1e-9  # how near a plan comes to a closed form
# SLSQP's stopping tolerance on the value. At 1e-12 its line search fails on some instances (its
# exit mode 8), with its point already within 1e-10 of the plan's value: below what it resolves.
FTOL = 1e-10

# validation/economic_plan.mac. One zone: riders 10 - 5 u, at the fare 3 (STEP 2).
ONE_ZONE = AffineResponse(np.array([[10.0]]), np.array([[[[-5.0]]]]))
# Two zones: riders (10, 8) + B u, at the fares (3, 2) (STEPs 3, 4 and 6).
TWO_ZONES = AffineResponse(
    np.array([[10.0, 8.0]]), np.array([[-5.0, 1.0], [2.0, -4.0]]).reshape(1, 2, 1, 2)
)
TWO_FARES = BilinearValue(product_weight=np.diag([3.0, 2.0]))
TEN_RIDERS = OutcomeSum(np.ones(2), lower=10.0)
COUPLED, COUPLED_VALUE, COUPLED_TOP = (592 / 431, 690 / 431), 14400 / 431, 7 * math.sqrt(2) - 23
GUARDED, GUARDED_VALUE, GUARDED_PRICE = (113 / 90, 127 / 90), 8929 / 270, 199 / 270


def test_the_condensed_quadratic_is_the_value_on_the_response() -> None:
    """STEP 1 on random weights over two periods, two levers and three outcomes: the quadratic
    is the value period by period, and its Hessian is ``K G + (K G)'``, ``K`` built here."""
    rng = np.random.default_rng(1)
    horizon, levers, outcomes = 2, 2, 3
    value = BilinearValue(
        rng.normal(size=(horizon, outcomes)),
        rng.normal(size=levers),
        rng.normal(size=(horizon, levers, outcomes)),
    )
    response = AffineResponse(
        rng.normal(size=(horizon, outcomes)), rng.normal(size=(horizon, outcomes, horizon, levers))
    )
    quadratic = _condense(value, response)
    for _ in range(5):
        actions = rng.normal(size=(horizon, levers))
        flat = actions.ravel()
        direct = value.total(actions, response.at(actions))
        condensed = (
            quadratic.constant + quadratic.linear @ flat + flat @ quadratic.hessian @ flat / 2
        )
        assert condensed == pytest.approx(direct, rel=1e-12)
    blocks = np.zeros((horizon * levers, horizon * outcomes))
    for k in range(horizon):
        blocks[k * levers : (k + 1) * levers, k * outcomes : (k + 1) * outcomes] = (
            value.product_weight[k]
        )
    product = blocks @ response.matrix.reshape(horizon * outcomes, horizon * levers)
    np.testing.assert_allclose(quadratic.hessian, product + product.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("value", "factor", "worth"),
    [
        (BilinearValue(product_weight=np.array([[3.0]])), 1.0, 15.0),  # STEP 2a
        (BilinearValue(np.array([0.5]), np.array([-1.0]), np.array([[3.0]])), 53 / 60, 4009 / 240),
    ],
)
def test_one_zone_prices_inside_the_box_as_maxima_does(
    value: BilinearValue, factor: float, worth: float
) -> None:
    """STEP 2: the revenue's peak, ``-alpha / (2 beta)``, and with a rider's and the factor's own
    worth, ``-(a beta + b + fare alpha) / (2 fare beta)``, both inside the box."""
    plan = economic_plan(value, ONE_ZONE, LO, HI)
    certificate = plan.certificate
    assert certificate.status == "certified", certificate.reason
    assert plan.actions == pytest.approx(np.array([[factor]]), abs=EXACT)
    assert plan.value == pytest.approx(worth, abs=EXACT)
    assert certificate.max_eigenvalue == pytest.approx(-30.0, abs=EXACT)


def test_two_coupled_zones_reach_maxima_s_stationary_point() -> None:
    """STEP 3: the stationary point inside the box, and the largest eigenvalue,
    ``7 sqrt(2) - 23``."""
    plan = economic_plan(TWO_FARES, TWO_ZONES, LO, HI)
    certificate = plan.certificate
    assert certificate.status == "certified", certificate.reason
    assert plan.actions.ravel() == pytest.approx(COUPLED, abs=EXACT)
    assert plan.value == pytest.approx(COUPLED_VALUE, abs=EXACT)
    assert certificate.max_eigenvalue == pytest.approx(COUPLED_TOP, abs=EXACT)
    assert certificate.gap <= certificate.gap_tolerance
    assert certificate.violation <= certificate.violation_tolerance


def test_a_binding_guardrail_reaches_maxima_s_lagrangian_optimum() -> None:
    """STEP 4: STEP 3's optimum takes 3912/431 riders, under the guardrail's 10, and the plan
    is the Lagrangian's solution, its riders on the guardrail."""
    plan = economic_plan(TWO_FARES, TWO_ZONES, LO, HI, outcome_sums=[TEN_RIDERS])
    certificate = plan.certificate
    assert certificate.status == "certified", certificate.reason
    assert plan.actions.ravel() == pytest.approx(GUARDED, abs=EXACT)
    assert plan.value == pytest.approx(GUARDED_VALUE, abs=EXACT)
    assert plan.outcomes.sum() == pytest.approx(10.0, abs=EXACT)
    assert certificate.gap <= certificate.gap_tolerance


@pytest.mark.parametrize(
    ("value", "response", "top"),
    [
        # STEP 5a: riders 2 + 3 u at the fare 3, a revenue convex in the price
        (
            BilinearValue(product_weight=np.array([[3.0]])),
            AffineResponse(np.array([[2.0]]), np.array([[[[3.0]]]])),
            18.0,
        ),
        # STEP 5b: each zone's own curvature is -2, but the cross effects outweigh it
        (
            BilinearValue(product_weight=np.eye(2)),
            AffineResponse(
                np.array([[10.0, 10.0]]), np.array([[-1.0, 4.0], [4.0, -1.0]]).reshape(1, 2, 1, 2)
            ),
            6.0,
        ),
    ],
)
def test_maxima_s_non_concave_values_are_refused(
    value: BilinearValue, response: AffineResponse, top: float
) -> None:
    plan = economic_plan(value, response, LO, HI)
    certificate = plan.certificate
    assert certificate.status == "refused"
    assert plan.actions is None
    assert plan.value is None
    assert certificate.max_eigenvalue == pytest.approx(top, abs=EXACT)
    assert f"{top:.6g}" in certificate.reason
    assert certificate.gap == math.inf


def test_the_gap_reads_step_6() -> None:
    """STEP 6 on STEP 4's problem: zero at the optimum with its multiplier, and Maxima's bounds
    on ``V* - V(u)`` at two plans off it, at the multipliers Maxima reads them at."""
    quadratic = _condense(TWO_FARES, TWO_ZONES)
    rows = _rows(TWO_ZONES, [TEN_RIDERS], [])
    lo, hi = np.full(2, LO), np.full(2, HI)

    def gap(at: tuple[float, float], price: float) -> float:
        # the guardrail is a lower side: written for -V, its multiplier is -lambda
        return _gap(quadratic, rows, np.array(at), lo, hi, np.array([-price]), 0.0)

    def short(at: tuple[float, float]) -> float:
        return GUARDED_VALUE - TWO_FARES.total(np.array([at]), TWO_ZONES.at(np.array([at])))

    assert gap(GUARDED, GUARDED_PRICE) == pytest.approx(0.0, abs=EXACT)
    off = (1.0, 5 / 3)
    assert short(off) == pytest.approx(529 / 270, abs=EXACT)
    for price, bound in zip(
        (0.0, 0.5, GUARDED_PRICE, 2.0), (701 / 45, 1411 / 90, 21229 / 1350, 719 / 45), strict=True
    ):
        assert gap(off, price) == pytest.approx(bound, abs=EXACT)
    assert short((1.0, 1.0)) == pytest.approx(829 / 270, abs=EXACT)
    assert gap((1.0, 1.0), GUARDED_PRICE) == pytest.approx(1492 / 135, abs=EXACT)


@dataclass(frozen=True)
class _Instance:
    """A random value strictly concave in the levers, and its rows, with the quadratic and the
    rows over the flattened levers built here rather than by the library."""

    value: BilinearValue
    response: AffineResponse
    lo: np.ndarray
    hi: np.ndarray
    sums: tuple[OutcomeSum, ...]
    constraints: tuple[LinearConstraint, ...]
    constant: float
    linear: np.ndarray
    hessian: np.ndarray
    rows: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def worth(self, levers: np.ndarray) -> float:
        return float(self.constant + self.linear @ levers + levers @ self.hessian @ levers / 2)

    def plan(self) -> EconomicPlan:
        shape = self.response.matrix.shape[2:]
        return economic_plan(
            self.value,
            self.response,
            self.lo.reshape(shape),
            self.hi.reshape(shape),
            outcome_sums=self.sums,
            constraints=self.constraints,
        )


def _instance(
    rng: np.random.Generator, horizon: int, levers: int, extra: int, count: int, fix: bool
) -> _Instance:
    """``K G = W - S``, ``S`` positive definite and ``W`` skew, so the Hessian is ``-2 S``. Each
    lever is priced on its own outcome; ``extra`` outcomes more enter the value and the rows but
    not the Hessian. ``count`` rows, each an outcome sum or a lever row and each a side, a band or
    an equality about one point of the box, so that some plan meets them all."""
    outcomes, size = levers + extra, horizon * levers
    fares = rng.uniform(0.5, 3.0, (horizon, levers))
    own = (np.arange(horizon)[:, None] * outcomes + np.arange(levers)).ravel()
    blocks = np.zeros((size, horizon * outcomes))
    blocks[np.arange(size), own] = fares.ravel()
    root, skew = rng.normal(size=(size, size)), rng.normal(size=(size, size))
    product = skew - skew.T - root @ root.T / size - 0.2 * np.eye(size)
    matrix = rng.normal(size=(horizon * outcomes, size))
    matrix[own] = product / fares.ravel()[:, None]
    offset = rng.normal(2.0, 1.0, horizon * outcomes)
    a, b = rng.normal(size=horizon * outcomes), rng.normal(size=size)
    weights = np.zeros((horizon, levers, outcomes))
    weights[:, np.arange(levers), np.arange(levers)] = fares
    lo = rng.uniform(-1.0, 0.5, size)
    hi = lo + rng.uniform(0.5, 2.0, size)
    if fix:
        held = rng.integers(size)
        hi[held] = lo[held]
    anchor = rng.uniform(lo, hi)
    sums, constraints, summed, lever_rows = [], [], [], []
    for _ in range(count):
        on_outcomes = bool(rng.integers(2))
        weight = rng.normal(size=horizon * outcomes)
        row = weight @ matrix if on_outcomes else rng.normal(size=size)
        shift = float(weight @ offset) if on_outcomes else 0.0
        level, room = row @ anchor + shift, rng.uniform(0.0, 0.4) * np.abs(row) @ (hi - lo)
        lower, upper = [
            (level - room, math.inf),
            (-math.inf, level + room),
            (level - room, level + rng.uniform(0.0, 0.4) * room),
            (level, level),
        ][rng.integers(4)]
        if on_outcomes:
            sums.append(OutcomeSum(weight.reshape(horizon, outcomes), lower, upper))
            summed.append((row, lower - shift, upper - shift))
        else:
            constraints.append(LinearConstraint(row[None, :], lower, upper))
            lever_rows.append((row, lower, upper))
    stacked = summed + lever_rows
    return _Instance(
        value=BilinearValue(a.reshape(horizon, outcomes), b.reshape(horizon, levers), weights),
        response=AffineResponse(
            offset.reshape(horizon, outcomes), matrix.reshape(horizon, outcomes, horizon, levers)
        ),
        lo=lo,
        hi=hi,
        sums=tuple(sums),
        constraints=tuple(constraints),
        constant=float(a @ offset),
        linear=matrix.T @ a + b + blocks @ offset,
        hessian=product + product.T,
        rows=np.array([r for r, _, _ in stacked]).reshape(len(stacked), size),
        lower=np.array([low for _, low, _ in stacked]),
        upper=np.array([up for _, _, up in stacked]),
    )


def _enumerated(instance: _Instance) -> float:
    """The best value over the box and the rows: on each face, each lever at a bound or free and
    each row at a side or off, the stationary point of the strictly concave value on the face's
    affine hull, and the best of those that are feasible. The optimum is one of them. Where the
    held rows depend on one another, as equalities do on a face with fewer free levers than rows,
    least squares finds the point, which strict concavity makes unique; where they contradict one
    another, the face is empty."""
    lo, hi, rows = instance.lo, instance.hi, instance.rows
    reach = np.abs(rows) @ (hi - lo)
    lever_states = [(0,) if lo[j] == hi[j] else (0, 1, 2) for j in range(lo.size)]
    row_states = [
        (instance.upper[r],)
        if instance.lower[r] == instance.upper[r]
        else (
            None,
            *(side for side in (instance.lower[r], instance.upper[r]) if math.isfinite(side)),
        )
        for r in range(rows.shape[0])
    ]
    best = -math.inf
    for state in itertools.product(*lever_states):
        free = np.array(state) == 2
        at = np.where(np.array(state) == 1, hi, lo)
        for sides in itertools.product(*row_states):
            held = [r for r, side in enumerate(sides) if side is not None]
            bound = np.array([sides[r] for r in held])
            face = rows[held]
            n, k = int(free.sum()), len(held)
            kkt = np.block(
                [
                    [instance.hessian[np.ix_(free, free)], -face[:, free].T],
                    [face[:, free], np.zeros((k, k))],
                ]
            )
            right = np.concatenate(
                [
                    -instance.linear[free] - instance.hessian[np.ix_(free, ~free)] @ at[~free],
                    bound - face[:, ~free] @ at[~free],
                ]
            )
            solution = np.linalg.lstsq(kkt, right)[0] if n + k else np.zeros(0)
            if np.linalg.norm(kkt @ solution - right) > EXACT * (1.0 + np.linalg.norm(right)):
                continue
            x = at.copy()
            x[free] = solution[:n]
            level = rows @ x
            if (
                np.all(x >= lo - EXACT * (hi - lo))
                and np.all(x <= hi + EXACT * (hi - lo))
                and np.all(level >= instance.lower - EXACT * reach)
                and np.all(level <= instance.upper + EXACT * reach)
            ):
                best = max(best, instance.worth(x))
    return best


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
@example(seed=1099)  # one lever, three sides: from off the central path the steps cycled
def test_random_concave_plans_match_the_enumerated_optimum(seed: int) -> None:
    """The plan's value is the optimum's within the gap's tolerance, and the gap bounds the
    plan's shortfall from it; so does the gap of any point of the box, at any multipliers whose
    signs match their rows' sides."""
    rng = np.random.default_rng(seed)
    horizon, levers = [(1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (4, 1)][rng.integers(6)]
    instance = _instance(
        rng,
        horizon,
        levers,
        extra=int(rng.integers(2)),
        count=int(rng.integers(3)),
        fix=horizon * levers > 1 and bool(rng.integers(2)),
    )
    plan = instance.plan()
    certificate = plan.certificate
    best = _enumerated(instance)
    rounding = 1e-3 * certificate.gap_tolerance
    assert certificate.status == "certified", certificate.reason
    assert certificate.max_eigenvalue < 0.0
    assert plan.value == pytest.approx(best, abs=certificate.gap_tolerance)
    assert best - plan.value <= certificate.gap + rounding
    quadratic = _condense(instance.value, instance.response)
    rows = _rows(instance.response, instance.sums, instance.constraints)
    for _ in range(5):
        x = rng.uniform(instance.lo, instance.hi)
        sizes = np.abs(rng.normal(size=instance.rows.shape[0])) * np.linalg.norm(instance.linear)
        sizes /= np.linalg.norm(instance.rows, axis=1)
        signs = np.where(
            np.isfinite(instance.lower) & np.isfinite(instance.upper),
            rng.choice([-1.0, 1.0], size=sizes.size),
            np.where(np.isfinite(instance.upper), 1.0, -1.0),
        )
        bound = _gap(quadratic, rows, x, instance.lo, instance.hi, signs * sizes, 0.0)
        assert best - instance.worth(x) <= bound + rounding


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
@example(seed=168)  # a lever within an ulp of its top: 1 - z was zero, and the barrier divided
def test_random_concave_plans_match_slsqp(seed: int) -> None:
    """Twelve levers over four periods and three rows: the plan's value and SLSQP's agree within
    the gap's tolerance and SLSQP's own."""
    instance = _instance(np.random.default_rng(seed), 4, 3, extra=1, count=3, fix=False)
    plan = instance.plan()
    # SciPy warns where one of its constraints mixes equalities and inequalities
    equal = instance.lower == instance.upper
    rows = [
        optimize.LinearConstraint(instance.rows[kind], instance.lower[kind], instance.upper[kind])
        for kind in (equal, ~equal)
        if kind.any()
    ]
    solved = optimize.minimize(
        lambda x: -instance.worth(x),
        (instance.lo + instance.hi) / 2,
        jac=lambda x: -(instance.linear + instance.hessian @ x),
        method="SLSQP",
        bounds=optimize.Bounds(instance.lo, instance.hi),
        constraints=rows,
        options={"ftol": FTOL, "maxiter": 1000},
    )
    assert solved.success, solved.message
    assert plan.certificate.status == "certified", plan.certificate.reason
    assert abs(plan.value + solved.fun) <= plan.certificate.gap_tolerance + FTOL


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_random_values_curved_up_somewhere_are_refused(seed: int) -> None:
    """``K G`` symmetric with a positive eigenvalue: the Hessian is twice it, and the plan is
    refused by twice that eigenvalue."""
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 6))
    basis = np.linalg.qr(rng.normal(size=(size, size)))[0]
    spectrum = rng.uniform(-3.0, 3.0, size)
    spectrum[0] = rng.uniform(0.5, 3.0)
    fares = rng.uniform(0.5, 3.0, size)
    product = basis @ np.diag(spectrum) @ basis.T
    response = AffineResponse(
        rng.normal(size=(1, size)), (product / fares[:, None]).reshape(1, size, 1, size)
    )
    plan = economic_plan(BilinearValue(product_weight=np.diag(fares)), response, LO, HI)
    assert plan.certificate.status == "refused"
    assert plan.actions is None
    assert plan.certificate.max_eigenvalue == pytest.approx(2 * spectrum.max(), rel=EXACT)


def test_a_lever_the_box_fixes_does_not_count_against_concavity() -> None:
    """A second zone whose revenue is convex in its price, STEP 5a's: refused while its price
    moves, planned once the box holds it at 1, the first zone's price where STEP 2a puts it."""
    response = AffineResponse(np.array([[10.0, 2.0]]), np.diag([-5.0, 3.0]).reshape(1, 2, 1, 2))
    value = BilinearValue(product_weight=np.diag([3.0, 3.0]))
    assert economic_plan(value, response, LO, HI).certificate.status == "refused"
    plan = economic_plan(value, response, [LO, 1.0], [HI, 1.0])
    assert plan.certificate.status == "certified", plan.certificate.reason
    assert plan.certificate.max_eigenvalue == pytest.approx(-30.0, abs=EXACT)
    assert plan.actions == pytest.approx(np.array([[1.0, 1.0]]), abs=EXACT)
    assert plan.value == pytest.approx(30.0, abs=EXACT)


def test_a_solve_stopped_short_is_uncertified_and_its_gap_still_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two interior-point steps and no polish on STEP 4's problem: the certificate says the plan
    is not certified, and its gap still bounds the plan's shortfall from Maxima's optimum."""
    monkeypatch.setattr(economic, "_STEPS", 2)
    monkeypatch.setattr(economic, "_polish", lambda program, point: None)
    plan = economic_plan(TWO_FARES, TWO_ZONES, LO, HI, outcome_sums=[TEN_RIDERS])
    certificate = plan.certificate
    assert certificate.status == "uncertified"
    assert certificate.reason
    assert GUARDED_VALUE - plan.value <= certificate.gap


def test_from_plant_is_the_plant_s_mean_path() -> None:
    rng = np.random.default_rng(3)
    plant = LinearGaussianPlant(
        a=0.4 * rng.normal(size=(3, 3)),
        b=rng.normal(size=(3, 2)),
        offset=rng.normal(size=3),
        noise=np.eye(3),
    )
    start, actions = rng.normal(size=3), rng.normal(size=(5, 2))
    response = AffineResponse.from_plant(plant, start, 5, [2, 0])
    state, path = start, []
    for lever in actions:
        state = plant.a @ state + plant.b @ lever + plant.offset
        path.append(state[[2, 0]])
    np.testing.assert_allclose(response.at(actions), np.array(path), rtol=1e-12, atol=1e-12)


PLANT = LinearGaussianPlant(a=np.eye(2), b=np.ones((2, 1)), offset=np.zeros(2), noise=np.eye(2))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: AffineResponse(np.zeros(3), np.zeros((3, 1, 3, 1))), "offset must be"),
        (lambda: AffineResponse(np.zeros((2, 1)), np.zeros((2, 1, 3, 1))), "matrix must be"),
        (lambda: AffineResponse(np.array([[np.nan]]), np.zeros((1, 1, 1, 1))), "not finite"),
        (lambda: AffineResponse.from_plant(PLANT, np.zeros(3), 2, [0]), "start"),
        (lambda: AffineResponse.from_plant(PLANT, np.zeros(2), 0, [0]), "horizon"),
        (lambda: AffineResponse.from_plant(PLANT, np.zeros(2), 2, [2]), "outcomes"),
        (lambda: BilinearValue(), "needs a weight"),
        (lambda: BilinearValue(product_weight=np.ones(2)), "dimensions"),
        (lambda: OutcomeSum(np.zeros(2), lower=1.0), "not all zero"),
        (lambda: OutcomeSum(np.ones(2), lower=math.nan), "NaN"),
        (lambda: OutcomeSum(np.ones(2), lower=2.0, upper=1.0), "above its upper"),
        (lambda: OutcomeSum(np.ones(2)), "finite lower or upper"),
        (lambda: economic_plan(TWO_FARES, TWO_ZONES, HI, LO), "u_lo"),
        (lambda: economic_plan(TWO_FARES, TWO_ZONES, 1.0, 1.0), "fixes every lever"),
        (lambda: economic_plan(TWO_FARES, TWO_ZONES, -math.inf, HI), "not finite"),
        (lambda: economic_plan(TWO_FARES, TWO_ZONES, np.zeros(3), HI), "u_lo has shape"),
        (
            lambda: economic_plan(BilinearValue(product_weight=np.eye(3)), TWO_ZONES, LO, HI),
            "product_weight",
        ),
        (
            lambda: economic_plan(
                TWO_FARES, TWO_ZONES, LO, HI, outcome_sums=[OutcomeSum(np.ones(2), lower=100.0)]
            ),
            "no plan in the box",
        ),
        (
            lambda: economic_plan(
                TWO_FARES, TWO_ZONES, LO, HI, constraints=[LinearConstraint(np.ones((1, 3)), 0, 1)]
            ),
            "columns",
        ),
    ],
)
def test_invalid_inputs_raise(build, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build()


PERIODS, ZONES = 96, 8  # Track R's day: 15-minute periods, origin zones
SPREAD = 0.4  # the log-sd of the multiple of the list fare a rider pays at most
BAND = 0.01  # the accepted share's room either side of the status quo's


def _track_r_day(coupled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineResponse]:
    """A synthetic day of Track R's shape: the requests, the list fare a request and the status
    quo's riders, each ``(96, 8)``, and the riders affine in the factors. A rider takes a factor up
    to a lognormal multiple whose median is the zone's, the bench's law, linearised at the status
    quo's surge factors. Coupled, a rider priced out of the period's other zones rides here, and one
    refused returns in the next period."""
    rng = np.random.default_rng(20261209)
    hours = np.arange(PERIODS) / 4
    profile = 0.3 + np.exp(-(((hours - 8.5) / 1.5) ** 2)) + 0.8 * np.exp(-(((hours - 18) / 2) ** 2))
    requests = 1.0 + rng.poisson(12.0 * np.outer(profile, rng.uniform(0.6, 1.4, ZONES)))
    fares = rng.uniform(600.0, 900.0, (PERIODS, ZONES))
    status_quo = np.clip(1.0 + (rng.gamma(2.0, 0.5, (PERIODS, ZONES)) - 1.0) / 2.0, 1.0, 2.0)
    score = (np.log(status_quo) - np.log(rng.uniform(0.82, 1.2, ZONES))) / SPREAD
    riders = requests * norm.sf(score)
    own = -requests * norm.pdf(score) / (SPREAD * status_quo)
    period, zone = np.meshgrid(np.arange(PERIODS), np.arange(ZONES), indexing="ij")
    matrix = np.zeros((PERIODS, ZONES, PERIODS, ZONES))
    matrix[period, zone, period, zone] = own
    if coupled:
        matrix[period, zone, period, :] -= 0.1 * own[..., None] * (1 - np.eye(ZONES)) / (ZONES - 1)
        matrix[period[1:], zone[1:], period[:-1], zone[:-1]] = -0.2 * own[:-1]
    offset = riders - np.einsum("kijl,jl->ki", matrix, status_quo)
    return requests, fares, riders, AffineResponse(offset, matrix)


def _track_r_decision(
    requests: np.ndarray, fares: np.ndarray, riders: np.ndarray, response: AffineResponse
) -> tuple[EconomicPlan, float]:
    """Track R's decision: the factor times the list fare times the riders, summed over the day,
    with the day's accepted share within a point of the status quo's and every factor on
    [0.6, 2]."""
    share = riders.sum() / requests.sum()
    band = OutcomeSum(
        np.ones(ZONES),
        lower=(share - BAND) * requests.sum(),
        upper=(share + BAND) * requests.sum(),
    )
    value = BilinearValue(product_weight=fares[:, :, None] * np.eye(ZONES))
    return economic_plan(value, response, LO, HI, outcome_sums=[band]), share


def test_track_r_s_decision_matches_a_lagrangian_bisection() -> None:
    """Zones and periods apart, the band's multiplier ``mu`` sets each factor apart, the revenue
    peak ``-c / (2 g)`` raised by ``mu / (2 f)`` and held to the box, and bisection on ``mu``
    finds where the riders fill the band: the optimum, to the plan's gap tolerance."""
    requests, fares, riders, response = _track_r_day(coupled=False)
    plan, share = _track_r_decision(requests, fares, riders, response)
    certificate = plan.certificate
    assert certificate.status == "certified", certificate.reason
    period, zone = np.meshgrid(np.arange(PERIODS), np.arange(ZONES), indexing="ij")
    own, intercept = response.matrix[period, zone, period, zone], response.offset
    peak, ceiling = -intercept / (2 * own), (share + BAND) * requests.sum()

    def factors(price: float) -> np.ndarray:
        return np.clip(peak + price / (2 * fares), LO, HI)

    def excess(price: float) -> float:
        return float(np.sum(intercept + own * factors(price))) - ceiling

    assert excess(0.0) > 0.0  # at the peaks the band's top binds
    price = optimize.brentq(excess, 0.0, float(np.max(2 * fares * (HI - peak))) + 1.0)
    best = factors(price)
    worth = float(np.sum(fares * best * (intercept + own * best)))
    assert plan.value == pytest.approx(worth, abs=certificate.gap_tolerance)
    assert worth - plan.value <= certificate.gap + 1e-3 * certificate.gap_tolerance
    # The Lagrangian at mu curves down by 2 f |g| at least: factors within the gap's tolerance of
    # the best value are within this of its factors.
    near = math.sqrt(2 * certificate.gap_tolerance / float(np.min(-2 * fares * own)))
    assert np.max(np.abs(plan.actions - best)) <= near
    assert plan.outcomes.sum() == pytest.approx(ceiling, rel=EXACT)
    assert np.any((plan.actions > LO) & (plan.actions < HI))


def test_track_r_s_coupled_decision_meets_its_optimality_conditions() -> None:
    """Zones and periods coupled: the value's slope, by the product rule
    ``f_jl y_jl + sum_kz f_kz u_kz G[k, z, j, l]``, is a multiple of the riders' at the factors
    inside the box, points out of the box at those on its faces, and the multiple is the band's
    top's, which binds. With the value concave, that is the optimum."""
    requests, fares, riders, response = _track_r_day(coupled=True)
    plan, share = _track_r_decision(requests, fares, riders, response)
    certificate = plan.certificate
    assert certificate.status == "certified", certificate.reason
    assert certificate.max_eigenvalue < 0.0
    assert plan.outcomes.sum() == pytest.approx((share + BAND) * requests.sum(), rel=EXACT)
    slope = fares * plan.outcomes + np.einsum("kz,kzjl->jl", fares * plan.actions, response.matrix)
    row = response.matrix.sum(axis=(0, 1))
    floor, top = plan.actions <= LO + 1e-7, plan.actions >= HI - 1e-7
    inside = ~(floor | top)
    price = float(slope[inside] @ row[inside] / (row[inside] @ row[inside]))
    rest, scale = slope - price * row, EXACT * float(np.max(np.abs(slope)))
    assert price > 0.0
    assert np.max(np.abs(rest[inside])) <= scale
    assert np.all(rest[floor] <= scale)
    assert np.all(rest[top] >= -scale)
