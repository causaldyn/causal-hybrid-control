"""Plans that maximise an economic value of the levers and the outcomes they move, under
guardrails on a horizon's sums. *Experimental.*

The set-point planners, :func:`chc.plan.causal_plan` and :func:`chc.decision.prescribe`, minimise
:class:`chc.cost.QuadraticCost`, ``(x - x*)'Q(x - x*)/2 + u'Ru/2``. A business often states its
decision otherwise. Revenue is a price times the riders it keeps. A margin is a value per unit sold
less a cost per unit of a lever. A guardrail bounds a sum of outcomes over the whole horizon, such
as a day's accepted share of requests. None of these is a set point. A target set far above reach
does not state them either: on a channel affine in a price, the tracking plan rests on the faces of
the box, where revenue peaks inside it.

Here a period's value is ``a_k'y_k + b_k'u_k + u_k'C_k y_k`` (:class:`BilinearValue`): what each
outcome is worth, what each lever is worth or costs, and what a lever times an outcome is worth,
a price times its own riders. The outcomes are affine in the levers over the horizon,
``y = y0 + G u`` (:class:`AffineResponse`), as a fitted linear channel makes them. The value is
then a quadratic in the levers. A guardrail is a weighted sum of the outcomes over the horizon,
at least or at most a bound (:class:`OutcomeSum`), and :class:`chc.control.LinearConstraint` adds
rows on the levers themselves.

:func:`economic_plan` maximises the value within the box and the rows. It plans only a value that
is concave in the levers, and says so in :class:`EconomicCertificate`: the largest eigenvalue of
the value's Hessian, which must not be positive, and a duality gap that bounds how far the plan's
value may be below the best plan's. Where the largest eigenvalue is positive, the plan is refused,
and the refusal names it.

Scope: one plan over a horizon, made before the horizon starts, on the response as given. The
value is linear in the outcomes given the levers, so on a response whose noise has mean zero the
value of the mean outcomes is the mean value. What the response gets wrong about the plant, its
fit's error among it, is not in the certificate, which compares plans on the response.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.linalg import lstsq as _lstsq
from scipy.optimize import linprog

from chc.control import LinearConstraint
from chc.evaluation import LinearGaussianPlant

__all__ = [
    "AffineResponse",
    "BilinearValue",
    "EconomicCertificate",
    "EconomicPlan",
    "EconomicStatus",
    "OutcomeSum",
    "economic_plan",
]

_RELATIVE = 1e-9  # the gap's and the violation's tolerance, each a share of its own scale
_CONCAVITY_ROUNDING = 16  # the concavity tolerance in units of n eps times the Hessian's terms
_STEPS = 100  # predictor-corrector iterations at most
_SETTLED = 1e-12  # the interior point's residuals, in its scaled units, at which it stops
_CENTRED = 1e-14  # and its mean complementarity
_FRACTION = 0.995  # of the way to the nearest bound, the most an interior step goes
_POLISH = 1e-9  # what the active-set polish counts as zero, in the scaled units

EconomicStatus = Literal["certified", "uncertified", "refused"]
"""What :class:`EconomicCertificate` says of a plan. ``certified``: the value is concave in the
levers within its tolerance, and the gap and the plan's violation of its rows are within theirs.
``uncertified``: the value is concave, but the gap or the violation is above its tolerance; the
gap still bounds how far the plan is from the best. ``refused``: the value's largest eigenvalue is
above its tolerance, and there is no plan."""


def _frozen(values: NDArray[np.float64]) -> NDArray[np.float64]:
    values.setflags(write=False)
    return values


def _finite(values: NDArray[np.float64], name: str) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} has an entry that is not finite")


@dataclass(frozen=True)
class AffineResponse:
    """The outcomes over a horizon, affine in the levers: ``y = offset + matrix u``.

    ``offset`` is ``(H, p)``: each period's ``p`` outcomes with every lever at zero. ``matrix`` is
    ``(H, p, H, m)``: ``matrix[k, i, j, l]`` is how far outcome ``i`` in period ``k`` moves per unit
    of lever ``l`` in period ``j``. A static fitted channel fills the blocks ``matrix[k, :, k, :]``.
    A channel whose levers move a state that carries into later periods also fills the blocks
    below them, as :meth:`from_plant` does.

    Raises:
        ValueError: on an ``offset`` that is not ``(H, p)``, a ``matrix`` that is not
            ``(H, p, H, m)`` for the same ``H`` and ``p``, or an entry that is not finite.
    """

    offset: NDArray[np.float64]
    matrix: NDArray[np.float64]

    def __post_init__(self) -> None:
        offset = np.array(self.offset, dtype=np.float64)
        matrix = np.array(self.matrix, dtype=np.float64)
        if offset.ndim != 2 or 0 in offset.shape:
            raise ValueError(
                f"offset must be (H, p), a row of outcomes a period, got {offset.shape}"
            )
        horizon, outcomes = offset.shape
        if matrix.ndim != 4 or matrix.shape[:3] != (horizon, outcomes, horizon) or not matrix.size:
            raise ValueError(
                f"matrix must be (H, p, H, m) = ({horizon}, {outcomes}, {horizon}, m), "
                f"got {matrix.shape}"
            )
        _finite(offset, "offset")
        _finite(matrix, "matrix")
        object.__setattr__(self, "offset", _frozen(offset))
        object.__setattr__(self, "matrix", _frozen(matrix))

    def at(self, actions: ArrayLike) -> NDArray[np.float64]:
        """``(H, p)``: the outcomes at ``actions``, ``(H, m)``.

        Raises:
            ValueError: on ``actions`` of another shape or with an entry that is not finite.
        """
        levers = np.asarray(actions, dtype=np.float64)
        if levers.shape != self.matrix.shape[2:]:
            raise ValueError(
                f"actions are {levers.shape}, the response's levers {self.matrix.shape[2:]}"
            )
        _finite(levers, "actions")
        return self.offset + np.einsum("kijl,jl->ki", self.matrix, levers)

    @classmethod
    def from_plant(
        cls,
        plant: LinearGaussianPlant,
        start: ArrayLike,
        horizon: int,
        outcomes: Sequence[int],
    ) -> AffineResponse:
        """The mean path of ``plant``, ``x' = a x + b u + offset + w``, from the state ``start``
        over ``horizon`` periods, read at the states ``outcomes``.

        Period ``k``'s outcomes are the states ``outcomes`` of ``x_{k+1}``, the state its levers
        lead to, so ``matrix[k, :, j, :]`` is the rows ``outcomes`` of ``a^(k-j) b`` for ``j <= k``
        and zero after. The mean path is exactly affine in the levers, and the noise ``w`` does not
        enter it.

        Raises:
            ValueError: on a ``start`` that is not one finite number per state, a ``horizon``
                below 1, or ``outcomes`` that are not one or more indices of the states.
        """
        state = np.asarray(start, dtype=np.float64)
        if state.shape != (plant.states,):
            raise ValueError(f"start is {state.shape}, the plant has {plant.states} states")
        _finite(state, "start")
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")
        rows = np.asarray(outcomes)
        if (
            rows.ndim != 1
            or not rows.size
            or not np.issubdtype(rows.dtype, np.integer)
            or rows.min() < 0
            or rows.max() >= plant.states
        ):
            raise ValueError(
                f"outcomes must be indices of the {plant.states} states, got {outcomes}"
            )
        offset = np.empty((horizon, rows.size))
        for period in range(horizon):
            state = plant.a @ state + plant.offset
            offset[period] = state[rows]
        matrix = np.zeros((horizon, rows.size, horizon, plant.actions))
        reach = plant.b
        for lag in range(horizon):
            for period in range(horizon - lag):
                matrix[period + lag, :, period, :] = reach[rows]
            reach = plant.a @ reach
        return cls(offset, matrix)


def _weight(given: ArrayLike | None, name: str, dimensions: int) -> NDArray[np.float64] | None:
    """``given`` as a frozen float64 array of ``dimensions`` or one more, or None."""
    if given is None:
        return None
    weight = np.array(given, dtype=np.float64)
    if weight.ndim not in (dimensions, dimensions + 1):
        raise ValueError(
            f"{name} has {weight.ndim} dimensions; it takes {dimensions} for every period or "
            f"{dimensions + 1} for each"
        )
    _finite(weight, name)
    return _frozen(weight)


def _per_period(
    weight: NDArray[np.float64] | None, shape: tuple[int, ...], name: str
) -> NDArray[np.float64]:
    """``weight`` read over the horizon, ``shape``: zero where it is None, and the same in every
    period where it has one dimension fewer."""
    if weight is None:
        return np.zeros(shape)
    if weight.shape == shape[1:]:
        return np.broadcast_to(weight, shape)
    if weight.shape == shape:
        return weight
    raise ValueError(f"{name} is {weight.shape}; the response needs {shape[1:]} or {shape}")


@dataclass(frozen=True)
class BilinearValue:
    """A period's value, ``a_k'y_k + b_k'u_k + u_k'C_k y_k``, summed over the horizon.

    * ``outcome_weight``, ``a``: what a unit of each outcome is worth, ``(p,)`` in every period or
      ``(H, p)`` for each;
    * ``lever_weight``, ``b``: what a unit of each lever is worth, negative where it costs,
      ``(m,)`` or ``(H, m)``;
    * ``product_weight``, ``C``: what a unit of a lever times a unit of an outcome is worth,
      ``(m, p)`` or ``(H, m, p)``. Revenue from a price lever ``l`` on its own riders ``i`` at a
      list fare ``f`` is ``C[l, i] = f``. With one price and one rider count a zone, in the same
      order, ``C`` holds the fares on its diagonal.

    A weight left out is zero. On a response the value is a quadratic in the levers, and
    :func:`economic_plan` plans it where that is concave.

    Raises:
        ValueError: where no weight is given, or on a weight of another number of dimensions or
            with an entry that is not finite.
    """

    outcome_weight: NDArray[np.float64] | None = None
    lever_weight: NDArray[np.float64] | None = None
    product_weight: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if (
            self.outcome_weight is None
            and self.lever_weight is None
            and self.product_weight is None
        ):
            raise ValueError("a value needs a weight: on an outcome, a lever or their product")
        for name, dimensions in (("outcome_weight", 1), ("lever_weight", 1), ("product_weight", 2)):
            object.__setattr__(self, name, _weight(getattr(self, name), name, dimensions))

    def weights(
        self, horizon: int, levers: int, outcomes: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``a (H, p)``, ``b (H, m)`` and ``C (H, m, p)`` over a horizon of ``horizon`` periods.

        Raises:
            ValueError: on a weight whose shape is neither its period's nor the horizon's.
        """
        return (
            _per_period(self.outcome_weight, (horizon, outcomes), "outcome_weight"),
            _per_period(self.lever_weight, (horizon, levers), "lever_weight"),
            _per_period(self.product_weight, (horizon, levers, outcomes), "product_weight"),
        )

    def total(self, actions: ArrayLike, outcomes: ArrayLike) -> float:
        """The value over the horizon of ``actions``, ``(H, m)``, and ``outcomes``, ``(H, p)``.

        Raises:
            ValueError: on arrays that are not two-dimensional over one horizon, or a weight of
                another shape.
        """
        levers = np.asarray(actions, dtype=np.float64)
        reached = np.asarray(outcomes, dtype=np.float64)
        if levers.ndim != 2 or reached.ndim != 2 or levers.shape[0] != reached.shape[0]:
            raise ValueError(
                f"actions {levers.shape} and outcomes {reached.shape} need (H, m), (H, p)"
            )
        a, b, c = self.weights(levers.shape[0], levers.shape[1], reached.shape[1])
        return float(
            np.sum(a * reached) + np.sum(b * levers) + np.einsum("kl,kli,ki->", levers, c, reached)
        )


@dataclass(frozen=True)
class OutcomeSum:
    """``lower <= sum_k weight_k'y_k <= upper``: a weighted sum of the outcomes over the horizon.

    ``weight`` is ``(p,)`` in every period or ``(H, p)`` for each, and an absent side is ``-inf``
    or ``inf``. A day's accepted share of requests at least the status quo's ``s0`` less a point
    is ``weight`` one on the accepted riders and ``lower`` ``(s0 - 0.01)`` times the day's
    requests. Where the requests are outcomes too, ``weight`` is ``-(s0 - 0.01)`` on them and
    ``lower`` zero.

    Raises:
        ValueError: on a weight of another number of dimensions, with an entry that is not
            finite, or all zero; a NaN bound, ``lower > upper``, or no finite side.
    """

    weight: NDArray[np.float64]
    lower: float = -math.inf
    upper: float = math.inf

    def __post_init__(self) -> None:
        weight = _weight(self.weight, "weight", 1)
        if weight is None or not np.any(weight):
            raise ValueError("an outcome sum needs a weight that is not all zero")
        lower, upper = float(self.lower), float(self.upper)
        if math.isnan(lower) or math.isnan(upper):
            raise ValueError("an outcome sum's bound is NaN; an absent side is -inf or inf")
        if lower > upper:
            raise ValueError(f"an outcome sum's lower {lower} is above its upper {upper}")
        if not (math.isfinite(lower) or math.isfinite(upper)):
            raise ValueError("an outcome sum needs a finite lower or upper bound")
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


@dataclass(frozen=True)
class EconomicCertificate:
    """Whether a plan of :func:`economic_plan` is the best its box and rows allow on the response,
    and how far below the best it may be.

    * ``max_eigenvalue``: the largest eigenvalue of the value's Hessian ``K G + (K G)'`` over the
      levers the box lets move, in the value's units per squared unit of the levers. The value is
      concave there where it is at most ``concavity_tolerance``, ``16 n eps`` times the Frobenius
      norm of that Hessian's terms taken in absolute value before they sum: the rounding of the
      product and of the eigenvalues, for ``n`` levers.
    * ``gap``: a bound on the best plan's value less this plan's. It holds for any multipliers of
      the rows, and is zero at the optimum with its own. ``gap_tolerance`` is ``1e-9`` times the
      value's scale over the box: its size at the plan, plus how far its slope and its curvature
      can move it across the box.
    * ``violation``: how far the plan breaks its worst row, as a share of how far the levers can
      move that row across the box; ``violation_tolerance`` is ``1e-9``. The plan is inside its box.

    Where ``status`` is ``refused``, ``gap`` is ``inf`` and ``gap_tolerance`` and ``violation``
    are NaN: there is no plan. ``reason`` says why a plan is not ``certified``, and is empty where
    it is.
    """

    status: EconomicStatus
    max_eigenvalue: float
    concavity_tolerance: float
    gap: float
    gap_tolerance: float
    violation: float
    violation_tolerance: float
    reason: str


@dataclass(frozen=True)
class EconomicPlan:
    """A plan of :func:`economic_plan`: the levers, ``(H, m)``, the outcomes the response predicts
    at them, ``(H, p)``, their value, and the certificate. Where the certificate refused there is
    no plan, and ``actions``, ``outcomes`` and ``value`` are None."""

    actions: NDArray[np.float64] | None
    outcomes: NDArray[np.float64] | None
    value: float | None
    certificate: EconomicCertificate


@dataclass(frozen=True)
class _Quadratic:
    """``V(u) = constant + linear'u + u'hessian u / 2`` over the levers flattened row-major, and
    ``magnitude``, the entries of ``K G`` with every term taken in absolute value."""

    constant: float
    linear: NDArray[np.float64]
    hessian: NDArray[np.float64]
    magnitude: NDArray[np.float64]


@dataclass(frozen=True)
class _Rows:
    """``lower <= matrix u <= upper`` over the flattened levers: the outcome sums', then the
    lever rows'."""

    matrix: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def _condense(value: BilinearValue, response: AffineResponse) -> _Quadratic:
    """The value on the response as a quadratic in the levers (``validation/economic_plan.mac``
    STEP 1): ``V = a'y0 + (G'a + b + K y0)'u + u'K G u``, ``K`` the block diagonal of the
    ``C_k``."""
    horizon, outcomes, _, levers = response.matrix.shape
    a, b, c = value.weights(horizon, levers, outcomes)
    size = horizon * levers
    product = np.einsum("kli,kijm->kljm", c, response.matrix).reshape(size, size)
    magnitude = np.einsum("kli,kijm->kljm", np.abs(c), np.abs(response.matrix))
    linear = (
        np.einsum("ki,kijl->jl", a, response.matrix)
        + b
        + np.einsum("kli,ki->kl", c, response.offset)
    )
    return _Quadratic(
        constant=float(np.sum(a * response.offset)),
        linear=linear.ravel(),
        hessian=product + product.T,
        magnitude=magnitude.reshape(size, size),
    )


def _rows(
    response: AffineResponse,
    outcome_sums: Sequence[OutcomeSum],
    constraints: Sequence[LinearConstraint],
) -> _Rows:
    """Every row on the flattened levers: an outcome sum ``w'y`` is ``w'y0 + (G'w)'u``."""
    horizon, outcomes, _, levers = response.matrix.shape
    size = horizon * levers
    matrices, lowers, uppers = [np.zeros((0, size))], [np.zeros(0)], [np.zeros(0)]
    for bound in outcome_sums:
        weight = _per_period(bound.weight, (horizon, outcomes), "an outcome sum's weight")
        shift = float(np.sum(weight * response.offset))
        matrices.append(np.einsum("ki,kijl->jl", weight, response.matrix).reshape(1, size))
        lowers.append(np.array([bound.lower - shift]))
        uppers.append(np.array([bound.upper - shift]))
    for constraint in constraints:
        if constraint.matrix.shape[1] != size and constraint.matrix.shape[0]:
            raise ValueError(
                f"a constraint has {constraint.matrix.shape[1]} columns, but the levers "
                f"({horizon}, {levers}) flatten to {size}"
            )
        matrices.append(constraint.matrix.reshape(-1, size))
        lowers.append(constraint.lower)
        uppers.append(constraint.upper)
    return _Rows(np.vstack(matrices), np.concatenate(lowers), np.concatenate(uppers))


def _box(bound: ArrayLike, shape: tuple[int, int], name: str) -> NDArray[np.float64]:
    """A scalar, a per-lever ``(m,)`` or a full ``(H, m)`` bound, read over the levers."""
    values = np.asarray(bound, dtype=np.float64)
    if values.ndim > 2 or (values.ndim >= 1 and values.shape != shape[2 - values.ndim :]):
        raise ValueError(
            f"{name} has shape {values.shape}; expected a scalar, {shape[1:]} or {shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} has a bound that is not finite: every lever needs its box")
    return np.broadcast_to(values, shape).ravel().copy()


def _feasible(rows: _Rows, lo: NDArray[np.float64], hi: NDArray[np.float64]) -> None:
    """Raise where no plan in the box meets the rows: settled once, by a linear program."""
    upper, lower = np.isfinite(rows.upper), np.isfinite(rows.lower)
    if not (upper.any() or lower.any()):
        return
    program = linprog(
        np.zeros(lo.size),
        A_ub=np.vstack([rows.matrix[upper], -rows.matrix[lower]]),
        b_ub=np.concatenate([rows.upper[upper], -rows.lower[lower]]),
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
    )
    if program.status == 2:
        raise ValueError(f"no plan in the box meets the {rows.matrix.shape[0]} rows")


def _concavity(quadratic: _Quadratic, free: NDArray[np.bool_]) -> tuple[float, float]:
    """The Hessian's largest eigenvalue over the levers that move, and its tolerance. A lever
    the box fixes moves nowhere, so its curvature does not count (Cauchy interlacing: the block's
    largest eigenvalue is never above the whole Hessian's)."""
    block = quadratic.hessian[np.ix_(free, free)]
    terms = 2.0 * float(np.linalg.norm(quadratic.magnitude[np.ix_(free, free)]))
    tolerance = _CONCAVITY_ROUNDING * int(free.sum()) * float(np.finfo(np.float64).eps) * terms
    return float(np.linalg.eigvalsh(0.5 * (block + block.T))[-1]), tolerance


@dataclass
class _Point:
    """An interior point of ``min z'Pz/2 + q'z`` over ``0 <= z <= 1``, ``G z <= h`` and
    ``E z = f``: the levers ``z`` and their room under 1, ``t``; the box's multipliers ``wl`` and
    ``wu``; the inequality rows' slacks ``s`` and multipliers ``ws``; and the equality rows' ``y``.
    ``t`` is carried apart from ``1 - z``, whose digits cancel as ``z`` nears 1: within an ulp of 1
    the room is zero and the barrier divides by it. A step holds the same fields."""

    z: NDArray[np.float64]
    t: NDArray[np.float64]
    wl: NDArray[np.float64]
    wu: NDArray[np.float64]
    s: NDArray[np.float64]
    ws: NDArray[np.float64]
    y: NDArray[np.float64]

    def moved(self, step: _Point, length: float) -> _Point:
        return _Point(
            self.z + length * step.z,
            self.t + length * step.t,
            self.wl + length * step.wl,
            self.wu + length * step.wu,
            self.s + length * step.s,
            self.ws + length * step.ws,
            self.y + length * step.y,
        )

    def complementarity(self) -> float:
        return float(self.z @ self.wl + self.t @ self.wu + self.s @ self.ws)


@dataclass(frozen=True)
class _Scaled:
    """The concave program over the free levers, in ``z = (u - lo) / (hi - lo)`` and divided by
    ``scale``: ``min z'Pz/2 + q'z`` over ``0 <= z <= 1``, the inequality sides ``G z <= h`` and
    the equality rows ``E z = f``. Side ``i`` is row ``side_row[i]`` of the stacked rows, its
    upper side where ``side_sign[i]`` is 1 and its lower where -1; equality ``i`` is row
    ``equal_row[i]``. ``norms`` is each stacked row's length in ``z``."""

    p: NDArray[np.float64]
    q: NDArray[np.float64]
    g: NDArray[np.float64]
    h: NDArray[np.float64]
    e: NDArray[np.float64]
    f: NDArray[np.float64]
    side_row: NDArray[np.intp]
    side_sign: NDArray[np.float64]
    equal_row: NDArray[np.intp]
    norms: NDArray[np.float64]
    scale: float


def _scaled(
    quadratic: _Quadratic,
    rows: _Rows,
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    free: NDArray[np.bool_],
) -> _Scaled:
    """``min -V`` over the free levers in units of their box, each row of unit length there and
    the program divided by its largest coefficient. A row the free levers do not move is left out:
    the box decides it, and the violation reads it."""
    width = (hi - lo)[free]
    fixed = lo[~free]
    p = -quadratic.hessian[np.ix_(free, free)]
    q = -quadratic.linear[free] - quadratic.hessian[np.ix_(free, ~free)] @ fixed
    q = width * (p @ lo[free] + q)
    p = width[:, None] * p * width[None, :]
    scale = max(float(np.max(np.abs(p), initial=0.0)), float(np.max(np.abs(q), initial=0.0)))
    scale = scale if scale > 0.0 else 1.0
    moved = rows.matrix[:, free] * width[None, :]
    norms = np.linalg.norm(moved, axis=1)
    reached = rows.matrix[:, ~free] @ fixed + rows.matrix[:, free] @ lo[free]
    kept = norms > 0.0
    safe = np.where(kept, norms, 1.0)
    lower, upper = (rows.lower - reached) / safe, (rows.upper - reached) / safe
    unit = moved / safe[:, None]
    equal = kept & (rows.lower == rows.upper) & np.isfinite(rows.upper)
    above = kept & ~equal & np.isfinite(rows.upper)
    below = kept & ~equal & np.isfinite(rows.lower)
    side_row = np.concatenate([np.flatnonzero(above), np.flatnonzero(below)])
    side_sign = np.concatenate([np.ones(int(above.sum())), -np.ones(int(below.sum()))])
    return _Scaled(
        p=p / scale,
        q=q / scale,
        g=unit[side_row] * side_sign[:, None],
        h=np.concatenate([upper[above], -lower[below]]),
        e=unit[equal],
        f=upper[equal],
        side_row=side_row,
        side_sign=side_sign,
        equal_row=np.flatnonzero(equal),
        norms=norms,
        scale=scale,
    )


def _reach(point: _Point, step: _Point) -> float:
    """The longest step along ``step`` that keeps every slack and multiplier at or above zero;
    ``inf`` where none falls."""
    longest = math.inf
    for level, change in (
        (point.z, step.z),
        (point.t, step.t),
        (point.wl, step.wl),
        (point.wu, step.wu),
        (point.s, step.s),
        (point.ws, step.ws),
    ):
        falling = change < 0.0
        if falling.any():
            longest = min(longest, float(np.min(-level[falling] / change[falling])))
    return longest


def _newton(
    program: _Scaled,
    factor: tuple[NDArray[np.float64], bool],
    point: _Point,
    residuals: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    targets: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
) -> _Point:
    """The Newton step on the optimality conditions, the complementarity residuals set to
    ``targets``, the box's and the rows' multipliers eliminated, and the equality rows' read off
    their Schur complement."""
    dual, primal, equal = residuals
    lower, upper, sides = targets
    z, t, wl, wu, s, ws = point.z, point.t, point.wl, point.wu, point.s, point.ws
    right = -dual - lower / z + upper / t + program.g.T @ ((sides - ws * primal) / s)
    if program.e.shape[0]:
        solved = cho_solve(factor, np.column_stack([right, program.e.T]))
        base, spread = solved[:, 0], solved[:, 1:]
        dy = _lstsq(program.e @ spread, program.e @ base + equal, lapack_driver="gelsy")[0]
        dz = base - spread @ dy
    else:
        dz, dy = cho_solve(factor, right), np.zeros(0)
    ds = -primal - program.g @ dz
    return _Point(
        z=dz,
        t=-dz,
        wl=-(lower + wl * dz) / z,
        wu=-(upper - wu * dz) / t,
        s=ds,
        ws=-(sides + ws * ds) / s,
        y=dy,
    )


def _residuals(
    program: _Scaled, point: _Point
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The stationarity, inequality and equality residuals of ``point``."""
    return (
        program.p @ point.z
        + program.q
        - point.wl
        + point.wu
        + program.g.T @ point.ws
        + program.e.T @ point.y,
        program.g @ point.z + point.s - program.h,
        program.e @ point.z - program.f,
    )


def _settled(
    program: _Scaled,
    residuals: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    mu: float,
) -> bool:
    """Whether every residual is within ``_SETTLED`` of zero, against one plus the size of what
    it compares, and the mean complementarity within ``_CENTRED``."""
    return mu <= _CENTRED and all(
        float(np.max(np.abs(r), initial=0.0))
        <= _SETTLED * (1.0 + float(np.max(np.abs(b), initial=0.0)))
        for r, b in zip(residuals, (program.q, program.h, program.f), strict=True)
    )


def _interior_point(program: _Scaled) -> _Point:
    """Mehrotra's predictor-corrector on ``program`` from the box's centre, until it settles, its
    step's matrix is not numerically positive definite, or ``_STEPS`` pass. It starts on the
    central path, every slack times its multiplier 1/2. Started off it, a far row's slack large and
    its multiplier 1, the steps cycled between the box's faces on a lever and three sides, and the
    plan stayed uncertified."""
    n = program.q.size
    centre = np.full(n, 0.5)
    slack = np.maximum(program.h - program.g @ centre, 1.0)
    point = _Point(
        z=centre,
        t=1.0 - centre,
        wl=np.ones(n),
        wu=np.ones(n),
        s=slack,
        ws=0.5 / slack,
        y=np.zeros(program.f.size),
    )
    count = 2 * n + program.h.size
    shift = n * float(np.finfo(np.float64).eps) * np.eye(n)
    for _ in range(_STEPS):
        residuals = _residuals(program, point)
        mu = point.complementarity() / count
        if _settled(program, residuals, mu):
            break
        weights = point.wl / point.z + point.wu / point.t
        try:
            factor = cho_factor(
                program.p
                + np.diag(weights)
                + (program.g.T * (point.ws / point.s)) @ program.g
                + shift
            )
        except LinAlgError:
            break
        affine = _newton(
            program,
            factor,
            point,
            residuals,
            (point.z * point.wl, point.t * point.wu, point.s * point.ws),
        )
        ahead = point.moved(affine, min(1.0, _reach(point, affine)))
        centring = (ahead.complementarity() / count / mu) ** 3
        step = _newton(
            program,
            factor,
            point,
            residuals,
            (
                point.z * point.wl + affine.z * affine.wl - centring * mu,
                point.t * point.wu + affine.t * affine.wu - centring * mu,
                point.s * point.ws + affine.s * affine.ws - centring * mu,
            ),
        )
        point = point.moved(step, min(1.0, _FRACTION * _reach(point, step)))
    return point


def _polish(program: _Scaled, point: _Point) -> _Point | None:
    """The interior point's active set solved exactly: each lever whose bound's multiplier exceeds
    its distance from the bound on that bound, each side whose multiplier exceeds its slack held,
    and the rest from the optimality conditions on that face. None where the face's solution
    leaves the box or a row, or a multiplier has the wrong sign: then the set was misread."""
    low = point.wl > point.z
    high = (point.wu > point.t) & ~low
    bound, free = low | high, ~(low | high)
    active = point.ws > point.s
    z = np.where(high, 1.0, 0.0)
    held = np.vstack([program.g[active], program.e])
    sides = np.concatenate([program.h[active], program.f])
    size = held.shape[0]
    kkt = np.block(
        [[program.p[np.ix_(free, free)], held[:, free].T], [held[:, free], np.zeros((size, size))]]
    )
    right = np.concatenate(
        [
            -program.q[free] - program.p[np.ix_(free, bound)] @ z[bound],
            sides - held[:, bound] @ z[bound],
        ]
    )
    solution = _lstsq(kkt, right, lapack_driver="gelsy")[0]
    count = int(free.sum())
    z[free] = solution[:count]
    pushes, equal = (
        solution[count : count + int(active.sum())],
        solution[count + int(active.sum()) :],
    )
    slope = program.p @ z + program.q + program.g[active].T @ pushes + program.e.T @ equal
    if not (
        np.all(z[free] >= -_POLISH)
        and np.all(z[free] <= 1.0 + _POLISH)
        and np.all(program.g[~active] @ z <= program.h[~active] + _POLISH)
        and np.all(pushes >= -_POLISH)
        and np.all(slope[low] >= -_POLISH)
        and np.all(slope[high] <= _POLISH)
    ):
        return None
    ws = np.zeros(program.h.size)
    ws[active] = np.maximum(pushes, 0.0)
    z = np.clip(z, 0.0, 1.0)
    return _Point(z, 1.0 - z, point.wl, point.wu, point.s, ws, equal)


def _gap(
    quadratic: _Quadratic,
    rows: _Rows,
    x: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    curvature: float,
) -> float:
    """A bound on ``V* - V(x)`` from the multipliers of the rows, ``validation/economic_plan.mac``
    STEP 6, written for ``f = -V``. The Lagrangian ``L = f + sum_i lam_i (A_i u - bound_i)``, at a
    row's upper bound where ``lam_i > 0`` and its lower where ``lam_i < 0``, is at most ``f`` on
    the feasible set. A curvature of ``L`` of at least ``-curvature`` puts its least over the box
    at or above its slope's least there less ``curvature`` times the box's squared diameter over
    2. So ``f(x) - f*`` is at most the box's and the rows' terms below and that."""
    slope = -(quadratic.linear + quadratic.hessian @ x) + rows.matrix.T @ multipliers
    box = np.maximum(slope, 0.0) @ (x - lo) + np.maximum(-slope, 0.0) @ (hi - x)
    level = rows.matrix @ x
    room_up = np.where(np.isfinite(rows.upper), rows.upper - level, 0.0)
    room_down = np.where(np.isfinite(rows.lower), level - rows.lower, 0.0)
    held = np.maximum(multipliers, 0.0) @ room_up + np.maximum(-multipliers, 0.0) @ room_down
    spread = 0.5 * max(curvature, 0.0) * float(np.sum((hi - lo) ** 2))
    return max(float(box + held) + spread, 0.0)


def _violation(
    rows: _Rows, x: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64]
) -> float:
    """The worst row's miss at ``x``, as a share of how far the levers move that row across the
    box; ``inf`` for a missed row they cannot move."""
    level = rows.matrix @ x
    miss = np.maximum(np.maximum(rows.lower - level, level - rows.upper), 0.0)
    reach = np.abs(rows.matrix) @ (hi - lo)
    share = np.divide(miss, reach, out=np.where(miss > 0.0, np.inf, 0.0), where=reach > 0.0)
    return float(np.max(share, initial=0.0))


def _candidates(
    program: _Scaled,
    rows: _Rows,
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    free: NDArray[np.bool_],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """The interior point's plan and, where it holds, its polished one, each with the stacked
    rows' multipliers in the value's units."""
    found = _interior_point(program)
    points = [found] + [p for p in (_polish(program, found),) if p is not None]
    out = []
    for point in points:
        x = lo.copy()
        x[free] = np.where(
            point.z <= 0.0,
            lo[free],
            np.where(point.z >= 1.0, hi[free], lo[free] + (hi - lo)[free] * point.z),
        )
        x = np.clip(x, lo, hi)
        multipliers = np.zeros(rows.matrix.shape[0])
        np.add.at(multipliers, program.side_row, program.side_sign * point.ws)
        np.add.at(multipliers, program.equal_row, point.y)
        safe = np.where(program.norms > 0.0, program.norms, 1.0)
        out.append((x, program.scale * multipliers / safe))
    return out


def _refused(top: float, tolerance: float) -> EconomicPlan:
    return EconomicPlan(
        actions=None,
        outcomes=None,
        value=None,
        certificate=EconomicCertificate(
            status="refused",
            max_eigenvalue=top,
            concavity_tolerance=tolerance,
            gap=math.inf,
            gap_tolerance=math.nan,
            violation=math.nan,
            violation_tolerance=_RELATIVE,
            reason=(
                f"the value is not concave in the levers: its Hessian's largest eigenvalue is "
                f"{top:.6g}, above its tolerance {tolerance:.3g}, so no gap bounds a plan and "
                "none is returned"
            ),
        ),
    )


def economic_plan(
    value: BilinearValue,
    response: AffineResponse,
    u_lo: ArrayLike,
    u_hi: ArrayLike,
    *,
    outcome_sums: Sequence[OutcomeSum] = (),
    constraints: Sequence[LinearConstraint] = (),
) -> EconomicPlan:
    """The levers that maximise ``value`` on ``response`` within the box and the rows, with a
    certificate that the value is concave and the plan within a stated gap of the best.

    On the response, ``y = y0 + G u``, the value is ``V(u) = a'y0 + (G'a + b + K y0)'u + u'K G u``,
    ``K`` the block diagonal of the periods' ``C_k``, and its Hessian is ``K G + (K G)'``
    (``validation/economic_plan.mac`` STEP 1). The plan is made only where that is negative
    semidefinite over the levers the box lets move, within
    :attr:`EconomicCertificate.concavity_tolerance`. Otherwise it is refused, and the certificate
    names the largest eigenvalue (STEP 5): a revenue convex in a price, or one whose zones' cross
    effects outweigh their own, has no best plan a local search can certify. A lever's own
    curvature can be negative while the whole Hessian is not.

    Where it is concave, the plan maximises the value over the box and the rows: Mehrotra's
    predictor-corrector interior point on the quadratic, in each lever's box as its unit, and the
    active set it ends on solved exactly. The certificate does not read the solver. It reads the
    gap of STEP 6 at the plan, from the rows' multipliers: the Lagrangian is concave and at least
    the value on the feasible set, so its first-order bound over the box bounds the best plan's
    value. The bound holds at any multipliers and is zero at the optimum with its own, so a solve
    stopped short loosens it and never voids it. The closed forms of STEPs 2 to 4, one zone with
    the price inside the box, two coupled zones, and a guardrail that binds, are what the tests
    hold the plan to.

    Args:
        value: what a period's outcomes and levers are worth.
        response: the outcomes over the horizon, affine in the levers; its shape sets the
            horizon ``H``, the levers ``m`` and the outcomes ``p``.
        u_lo, u_hi: the box: a scalar, one bound a lever ``(m,)``, or one a lever and period
            ``(H, m)``; finite. A lever whose bounds are equal is fixed there.
        outcome_sums: guardrails on weighted sums of the outcomes over the horizon.
        constraints: rows on the levers, flattened row-major: column ``k * m + j`` is lever ``j``
            in period ``k``, as :class:`chc.control.LinearConstraint` reads them.

    Returns:
        The plan and its certificate. A refused plan has no actions.

    Raises:
        ValueError: on a box that is not finite, inverted, or leaves no lever room to move; a
            weight or a row of another shape than the response's; or a box and rows that no plan
            meets.
    """
    shape = (response.matrix.shape[0], response.matrix.shape[3])
    lo, hi = _box(u_lo, shape, "u_lo"), _box(u_hi, shape, "u_hi")
    if np.any(lo > hi):
        first = int(np.flatnonzero(lo > hi)[0])
        raise ValueError(
            f"lever {first} of the flattened box has u_lo {lo[first]} > u_hi {hi[first]}"
        )
    free = hi > lo
    if not free.any():
        raise ValueError("the box fixes every lever: there is nothing to plan")
    quadratic = _condense(value, response)
    rows = _rows(response, outcome_sums, constraints)
    _feasible(rows, lo, hi)
    top, tolerance = _concavity(quadratic, free)
    if top > tolerance:
        return _refused(top, tolerance)
    program = _scaled(quadratic, rows, lo, hi, free)
    read = [
        (x, _gap(quadratic, rows, x, lo, hi, multipliers, top), _violation(rows, x, lo, hi))
        for x, multipliers in _candidates(program, rows, lo, hi, free)
    ]
    x, gap, violation = min(read, key=lambda item: (item[2] > _RELATIVE, item[1], item[2]))
    actions = x.reshape(shape)
    outcomes = response.at(actions)
    worth = value.total(actions, outcomes)
    width = hi - lo
    slope = quadratic.linear + quadratic.hessian @ x
    scale = (
        abs(worth)
        + float(np.abs(slope) @ width)
        + 0.5 * float(width @ np.abs(quadratic.hessian) @ width)
    )
    gap_tolerance = _RELATIVE * scale
    misses = []
    if gap > gap_tolerance:
        misses.append(f"the gap {gap:.3g} is above its tolerance {gap_tolerance:.3g}")
    if violation > _RELATIVE:
        misses.append(f"the plan breaks a row by {violation:.3g} of its reach, above {_RELATIVE:g}")
    return EconomicPlan(
        actions=_frozen(actions),
        outcomes=_frozen(outcomes),
        value=worth,
        certificate=EconomicCertificate(
            status="uncertified" if misses else "certified",
            max_eigenvalue=top,
            concavity_tolerance=tolerance,
            gap=gap,
            gap_tolerance=gap_tolerance,
            violation=violation,
            violation_tolerance=_RELATIVE,
            reason="; ".join(misses),
        ),
    )
