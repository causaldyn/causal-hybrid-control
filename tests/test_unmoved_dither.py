"""unmoved_dither: the least-cost dither along the lever directions a fitted log never moved.

The optimum's numbers are validation/dither_unmoved.mac's. The logs are CHC's own (R19): no
environment CHC did not write has levers that move together with a known channel, so the recovery
here is by construction.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from chc.dynamics_id import CausalDynamicsFit, fit_causal_residual
from chc.experiment import (
    _dither_value,
    _isotropic_dither,
    _least_cost_dither,
    _symmetric_root,
    dither_covariance,
    unmoved_dither,
)

C2 = np.array([[2.0, 1.0], [1.0, 1.0]])
Q2 = np.array([[1.0, -0.5], [-0.5, 2.0]])
TOGETHER = np.ones((2, 2)) / 4.0  # 0.5 e e', e = (1, 1)/sqrt 2: nothing along d = (1, -1)/sqrt 2
# The numeric route stops where its objective is flat to rounding, so the plan, and what is read
# off it alone (its error, its cost), holds to about that rounding's square root: CI's CPUs put
# them 1e-9 to 3e-9 apart. The Lagrangian, second order in the plan, holds to the certified gap.
NUMERIC = 1e-7
D = np.array([1.0, -1.0]) / math.sqrt(2.0)
CHANNEL = np.array([[0.8, 0.1], [-0.4, 0.3]])
ROWS = 2000
TARGET = 0.004


def _core(
    c: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    *,
    error: float | None = None,
    budget: float | None = None,
) -> tuple[np.ndarray, str, float, float]:
    root = _symmetric_root(c, "cost", definite=True)
    return _least_cost_dither(c, q, p, root, error=error, budget=budget)


def test_two_levers_that_cost_alike_take_the_rational_optimum() -> None:
    # validation/dither_unmoved.mac STEP 4a: C = Q = I, the closed form does not clear P
    v, method, gap, scale = _core(np.eye(2), np.eye(2), TOGETHER, error=32 / 5)
    assert method == "numeric"
    assert 0.0 <= gap <= 1e-9
    np.testing.assert_allclose(v, 5 / 22 * np.outer(D, D), rtol=0.0, atol=NUMERIC)
    # the weight is read off the same L-BFGS iterate as v, so it holds to that iterate's NUMERIC
    assert scale == pytest.approx(25 / 484, rel=NUMERIC)
    white = _isotropic_dither(np.eye(2), TOGETHER, 32 / 5)
    assert white == pytest.approx((math.sqrt(89.0) - 3.0) / 32.0, rel=1e-12)
    assert float(np.trace(v)) / (2.0 * white) == pytest.approx(0.56518096054803, rel=NUMERIC)


def test_a_rank_one_optimum_matches_the_forty_digit_solution() -> None:
    # STEP 4b: C = [[2, 1], [1, 1]], the optimum is y y' off the unmoved direction
    v, method, gap, scale = _core(C2, np.eye(2), TOGETHER, error=32 / 5)
    y = np.array([0.2765121020868903523849627714326737845607, -0.4030652020700044909815173116869])
    assert method == "numeric"
    np.testing.assert_allclose(v, np.outer(y, y), rtol=0.0, atol=NUMERIC)
    assert scale == pytest.approx(0.0213535623753369366321865662162, rel=NUMERIC)
    error = _dither_value(v, np.zeros((2, 2)), np.eye(2), TOGETHER)
    assert error == pytest.approx(6.4, rel=NUMERIC)
    # The numeric route is exact to its certified gap, not to rounding: L-BFGS stops at another
    # iterate on another CPU (1e-9 apart in cost on CI). By duality at the weight lambda, the cost
    # plus lambda times the error's excess lies between the optimum and the optimum plus the gap.
    lagrangian = float(np.sum(C2 * v)) + scale * (error - 6.4)
    optimum = 0.0924746297158469557572558566706
    assert -1e-13 <= lagrangian - optimum <= gap + 1e-13, (lagrangian - optimum, gap)


def test_a_singular_prior_the_closed_form_clears() -> None:
    # STEP 5: P of rank one below M* = sqrt(3 + sqrt 7) C^-1 # Q
    p = np.ones((2, 2)) / 20.0
    v, method, gap, _ = _core(C2, Q2, p, error=1.0)
    assert method == "closed_form"
    assert gap == 0.0
    assert float(np.sum(C2 * v)) == pytest.approx(3.0 + math.sqrt(7.0) - 0.25, rel=1e-12)
    assert _dither_value(v, np.zeros((2, 2)), Q2, p) == pytest.approx(1.0, rel=1e-12)


def test_a_prior_grown_along_its_range_tends_to_the_schur_closed_form() -> None:
    # STEPS 2 and 3a: at g = 1e6 along e the optimum is near s C^-1 d d' C^-1 / k^2, s = q_dd / E,
    # and it costs near 1 / (k tr C) = 2/15 of the white dither of its error
    p = 1e6 * np.outer(np.ones(2), np.ones(2)) / 2.0
    v, _, _, _ = _core(C2, np.eye(2), p, error=1.0)
    lean = np.linalg.solve(C2, D)
    k = float(D @ lean)
    np.testing.assert_allclose(v, np.outer(lean, lean) / k**2, rtol=0.0, atol=1e-5)
    error = _dither_value(v, np.zeros((2, 2)), np.eye(2), p)
    white = _isotropic_dither(np.eye(2), p, error)
    assert float(np.sum(C2 * v)) == pytest.approx(1.0 / k, rel=1e-5)
    assert float(np.sum(C2 * v)) / (white * 3.0) == pytest.approx(2.0 / 15.0, rel=1e-5)


def test_a_budget_reads_the_target_s_design_back() -> None:
    at_target, *_ = _core(C2, np.eye(2), TOGETHER, error=32 / 5)
    at_budget, *_ = _core(C2, np.eye(2), TOGETHER, budget=float(np.sum(C2 * at_target)))
    np.testing.assert_allclose(at_budget, at_target, rtol=0.0, atol=1e-8)


def test_a_prior_that_reaches_the_target_alone_needs_no_dither() -> None:
    v, method, gap, scale = _core(np.eye(2), np.eye(2), np.eye(2), error=2.5)
    assert np.array_equal(v, np.zeros((2, 2)))
    assert (method, gap, scale) == ("closed_form", 0.0, 0.0)
    assert _isotropic_dither(np.eye(2), np.eye(2), 2.5) == 0.0


def _known(t: float | jax.Array, x: jax.Array, u: jax.Array) -> jax.Array:
    return jnp.zeros_like(x)


def _log(seed: int, dither: np.ndarray | None = None, units: float = 1.0) -> dict[str, jax.Array]:
    """Two states, two levers the policy sets to one value, ``0.9 z - 0.3 x0 + 0.5 eta``, the
    second logged in ``units`` times the first's, the confounder ``z`` adjusted for; with
    ``dither``, a draw of that covariance added to the levers each transition. The channel is
    :func:`_channel`'s, the rates' noise sd 0.1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (ROWS, 2))
    z = rng.normal(0.0, 1.0, ROWS)
    level = 0.9 * z - 0.3 * x[:, 0] + rng.normal(0.0, 0.5, ROWS)
    u = np.stack([level, units * level], axis=1)
    if dither is not None:
        u = u + rng.multivariate_normal(np.zeros(2), dither, ROWS, method="eigh")
    rate = (
        x @ np.array([[-0.5, 0.2], [0.0, -0.3]]).T + u @ _channel(units).T + np.outer(z, [1.5, 0.0])
    )
    return {
        "x": jnp.asarray(x),
        "u": jnp.asarray(u),
        "x_next": jnp.asarray(x + 0.1 * rate + rng.normal(0.0, 0.01, (ROWS, 2))),
        "z": jnp.asarray(z[:, None]),
    }


def _channel(units: float) -> np.ndarray:
    """``CHANNEL`` with the second lever in ``units`` times its units: the same push."""
    return CHANNEL / np.array([1.0, units])


def _fit(data: dict[str, jax.Array], channel_degree: int = 0) -> CausalDynamicsFit:
    return fit_causal_residual(
        _known, data, 0.1, adjust_for=("z",), nuisance_degree=2, channel_degree=channel_degree
    )


@pytest.fixture(scope="module")
def together() -> CausalDynamicsFit:
    return _fit(_log(0))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cost", [np.eye(2), C2], ids=["levers that cost alike", "coupled cost"])
def test_a_designed_dither_identifies_the_channel_at_the_predicted_error(
    seed: int, cost: np.ndarray
) -> None:
    """Two levers always set together: the log moves one direction of each state's channel, and
    the fit names the other unmoved. The dither designed from it, added to the same policy on a
    second log, moves both: the fit reads ``identified=True`` with no direction unmoved, at a
    ``channel_error`` within 20 % of the prediction (measured 0.989 to 1.033 of it over these ten
    cases), and the channel within four of its errors. The design costs 0.565 to 0.584 of the
    white dither of its error at ``C = I`` and 0.153 to 0.159 at ``C = [[2, 1], [1, 1]]``,
    whose limit is 1/2 and 2/15 (``validation/dither_unmoved.mac`` STEP 3a): far from the 5 %
    margin at which the design would not be worth its own function."""
    first = _fit(_log(seed))
    assert first.unmoved is not None
    assert first.unmoved.shape[1] == 2  # one direction a state
    design = unmoved_dither(first, cost, periods=ROWS, target=TARGET)
    assert design.channel_error == pytest.approx(TARGET, rel=1e-8)
    assert design.cost <= 0.95 * design.isotropic_cost
    second = _fit(_log(1000 + seed, design.covariance))
    assert second.identified
    assert second.unmoved is not None
    assert second.unmoved.shape[1] == 0
    assert second.channel_error is not None
    assert abs(second.channel_error / design.channel_error - 1.0) <= 0.2
    channel = np.asarray(second.residual.channel)[:, :, 0]
    assert float(np.max(np.abs(channel - CHANNEL))) <= 4.0 * second.channel_error


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cost", [np.eye(2), C2], ids=["levers that cost alike", "coupled cost"])
def test_levers_logged_in_units_a_hundred_apart_are_designed_for_alike(
    seed: int, cost: np.ndarray
) -> None:
    """The same logs with the second lever in units a hundred times the first's, ``u2 = 100 u1``:
    the unmoved direction is ``(100, -1)`` in raw coefficients, which ``CausalDynamicsFit.unmoved``
    holds raw, orthogonal only once scaled by ``_parameter_size``. The prior nulls that raw span,
    and the second log reads as on levers of one unit: identified, nothing unmoved, its
    ``channel_error`` 0.989 to 1.049 times the prediction over these ten cases, and the design
    costs 0.500 of the white dither's at ``C = I`` and 0.327 at ``C = [[2, 1], [1, 1]]``, the
    Schur limit ``1 / (d' C^-1 d tr C)``: the log's information along ``(1, 100)`` is that large.
    Read in the scaled coordinates instead, the nulled span missed, and the second log read
    1.33 to 1.73 times the prediction."""
    units = 100.0
    first = _fit(_log(seed, units=units))
    design = unmoved_dither(first, cost, periods=ROWS, target=TARGET)
    raw = np.array([units, -1.0]) / math.hypot(units, 1.0)
    assert abs(float(design.unmoved[:, 0] @ raw)) == pytest.approx(1.0, abs=1e-9)
    scale = float(np.max(np.linalg.eigvalsh(design.precision)))
    assert float(np.linalg.norm(design.precision @ raw)) <= 1e-9 * scale
    assert design.cost <= 0.95 * design.isotropic_cost
    second = _fit(_log(1000 + seed, design.covariance, units=units))
    assert second.identified
    assert second.unmoved is not None
    assert second.unmoved.shape[1] == 0
    assert second.channel_error is not None
    assert abs(second.channel_error / design.channel_error - 1.0) <= 0.2
    channel = np.asarray(second.residual.channel)[:, :, 0]
    assert float(np.max(np.abs(channel - _channel(units)))) <= 4.0 * second.channel_error


def test_the_design_is_dither_covariance_s_at_its_weight_and_precision(
    together: CausalDynamicsFit,
) -> None:
    design = unmoved_dither(together, C2, periods=ROWS, target=TARGET)
    again = dither_covariance(C2, design.weight, design.precision)
    np.testing.assert_array_equal(again.covariance, design.covariance)
    assert design.method == again.method
    assert design.unmoved.shape == (2, 1)
    assert abs(float(design.unmoved[:, 0] @ D)) == pytest.approx(1.0, abs=1e-12)
    scale = float(np.max(np.linalg.eigvalsh(design.precision)))
    assert float(np.linalg.norm(design.precision @ design.unmoved)) <= 1e-12 * scale
    assert float(np.linalg.eigvalsh(design.precision + design.covariance)[0]) > 0.0
    assert design.cost == pytest.approx(float(np.sum(C2 * design.covariance)), rel=1e-14)
    assert design.isotropic_cost == pytest.approx(3.0 * design.isotropic, rel=1e-14)


def test_a_budget_reaches_the_least_error_it_buys(together: CausalDynamicsFit) -> None:
    at_target = unmoved_dither(together, np.eye(2), periods=ROWS, target=TARGET)
    at_budget = unmoved_dither(together, np.eye(2), periods=ROWS, budget=at_target.cost)
    assert at_budget.cost == pytest.approx(at_target.cost, rel=NUMERIC)
    assert at_budget.channel_error == pytest.approx(TARGET, rel=1e-7)


def test_a_log_that_moves_every_direction_needs_no_rank_restored() -> None:
    design = unmoved_dither(_fit(_log(7, 0.09 * np.eye(2))), np.eye(2), periods=ROWS, budget=0.1)
    assert design.unmoved.shape == (2, 0)
    assert float(np.linalg.eigvalsh(design.precision)[0]) > 0.0
    assert design.cost == pytest.approx(0.1, rel=1e-9)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"identified": False}, "not identified"),
        ({"method": "iv"}, "method"),
        ({"integrator": "rk4"}, "Euler"),
        ({"weighted": True}, "Euler"),
        ({"clusters": np.zeros(ROWS, dtype=int)}, "clusters or periods"),
        ({"periods": np.arange(ROWS)}, "clusters or periods"),
    ],
)
def test_a_fit_read_otherwise_is_refused(
    together: CausalDynamicsFit, change: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        unmoved_dither(dataclasses.replace(together, **change), np.eye(2), periods=10, target=0.1)


def test_a_channel_that_moves_with_the_state_is_refused() -> None:
    with pytest.raises(ValueError, match="channel_degree=0"):
        unmoved_dither(_fit(_log(0), channel_degree=1), np.eye(2), periods=10, target=0.1)


@pytest.mark.parametrize(
    ("cost", "kw", "match"),
    [
        (np.eye(3), {"periods": 10, "target": 0.1}, "shape"),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), {"periods": 10, "target": 0.1}, "positive definite"),
        (np.eye(2), {"periods": 0, "target": 0.1}, "periods"),
        (np.eye(2), {"periods": 1.5, "target": 0.1}, "periods"),
        (np.eye(2), {"periods": True, "target": 0.1}, "periods"),
        (np.eye(2), {"periods": 10}, "one of target and budget"),
        (np.eye(2), {"periods": 10, "target": 0.1, "budget": 1.0}, "one of target and budget"),
        (np.eye(2), {"periods": 10, "target": -0.1}, "target"),
        (np.eye(2), {"periods": 10, "budget": math.inf}, "budget"),
        (np.eye(2), {"periods": 10, "budget": math.nan}, "budget"),
    ],
)
def test_arguments_out_of_range_are_refused(
    together: CausalDynamicsFit, cost: np.ndarray, kw: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        unmoved_dither(together, cost, **kw)
