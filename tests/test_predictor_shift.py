"""Planning through an input dead time by a predictor shift (``chc.delay.predictor_shift``).

The oracle is ``validation/delay_predictor_shift.mac``: on the discrete LQ problem the shifted
delay-free gain is the augmented plant's Riccati gain, and the prediction is the model rolled
through the issued actions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from chc.delay import predictor_shift
from chc.dynamics import LinearDynamics
from chc.integrate import rk4_step
from chc.lqr import finite_horizon_dlqr

K0 = 1.3623703300181457  # validation/delay_predictor_shift.mac, STEP 1
K_AUG = (1.2261332970163311, 0.6811851650090729)  # STEP 2


def _rk4_scalar(a_d: float, b_d: float) -> LinearDynamics:
    """``x' = alpha x + beta u`` whose RK4 step at ``dt = 1`` is exactly ``x+ = a_d x + b_d u``:
    RK4's map is ``P(z) x + phi(z) beta u``, ``P(z) = 1 + z phi(z)``, ``phi(z) = 1 + z/2 + z^2/6
    + z^3/24``."""

    def phi(z: float) -> float:
        return 1.0 + z / 2.0 + z**2 / 6.0 + z**3 / 24.0

    z = brentq(lambda z: 1.0 + z * phi(z) - a_d, -1.0, 0.0, xtol=1e-16, rtol=1e-15)
    return LinearDynamics(jnp.array([[z]]), jnp.array([[b_d / phi(z)]]))


def test_the_delay_free_gain_is_maximas() -> None:
    gains, _ = finite_horizon_dlqr(
        jnp.array([[0.9]]), jnp.array([[0.5]]), jnp.eye(1), 0.1 * jnp.eye(1), jnp.zeros((1, 1)), 400
    )
    assert float(gains[0, 0, 0]) == pytest.approx(K0, abs=1e-10)


def test_the_shifted_gain_is_the_augmented_optimum() -> None:
    """Lag 1 on ``x+ = 0.9 x + 0.5 u``, ``q = 1``, ``r = 0.1``: the action the shift issues is
    linear in ``(x, u_prev)`` with the augmented plant's Riccati gain (STEP 2), and the library's
    own recursion on the augmented plant reads the same gain."""
    plant = _rk4_scalar(0.9, 0.5)

    def planner(x: jax.Array, t: float) -> jax.Array:
        return -K0 * x[None, :]

    def act(x: float, u_prev: float) -> float:
        shift = predictor_shift(plant, jnp.array([x]), jnp.array([[u_prev]]), 1.0, planner)
        return float(shift.action[0])

    gain = (-act(1.0, 0.0), -act(0.0, 1.0))
    assert gain == pytest.approx(K_AUG, abs=1e-10)
    augmented, _ = finite_horizon_dlqr(
        jnp.array([[0.9, 0.5], [0.0, 0.0]]),
        jnp.array([[0.0], [1.0]]),
        jnp.diag(jnp.array([1.0, 0.0])),
        0.1 * jnp.eye(1),
        jnp.zeros((2, 2)),
        400,
    )
    assert tuple(np.asarray(augmented[0, 0])) == pytest.approx(K_AUG, abs=1e-10)


def test_the_prediction_is_the_state_the_delayed_plant_reaches() -> None:
    """A noise-free plant whose input acts three steps late: the shift's predicted state is the
    state the plant reaches when the action lands, to rounding."""
    plant = LinearDynamics(jnp.array([[0.0, 1.0], [-2.0, -0.3]]), jnp.array([[0.0], [1.0]]))
    dt, lag = 0.1, 3
    rng = np.random.default_rng(0)
    history = jnp.asarray(rng.normal(size=(lag, 1)))
    x0 = jnp.array([1.0, -0.5])

    def planner(x: jax.Array, t: float) -> jax.Array:
        return jnp.array([[-0.8 * x[0] - 0.2 * x[1]]])

    shift = predictor_shift(plant, x0, history, dt, planner)
    x, t = x0, 0.0
    for k in range(lag):  # the plant applies what was issued lag steps ago
        x = rk4_step(plant, t, x, history[k], dt)
        t += dt
    np.testing.assert_allclose(np.asarray(shift.predicted), np.asarray(x), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(shift.path[-1]), np.asarray(x), rtol=0, atol=1e-14)
    assert shift.lag == lag
    assert shift.actions.shape == (lag + 1, 1)
    np.testing.assert_array_equal(np.asarray(shift.actions[:lag]), np.asarray(history))
    np.testing.assert_array_equal(np.asarray(shift.actions[lag]), np.asarray(shift.action))


def test_no_lag_plans_on_the_present_state() -> None:
    plant = _rk4_scalar(0.9, 0.5)
    seen: list[jax.Array] = []

    def planner(x: jax.Array, t: float) -> jax.Array:
        seen.append(x)
        return jnp.array([[2.0], [3.0]])

    shift = predictor_shift(plant, jnp.array([0.7]), jnp.zeros((0, 1)), 1.0, planner)
    assert float(seen[0][0]) == 0.7
    assert shift.lag == 0
    assert float(shift.action[0]) == 2.0
    np.testing.assert_array_equal(np.asarray(shift.actions), np.asarray(shift.plan))


def test_malformed_issued_actions_or_plans_are_refused() -> None:
    plant = _rk4_scalar(0.9, 0.5)
    with pytest.raises(ValueError, match="issued must be"):
        predictor_shift(plant, jnp.array([0.7]), jnp.zeros(2), 1.0, lambda x, t: x[None, :])
    with pytest.raises(ValueError, match="planner must return"):
        predictor_shift(plant, jnp.array([0.7]), jnp.zeros((1, 1)), 1.0, lambda x, t: x)
