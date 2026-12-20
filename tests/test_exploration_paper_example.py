"""The exploration paper's running example, reproduced by the functions that compute it.

The paper (arXiv:2612.11287) fixes one scalar plant for its tables: ``b0 = 1``, ``rr = 0.5``,
``xt = 1``, ``sigma = 0.7``, ``eta = 0.6`` and ``I0 = 1``, so ``A = 3/2``, ``K = 2/27`` and
``c = 60/49`` -- the defaults of :func:`chc.regret.capped_exploration_policy` and
:func:`chc.regret.minimax_exploration_certificate`. The expected values are the paper's exact
ones, computed at 77 digits by PARI/GP in its ancillary ``run_varying.gp`` and printed there to
twelve; the ``docs/theory.md`` table maps each result of the paper to its function.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from chc.regret import capped_exploration_policy, minimax_exploration_certificate

A, K, C = 1.5, 2.0 / 27.0, 60.0 / 49.0
HORIZON = 4000


def test_minimax_constant_is_the_papers() -> None:
    """Theorem 1: ``c_causal = 2 sqrt(A K / c)`` on the running example."""
    curve = minimax_exploration_certificate()
    assert curve.c_causal == pytest.approx(0.602464076076709, rel=1e-12)
    assert curve.c_causal == pytest.approx(2.0 * math.sqrt(A * K / C), rel=1e-12)


def _ramp(start: float, stop: float) -> list[float]:
    return [start + (stop - start) * t / (HORIZON - 1) for t in range(HORIZON)]


SCHEDULES = {
    "constant 0.03": ([0.03] * HORIZON, 11.2727124084, 376),
    "ramp up": (_ramp(0.01, 0.05), 10.6019305388, 767),
    "ramp down": (_ramp(0.05, 0.01), 11.5040141974, 236),
    "dead first third": (
        [0.0] * (HORIZON // 3) + [0.03] * (HORIZON - HORIZON // 3),
        8.95572242083,
        1632,
    ),
    "uniform noise": (
        list(np.random.default_rng(0).uniform(0.0, 0.06, HORIZON)),
        11.3110148280,
        353,
    ),
}


@pytest.mark.parametrize("name", list(SCHEDULES))
def test_varying_cap_mass_and_stopping_round(name: str) -> None:
    """Theorem 11, Table B.2: the delivered mass and the round that delivers it, per schedule."""
    caps, mass, rounds = SCHEDULES[name]
    policy = capped_exploration_policy(horizon=HORIZON, cap=caps)
    assert policy.exploration_mass == pytest.approx(mass, abs=6e-11)  # the printed digits
    assert policy.block_rounds == rounds


def test_constant_cap_logarithmic_excess() -> None:
    """Theorem 9: the leading excess of a constant cap is ``(K / (2 c cap)) ln T``."""
    cap = 0.03
    policy = capped_exploration_policy(horizon=HORIZON, cap=cap)
    assert policy.predicted_excess == pytest.approx(
        K / (2.0 * C * cap) * math.log(HORIZON), rel=1e-12
    )
