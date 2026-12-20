"""chc.research.effect_box.box_readings: one reading per corner of a box of channel coefficients.

Checked against ``validation/effect_box_vertex.mac``: the best return of two Michaelis-Menten
channels in closed form at a corner, and the minimax split over the corners never regretting more
inside the box than at them, regrets read against the Karush-Kuhn-Tucker best of each point.
"""

import numpy as np
import pytest

from chc.allocation import minimax_allocate
from chc.research.effect_box import MAX_OPEN, box_readings
from chc.response import Channel, GeometricAdstock, MichaelisMenten

ONE = GeometricAdstock(0.0, length=1, normalized=False)  # no carryover
BUDGET = 10.0


def _channels(scales, coefficients):
    return [
        Channel(ONE, MichaelisMenten(float(k)), float(c))
        for k, c in zip(scales, coefficients, strict=True)
    ]


def _mm_best(c, k, budget):
    """Best return of ``sum c_i s_i / (k_i + s_i)`` at the budget, a row of ``c`` each.

    The first-order condition gives ``s_i = max(0, sqrt(c_i k_i / lam) - k_i)``; the multiplier is
    found by bisection on the spend it implies.
    """
    lo = np.full(c.shape[0], 1e-300)
    hi = (c / k).max(axis=1)
    for _ in range(200):
        lam = np.sqrt(lo * hi)
        over = np.maximum(0.0, np.sqrt(c * k / lam[:, None]) - k).sum(axis=1) > budget
        lo, hi = np.where(over, lam, lo), np.where(over, hi, lam)
    s = np.maximum(0.0, np.sqrt(c * k / hi[:, None]) - k)
    s *= budget / s.sum(axis=1, keepdims=True)
    return (c * s / (k + s)).sum(axis=1)


def test_a_degenerate_box_is_the_plug_in_reading():
    chans = _channels([5.0, 7.0], [1.0, 1.0])
    (reading,) = box_readings(chans, [2.0, 3.0], [2.0, 3.0])
    assert [float(ch.coefficient) for ch in reading] == [2.0, 3.0]


def test_k_open_intervals_give_two_to_the_k_corners_with_kernels_and_curves_kept():
    chans = _channels([5.0, 7.0, 9.0], [1.0, 1.0, 1.0])
    readings = box_readings(chans, [1.0, 2.0, 4.0], [3.0, 2.0, 6.0])
    corners = {tuple(float(ch.coefficient) for ch in r) for r in readings}
    assert corners == {(1.0, 2.0, 4.0), (1.0, 2.0, 6.0), (3.0, 2.0, 4.0), (3.0, 2.0, 6.0)}
    for reading in readings:
        assert all(
            ch.kernel is old.kernel and ch.curve is old.curve
            for ch, old in zip(reading, chans, strict=True)
        )


def test_the_library_best_at_a_corner_is_maxima_s_closed_form():
    # validation/effect_box_vertex.mac STEP 3: V(2, 3) at K = (5, 7), B = 10.
    plan = minimax_allocate(
        box_readings(_channels([5.0, 7.0], [1.0, 1.0]), [2.0, 3.0], [2.0, 3.0]),
        BUDGET,
        1,
        lower=np.zeros(2),
        upper=np.full(2, BUDGET),
    )
    assert plan.best[0] == pytest.approx(2.2735112048918692, rel=1e-8)


def test_no_point_inside_the_box_regrets_more_than_the_worst_corner():
    rng = np.random.default_rng(0)
    for _ in range(5):
        n = int(rng.integers(2, 4))
        k = rng.uniform(1.0, 20.0, n)
        lo = rng.uniform(0.5, 5.0, n)
        hi = lo * rng.uniform(1.0, 3.0, n)
        readings = box_readings(_channels(k, lo), lo, hi)
        plan = minimax_allocate(readings, BUDGET, 1, lower=np.zeros(n), upper=np.full(n, BUDGET))
        corners = np.array([[float(ch.coefficient) for ch in r] for r in readings])
        assert np.max(np.abs(_mm_best(corners, k, BUDGET) - plan.best)) <= 1e-8 * plan.best.max()
        c = rng.uniform(lo, hi, size=(200, n))
        regret = _mm_best(c, k, BUDGET) - (c * plan.spend / (k + plan.spend)).sum(axis=1)
        assert regret.max() <= plan.worst + 1e-8 * plan.best.max()


@pytest.mark.parametrize(
    ("lower", "upper", "match"),
    [
        ([1.0], [2.0], "one bound a channel"),
        ([1.0, np.inf], [2.0, np.inf], "finite"),
        ([3.0, 1.0], [2.0, 1.0], "above its upper"),
    ],
)
def test_malformed_boxes_are_refused(lower, upper, match):
    with pytest.raises(ValueError, match=match):
        box_readings(_channels([5.0, 7.0], [1.0, 1.0]), lower, upper)


def test_more_open_intervals_than_the_cap_are_refused():
    n = MAX_OPEN + 1
    with pytest.raises(ValueError, match="open intervals"):
        box_readings(_channels(np.ones(n), np.ones(n)), np.ones(n), np.full(n, 2.0))
    with pytest.raises(ValueError, match="no channels"):
        box_readings([], [], [])
