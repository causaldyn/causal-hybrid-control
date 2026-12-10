"""The gate's betting e-processes read on their own: ``chc.gate.betting_eprocess``, the confidence
sequence ``chc.gate.confidence_sequence`` reads off them, and e-BH, ``chc.gate.ebh``.

The recursion is checked against the exact rationals of
``validation/betting_confidence_sequence.mac`` and against the gate's own evidence; Ville's
inequality and the null's mean by exact enumeration of every path of a short stream, and of every
draw of a short block design whose rewards depend on the draws before; the sequence's ends against
the e-processes they are read off and against Maxima's roots; and its time-uniform coverage on
2000 null streams of 5000 observations or blocks, i.i.d. and blocked AR(1).
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.signal import lfilter

from chc.gate import (
    BlockBatch,
    DeploymentGate,
    GateConfig,
    ZonePlan,
    betting_eprocess,
    confidence_sequence,
    ebh,
)

ALPHA = 0.05
BETS = [Fraction(9, 10) / 2**k for k in range(12)]
LEVELS = (2.0, 5.0, 40.0)
# Read by no rule in blocks.
PLAN = ZonePlan(chi2=math.exp(0.4**2) - 1.0, tv=0.1585)


def _exact(increments: list[Fraction]) -> list[Fraction]:
    """The e-process after each increment, in rationals: the recursion as the Maxima file writes
    it, the wealth per bet multiplied up and then mixed."""
    wealth = [Fraction(1)] * len(BETS)
    values = []
    for y in increments:
        wealth = [w * (1 + lam * y) for w, lam in zip(wealth, BETS, strict=True)]
        values.append(sum(wealth, Fraction(0)) / len(BETS))
    return values


def _floats(values: list[Fraction]) -> np.ndarray:
    return np.array([float(v) for v in values])


def test_betting_eprocess_is_the_recursion_maxima_computes_in_rationals() -> None:
    """On ``[1, 0, 1, 1/2, 1, 3/4]``, the bet above the mean 1/3 and the bet below 3/4: every
    prefix of the float e-process is the rational recursion's, whose last values Maxima prints."""
    stream = [Fraction(1), Fraction(0), Fraction(1), Fraction(1, 2), Fraction(1), Fraction(3, 4)]
    up = _exact([(x - Fraction(1, 3)) / Fraction(1, 3) for x in stream])
    down = _exact([(Fraction(3, 4) - x) / Fraction(1, 4) for x in stream])
    assert up[-1] == Fraction(27685927951126502897398849, 11805916207174113034240000)
    assert down[-1] == Fraction(511917922433604033743, 576460752303423488000)
    x = _floats(stream)
    np.testing.assert_allclose(betting_eprocess(x, 1 / 3), _floats(up), rtol=1e-13)
    np.testing.assert_allclose(
        betting_eprocess(x, 0.75, alternative="less"), _floats(down), rtol=1e-13
    )


def test_in_blocks_betting_eprocess_is_the_recursion_maxima_computes_in_rationals() -> None:
    """Four blocks of a design whose candidate share is 2/5, read after a burned period, at the
    contrast 1/10: each side's float e-process is the rational recursion on ``D R`` and
    ``D (1 - R)``, whose last values Maxima prints."""
    rho, contrast = Fraction(2, 5), Fraction(1, 10)
    blocks = [(True, Fraction(7, 10)), (False, Fraction(1, 2)), (True, Fraction(9, 10))]
    blocks.append((False, Fraction(1, 5)))
    floor = 1 / (1 - rho)

    def weight(ran: bool) -> Fraction:
        return 1 / rho if ran else -1 / (1 - rho)

    up = _exact([(weight(ran) * r - contrast) / (floor + contrast) for ran, r in blocks])
    down = _exact([(weight(ran) * (1 - r) + contrast) / (floor - contrast) for ran, r in blocks])
    assert up[-1] == Fraction(6316734854960785956014539, 5552432389277184163840000)
    assert down[-1] == Fraction(6151853195784891618980003, 6867540479152152903680000)
    ran = np.array([b[0] for b in blocks])
    reward = np.array([[0.25, float(r)] for _, r in blocks])
    batch = BlockBatch(reward, ran, np.where(ran, 0.4, 0.6))
    np.testing.assert_allclose(betting_eprocess(batch, 0.1, burn_in=1), _floats(up), rtol=1e-13)
    np.testing.assert_allclose(
        betting_eprocess(batch, 0.1, alternative="less", burn_in=1), _floats(down), rtol=1e-13
    )


def test_in_blocks_betting_eprocess_is_the_gate_s_deploy_and_harm_evidence() -> None:
    """Fed the same blocks, a gate in blocks holds as its DEPLOY evidence at ``delta`` and its harm
    evidence at ``delta_harm`` what ``betting_eprocess`` returns at the contrasts ``delta`` and
    ``-delta_harm``: a blocked stream is read with the gate's own increments."""
    config = GateConfig(
        delta=0.03,
        delta_harm=0.02,
        min_effect=0.02,
        horizon=10**6,
        rho=0.3,
        block_length=4,
        burn_in=1,
    )
    rng = np.random.default_rng(20261209)
    ran = rng.random(80) < config.rho
    batch = BlockBatch(rng.random((80, 4)), ran, np.where(ran, config.rho, 1.0 - config.rho))
    gate = DeploymentGate({"z": PLAN}, config)
    gate.update({"z": batch})
    assert gate.mode("z") == "experiment"
    zone = gate._zones["z"]
    deploy = betting_eprocess(batch, config.delta, burn_in=config.burn_in)
    harm = betting_eprocess(batch, -config.delta_harm, alternative="less", burn_in=config.burn_in)
    assert math.log(deploy[-1]) == pytest.approx(zone.improvement.log_mixture, rel=1e-12, abs=1e-12)
    assert math.log(harm[-1]) == pytest.approx(zone.harm.log_mixture, rel=1e-12, abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(1, 9),
    low=st.floats(0.0, 1.0),
    high=st.floats(0.0, 1.0),
    share=st.floats(0.01, 0.99),
    gap=st.floats(0.0, 0.3),
    at_the_mean=st.booleans(),
    alternative=st.sampled_from(["greater", "less"]),
)
def test_betting_eprocess_keeps_ville_s_bound_over_every_path_of_a_short_stream(
    n: int, low: float, high: float, share: float, gap: float, at_the_mean: bool, alternative: str
) -> None:
    """Every path of ``n`` draws of ``high`` with probability ``share``, else ``low``, its mean
    ``mu``: at a mean ``m`` on the null's side of ``mu``, ``mu + gap`` for ``"greater"`` and
    ``mu - gap`` for ``"less"``, the e-process's mean at ``n`` is at most 1, and 1 at ``m = mu``;
    and it ever reaches ``c`` with probability at most ``1 / c``."""
    mu = (1.0 - share) * low + share * high
    shift = 0.0 if at_the_mean else gap
    m = mu + shift if alternative == "greater" else mu - shift
    assume(0.01 < m < 0.99)
    mean, crossed = 0.0, dict.fromkeys(LEVELS, 0.0)
    for bits in itertools.product((False, True), repeat=n):
        k = sum(bits)
        prob = share**k * (1.0 - share) ** (n - k)
        e = betting_eprocess(np.where(bits, high, low), m, alternative=alternative)
        mean += prob * e[-1]
        for c in LEVELS:
            crossed[c] += prob * (e.max() >= c)
    assert mean <= 1.0 + 1e-9
    if at_the_mean:
        assert mean == pytest.approx(1.0, rel=1e-9)
    assert all(p <= 1.0 / c + 1e-12 for c, p in crossed.items()), crossed


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(1, 8),
    rho=st.floats(0.1, 0.9),
    contrast=st.floats(-0.8, 0.8),
    seed=st.integers(0, 2**32 - 1),
)
def test_in_blocks_betting_eprocess_keeps_ville_s_bound_over_every_draw_of_the_design(
    n: int, rho: float, contrast: float, seed: int
) -> None:
    """Every draw of ``n`` blocks, each the candidate's with probability ``rho``. A block's read
    mean under the baseline is set by the draws before it, from a table, and under the candidate
    it is ``contrast`` more: the rewards depend on the past, and the draw is the only randomness.
    Both sides' e-processes at ``contrast`` then have mean 1 at the last block, and each ever
    reaches ``c`` with probability at most ``1 / c``."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(max(0.0, -contrast), min(1.0, 1.0 - contrast), size=(n, 2**n))
    mean = {"greater": 0.0, "less": 0.0}
    crossed = {(side, c): 0.0 for side in mean for c in LEVELS}
    for bits in itertools.product((False, True), repeat=n):
        k = sum(bits)
        prob = rho**k * (1.0 - rho) ** (n - k)
        past = [sum(b << i for i, b in enumerate(bits[:j])) for j in range(n)]
        read = np.clip([base[j, past[j]] + (contrast if bits[j] else 0.0) for j in range(n)], 0, 1)
        ran = np.array(bits)
        batch = BlockBatch(read[:, None], ran, np.where(ran, rho, 1.0 - rho))
        for side in mean:
            e = betting_eprocess(batch, contrast, alternative=side)
            mean[side] += prob * e[-1]
            for c in LEVELS:
                crossed[side, c] += prob * (e.max() >= c)
    assert mean == pytest.approx({"greater": 1.0, "less": 1.0}, rel=1e-9)
    assert all(p <= 1.0 / c + 1e-12 for (_, c), p in crossed.items()), crossed


@pytest.mark.parametrize(
    ("n", "root"), [(10, 0.5192389554896839), (40, 0.8455679994613595), (200, 0.9667711641790525)]
)
@pytest.mark.parametrize("resolution", [1e-3, 1e-4])
def test_confidence_sequence_on_ones_rounds_maxima_s_root_down_to_its_grid(
    n: int, root: float, resolution: float
) -> None:
    """On ``n`` ones the lower end after the last is the root of ``(1/12) sum_k (1 - lam_k +
    lam_k / m)^n = 2 / alpha``, which Maxima finds to 30 digits: the sequence reports the grid mean
    at or below it, within one step. Nothing bets the mean below 1, so the upper end stays 1."""
    lower, upper = confidence_sequence(np.ones(n), ALPHA, resolution=resolution)
    assert lower[-1] <= root < lower[-1] + resolution
    assert upper[-1] == 1.0


def _ends_check(stream: np.ndarray | BlockBatch, grid: np.ndarray, burn_in: int) -> None:
    """At each tenth of the stream: the lower end is the largest grid mean the ``"greater"``
    e-process has reached ``2 / alpha`` at, then or before, and the upper end the smallest the
    ``"less"`` one has; the range's own end where there is none. Both move only inward."""
    lower, upper = confidence_sequence(stream, ALPHA, burn_in=burn_in)
    assert np.all(np.diff(lower) >= 0.0)
    assert np.all(np.diff(upper) <= 0.0)
    ends = (-1.0, 1.0) if isinstance(stream, BlockBatch) else (0.0, 1.0)

    def peak(m: float, side: str, t: int) -> float:
        e = betting_eprocess(stream, m, alternative=side, burn_in=burn_in)
        return float(e[: t + 1].max())

    for t in np.linspace(0, lower.size - 1, 10).astype(int):
        if lower[t] == ends[0]:
            assert peak(grid[0], "greater", t) < 2.0 / ALPHA
        else:
            i = int(np.flatnonzero(grid == lower[t])[0])
            assert peak(grid[i], "greater", t) >= 2.0 / ALPHA
            assert i + 1 == grid.size or peak(grid[i + 1], "greater", t) < 2.0 / ALPHA
        if upper[t] == ends[1]:
            assert peak(grid[-1], "less", t) < 2.0 / ALPHA
        else:
            i = int(np.flatnonzero(grid == upper[t])[0])
            assert peak(grid[i], "less", t) >= 2.0 / ALPHA
            assert i == 0 or peak(grid[i - 1], "less", t) < 2.0 / ALPHA


def test_confidence_sequence_ends_are_the_last_grid_means_the_eprocesses_rejected() -> None:
    """On 400 Beta(2, 5) observations and on 300 blocks: the exact set of means neither e-process
    has rejected lies within ``[lower, upper]``, one grid step at most from each end."""
    rng = np.random.default_rng(20261210)
    _ends_check(rng.beta(2.0, 5.0, 400), np.linspace(0.0, 1.0, 1001)[1:-1], 0)
    ran = rng.random(300) < 0.4
    reward = np.clip(rng.normal(np.where(ran, 0.6, 0.45)[:, None], 0.1, (300, 3)), 0.0, 1.0)
    batch = BlockBatch(reward, ran, np.where(ran, 0.4, 0.6))
    _ends_check(batch, np.linspace(-1.0, 1.0, 2001), 1)


def _ar1_blocks(rng: np.random.Generator, blocks: int, rho: float, tau: float) -> BlockBatch:
    """Blocks of 5 periods of the state ``s' = s / 2 + v / 2``, ``v = (1 - tau) w + tau u``, ``w``
    uniform on ``[0, 1]`` and ``u`` 1 in a candidate block, 0 in a baseline one; the reward is the
    state after each period, and the state runs on across blocks. Read after 2 burned periods,
    the contrast is ``tau (1 - mean(1/8, 1/16, 1/32)) = 89 tau / 96`` in every block, whatever the
    state it starts in."""
    candidate = rng.random(blocks) < rho
    v = (1.0 - tau) * rng.random(blocks * 5) + tau * np.repeat(candidate.astype(float), 5)
    reward, _ = lfilter([0.5], [1.0, -0.5], v, zi=[0.5 * rng.random()])
    return BlockBatch(reward.reshape(blocks, 5), candidate, np.where(candidate, rho, 1.0 - rho))


@pytest.mark.parametrize(
    ("case", "seed"),
    [
        ("iid Bernoulli(1/2)", 20261211),
        ("blocked AR(1) A/A", 20261212),
        ("blocked AR(1) 0.2", 20261213),
    ],
)
def test_confidence_sequence_leaves_the_mean_out_at_most_alpha_over_2000_streams_of_5000(
    case: str, seed: int
) -> None:
    """2000 streams of 5000: i.i.d. Bernoulli(1/2) observations, or blocks of AR(1) draws, as
    alike under the two policies (contrast 0, ``rho = 1/2``) or with the candidate's input ``tau =
    0.2`` (contrast 89/480, ``rho = 1/4``). The set of means neither e-process has rejected, which
    ``[lower, upper]`` holds (above), ever leaves the true mean out -- either e-process at it
    reaches ``2 / alpha`` by the last observation -- on at most ``alpha`` plus three standard
    errors of them. On the first two, ``[lower, upper]`` leaves it out only where that set
    does."""
    rng = np.random.default_rng(seed)
    streams, length = 2000, 5000
    missed = 0
    for path in range(streams):
        if case == "iid Bernoulli(1/2)":
            stream, mean, burn_in = (rng.random(length) < 0.5).astype(float), 0.5, 0
        elif case == "blocked AR(1) A/A":
            stream, mean, burn_in = _ar1_blocks(rng, length, 0.5, 0.0), 0.0, 2
        else:
            stream, mean, burn_in = _ar1_blocks(rng, length, 0.25, 0.2), 89 / 480, 2
        out = any(
            betting_eprocess(stream, mean, alternative=side, burn_in=burn_in).max() >= 2.0 / ALPHA
            for side in ("greater", "less")
        )
        missed += out
        if path < 2:
            lower, upper = confidence_sequence(stream, ALPHA, burn_in=burn_in)
            assert out or not np.any((lower > mean) | (upper < mean))
    assert missed / streams <= ALPHA + 3.0 * math.sqrt(ALPHA * (1.0 - ALPHA) / streams)


def _self_consistent(e: np.ndarray, alpha: float, chosen: np.ndarray) -> bool:
    size = int(chosen.sum())
    return size > 0 and bool(np.all(e[chosen] >= e.size / (alpha * size)))


E_VALUES = st.lists(
    st.one_of(st.floats(0.0, 400.0), st.just(0.0), st.just(math.inf)), min_size=1, max_size=8
)


@settings(max_examples=60, deadline=None)
@given(e=E_VALUES, alpha=st.floats(0.01, 0.5))
def test_ebh_rejects_the_largest_self_consistent_set(e: list[float], alpha: float) -> None:
    """Over every subset of ``K`` nulls: e-BH rejects the largest set each of whose e-values is at
    least ``K / (alpha R)``, ``R`` its size, and nothing where no set is."""
    values = np.array(e)
    sets = [np.array(mask) for mask in itertools.product((False, True), repeat=values.size)]
    sizes = [int(s.sum()) for s in sets if _self_consistent(values, alpha, s)]
    rejected = ebh(values, alpha)
    if not sizes:
        assert not rejected.any()
    else:
        assert int(rejected.sum()) == max(sizes)
        assert _self_consistent(values, alpha, rejected)


@settings(max_examples=60, deadline=None)
@given(e=E_VALUES, data=st.data(), alpha=st.floats(0.01, 0.5))
def test_ebh_bounds_each_false_discovery_share_by_alpha_e_over_k(
    e: list[float], data: st.DataObject, alpha: float
) -> None:
    """Whichever nulls are true, the share of e-BH's rejections that are true nulls is at most
    ``alpha / K`` times the sum of their e-values: the pointwise bound whose mean, each true
    null's e-value averaging at most 1, bounds the false discovery rate by ``alpha``."""
    values = np.array(e)
    true = np.array(data.draw(st.lists(st.booleans(), min_size=values.size, max_size=values.size)))
    rejected = ebh(values, alpha)
    if rejected.any():
        share = (rejected & true).sum() / rejected.sum()
        assert share <= alpha / values.size * values[true].sum() + 1e-12


def test_betting_eprocess_past_a_float_s_range_is_inf() -> None:
    lots = betting_eprocess(np.ones(5000), 0.01)
    assert np.isinf(lots[-1])
    assert np.all(lots[1:] >= lots[:-1])


def test_an_empty_stream_reads_nothing() -> None:
    assert betting_eprocess(np.array([]), 0.5).shape == (0,)
    lower, upper = confidence_sequence(np.array([]))
    assert lower.shape == upper.shape == (0,)


_BLOCKS = BlockBatch(np.full((3, 2), 0.5), np.array([True, False, True]), np.full(3, 0.5))


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda: betting_eprocess([0.2, 1.5], 0.5), ValueError, "lie in"),
        (lambda: betting_eprocess([0.2, np.nan], 0.5), ValueError, "not finite"),
        (lambda: betting_eprocess([[0.2]], 0.5), ValueError, "vector"),
        (lambda: betting_eprocess([0.2], 0.0), ValueError, "mean must lie"),
        (lambda: betting_eprocess([0.2], 1.0), ValueError, "mean must lie"),
        (lambda: betting_eprocess(_BLOCKS, 1.5), ValueError, "mean must lie"),
        (lambda: betting_eprocess([0.2], 0.5, alternative="two"), ValueError, "alternative"),
        (lambda: betting_eprocess([0.2], 0.5, burn_in=1), ValueError, "burn_in"),
        (lambda: betting_eprocess(_BLOCKS, 0.0, burn_in=2), ValueError, "burn_in"),
        (lambda: betting_eprocess(_BLOCKS, 0.0, burn_in=1.0), TypeError, "whole number"),
        (lambda: betting_eprocess(_BLOCKS, 0.0, burn_in=True), TypeError, "whole number"),
        (
            lambda: betting_eprocess(
                BlockBatch(np.full((2, 1), 0.5), np.array([True, True]), np.ones(2)), 0.0
            ),
            ValueError,
            "probability 1",
        ),
        (lambda: confidence_sequence([0.2], 0.0), ValueError, "alpha"),
        (lambda: confidence_sequence([0.2], 1.0), ValueError, "alpha"),
        (lambda: confidence_sequence([0.2], resolution=0.0), ValueError, "resolution"),
        (lambda: confidence_sequence([0.2], resolution=0.6), ValueError, "resolution"),
        (lambda: ebh([1.0, -0.5]), ValueError, "non-negative"),
        (lambda: ebh([1.0, np.nan]), ValueError, "non-negative"),
        (lambda: ebh([[1.0]]), ValueError, "vector"),
        (lambda: ebh([1.0], 0.0), ValueError, "alpha"),
    ],
)
def test_inputs_outside_the_contract_are_refused(call, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        call()
