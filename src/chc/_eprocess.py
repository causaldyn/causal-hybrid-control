"""The betting e-processes :mod:`chc.gate` reads, in NumPy alone.

An e-process here is the mixture, with equal weights, over the twelve constant bets
``lam_k = 0.9 * 2^-k`` of the wealth ``prod_t (1 + lam_k Y_t)``, each increment ``Y_t`` scaled so
that ``Y_t >= -1``. While every increment's mean given the past is at most 0, each wealth is a test
supermartingale, and so is the mixture: by Ville's inequality it ever reaches ``1 / alpha`` with
probability at most ``alpha``. :class:`_Evidence` and :class:`_RestartEvidence` keep a zone's
wealth from batch to batch, :func:`_ebh` reads e-BH over the zones, and :func:`_log_eprocess` and
:func:`_sequence` read one stream's e-process after each increment and the means it has not
rejected, for :func:`chc.gate.betting_eprocess` and :func:`chc.gate.confidence_sequence`. This
module imports nothing from ``chc``, and nothing but NumPy.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import NDArray

_Array = NDArray[np.float64]

_BETS = 0.9 * 2.0 ** -np.arange(12)  # constant bets, mixed with equal weight
_LOG_BETS = math.log(_BETS.size)
# the grid means times bets one chunk of a confidence sequence reads at once: 8 MB a float array
_CHUNK = 1 << 20


def _ebh(log_e: _Array, alpha: float) -> NDArray[np.bool_]:
    """e-BH on log e-values: each ``e_k >= K / (alpha r*)``, where
    ``r* = max{r : e_(r) >= K / (alpha r)}`` and ``e_(r)`` is the ``r``-th largest."""
    k = log_e.size
    ranks = np.arange(1, k + 1)
    ok = np.sort(log_e)[::-1] >= np.log(k / (alpha * ranks))
    if not ok.any():
        return np.zeros(k, dtype=bool)
    r = int(np.max(ranks[ok]))
    return log_e >= math.log(k / (alpha * r))


def _epoch_weight(epoch: int) -> float:
    return 0.9 if epoch == 1 else 0.1 / ((epoch - 1) * epoch)


class _Evidence:
    """A mixture over evidence epochs of mixtures over constant bets: one test supermartingale.

    Epoch ``k`` carries weight ``0.9`` for ``k = 1`` and ``0.1 / ((k - 1) k)`` after, which sum to
    1, and an epoch not yet opened counts at its initial value 1. A drift alarm zeroes the current
    epoch -- a nonnegative supermartingale may always drop to zero -- and opens the next, so
    evidence from before a change never supports a decision after it.
    """

    def __init__(self) -> None:
        self.epoch = 1
        self.log_wealth = np.zeros(_BETS.size)

    def add(self, increments: _Array) -> None:
        self.log_wealth += np.log1p(np.multiply.outer(increments, _BETS)).sum(axis=0)

    def restart(self) -> None:
        self.epoch += 1
        self.log_wealth[:] = 0.0

    @property
    def log_mixture(self) -> float:
        return float(functools.reduce(np.logaddexp, self.log_wealth)) - _LOG_BETS

    @property
    def log_value(self) -> float:
        unopened = 0.1 / self.epoch  # the weights of every later epoch, summed
        return float(
            np.logaddexp(math.log(_epoch_weight(self.epoch)) + self.log_mixture, math.log(unopened))
        )


class _RestartEvidence:
    """A deployed zone's rollback evidence started again every ``every`` increments and never
    discarded: ``N_t = sum_k w_k E_k(t)``, ``E_k`` the mixture over constant bets started at
    increment ``(k - 1) every``, 1 before it. Each ``E_k`` is a test supermartingale under the
    rollback's null, and the weights sum to at most 1, so ``N_t`` is one test supermartingale, and
    Ville's inequality bounds the chance that it ever reaches ``1 / alpha_harm`` by
    ``alpha_harm``. Per bet the started e-processes add up to ``A_t = (A_(t-1) + w_t)(1 + lam
    Y_t)``, ``w_t`` the weight of a start at ``t`` and 0 elsewhere, so the memory is one number a
    bet however many starts there are.

    The weights are the drift alarm's epochs', or, over a ``horizon``, ``1 / ceil(horizon /
    every)`` for each start within it and none after it. A start not yet opened counts at its
    initial value 1. A drift alarm retires a deployed zone, so this evidence is never started
    again as an epoch."""

    def __init__(self, every: int, horizon: int | None) -> None:
        self.every = every
        self.starts = None if horizon is None else -(-horizon // every)
        self.read = 0  # increments read since the DEPLOY
        self.opened = 0
        self.log_wealth = np.full(_BETS.size, -np.inf)

    def _weight(self, start: int) -> float:
        return _epoch_weight(start) if self.starts is None else 1.0 / self.starts

    def add(self, increments: _Array) -> None:
        done = 0
        while done < increments.size:
            if self.read % self.every == 0 and (self.starts is None or self.opened < self.starts):
                self.opened += 1
                self.log_wealth = np.logaddexp(self.log_wealth, math.log(self._weight(self.opened)))
            stop = min(increments.size, done + self.every - self.read % self.every)
            terms = np.log1p(np.multiply.outer(increments[done:stop], _BETS))
            self.log_wealth = self.log_wealth + terms.sum(axis=0)
            self.read += stop - done
            done = stop

    @property
    def log_value(self) -> float:
        if self.starts is None:
            unopened = 1.0 if self.opened == 0 else 0.1 / self.opened
        else:
            unopened = (self.starts - self.opened) / self.starts
        mixture = float(functools.reduce(np.logaddexp, self.log_wealth)) - _LOG_BETS
        return float(np.logaddexp(mixture, math.log(unopened))) if unopened > 0.0 else mixture


def _log_eprocess(increments: _Array) -> _Array:
    """The mixture's log after each increment: what :class:`_Evidence` holds in one epoch, read
    after every increment rather than after a batch."""
    wealth = np.cumsum(np.log1p(np.multiply.outer(increments, _BETS)), axis=0)
    return np.logaddexp.reduce(wealth, axis=1) - _LOG_BETS


def _sequence(
    above: tuple[_Array, _Array],
    below: tuple[_Array, _Array],
    grid: _Array,
    ends: tuple[float, float],
    alpha: float,
) -> tuple[_Array, _Array]:
    """After each observation, the lower and the upper end of the grid's means at which neither
    one-sided e-process has reached ``2 / alpha``, then or before.

    ``above = (z, f)``: at a mean ``m`` the e-process that bets on a mean above ``m`` reads the
    increment ``(z - m) / (f + m)``. ``below = (z, f)``: the one that bets on a mean below it reads
    ``(z + m) / (f - m)``. Each ``z >= -f``, so each increment is at least -1 at every grid mean.
    Each factor ``1 + lam Y`` of the first is nonincreasing in ``m``, and of the second
    nondecreasing, so the first has reached its level at every mean below one it has reached it
    at, and the second at every mean above. The lower end is the largest grid mean the first has
    reached it at, ``ends[0]`` while there is none; the upper end is the smallest the second has,
    ``ends[1]`` while there is none. Both are rounded outward to the grid, and a lower end above the
    upper says that no mean is left.

    A mean either e-process has reached its level at is not read again: the grid means read are
    those between the two ends, so the work shrinks as the interval does."""
    up, up_floor = above
    down, down_floor = below
    level = math.log(2.0 / alpha)
    lower, upper = np.empty(up.size), np.empty(up.size)
    wealth = np.zeros((2, grid.size, _BETS.size))  # log wealth per side, grid mean and bet
    low, high = -1, grid.size  # the last grid mean reached from below, the first from above

    def ends_at(lows: NDArray[np.int64], highs: NDArray[np.int64]) -> tuple[_Array, _Array]:
        at_low = np.where(lows >= 0, grid[np.maximum(lows, 0)], ends[0])
        at_high = np.where(highs < grid.size, grid[np.minimum(highs, grid.size - 1)], ends[1])
        return at_low, at_high

    t = 0
    while t < up.size:
        if high - low <= 1:  # no grid mean left between the ends: they stay where they are
            lower[t:], upper[t:] = ends_at(np.array([low]), np.array([high]))
            break
        alive = slice(low + 1, high)
        m = grid[alive]
        stop = min(up.size, t + max(1, _CHUNK // (m.size * _BETS.size)))
        rises = (up[t:stop, None] - m) / (up_floor[t:stop, None] + m)
        falls = (down[t:stop, None] + m) / (down_floor[t:stop, None] - m)
        reached = []
        for side, increments in enumerate((rises, falls)):
            path = wealth[side, alive] + np.cumsum(np.log1p(increments[..., None] * _BETS), axis=0)
            wealth[side, alive] = path[-1]
            reached.append(np.logaddexp.reduce(path, axis=2) - _LOG_BETS >= level)
        from_below, from_above = reached
        last = m.size - 1 - np.argmax(from_below[:, ::-1], axis=1)
        lows = np.where(from_below.any(axis=1), low + 1 + last, -1)
        highs = np.where(from_above.any(axis=1), low + 1 + np.argmax(from_above, axis=1), grid.size)
        lows = np.maximum.accumulate(np.maximum(lows, low))
        highs = np.minimum.accumulate(np.minimum(highs, high))
        lower[t:stop], upper[t:stop] = ends_at(lows, highs)
        low, high = int(lows[-1]), int(highs[-1])
        t = stop
    return lower, upper
