"""Readings of the channels at the corners of a box of their coefficients, for a robust split.

A channel's effect identified only to an interval, ``lower <= coefficient <= upper``, gives no
single reading for :func:`chc.allocation.allocate`. :func:`box_readings` turns the box into the
readings that :func:`chc.allocation.minimax_allocate` and :func:`chc.allocation.cvar_allocate`
take: one per vertex.

Why the vertices suffice for the least worst regret. Under a reading with coefficients ``c`` a
split ``s`` regrets ``max_s' sum_i c_i g_i(s'_i) - sum_i c_i g_i(s_i)``: a maximum of functions
linear in ``c``, less a linear one. That is convex in ``c``, so over a box its maximum sits at a
vertex, for every split. The worst regret over the box is therefore the worst over its vertices,
and the minimax split over the vertices is the minimax split over the box. The argument needs the
curves and kernels fixed; a box on a saturation or carryover parameter enters non-linearly, and
its worst need not sit at a vertex, so only coefficients are boxed here. It also needs each
reading's best to be exact, which :func:`chc.allocation.allocate` gives on concave curves.

``validation/effect_box_vertex.mac`` derives the best return of two Michaelis-Menten channels in
closed form, ``V(c) = c_1 + c_2 - (sqrt(c_1 K_1) + sqrt(c_2 K_2))^2 / (B + K_1 + K_2)``, and its
Hessian in ``c``: determinant 0, trace positive, so convex.

Novelty: none; this is the vertex property of a convex function on a polytope, applied to the
robust allocation of Ben-Tal and Nemirovski's interval uncertainty.

Failure modes: the number of readings doubles with each channel whose interval is open, so more
than :data:`MAX_OPEN` open channels are refused; the guarantee is for the box only, and says
nothing of a truth outside it; on S-shaped curves a reading's best is a search's, and the worst
regret read against it may be low (:attr:`chc.allocation.MinimaxAllocation.stopped`).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from chc.response import Channel

__all__ = ["MAX_OPEN", "box_readings"]

#: The most channels with an open interval a box may have: 2**6 = 64 readings.
MAX_OPEN = 6


def box_readings(
    channels: Sequence[Channel], lower: ArrayLike, upper: ArrayLike
) -> tuple[tuple[Channel, ...], ...]:
    """One reading of ``channels`` per vertex of the box ``lower <= coefficient <= upper``.

    Each reading is the channels with their kernels and curves unchanged and each coefficient at
    one end of its interval; a channel with ``lower == upper`` keeps that one value, so a box of
    ``k`` open intervals gives ``2**k`` readings, and a degenerate box one: the plug-in reading.

    Raises:
        ValueError: on bounds of another length than ``channels``, a bound that is not finite, a
            lower bound above its upper one, no channels, or more than :data:`MAX_OPEN` open
            intervals.
    """
    channels = tuple(channels)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not channels:
        raise ValueError("no channels to box")
    if lo.shape != (len(channels),) or hi.shape != (len(channels),):
        raise ValueError(
            f"lower and upper must each hold one bound a channel, {len(channels)}; "
            f"got {lo.shape} and {hi.shape}"
        )
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("every bound must be finite")
    if np.any(lo > hi):
        raise ValueError(f"a lower bound is above its upper one: {lo} > {hi}")
    ends = [(a,) if a == b else (a, b) for a, b in zip(lo.tolist(), hi.tolist(), strict=True)]
    open_count = sum(len(e) == 2 for e in ends)
    if open_count > MAX_OPEN:
        raise ValueError(
            f"{open_count} open intervals make {2**open_count} readings; at most {MAX_OPEN} "
            f"({2**MAX_OPEN}) are read"
        )
    return tuple(
        tuple(Channel(ch.kernel, ch.curve, c) for ch, c in zip(channels, vertex, strict=True))
        for vertex in itertools.product(*ends)
    )
