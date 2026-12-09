"""A deployment gate that can be read at any time: per zone, a candidate policy runs in shadow of
the baseline until the evidence says deploy, hold, experiment or roll back.

The baseline acts, and each decision is logged with its propensity. After every batch -- every
fifteen minutes, or every decision -- :meth:`DeploymentGate.update` returns a :data:`Verdict` per
zone:

* ``"deploy"``: the candidate beats the baseline by more than ``delta``;
* ``"hold"``: the candidate is worse than the baseline by more than ``delta_harm`` and retires, or
  the zone's channel drifted and its evidence starts again;
* ``"experiment"``: shadow evidence would come too slowly, so the zone logs under a mixture of the
  two policies, which bounds both weights;
* ``"rollback"``: a deployed candidate turned out worse than the baseline, or its channel drifted;
* ``"shadow"``: not yet, or, with a futility stop, no longer in an experiment whose candidate is
  not worth ``min_effect``.

Each verdict is an e-process crossing a threshold: a mixture over constant bets of
``prod(1 + lam Y_t)``, with ``Y_t`` a decision's weighted contrast less the margin, scaled so that
``Y_t >= -1``. Only the baseline's weight needs a bound, and the logging design supplies it
(Waudby-Smith et al. 2024, ACM/IMS Journal of Data Science 1(3), doi:10.1145/3643693). Across
zones, e-BH over e-values that freeze when their zone stops gathering keeps the false-deploy rate
at every read (Wang, Dandapanthula and Ramdas 2025, arXiv:2502.08539).

What the guarantee needs, and the gate cannot check:

* **Propensities logged at decision time.** A behaviour law fitted to the logs afterwards, as
  :func:`chc.offpolicy.fit_behavior_policy` does, took a lab gate's type-I error from 0.013 to
  1.000. The gate takes the logged propensity and refuses a batch whose propensities are not those
  of the policy it asked to log, but it cannot tell a logged propensity from a refitted one. A
  :class:`DecisionLog` is the record that carries it: read back from storage, it refuses a record
  that does not say which version it is, or lacks a field, rather than filling one in.
* **No spillover between zones**: each zone's null holds given every zone's past.
* **No carryover**: a decision's reward does not depend on earlier decisions. On a plant with
  memory, per-decision increments certify the myopic contrast; in the lab they deployed, with
  probability 1.000, a candidate that was +0.029 better myopically and -0.010 worse in the long run.
  On such a plant, run the gate in blocks (below), or estimate a plan's value with
  :func:`chc.evaluation.evaluate_plan`. Without blocks the gate tests for carryover of order up to
  ``GateConfig.carryover_lags``, 5 by default: the logged actions are randomised, so a reward that
  correlates with the score ``(candidate - baseline) / logged`` of a decision ``k`` back reads that
  decision. The check reads within each of the zone's modes, shadow, experiment and deployed, and
  not across a switch between them. It logs one warning per zone, ``gate_carryover``, naming the
  lag and the block design, and moves no verdict. Over 200 paths of 6000 decisions, an action that
  pays 0.4 now and costs 0.6 one, three or five decisions on was warned of on every path, at a
  median of 150 decisions, and deployed on every path as before; with no late cost, or none at
  all, or a reward common to both actions that persists as an AR(0.95), it warned on 0.040 to
  0.070 of them, and on 0.020 to 0.045 with a candidate that always takes the action and is
  deployed. A carryover past the lags read is not seen: at seven decisions on, 0.035. A
  candidate that takes one action for certain logs no randomised action once deployed, so the
  check reads only the decisions before: a cost of 0.3 one or three decisions on was warned of
  on 0.67 and 0.70 of 100 paths.
* **Rewards in** ``[0, 1]``.
* **A contrast that holds still.** A DEPLOY rejects the null that every decision's contrast, given
  the past, is at most ``delta``: it says the candidate beat the baseline over the decisions read,
  not that it still does. A candidate +0.06 better for its first 3000 decisions and -0.06 worse for
  the next 3000, even on average, was deployed in the first half on 200 of 200 paths, and the
  rollback e-process had caught the turn on 3 of them by the end; started again every 250
  decisions (below), on 185.

**Plants with memory: the gate in blocks** (*experimental*). With ``GateConfig(block_length=L,
burn_in=b)``, a zone's evidence comes from an experiment on policies, not on decisions: each block
of ``L`` periods draws one policy, the candidate with probability ``rho``, runs it for the whole
block, and logs the probability of that draw. A :class:`BlockBatch` carries the blocks. The gate
drops the first ``b`` periods of each block, averages the reward over the last ``r = L - b``, and
weighs the block by the inverse of its logged probability. One block is one increment of the same
e-processes, and e-BH reads them as before. The inference is design-based: the only randomness it
uses is the gate's own draw, so the dependence between one zone's blocks does not matter (Bojinov
and Shephard 2019; Ham, Bojinov, Lindon and Tingley 2026). What a DEPLOY then claims is that the
candidate's mean reward over the read periods beats the baseline's by more than ``delta``, block by
block, given everything before the block.

* **Carryover of order** ``p <= b`` (a reward depends on the decisions of the last ``p`` periods
  only; Bojinov and Shephard's ``m``-period causal impact): the read periods see only their own
  block's policy, so the contrast is the sustained one, that of running the candidate rather than
  the baseline for good.
* **Geometric memory**: a plant whose expected reward ``t`` periods after a policy takes over lies
  within ``C a^t`` of that policy's long-run value ``V``, whatever the state it took over in. The
  block's contrast then lies within ``2 C a^b (1 - a^r) / (r (1 - a))``, of order ``a^b``, of
  ``V_new - V_base`` (``validation/gate_block_contrast.mac``), and a DEPLOY claims only
  ``V_new - V_base > delta`` less that bias: ``delta`` must cover it. On the lab's plant above
  (``a = 0.9``), with ``r = 10``, the block's contrast is +0.014 from a start at 0.2, the
  stationary mean under ``rho = 0.5``, and +0.062 from one at -1.1: the wrong sign. With
  ``b = 40`` it lies between -0.0115 and -0.0069 for every start in ``[-1.1, 1.5]``, against
  -0.0096 in the long run, and the gate in blocks deployed the candidate on 5 of 1000 paths of
  20 000 periods, where without blocks it deployed on every path.
* **A carryover check** (*experimental*), with ``GateConfig(check_burn_in=True)``. Carryover of
  order at most ``b`` leaves a block's read mean unmoved by the draw of the block before, which the
  design drew independently of everything else, so the gate can test it on its own data. The
  experiment's blocks pair up in the order they run, and each pair bets on its first block's score
  ``s`` against ``R - c``: its second block's read mean less the mean read of that block's policy
  over the earlier pairs. While the null holds each factor has mean 1, whatever the rewards'
  dependence: the randomisation test of Liu and Zhong (2026, arXiv:2602.23257, Theorem 4.1), read
  after every pair at level 0.05 by Ville's inequality (``validation/gate_centred_increment.mac``).
  It logs one warning per zone, ``gate_carryover``, that says to raise ``burn_in``, and moves no
  verdict. Fed every block of 2000, under carryover of order 3 in blocks of 5 with 1 burned and a
  cost of 0.6 three periods on, it warned on 400 of 400 paths after a median of 72 blocks, and at a
  cost of 0.1, which moves the read mean by 0.05, after a median of 517; with ``b >= p``, on 1 of
  400 in each of three settings. Under a stock ``m' = 0.9 m + 0.1 u`` in blocks of 50 it warned on
  381 of 400 paths with 10 burned, and on none with 40. It reads only a carryover that moves the
  read mean, and a DEPLOY can come first: on the plant of order 3, where the read periods' contrast
  is +0.1 and the sustained one -0.2, the gate deployed on 204 of 400 paths, 5 of them with no
  warning before.
* A block is one increment however long it is, and its burned periods read nothing. Under
  carryover of order 1, a candidate +0.3 better sustained was deployed after a median of 562
  periods in blocks of 2 with 1 burned, 978 in blocks of 5 with 1 burned, and 1288 in blocks of 5
  with 4 burned.
* **The rollback in blocks** (*experimental*). Deployed, a zone runs the candidate in every block,
  so its rollback e-process has no baseline block to read, and only a drift alarm rolls it back.
  With ``GateConfig(rollback_baseline_share=q)`` each deployed block runs the baseline with
  probability ``q`` instead, and logs it: the deployed zone is an experiment whose candidate share
  is ``1 - q``, and the rollback e-process reads the experiment's harm increments, after the
  burn-in and weighted by the inverse of the logged probability, centred with ``centred``
  against a level read from the deployed blocks alone, which starts again at the DEPLOY
  (``validation/gate_block_rollback.mac``). A ROLLBACK then claims, design-based, that the
  baseline beat the candidate by more than ``delta_harm`` over the blocks read since the DEPLOY.
  The share costs ``q`` times the candidate's sustained gain, on a plant whose reward is affine
  in its recent actions exactly. On the lab's plant, in blocks of 50 with 40 burned, read every 5
  blocks, the candidate 0.0096 worse in the long run was rolled back on none of 1000 paths of
  20 000 periods at ``q`` 0.1, 0.2 and 0.3, plain or centred; after it turned 0.157 worse, 40
  blocks after the DEPLOY, the centred rollback fired on 31%, 96.5% and 99.75% of 400 paths within
  360 blocks, after a median of 320, 215 and 155, and plain on 9%, 46% and 62%; without the share,
  on none. Each zone was deployed through the gate, by twenty blocks the candidate won outright: a
  level that went on reading those blocks' arm means fired on 14.75%, 52.5% and 86.75%. On a plant
  of order 1 whose candidate repays a cost of 0.2 one period on, exactly as good sustained, in
  blocks of 2, the rollback fired on at most 0.25% of 400 paths with one period burned, and on 30%
  to 100% with none: the burn-in must cover the carryover here too.

**A rollback that starts again** (*experimental*). With ``GateConfig(rollback_restart=0)``, the
default up to 1.6.0, a deployed zone's rollback e-process reads every decision since the DEPLOY,
blocks in blocks, and while the candidate is no worse each of its constant bets pays the margin
and the increments' variance at every decision, the larger bets most: in blocks of one period
whose read means are Bernoulli at 0.5, the baseline's blocks at ``q = 0.2``, centred, 5000 blocks
as good as the baseline left the largest bet at -965 nats on average, and a turn then meets bets
with nothing left to win. With ``GateConfig(rollback_restart=K)``, ``K = 250`` by default from
1.7.0, the rollback reads a mixture of e-processes started every ``K`` decisions after the
DEPLOY, blocks in blocks, each 1 until its start, and none discarded.
While no decision since the DEPLOY is worse than the baseline by more than ``delta_harm`` given
the past, each is a test supermartingale, and so is their mixture, whose weights sum to 1:
Ville's inequality bounds a wrong ROLLBACK by ``alpha_harm`` as before, on the same null. A
ROLLBACK then says that the baseline beat the candidate by more than ``delta_harm`` over the
decisions since one of the starts. The starts carry the drift alarm's epoch weights, 0.9 on the
first, so that a turn at the DEPLOY is read as before, or, with ``rollback_horizon=H``, the
weight ``1 / ceil(H / K)`` each up to ``H``. One number a bet carries the whole mixture. A drift
alarm still rolls a deployed zone back, and ``log_rollback`` in the gate's log records is the
mixture's, beside the ``rollback_restart`` and ``rollback_horizon`` it was read with. On the
plant above, read every 10 blocks, a candidate that turned 0.12 worse 0, 1000 or 5000 blocks
after its DEPLOY was rolled back within 3000 blocks of the turn on 0.925, 0.686 and 0.070 of
1000 paths at 0; started every 250 blocks with the epoch weights, on 0.929, 0.761 and 0.340;
with weights alike over 10 000 blocks, on 0.732, 0.790 and 0.770. Alike weights spread the first
start's 0.9 over the horizon, so they read a turn near the DEPLOY later: on the lab's turn 40
blocks after it, above, 0.53 of 400 paths where the epoch weights, like the rollback at 0, read
0.965. A candidate that did not turn was rolled back within 8000 blocks on 6 of 1000 paths
at 0 and with the epoch weights and on 4 alike, at an ``alpha_harm`` of 0.05; on the lab's
plant, on none of 1000 paths in each of its six cells at ``q`` 0.1, 0.2 and 0.3, plain or
centred, started every 250 or every 10 blocks with either weighting. Per decision, the contrast
that turns above was caught on 185 of 200 paths with the epoch weights and on 198 with weights
alike over 10 000 decisions, against 3 at 0.

**Centred increments** (*experimental*). Under the experiment's mixture the difference of the two
weights, ``D = w_new - w_base``, lies in ``[-1 / (1 - rho), 1 / rho]`` and has mean 0 given the
past, so a reward read less any level ``c`` set before its decision keeps the contrast:
``E[D (R - c)] = V_new - V_base``. With ``GateConfig(centred=True)`` the experiment reads each
reward less ``c = (1 - rho) m_new + rho m_base``, from the arms' earlier rewards in the experiment,
and scales its increments by the bounds ``D (R - c)`` meets: ``max(c / rho, (1 - c) / (1 - rho))``
below, ``max((1 - c) / rho, c / (1 - rho))`` above. It is the doubly robust increment of
Waudby-Smith et al. (2024), and the guarantees hold as before. Its second moment no longer carries
the reward's level: for read means ``mu + Delta u`` plus noise of variance ``s^2``, it is
``s^2 / (rho (1 - rho)) + Delta^2`` at the level's limit, against
``((1 - rho)(mu + Delta)^2 + rho mu^2 + s^2) / (rho (1 - rho))`` for the plain increment
(``validation/gate_centred_increment.mac``). In blocks of one period at ``mu = 0.5``, ``s = 0.05``
and ``Delta = 0.03``, the gate deployed on 200 of 200 paths after a median of 230.5 blocks, where
plain increments deployed on 25 within 3000. On the lab's plant, in blocks of 50 with 40 burned, a
candidate that acts 0, +0.030 better in the long run, was deployed on 36 of 200 paths within 20 000
periods and on 196 within 100 000, after a median of 41 500, against 2 and 6 plain; the candidate
0.0096 worse in the long run, on none of 1000 paths, against 5. A candidate whose read periods
still see the block before is deployed sooner too, at times before the carryover check has warned:
on the plant of order 3 above, on all 400 paths, 15 of them with no warning before; under the stock
in blocks of 10 with 5 burned, on 140 of 400 with no warning before, against 13 plain. Shadow and
deployed increments do not change: there the candidate's weight has no bound from the design. A
centred e-value is on another scale than a plain one, and each of the gate's log records says
which, under ``centred``.

**The e-processes on their own** (*experimental*). :func:`betting_eprocess` returns the gate's
e-process against a mean after every observation or block, for observations in ``[0, 1]`` or a
:class:`BlockBatch`; :func:`confidence_sequence` reads off it the means no e-process has rejected,
an interval that holds at any number of looks; and :func:`ebh` is the e-BH the gate reads over its
zones. In blocks both read the gate's own block increments, so the interval is design-based as
the gate's verdicts are. Each side of the sequence spends ``alpha / 2``, where a gate of one zone
spends all of ``alpha`` on its DEPLOY: the lower end needs more evidence to pass ``delta`` than
the DEPLOY does.

A zone's channel is watched through per-decision drift e-values. :func:`channel_drift_evalues`
reads them off the Gaussian dither a :class:`DecisionLog` records, and :class:`DriftAlarm` turns
them into an alarm outside the gate as well. Once the channel has moved, :func:`channel_move`
re-reads it off the same dither, :meth:`ChannelMove.price` puts the move in a plan's own cost, and
:meth:`ChannelMove.keep_or_replan` re-solves the plan on it and tests whether that pays.

A deployed model's one-step innovations are watched too (*experimental*): :class:`MissRateAlarm`
alarms when they leave a split-conformal radius more often than its calibration allows, and
:class:`OnlineRadius` moves a radius per horizon so that each horizon's long-run miss rate stays
near its target on any sequence. :class:`ConformalPessimism` moves a pessimism weight by the losses
its decisions realise, so that their mean stays near its target on any sequence on which a weight
high enough meets it, and :class:`ConformalHorizon` feeds that weight to a
:class:`chc.mpc.RecedingHorizon`'s ``lam_unc``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import numpy as np
from jax import Array
from numpy.typing import ArrayLike, NDArray
from scipy import special
from scipy.optimize import brentq

from chc._eprocess import (
    _BETS,
    _ebh,
    _epoch_weight,
    _Evidence,
    _log_eprocess,
    _RestartEvidence,
    _sequence,
)
from chc.claim import Claim, ClaimForm
from chc.frames import _real_numbers
from chc.misspecification import _mixture_weights
from chc.mpc import RecedingHorizon
from chc.plan import CausalPlan, DecisionWeight, _replanned
from chc.uncertainty import _as_written, _chi_square_mixture_survival, _conformal_rank

__all__ = [
    "BlockBatch",
    "ChannelMove",
    "ConformalHorizon",
    "ConformalPessimism",
    "DecisionLog",
    "DeploymentGate",
    "DriftAlarm",
    "GateConfig",
    "GateMode",
    "KeepOrReplan",
    "MissRateAlarm",
    "MovePrice",
    "OnlineRadius",
    "Verdict",
    "ZoneBatch",
    "ZonePlan",
    "betting_eprocess",
    "channel_drift_evalues",
    "channel_move",
    "confidence_sequence",
    "ebh",
]

_log = logging.getLogger(__name__)

Verdict = Literal["deploy", "shadow", "experiment", "hold", "rollback"]
GateMode = Literal["shadow", "experiment", "deployed", "retired"]

_Array = NDArray[np.float64]

_MATCH = 1e-6  # relative gap allowed between a logged propensity and the mode's
_DRIFT_BETS = 2.0 ** -np.arange(8)  # |theta|, in residual scales per dither scale
_DITHER_LEVEL = 1e-9  # a dither this far from its stated scale is a slip, not a draw
_CARRYOVER_FIRST = 100  # decisions before the carryover check first reads, then at every doubling
_CARRYOVER_LEVEL = 0.05  # a zone's chance of a false carryover warning over its whole run
# the largest level at which the null's noncentrality, all on W S's largest eigenvalue, is read
# least favourable: over 154 spectra of 2 to 11 directions, no split of it read a heavier tail at
# levels up to 0.25, and at 0.3 one read 0.010 more
_REPLAN_LEVEL = 0.2


def _vector(value: ArrayLike, name: str) -> _Array:
    array = np.array(_real_numbers(value, name), dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a vector, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} is not finite")
    array.setflags(write=False)
    return array


def _evalues(value: ArrayLike, name: str, size: int | None = None) -> _Array:
    """E-values as one row per decision and one column per detector."""
    evalues = np.array(_real_numbers(value, name), dtype=np.float64)
    if evalues.ndim == 1:
        evalues = evalues[:, None]
    rows = "decisions" if size is None else size
    if (
        evalues.ndim != 2
        or evalues.shape[1] == 0
        or (size is not None and evalues.shape[0] != size)
    ):
        raise ValueError(
            f"{name} must have shape ({rows},) or ({rows}, detectors), got {evalues.shape}"
        )
    if not (np.all(np.isfinite(evalues)) and np.all(evalues >= 0.0)):
        raise ValueError(f"{name} e-values must be finite and non-negative")
    evalues.setflags(write=False)
    return evalues


@dataclass(frozen=True)
class GateConfig:
    """What the gate tests, and at what level.

    ``delta`` is the improvement margin: a DEPLOY claims ``V_new - V_base > delta``. ``delta_harm``
    is the harm margin: a HOLD for harm or a ROLLBACK claims ``V_base - V_new > delta_harm``.
    ``alpha`` bounds the expected share of wrong DEPLOY decisions across zones, a zone rolled back
    since its DEPLOY still counted, ``alpha_harm`` each HOLD for harm and each ROLLBACK, and
    ``drift_arl`` is the average number of decisions between false drift alarms on an unchanged
    channel. ``rho`` is the candidate's share of the logging mixture in EXPERIMENT.

    ``min_effect``, the smallest improvement beyond ``delta`` worth deploying, and ``horizon``, the
    decisions per zone the gate may spend, decide when to switch to EXPERIMENT, and no guarantee
    depends on them.

    ``alpha_futility`` (*experimental*), unset by default, adds a futility stop: an experiment
    whose evidence says the candidate does not beat the baseline by ``delta + min_effect`` returns
    to shadow, and the zone no longer switches to EXPERIMENT until its channel drifts. Each stop is
    wrong, stopping a candidate that does beat the baseline by more than ``delta + min_effect``,
    with probability at most ``alpha_futility``.

    ``block_length`` (*experimental*), unset by default, runs the gate in blocks of that many
    periods, for a plant with memory (see :mod:`chc.gate`), and ``burn_in``, the periods at the
    start of each block that are not read, must be at least the plant's carryover order. In blocks,
    ``rho`` is the probability that a block runs the candidate, and ``horizon`` and the zones'
    :class:`ZonePlan` are not read.

    ``carryover_lags``, 5 by default, is how many lags the carryover check reads when the gate is
    not in blocks (see :mod:`chc.gate`); 0 turns it off. The check logs a warning and changes no
    verdict.

    ``check_burn_in`` (*experimental*), off by default, runs the carryover check of a gate in
    blocks: an exact test that a block's read mean does not move with the policy of the block
    before, which a ``burn_in`` short of the plant's carryover lets it do (see :mod:`chc.gate`). It
    too logs a warning and changes no verdict.

    ``centred`` (*experimental*), off by default, centres the experiment's increments: each reward
    is read less a level predicted from the zone's earlier decisions in the experiment, so that
    the reward's own level no longer adds to the increment's variance (see :mod:`chc.gate`). The
    guarantees do not change. Shadow and deployed increments do not change either, but for the
    deployed blocks below. The logged e-values are on another scale, and the gate's log records
    say which, under ``centred``.

    ``rollback_baseline_share`` (*experimental*), unset by default, keeps a randomised baseline in
    a deployed zone of a gate in blocks, so that its rollback reads evidence: each deployed block
    runs the baseline with this probability, and the rollback e-process reads the blocks' contrast
    after the burn-in, as the experiment does, with ``centred`` against a level the deployed
    blocks alone set (see :mod:`chc.gate`). Unset, a deployed zone runs the candidate in every
    block, and only a drift alarm rolls it back.

    ``rollback_restart`` (*experimental*), 250 by default, starts the rollback's evidence again
    every that many decisions after the DEPLOY, blocks in blocks, and discards none: the rollback
    e-process is a mixture of e-processes started at those times, each 1 until its start, so it
    reads a turn after a long good period from the turn on, where ``0`` reads every decision since
    the DEPLOY (see :mod:`chc.gate`). The guarantee does not change. The starts are weighted as
    the drift alarm's epochs are, 0.9 for the first and ``0.1 / ((k - 1) k)`` for the ``k``-th,
    or, with ``rollback_horizon`` (*experimental*), alike over the starts within that many
    decisions or blocks of the DEPLOY, and none after it: the first start then weighs less, and a
    turn at the DEPLOY is read later. Under the epochs' weights the rollback's e-value is never
    below the one read since the DEPLOY less 0.1, the later starts' share
    (``validation/gate_rollback_restart.mac``), so it rolls back wherever that one reaches
    ``1 / alpha_harm + 0.1``, and Ville's inequality bounds a wrong ROLLBACK as before. In blocks
    without a ``rollback_baseline_share`` the rollback has no evidence to start again, and reads
    as ``0`` does. Pass ``0`` to keep the reading of 1.6.0 and before.

    Raises:
        ValueError: on a margin outside ``[0, 1)``, a level or ``rho`` outside ``(0, 1)``, a
            ``min_effect`` that is not positive, a ``horizon`` below 1, a ``drift_arl`` not above
            1, an ``alpha_futility`` with ``delta + min_effect`` not below 1, which no reward
            in ``[0, 1]`` can beat, a ``block_length`` below 1, a ``burn_in`` that is negative,
            leaves no period of a block to read, or is set without a ``block_length``, a
            ``check_burn_in`` or a ``rollback_baseline_share`` set without one, a
            ``rollback_baseline_share`` outside ``(0, 1)``, a negative ``carryover_lags``, a
            negative ``rollback_restart``, a ``rollback_horizon`` below 1 or without a
            ``rollback_restart`` above 0, or a ``rollback_horizon`` in blocks without a
            ``rollback_baseline_share``, whose rollback has no baseline block to read.
        TypeError: on a ``horizon``, ``block_length``, ``burn_in``, ``carryover_lags``,
            ``rollback_restart`` or ``rollback_horizon`` that is not a whole number: a float, or a
            bool; or a ``check_burn_in`` or ``centred`` that is not a bool.
    """

    delta: float
    delta_harm: float
    min_effect: float
    horizon: int
    alpha: float = 0.05
    alpha_harm: float = 0.05
    drift_arl: float = 10_000.0
    rho: float = 0.5
    alpha_futility: float | None = None
    block_length: int | None = None
    burn_in: int = 0
    carryover_lags: int = 5
    check_burn_in: bool = False
    centred: bool = False
    rollback_baseline_share: float | None = None
    rollback_restart: int = 250
    rollback_horizon: int | None = None

    def __post_init__(self) -> None:  # noqa: C901, PLR0912
        optional_counts = ("block_length", "rollback_horizon")
        for name in (
            "horizon",
            "burn_in",
            "carryover_lags",
            "rollback_restart",
            *(n for n in optional_counts if getattr(self, n) is not None),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | np.integer):
                raise TypeError(f"{name} must be a whole number, got {value!r}")
        for name in ("check_burn_in", "centred"):
            value = getattr(self, name)
            if not isinstance(value, bool | np.bool_):
                raise TypeError(f"{name} must be True or False, got {value!r}")
        for name in ("delta", "delta_harm"):
            value = getattr(self, name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must lie in [0, 1), got {value}")
        optional = ("alpha_futility", "rollback_baseline_share")
        levels = (
            "alpha",
            "alpha_harm",
            "rho",
            *(n for n in optional if getattr(self, n) is not None),
        )
        for name in levels:
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must lie in (0, 1), got {value}")
        if not (math.isfinite(self.min_effect) and self.min_effect > 0.0):
            raise ValueError(f"min_effect must be positive, got {self.min_effect}")
        if self.alpha_futility is not None and not self.delta + self.min_effect < 1.0:
            raise ValueError(
                f"a futility stop tests whether the candidate beats the baseline by delta +"
                f" min_effect = {self.delta + self.min_effect:g}, which no reward in [0, 1] can"
            )
        if self.horizon < 1:
            raise ValueError(f"horizon must be at least 1 decision, got {self.horizon}")
        if not self.drift_arl > 1.0:
            raise ValueError(f"drift_arl must exceed 1, got {self.drift_arl}")
        if self.carryover_lags < 0:
            raise ValueError(f"carryover_lags must be at least 0, got {self.carryover_lags}")
        if self.rollback_restart < 0:
            raise ValueError(f"rollback_restart must be at least 0, got {self.rollback_restart}")
        if self.rollback_horizon is not None and self.rollback_horizon < 1:
            raise ValueError(f"rollback_horizon must be at least 1, got {self.rollback_horizon}")
        if self.rollback_horizon is not None and not self.rollback_restart:
            raise ValueError(
                "rollback_horizon without a rollback_restart above 0: the horizon weighs the"
                " rollback's starts, and without a rollback_restart it has one"
            )
        if (
            self.rollback_horizon is not None
            and self.block_length is not None
            and self.rollback_baseline_share is None
        ):
            raise ValueError(
                "rollback_horizon in blocks without a rollback_baseline_share: a deployed zone"
                " then runs the candidate in every block, and its rollback has no evidence to"
                " start again"
            )
        if self.block_length is None:
            if self.burn_in != 0:
                raise ValueError(
                    f"burn_in = {self.burn_in} without a block_length: a burn-in is the start of a"
                    " block"
                )
            if self.check_burn_in:
                raise ValueError(
                    "check_burn_in without a block_length: the check reads blocks; without them"
                    " carryover_lags sets the carryover check"
                )
            if self.rollback_baseline_share is not None:
                raise ValueError(
                    "rollback_baseline_share without a block_length: a deployed zone not in"
                    " blocks reads its rollback off the logged baseline propensity"
                )
        elif self.block_length < 1:
            raise ValueError(f"block_length must be at least 1 period, got {self.block_length}")
        elif not 0 <= self.burn_in < self.block_length:
            raise ValueError(
                f"burn_in must lie in [0, block_length) = [0, {self.block_length}), so that a"
                f" block has a period to read, got {self.burn_in}"
            )


@dataclass(frozen=True)
class ZonePlan:
    """What is known about a zone's candidate before any data, used only to decide when to switch
    to EXPERIMENT.

    ``chi2`` is the chi-square divergence of the candidate's action law from the baseline's, per
    decision: the variance of the shadow weight. ``tv`` is their total variation distance. Compute
    both from the two policies, never from logged weights: when the candidate's action law is wider
    than the baseline's by a factor of ``sqrt(2)`` or more, ``chi2`` is infinite, an estimate from
    weights is finite, and a tail index estimated from them reads far heavier than the true one.
    For Gaussian actions ``N(m_new, s_new^2)`` against ``N(m_base, s_base^2)``::

        1 + chi2 = s_base^2 / (s_new sqrt(2 s_base^2 - s_new^2))
                   * exp((m_new - m_base)^2 / (2 s_base^2 - s_new^2)),

    infinite when ``s_new^2 >= 2 s_base^2``.

    Raises:
        ValueError: on a negative or NaN ``chi2``, or a ``tv`` outside ``[0, 1]``.
    """

    chi2: float
    tv: float

    def __post_init__(self) -> None:
        if not self.chi2 >= 0.0:
            raise ValueError(f"chi2 must be non-negative, got {self.chi2}")
        if not 0.0 <= self.tv <= 1.0:
            raise ValueError(f"tv must lie in [0, 1], got {self.tv}")


def _column(records: list[Mapping[str, object]], key: str) -> list[object]:
    missing = [i for i, record in enumerate(records) if key not in record]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(records)} records have no {key!r} (the first is record"
            f" {missing[0]}); a decision log is read as it was written, never filled in"
        )
    return [record[key] for record in records]


def _record_numbers(records: list[Mapping[str, object]], key: str) -> _Array:
    """Field ``key`` of every record as float64, where it holds real numbers: a record's row is its
    position among ``records``."""
    return np.array(_real_numbers(_column(records, key), key), dtype=np.float64)


@dataclass(frozen=True)
class DecisionLog:
    """What each decision recorded when it was taken, one entry per decision.

    ``action`` is the action as applied, one row per decision for a vector action. ``propensity``
    is the probability, or density, of drawing it, computed by the policy that drew it when it drew
    it: the number the gate's guarantee is stated on. ``saturated`` flags a decision whose action
    was clipped, so that what was applied is not what was drawn. ``dither``, optional, is the
    Gaussian perturbation drawn for the policy's action, as drawn: on a clipped decision, the draw,
    not what the clip left of it.

    Stored, a decision is a record with ``decision_log_version`` beside those fields.
    :meth:`from_records` reads version :attr:`VERSION` and refuses a record with no version, or
    with another, rather than guess what an older log meant. What a new version would require of
    stored logs is in ``docs/adr/0015-what-a-logged-decision-records.md``.

    Raises:
        ValueError: on entries whose number differs between the fields, a non-finite entry, a
            propensity that is not positive, a ``saturated`` that is not boolean, or a ``dither``
            whose shape is not the action's.
    """

    action: NDArray[np.float64]
    propensity: NDArray[np.float64]
    saturated: NDArray[np.bool_]
    dither: NDArray[np.float64] | None = None

    VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        propensity = _vector(self.propensity, "propensity")
        size = propensity.shape[0]
        if size and not np.min(propensity) > 0.0:
            raise ValueError(
                f"a logged propensity must be positive, got {np.min(propensity)}: the action could"
                " not have been drawn"
            )
        action = np.array(_real_numbers(self.action, "action"), dtype=np.float64)
        if action.ndim not in (1, 2) or action.shape[0] != size:
            raise ValueError(
                f"action must have shape ({size},) or ({size}, actions), got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("action is not finite")
        saturated = np.array(_real_numbers(self.saturated, "saturated"))
        if saturated.size == 0:
            saturated = saturated.astype(np.bool_)
        if saturated.dtype != np.bool_ or saturated.shape != (size,):
            raise ValueError(
                f"saturated must hold {size} booleans, got {saturated.dtype} of shape"
                f" {saturated.shape}"
            )
        for name, array in (
            ("propensity", propensity),
            ("action", action),
            ("saturated", saturated),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.dither is not None:
            dither = np.array(_real_numbers(self.dither, "dither"), dtype=np.float64)
            if dither.shape != action.shape:
                raise ValueError(f"dither has shape {dither.shape}, the action {action.shape}")
            if not np.all(np.isfinite(dither)):
                raise ValueError("dither is not finite")
            dither.setflags(write=False)
            object.__setattr__(self, "dither", dither)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> DecisionLog:
        """The log that stored records hold, such as JSON lines or a table's rows.

        Every record needs ``decision_log_version`` equal to :attr:`VERSION`, and ``action``,
        ``propensity`` and ``saturated``, a boolean. ``dither`` is on every record or on none. Keys
        the log does not define, such as a timestamp, the reward or the caller's own ``version``,
        are left to the caller.

        Raises:
            ValueError: on a record with no version or with another, a missing field, a
                ``saturated`` that is not a boolean, or a ``dither`` on some records and not
                others; and on what the constructor refuses.
        """
        rows = list(records)
        versions = _column(rows, "decision_log_version")
        other = sorted(
            {
                repr(v)
                for v in versions
                if isinstance(v, bool | np.bool_)
                or not isinstance(v, int | np.integer)
                or v != cls.VERSION
            }
        )
        if other:
            raise ValueError(
                f"records of decision_log_version {', '.join(other)}; this version of chc reads"
                f" version {cls.VERSION} only"
            )
        saturated = _column(rows, "saturated")
        if not all(isinstance(flag, bool | np.bool_) for flag in saturated):
            raise ValueError("saturated must be true or false on every record")
        with_dither = sum(row.get("dither") is not None for row in rows)
        if 0 < with_dither < len(rows):
            raise ValueError(
                f"{with_dither} of {len(rows)} records carry a dither: a log records the dither of"
                " every decision or of none"
            )
        return cls(
            action=_record_numbers(rows, "action"),
            propensity=_record_numbers(rows, "propensity"),
            saturated=np.array(saturated, dtype=np.bool_),
            dither=_record_numbers(rows, "dither") if with_dither else None,
        )

    def to_records(self) -> list[dict[str, object]]:
        """One record per decision, versioned and ready for JSON, which :meth:`from_records`
        reads back to the bit."""
        records: list[dict[str, object]] = []
        for i in range(self.propensity.shape[0]):
            record: dict[str, object] = {
                "decision_log_version": self.VERSION,
                "action": self.action[i].tolist(),
                "propensity": float(self.propensity[i]),
                "saturated": bool(self.saturated[i]),
            }
            if self.dither is not None:
                record["dither"] = self.dither[i].tolist()
            records.append(record)
        return records

    def dither_draws(self) -> NDArray[np.float64]:
        """The dither of every decision, for a reader that needs each action to carry its whole
        draw, as :func:`channel_move` does: on a clipped decision, what the product of the residual
        and the draw reads is scaled by the chance that the draw was not clipped.

        Raises:
            ValueError: on a log with no dither, or with a clipped decision.
        """
        if self.dither is None:
            raise ValueError("the log records no dither")
        if self.saturated.any():
            raise ValueError(
                f"{int(self.saturated.sum())} of {self.saturated.size} decisions were clipped (the"
                f" first is decision {int(np.argmax(self.saturated))}), and a clipped decision's"
                " action does not carry the whole of its draw"
            )
        return self.dither


@dataclass(frozen=True)
class ZoneBatch:
    """One zone's decisions since the gate was last read, one entry per decision.

    ``candidate`` and ``baseline`` are the two policies' propensities of the action taken -- a
    probability for a discrete action, a density for a continuous one -- and ``logged`` is the
    propensity recorded when the action was drawn, under the policy the zone's mode asked for;
    :meth:`from_log` reads it off a :class:`DecisionLog`. ``drift``, optional, holds per-decision
    e-values for "the channel is unchanged", one column per detector, each with expectation at most
    1 given the past while the channel holds: :func:`channel_drift_evalues` reads them off the
    log's dither.

    Raises:
        ValueError: on arrays of different lengths, a non-finite entry, a reward outside ``[0, 1]``,
            a negative propensity, a logged propensity that is not positive, or a negative e-value.
    """

    reward: NDArray[np.float64]
    candidate: NDArray[np.float64]
    baseline: NDArray[np.float64]
    logged: NDArray[np.float64]
    drift: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        reward = _vector(self.reward, "reward")
        size = reward.shape[0]
        if size and not (np.min(reward) >= 0.0 and np.max(reward) <= 1.0):
            raise ValueError(
                f"rewards must lie in [0, 1], got [{np.min(reward)}, {np.max(reward)}]"
            )
        object.__setattr__(self, "reward", reward)
        for name in ("candidate", "baseline", "logged"):
            array = _vector(getattr(self, name), name)
            if array.shape[0] != size:
                raise ValueError(f"{name} has {array.shape[0]} entries for {size} rewards")
            if size and np.min(array) < 0.0:
                raise ValueError(f"{name} holds a negative propensity, {np.min(array)}")
            object.__setattr__(self, name, array)
        if size and np.min(self.logged) <= 0.0:
            raise ValueError("a logged propensity is 0: the action could not have been drawn")
        with np.errstate(over="ignore"):
            weights = np.concatenate([self.candidate, self.baseline]) / np.tile(self.logged, 2)
        if not np.isfinite(weights).all():
            # an infinite weight times a reward of 0 is nan: the e-value keeps it until its epoch
            # restarts, and e-BH sorts a nan first, which lowers the bar the other zones meet
            raise ValueError(
                f"a logged propensity of {np.min(self.logged)} makes an importance weight overflow"
            )
        if self.drift is not None:
            object.__setattr__(self, "drift", _evalues(self.drift, "drift", size))

    @classmethod
    def from_log(
        cls,
        log: DecisionLog,
        *,
        reward: NDArray[np.float64],
        candidate: NDArray[np.float64],
        baseline: NDArray[np.float64],
        drift: NDArray[np.float64] | None = None,
    ) -> ZoneBatch:
        """The batch whose logged propensities are the ones ``log`` recorded, decision by decision.

        Raises:
            ValueError: on what the constructor refuses.
        """
        return cls(reward, candidate, baseline, log.propensity, drift)


@dataclass(frozen=True)
class BlockBatch:
    """One zone's blocks since the gate was last read, for a gate in blocks. *Experimental.*

    ``reward`` holds one row per block and one column per period of it, burn-in included.
    ``candidate`` says whether the block ran the candidate, and ``logged`` is the probability with
    which the block's draw chose the policy it ran, recorded at the draw: ``rho`` or ``1 - rho`` in
    an experiment, and 1 when the zone's mode left no choice. ``drift``, optional, is a
    :class:`ZoneBatch`'s, with one row per period, block by block.

    Raises:
        ValueError: on rewards that are not one row per block of at least one period, a non-finite
            entry, a reward outside ``[0, 1]``, a ``candidate`` that is not one boolean per block,
            a ``logged`` that is not one probability in ``(0, 1]`` per block, or a negative
            e-value.
    """

    reward: NDArray[np.float64]
    candidate: NDArray[np.bool_]
    logged: NDArray[np.float64]
    drift: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        reward = np.array(_real_numbers(self.reward, "reward"), dtype=np.float64)
        if reward.ndim != 2 or reward.shape[1] == 0:
            raise ValueError(
                f"reward must have shape (blocks, periods), at least one period, got {reward.shape}"
            )
        if not np.all(np.isfinite(reward)):
            raise ValueError("reward is not finite")
        if reward.size and not (np.min(reward) >= 0.0 and np.max(reward) <= 1.0):
            raise ValueError(
                f"rewards must lie in [0, 1], got [{np.min(reward)}, {np.max(reward)}]"
            )
        blocks = reward.shape[0]
        candidate = np.array(_real_numbers(self.candidate, "candidate"))
        if candidate.size == 0:
            candidate = candidate.astype(np.bool_)
        if candidate.dtype != np.bool_ or candidate.shape != (blocks,):
            raise ValueError(
                f"candidate must hold {blocks} booleans, got {candidate.dtype} of shape"
                f" {candidate.shape}"
            )
        logged = _vector(self.logged, "logged")
        if logged.shape != (blocks,):
            raise ValueError(f"logged has {logged.shape[0]} entries for {blocks} blocks")
        if blocks and not (np.min(logged) > 0.0 and np.max(logged) <= 1.0):
            raise ValueError(
                f"a logged probability must lie in (0, 1], got [{np.min(logged)}, {np.max(logged)}]"
            )
        for name, array in (("reward", reward), ("candidate", candidate), ("logged", logged)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.drift is not None:
            object.__setattr__(self, "drift", _evalues(self.drift, "drift", reward.size))


def _per_block(batch: BlockBatch, burn_in: int) -> ZoneBatch:
    """One decision per block: the policy drawn is the action, so the candidate's propensity is 1
    on its own blocks and 0 on the baseline's, and the reward is the read periods' mean."""
    ran = batch.candidate.astype(np.float64)
    return ZoneBatch(batch.reward[:, burn_in:].mean(axis=1), ran, 1.0 - ran, batch.logged)


def _entries(value: ArrayLike, shape: tuple[int, ...], name: str) -> _Array:
    array = np.array(_real_numbers(value, name), dtype=np.float64)
    if array.ndim and array.shape != shape:
        raise ValueError(f"{name} must be a scalar or of shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} is not finite")
    return np.broadcast_to(array, shape)


def _residual_rows(residual: ArrayLike, size: int) -> _Array:
    """The residual as one row per decision and one column per state."""
    rows = np.array(_real_numbers(residual, "residual"), dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[:, None]
    if rows.ndim != 2 or rows.shape[0] != size:
        raise ValueError(
            f"residual must have shape ({size},) or ({size}, states), one row per decision, got"
            f" {rows.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError("residual is not finite")
    return rows


def _standardised_dither(dither: _Array, sigma: _Array) -> _Array:
    """The dither over its stated scale, refused when a two-sided chi-square test rejects the draws
    as ``N(0, 1)`` there."""
    xi = dither / sigma
    size = xi.shape[0]
    if size:
        squares = np.sum(xi * xi, axis=0)
        tail = 2.0 * np.minimum(special.chdtr(size, squares), special.chdtrc(size, squares))
        if np.any(tail < _DITHER_LEVEL):
            j = int(np.argmin(tail))
            raise ValueError(
                f"the dither of action {j}, over its dither_scale {sigma[j]:g}, has mean square"
                f" {squares[j] / size:.4g} over {size} decisions, where N(0, 1) draws give 1"
                f" (two-sided chi-square p = {tail[j]:.2g}): drawn at another scale than stated,"
                " or a variance passed for a standard deviation"
            )
    return xi


def channel_drift_evalues(
    log: DecisionLog,
    residual: ArrayLike,
    *,
    dither_scale: ArrayLike,
    radius: ArrayLike,
    residual_scale: ArrayLike,
) -> NDArray[np.float64]:
    """Per-decision e-values for "every entry of the one-step channel lies within ``radius`` of the
    model's", read off the logged dither: a :class:`ZoneBatch`'s ``drift``, or what a
    :class:`DriftAlarm` runs on.

    ``residual`` holds, for each decision in ``log``, the next state less the model's one-step
    prediction at the action as applied, one column per state. ``dither_scale`` is the standard
    deviation each action's dither was drawn with. ``radius`` bounds, entry by entry, how far the
    plant's one-step channel ``d x_(t+1) / d u_t`` may lie from the model's while nothing has
    moved, in the residual's units per unit of action. ``residual_scale``, one per state and fixed
    before the data, such as the model's one-step noise, is the unit the bets are placed in. A
    scalar stands for every state or action.

    For state ``i`` and action ``j``, the dither is standardised, ``xi = dither_j /
    dither_scale_j``, and the residual is moved to the radius's edge and scaled,
    ``r = (residual_i - radius_ij u_j) / residual_scale_i`` against a channel that grew and
    ``(residual_i + radius_ij u_j) / residual_scale_i`` against one that shrank. The e-value at a
    bet ``theta`` is ``exp(theta r xi - theta^2 r^2 / 2)``, with ``theta`` among ``1, 1/2, ...,
    1/128``, negated against shrinkage. On a plant whose one-step map is ``g(x) + B u`` plus noise,
    ``r = c + k xi``, where ``k`` is how far ``B_ij`` lies past that edge, times
    ``dither_scale_j / residual_scale_i``, and ``c`` is everything else. When ``xi`` is ``N(0, 1)``
    and independent of ``c``, ``E[exp(theta r xi - theta^2 r^2 / 2) | c] = 1 / |1 - theta k|``,
    which is at most 1 on each side the entry has not crossed, whatever the model's error in ``g``,
    the noise's law or the policy. Row ``t`` of the result, reshaped to ``(states, actions, 2,
    8)``, holds decision ``t``'s e-values by state, action, growth then shrinkage, and bet.

    A clipped decision is read the same way: the bet reads the draw, and the residual moves with
    the action as applied. With a box cutting the draw to ``h = clip(xi, -m1, m2)`` in dither
    units, ``r = c + k h``, and the mean given ``c`` is ``1 - (Phi(u2) - Phi(u1)) (1 - 1 / s)``,
    with ``s = 1 - theta k``, ``u1 = -s m1 - theta c`` and ``u2 = s m2 - theta c``. That is at
    most 1 on each side the entry has not crossed, exactly 1 on the radius's edge whatever the
    clip, and at least 1 on the side it has (``validation/dither_drift_evalue.mac`` STEP 8). On the
    sides not crossed, the mean stays at most 1 for an action applied as any nondecreasing function
    of its own draw, such as a saturating actuator. The draw is what the log must carry: the dither
    as applied, put in its place, is not an e-value, and on the edge, with the nominal action on a
    bound, its mean reaches 1.15.

    On the lab's plant, whose model has the drift wrong and whose noise is Laplace, a
    :class:`DriftAlarm` on these e-values ran at least 3.2 and 5.6 times its target on an unchanged
    channel, at ``10^3`` and ``10^4``, and caught a channel at 1.4 instead of 1.07 in 259 and 456
    decisions on average: 1.56 and 1.37 times an oracle that knew which entry moved, which way and
    at what rate (``scripts/bench_drift.py``, 300 paths). With the actions boxed to ``+-0.5``, so
    that a quarter of the decisions clipped, it ran at least 2.8 and 4.6 times its target and caught
    the move in 438 and 749 decisions, 1.69 and 1.64 times the unboxed delays. With the clipped
    decisions' e-values set to 0 instead, which is also valid, it caught the move on none of the
    paths within 3000 decisions.

    What the guarantee needs, and the function cannot check:

    * **A plant affine in the action over one step.** The model's error in ``g`` and the noise
      must not depend on the dither drawn at that step. A response nonlinear in the action, such
      as ``xi^2 - 1`` in the next state, is uncorrelated with the dither and still breaks the
      identity: in the lab, a running product of such e-values passed 20 on 27% of paths, where
      Ville's inequality allows 5%. A plant integrated over a step has a one-step channel that
      carries the drift's Jacobian too, to first order in the step.
    * **A dither drawn as stated and logged as drawn**: each action's from
      ``N(0, dither_scale_j^2)``, independently of the other actions' and of the past, and applied
      whole or cut by a box on that action alone, fixed before the draw. A projection that couples
      the actions, such as a budget shared across them, moves one action's residual with another's
      draw, and is not covered. With a fifth more variance than stated, the e-value's mean at
      ``theta r = 1`` is ``exp(0.1) = 1.105``.
    * **A radius that covers the identification error.** The e-values hold while every entry lies
      inside it. On the same plant, a channel 0.07 from the model's, watched with no radius,
      alarmed after 0.36 of the average run length the alarm was set for. A standard error, such as
      :attr:`chc.dynamics_id.CausalDynamicsFit.channel_error`, is a scale, not a radius.

    Raises:
        ValueError: on a log with no dither; on a residual without one row per decision, a
            non-finite entry, a scale that is not positive, a negative radius, or a scale or radius
            that is neither a scalar nor of its full shape; and on a dither whose draws, over
            ``dither_scale``, a two-sided chi-square test rejects at ``1e-9``: a slip in units, or
            a variance passed for a standard deviation.
    """
    if log.dither is None:
        raise ValueError("the log records no dither")
    dither = log.dither
    size = dither.shape[0]
    action = log.action if log.action.ndim == 2 else log.action[:, None]
    xi = dither if dither.ndim == 2 else dither[:, None]
    r = _residual_rows(residual, size)
    states, actions = r.shape[1], action.shape[1]
    sigma = _entries(dither_scale, (actions,), "dither_scale")
    scale = _entries(residual_scale, (states,), "residual_scale")
    edge = _entries(radius, (states, actions), "radius")
    for name, array in (("dither_scale", sigma), ("residual_scale", scale)):
        if not np.all(array > 0.0):
            raise ValueError(f"{name} must be positive, got {np.min(array)}")
    if not np.all(edge >= 0.0):
        raise ValueError(f"radius must be non-negative, got {np.min(edge)}")
    xi = _standardised_dither(xi, sigma)
    side = np.array([1.0, -1.0])
    moved = r[:, :, None, None] - side * edge[None, :, :, None] * action[:, None, :, None]
    bet = (moved / scale[None, :, None, None])[..., None] * (side[:, None] * _DRIFT_BETS)
    log_e = bet * xi[:, None, :, None, None] - bet * bet / 2.0
    return np.exp(log_e).reshape(size, states * actions * side.size * _DRIFT_BETS.size)


class DriftAlarm:
    """Shiryaev-Roberts over e-values for "the channel is unchanged": an alarm that sounds, on an
    unchanged channel, after ``arl`` decisions on average or later.

    Each detector's statistic runs ``R_t = (R_(t-1) + 1) e_t`` from ``R_0 = 0``, and the alarm
    sounds when their average reaches ``arl``. While every e-value has expectation at most 1 given
    the past, the average less ``t`` is a supermartingale, whatever the dependence between the
    detectors, so the average run length is at least ``arl`` (Shin, Ramdas and Rinaldo 2024,
    arXiv:2203.03532). After an alarm the statistic starts again at the next call, and the call's
    e-values after the alarming decision are dropped: they were computed against the model the
    alarm rejected. :class:`DeploymentGate` runs one per zone.

    Raises:
        ValueError: on an ``arl`` not above 1.
    """

    def __init__(self, arl: float) -> None:
        if not arl > 1.0:
            raise ValueError(f"arl must exceed 1, got {arl}")
        self.arl = float(arl)
        self._running: _Array | None = None

    @property
    def detectors(self) -> int | None:
        """How many detectors the running statistic follows: ``None`` before the first e-value and
        after an alarm, when any number may start."""
        return None if self._running is None else self._running.shape[0]

    @property
    def statistic(self) -> float:
        """The detectors' average statistic, 0 before the first e-value and after an alarm."""
        return 0.0 if self._running is None else float(self._running.mean())

    def update(self, evalues: ArrayLike) -> bool:
        """Add e-values, one row per decision and one column per detector, and say whether the
        alarm sounded.

        Raises:
            ValueError: on e-values that are not finite and non-negative, or whose number of
                detectors is not the running statistic's.
        """
        rows = _evalues(evalues, "evalues")
        if self._running is not None and rows.shape[1] != self._running.shape[0]:
            raise ValueError(
                f"{rows.shape[1]} drift detectors, where the running statistic has"
                f" {self._running.shape[0]}"
            )
        if rows.shape[0] == 0:
            return False
        running = np.zeros(rows.shape[1]) if self._running is None else self._running
        for t, row in enumerate(rows):
            running = (running + 1.0) * row
            if running.mean() >= self.arl:
                self._running = None
                _log.warning(
                    "channel drift alarm: the detectors' average Shiryaev-Roberts statistic"
                    " reached %.4g >= %g at decision %d of %d in this update; %d later e-values"
                    " were dropped",
                    running.mean(),
                    self.arl,
                    t,
                    rows.shape[0],
                    rows.shape[0] - t - 1,
                    extra={
                        "chc_event": "drift_alarm",
                        "statistic": float(running.mean()),
                        "arl": self.arl,
                        "decision": t,
                        "detectors": rows.shape[1],
                    },
                )
                return True
        self._running = running
        return False


def _state_rows(residuals: ArrayLike, name: str, states: int | None) -> _Array:
    """Residuals as one row per step and one column per state."""
    rows = np.array(_real_numbers(residuals, name), dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[:, None]
    if rows.ndim != 2 or (states is not None and rows.shape[1] != states):
        raise ValueError(
            f"{name} must have shape (steps,) or (steps, {states or 'states'}), got {rows.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError(f"{name} is not finite")
    return rows


def _log_miss_mixture(misses: NDArray[np.int64], steps: NDArray[np.int64], bound: float) -> _Array:
    """The log of ``int_bound^1 (p / bound)^S ((1 - p) / (1 - bound))^F dp / (1 - bound)``, the
    likelihood ratios of a miss rate ``p`` against ``bound`` mixed over ``p`` uniform on
    ``[bound, 1]``, after ``S`` misses in ``S + F`` steps: ``B(S + 1, F + 1)`` times the upper
    regularised incomplete beta at ``bound``, over ``bound^S (1 - bound)^(F + 1)``."""
    s = misses.astype(np.float64)
    f = (steps - misses).astype(np.float64)
    with np.errstate(divide="ignore"):  # a tail below the smallest float: the e-value is 0
        tail = np.log(special.betaincc(s + 1.0, f + 1.0, bound))
    return (
        special.betaln(s + 1.0, f + 1.0)
        + tail
        - s * math.log(bound)
        - (f + 1.0) * math.log1p(-bound)
    )


class MissRateAlarm:
    """An alarm that sounds once a deployed model's one-step innovations leave a split-conformal
    radius more often than its calibration allows: on a plant the model still describes, it ever
    sounds with probability at most ``delta``.

    ``calibration`` holds one-step residuals, the next state less the model's prediction, of
    consecutive steps held out from the fit, one column per state. Each residual is whitened against
    the one before, ``w_t = r_t - persistence r_(t-1)``, and scored by its Euclidean norm, in the
    states' units: scale them first where those differ. ``radius`` is the ``k``-th smallest of the
    ``n`` scores, ``k = ceil((n + 1)(1 - alpha))``, split conformal's radius. Given the calibration,
    the share of later innovations outside it is a fixed ``p``, and over calibrations ``p`` follows
    ``Beta(n + 1 - k, k)`` (Vovk 2012; Lin and Bansal 2024): ``bound``, its upper ``delta / 2``
    quantile, exceeds ``p`` with probability at least ``1 - delta / 2``.

    :meth:`update` whitens each deployed residual against the one before it and counts the
    innovations outside ``radius``. After ``S`` misses in ``t`` innovations, ``statistic`` is the
    likelihood ratio of a miss rate ``q`` against ``bound``, mixed over ``q`` uniform on
    ``[bound, 1]``, in closed form through the incomplete beta function. While each innovation
    misses with probability at most ``bound`` given the past, it is a nonnegative supermartingale
    from 1, so by Ville's inequality it ever reaches ``2 / delta`` with probability at most
    ``delta / 2``, and the alarm sounds there. The two halves add up to ``delta``: Podkopaev and
    Ramdas's test for a harmful shift (ICLR 2022, Proposition 1), with the source risk's bound read
    off the calibration's exact law and no tolerance. After an alarm the counts start again at the
    next call, and the call's later residuals are dropped.

    On a plant whose model is exact and whose noise is AR(1) at 0.8, with 300 calibration
    innovations, ``alpha = delta = 0.1`` and 1000 paths of 1000 steps read every 100, the alarm
    sounded on 0.016 of the paths at the noise's persistence, on 0.020 at the lag-1 correlation
    fitted on each calibration log, and on 0.209 unwhitened. With the noise's scale 1.5 times the
    calibration's, it sounded on every one of 200 paths.

    What the guarantee needs, and the alarm cannot check:

    * **Innovations independent of the past and exchangeable with the calibration's**: the model
      right, so a residual is the plant's noise, and the noise AR(1) at rate ``persistence``,
      such as :attr:`chc.decision.DecisionCertificate.tube_persistence` or a fit's lag-1
      correlation. Without whitening, misses cluster: a miss makes the next one likelier, and the
      supermartingale fails.
    * **A persistence fixed before the deployed data**; one estimated on the calibration log
      leaves a correlation of the order of its error.

    Raises:
        ValueError: on ``alpha`` or ``delta`` not in ``(0, 1)``, a persistence not in ``(-1, 1)``,
            residuals that are not finite or not one row per step, and fewer calibration
            innovations than ``(1 - alpha) / alpha``, below which no radius carries the coverage.
    """

    def __init__(
        self, calibration: ArrayLike, *, persistence: float, alpha: float, delta: float
    ) -> None:
        for name, level in (("alpha", alpha), ("delta", delta)):
            if not 0.0 < level < 1.0:
                raise ValueError(f"{name} must lie in (0, 1), got {level}")
        if not -1.0 < persistence < 1.0:
            raise ValueError(f"persistence must lie in (-1, 1), got {persistence}")
        rows = _state_rows(calibration, "calibration", None)
        self.persistence = float(persistence)
        self.delta = float(delta)
        scores = np.linalg.norm(rows[1:] - self.persistence * rows[:-1], axis=1)
        n = scores.size
        k = _conformal_rank(n, alpha)
        if k > n:
            least = math.ceil((1 - _as_written(alpha)) / _as_written(alpha))
            raise ValueError(
                f"{n} calibration innovations cannot give a radius covering {1.0 - alpha:.6g}: it"
                f" is the {k}-th smallest score, so it needs at least {least} of them, that is"
                f" {least + 1} residuals"
            )
        self.radius = float(np.sort(scores)[k - 1])
        self.bound = float(special.betaincinv(n + 1 - k, k, 1.0 - self.delta / 2.0))
        self._states = rows.shape[1]
        self._last: _Array | None = None
        self._misses = 0
        self._steps = 0

    @property
    def misses(self) -> int:
        """Innovations outside ``radius`` since the start or the last alarm."""
        return self._misses

    @property
    def steps(self) -> int:
        """Innovations read since the start or the last alarm."""
        return self._steps

    @property
    def statistic(self) -> float:
        """The mixture's e-value: 1 before any innovation and after an alarm."""
        log_e = _log_miss_mixture(np.array([self._misses]), np.array([self._steps]), self.bound)
        return float(np.exp(log_e[0]))

    def update(self, residuals: ArrayLike) -> bool:
        """Add one-step residuals, one row per consecutive step, and say whether the alarm
        sounded. The first residual after the start or an alarm only whitens the next.

        Raises:
            ValueError: on residuals that are not finite, or not one column per calibration state.
        """
        rows = _state_rows(residuals, "residuals", self._states)
        if rows.shape[0] == 0:
            return False
        lagged = rows if self._last is None else np.vstack([self._last, rows])
        innovations = lagged[1:] - self.persistence * lagged[:-1]
        missed = np.linalg.norm(innovations, axis=1) > self.radius
        misses = self._misses + np.cumsum(missed)
        steps = self._steps + np.arange(1, missed.size + 1)
        crossed = np.flatnonzero(
            _log_miss_mixture(misses, steps, self.bound) >= math.log(2.0 / self.delta)
        )
        if crossed.size == 0:
            self._last = rows[-1]
            if missed.size:
                self._misses, self._steps = int(misses[-1]), int(steps[-1])
            return False
        at = int(crossed[0])
        self._last, self._misses, self._steps = None, 0, 0
        _log.warning(
            "miss-rate alarm: %d of %d innovations outside the radius %.4g, where at most a share"
            " %.4g may miss; %d later residuals were dropped",
            misses[at],
            steps[at],
            self.radius,
            self.bound,
            missed.size - at - 1,
            extra={
                "chc_event": "miss_rate_alarm",
                "misses": int(misses[at]),
                "steps": int(steps[at]),
                "radius": self.radius,
                "bound": self.bound,
            },
        )
        return True


class OnlineRadius:
    """A radius per horizon, updated online so that, over any sequence of scores, each horizon's
    long-run miss rate comes within a stated bound of ``alpha`` (Angelopoulos, Barber and Bates,
    ICML 2024).

    Horizon ``h`` (``1`` to ``H``, one per entry of ``initial``) has a radius. Each period issues
    ``radius``, one per horizon, and closes with :meth:`update`, which takes one score per
    horizon: for horizon ``h``, the score of the prediction issued ``h - 1`` periods before this
    one, ``nan`` where there is none. A score is any number in ``[0, bound]`` the caller computes,
    such as the error's norm over the tube's scale, and the prediction misses when its score
    exceeds the radius it was issued with. Each scored horizon's radius then moves by
    ``eta_n (miss - alpha)``, with ``eta_n = step n^(-decay)`` at its ``n``-th score: up after a
    miss, down otherwise.

    On any sequence of scores in ``[0, bound]``, chosen even by an adversary who sees the radii,
    such as a plan steering its own states, the miss rate of horizon ``h`` after ``n`` scores
    lies within ``miss_bound = (bound + h step) / (eta_n n)`` of ``alpha``, which shrinks as
    ``n^(decay - 1)``. For ``h = 1`` it is their Theorem 1. For ``h > 1``, up to ``h - 1`` updates
    are in flight while a prediction waits for its score, which widens their Lemma 1's range of the
    radius from ``bound + eta_1`` to ``bound + h eta_1``; the proof is otherwise theirs. On every
    one of the ``2^12`` sequences of misses an adversary can force in 12 periods, at a constant
    step of 1, horizon 3 came within 0.9 of that bound and past the one without ``h``. The bound
    holds for each horizon on its own, and on no other sequence than the one scored; it says
    nothing of coverage at any one period. Their step is ``decay = 0.6``.

    Raises:
        ValueError: on an empty or non-finite ``initial`` or one outside ``[0, bound]``, ``alpha``
            not in ``(0, 1)``, a ``bound`` or ``step`` that is not positive and finite, or a
            ``decay`` not in ``[0, 1)``.
    """

    def __init__(
        self,
        initial: ArrayLike,
        *,
        alpha: float,
        bound: float,
        step: float,
        decay: float = 0.6,
    ) -> None:
        radius = np.array(_vector(initial, "initial"))
        if radius.size == 0:
            raise ValueError("initial must hold one radius per horizon, got none")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        for name, value in (("bound", bound), ("step", step)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must lie in [0, 1), got {decay}")
        if not np.all((radius >= 0.0) & (radius <= bound)):
            raise ValueError(f"initial radii must lie in [0, bound = {bound}], got {radius}")
        self.alpha, self.bound, self.step, self.decay = (
            float(alpha),
            float(bound),
            float(step),
            float(decay),
        )
        self._radius = radius
        self._issued: list[_Array] = []
        self._periods = 0
        self._scored = np.zeros(radius.size, dtype=np.int64)
        self._misses = np.zeros(radius.size, dtype=np.int64)

    @property
    def radius(self) -> _Array:
        """The radius each horizon issues at the next period."""
        radius = self._radius.copy()
        radius.setflags(write=False)
        return radius

    @property
    def scored(self) -> NDArray[np.int64]:
        """How many predictions each horizon has scored."""
        return self._scored.copy()

    @property
    def miss_rate(self) -> _Array:
        """Each horizon's share of scored predictions that missed, ``nan`` before its first."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._misses / self._scored

    @property
    def miss_bound(self) -> _Array:
        """``(bound + h step) / (eta_n n)``: how far each horizon's miss rate may lie from
        ``alpha``, ``inf`` before its first score."""
        horizon = np.arange(1, self._radius.size + 1)
        n = self._scored.astype(np.float64)
        with np.errstate(divide="ignore"):
            return (self.bound + horizon * self.step) / (self.step * n ** (1.0 - self.decay))

    def update(self, scores: ArrayLike) -> NDArray[np.bool_]:
        """Close a period: score each horizon's prediction that resolved in it, ``nan`` for
        none, against the radius it was issued with, and move the scored horizons' radii. Returns
        which horizons missed.

        Raises:
            ValueError: on scores that are not one per horizon, a score outside ``[0, bound]``, or
                a score for horizon ``h`` before ``h`` periods have closed, when no prediction for
                it has been issued.
        """
        given = np.array(_real_numbers(scores, "scores"), dtype=np.float64)
        horizons = self._radius.size
        if given.shape != (horizons,):
            raise ValueError(
                f"scores must hold one entry per horizon, shape ({horizons},), got {given.shape}"
            )
        scored = ~np.isnan(given)
        if not np.all((given[scored] >= 0.0) & (given[scored] <= self.bound)):
            raise ValueError(f"scores must lie in [0, bound = {self.bound}], got {given}")
        early = np.flatnonzero(scored & (np.arange(1, horizons + 1) > self._periods + 1))
        if early.size:
            raise ValueError(
                f"horizon {early[0] + 1} scored at period {self._periods + 1}, before any"
                " prediction for it was issued"
            )
        self._periods += 1
        self._issued = [*self._issued, self._radius.copy()][-horizons:]
        missed = np.zeros(horizons, dtype=bool)
        for h in np.flatnonzero(scored):
            issued = self._issued[-(h + 1)][h]
            missed[h] = given[h] > issued
            self._scored[h] += 1
            self._misses[h] += missed[h]
            eta = self.step * float(self._scored[h]) ** -self.decay
            self._radius[h] += eta * (float(missed[h]) - self.alpha)
        return missed


class ConformalPessimism:
    """A pessimism weight moved online by the losses its decisions realise, so that their mean
    comes within a stated bound of ``target`` on any sequence on which a weight of at least ``safe``
    keeps the loss at the target: the conformal controller of Lekeufack, Angelopoulos, Bajcsy,
    Jordan and Malik (ICRA 2024, arXiv:2310.05921). *Experimental.*

    Each decision is taken at :attr:`weight` and closes with :meth:`update`, which takes the loss in
    ``[0, bound]`` the decision realised and moves the weight by ``step (loss - target)``: up after
    a loss above the target, down after one below it. The weight is held to ``[lower, cap]``. A
    larger weight is the more conservative decision, as a larger ``lam_unc`` is in
    :class:`chc.mpc.RecedingHorizon`, which :class:`ConformalHorizon` feeds it to.

    The weight after ``n`` decisions is ``initial + step (sum of loss - target)``, plus what the
    floor lifted and less what the cap cut. While the cap has cut nothing, the mean loss is
    therefore at most ``target + excess_bound``, with

    ``excess_bound = (cap - initial) / (step n) = ((safe - initial) / step + window (bound -
    target)) / n``,

    whatever the losses were. **Eventual safety** keeps the cap from cutting: on every ``window``
    consecutive decisions, all taken at a weight of at least ``safe``, the losses average at most
    ``target`` (their Definition 1). The weight then never rises past ``cap = safe + window step
    (bound - target)``, on any sequence of losses, chosen even by an adversary who sees the weights
    (their Lemma 1.1). With the identity above that is their Theorem 1, the bound
    ``((lambda_1 - lambda_safe) / eta + K) / t`` for losses in ``[0, 1]``, written for a weight
    that grows with conservatism (their ``lambda`` is ``-weight``) and with a step's largest rise,
    ``step (bound - target)``, in place of their ``eta``; the proof is theirs
    (``validation/conformal_decision.mac``). Their weight is not clipped. Here the cap keeps a
    weight whose assumption failed from growing without end, and the floor keeps it where the
    caller's weight is defined, as ``lam_unc`` is at 0 and above. A floor ``lower`` at most
    ``safe`` lifts the weight only after a loss below the target, so it keeps the bound. While the
    floor has lifted nothing either, the mean loss is at least ``target - (initial - lower) /
    (step n)``.

    A weight the cap cuts refutes the assumption at ``safe`` and ``window``: :attr:`capped` counts
    such decisions, and the first one logs a warning (``chc_event = "conformal_cap"``). From then on
    ``excess_bound`` need not hold: a loss whose rise the cap cut is not counted in it. A cap never
    reached does not say the assumption held, only that the bound did.

    What the guarantee needs, and the weight cannot check:

    * **A weight at which the loss meets the target**, ``safe``. Where the loss falls as the weight
      grows -- more pessimism, smaller actions, fewer misses -- such a weight exists. Where a weight
      too high costs something of its own, such as a plan so cautious it misses its target, no
      weight is safe: the weight then climbs to the cap and stays there, and so does the loss.
    * **Each loss the one its decision realised**, at the weight it was issued with, and read
      before the next decision. A loss that reads earlier decisions too, on a plant with memory, is
      covered by ``window``: how many consecutive decisions at a weight of at least ``safe`` it
      takes to bring the losses' average to the target.

    The bound is on the running mean of the sequence scored, not on any one decision's loss.

    Raises:
        ValueError: on a ``target`` not in ``[0, bound)``, a ``bound`` or ``step`` that is not
            positive and finite, a ``safe`` or ``lower`` that is not finite, a ``lower`` above
            ``safe``, an ``initial`` outside ``[lower, safe + step (bound - target)]``, or a
            ``window`` below 1.
    """

    def __init__(
        self,
        initial: float,
        *,
        target: float,
        step: float,
        bound: float,
        safe: float,
        lower: float = 0.0,
        window: int = 1,
    ) -> None:
        for name, value in (("bound", bound), ("step", step)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if not 0.0 <= target < bound:
            raise ValueError(f"target must lie in [0, bound = {bound}), got {target}")
        for name, value in (("safe", safe), ("lower", lower)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if lower > safe:
            raise ValueError(f"lower must not exceed safe = {safe}, got {lower}")
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        rise = step * (bound - target)
        if not lower <= initial <= safe + rise:
            raise ValueError(
                f"initial must lie in [lower, safe + step (bound - target)] = [{lower},"
                f" {safe + rise}], got {initial}"
            )
        self.target, self.step, self.bound = float(target), float(step), float(bound)
        self.safe, self.lower, self.window = float(safe), float(lower), int(window)
        self.cap = self.safe + self.window * rise
        self._path = [float(initial)]
        self._total = 0.0
        self._capped = 0
        self._floored = 0

    @property
    def weight(self) -> float:
        """The weight the next decision is taken at."""
        return self._path[-1]

    @property
    def path(self) -> _Array:
        """Every weight issued, the first ``initial`` and the last :attr:`weight`, which no loss
        has scored yet: one more than :attr:`steps`."""
        path = np.array(self._path)
        path.setflags(write=False)
        return path

    @property
    def steps(self) -> int:
        """How many losses have been scored."""
        return len(self._path) - 1

    @property
    def mean_loss(self) -> float:
        """The scored losses' mean, ``nan`` before the first."""
        return self._total / self.steps if self.steps else math.nan

    @property
    def excess_bound(self) -> float:
        """``(cap - initial) / (step n)``: how far the mean loss may lie above ``target`` while
        :attr:`capped` is 0, ``inf`` before the first loss."""
        if not self.steps:
            return math.inf
        return (self.cap - self._path[0]) / (self.step * self.steps)

    @property
    def capped(self) -> int:
        """How many updates the cap cut: each refutes the assumption at ``safe`` and ``window``."""
        return self._capped

    @property
    def floored(self) -> int:
        """How many updates the floor lifted, each after a loss below the target."""
        return self._floored

    def update(self, loss: float) -> float:
        """Score the loss the decision taken at :attr:`weight` realised, and return the weight the
        next decision is taken at.

        Raises:
            ValueError: on a loss that is not one number in ``[0, bound]``.
        """
        value = np.asarray(_real_numbers(loss, "loss"), dtype=np.float64)
        if value.shape != () or not 0.0 <= float(value) <= self.bound:
            raise ValueError(f"loss must be one number in [0, bound = {self.bound}], got {loss}")
        moved = self.weight + self.step * (float(value) - self.target)
        if moved > self.cap:
            self._capped += 1
            if self._capped == 1:
                _log.warning(
                    "conformal pessimism: the weight %.6g rose past its cap %.6g after loss %d, so"
                    " a weight of at least %.6g did not keep %d consecutive losses at the target"
                    " %.4g; the excess bound no longer holds",
                    moved,
                    self.cap,
                    self.steps + 1,
                    self.safe,
                    self.window,
                    self.target,
                    extra={
                        "chc_event": "conformal_cap",
                        "weight": moved,
                        "cap": self.cap,
                        "decision": self.steps + 1,
                    },
                )
        elif moved < self.lower:
            self._floored += 1
        self._total += float(value)
        self._path.append(min(max(moved, self.lower), self.cap))
        return self.weight


@dataclass(eq=False)
class ConformalHorizon:
    """A :class:`chc.mpc.RecedingHorizon` whose ``lam_unc`` a :class:`ConformalPessimism` moves,
    one plan and one loss at a time. *Experimental.*

    ::

        pessimism = ConformalPessimism(0.0, target=0.1, step=2.0, bound=1.0, safe=20.0)
        loop = ConformalHorizon(controller, pessimism)
        while running:
            plan = loop.step(measure(), t)
            apply(plan.actions[0])
            loop.update(loss())  # what the applied action realised

    :meth:`step` sets the controller's ``lam_unc`` to the pessimism's weight and plans;
    :meth:`update` scores the plan's loss and moves the weight. They alternate: a step whose plan
    has not been scored is refused, and so is a loss with no plan before it, so that each loss is
    the one its plan's weight realised, as the pessimism's bound needs. The controller is the
    caller's, and nothing else of it changes; its ``lam_unc`` is the pessimism's from the first
    step on.

    The weight reaches the controller as a numpy ``float64``, which is a float, and which the
    penalised descent's compiled program reads as an input: a Python float is part of the program
    instead, and each new weight compiled the descent again.

    Raises:
        ValueError: on a controller with no uncertainty model, whose ``lam_unc`` weighs nothing,
            and a pessimism whose ``lower`` is negative, a weight that would reward the uncertainty.
    """

    controller: RecedingHorizon
    pessimism: ConformalPessimism
    _planned: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.controller.uncertainty is None:
            raise ValueError(
                "the controller has no uncertainty model, so its lam_unc weighs nothing; give it"
                " the penalty whose weight the pessimism moves"
            )
        if self.pessimism.lower < 0.0:
            raise ValueError(
                f"lam_unc must not be negative, and the pessimism's floor is {self.pessimism.lower}"
            )

    def step(self, x: Array, t: float = 0.0, spent: float | None = None) -> CausalPlan:
        """Plan from the measured state ``x`` at the pessimism's weight, as
        :meth:`chc.mpc.RecedingHorizon.step` does.

        Raises:
            ValueError: where the last plan's loss has not been scored, and on what
                :meth:`chc.mpc.RecedingHorizon.step` refuses.
        """
        if self._planned:
            raise ValueError(
                "the last plan's loss has not been scored: call update with it before planning"
                " again"
            )
        self.controller.lam_unc = np.float64(self.pessimism.weight)
        plan = self.controller.step(x, t, spent)
        self._planned = True
        return plan

    def update(self, loss: float) -> float:
        """Score the loss the last plan realised, and return the weight the next plan is made at.

        Raises:
            ValueError: where no plan awaits a loss, and on what :meth:`ConformalPessimism.update`
                refuses.
        """
        if not self._planned:
            raise ValueError("no plan awaits a loss: call step before update")
        weight = self.pessimism.update(loss)
        self._planned = False
        return weight


@dataclass(frozen=True)
class MovePrice:
    """What a move of the one-step channel costs a plan, against the plan that knew it, in
    expectation. *Experimental.*

    See :meth:`ChannelMove.price`.
    """

    # Keeping the plan: d' W d / 2, estimated without bias, so negative when the estimate's noise
    # outweighs the move rather than clipped, which would bias it up.
    keep: float
    # keep's standard error: a scale, not coverage
    keep_error: float
    # A plan re-solved on the estimate: tr(W S) / 2, what the estimate's error costs it on average
    replan: float


@dataclass(frozen=True)
class KeepOrReplan:
    """Whether to keep a plan whose one-step channel moved or to re-plan on the move's estimate,
    the test that chose, and the re-solved plan. *Experimental.*

    See :meth:`ChannelMove.keep_or_replan`.
    """

    price: MovePrice  # the two expectations the test compares, keep and replan
    # the least keep - replan, in the plan's cost, at which the test re-plans
    margin: float
    # the largest chance, over the moves re-planning does not pay for, that keep - replan reads at
    # least this large
    p_value: float
    level: float  # the false re-plan rate the test was read at
    decision: Literal["keep", "replan"]
    # the plan re-solved on the estimate, whatever the decision; it carries no tube
    replanned: CausalPlan

    @property
    def difference(self) -> float:
        """The test's statistic, ``keep - replan``: what re-planning saves, in expectation."""
        return self.price.keep - self.price.replan


@dataclass(frozen=True)
class ChannelMove:
    """How far the plant's one-step channel lies from the model's, read off a log's dither.
    *Experimental.*

    See :func:`channel_move`.
    """

    # (states, actions): the plant's one-step channel less the model's, per unit of action
    estimate: NDArray[np.float64]
    # (states * actions, states * actions): the estimate's covariance, entry (i, j) of the channel
    # at index i * actions + j, the order chc.plan.DecisionWeight reads it in
    covariance: NDArray[np.float64]
    effective_size: float  # (sum w)^2 / sum w^2: how many equally weighted decisions it is worth

    def price(self, weight: DecisionWeight) -> MovePrice:
        """What the move costs the plan ``weight`` was read off, kept or re-solved on the estimate.

        With ``W`` the plan's :meth:`chc.plan.CausalPlan.decision_weight`, ``d`` the move and ``S``
        the covariance, keeping the plan loses ``d' W d / 2`` to the plan that knew ``d``, and a
        plan re-solved on the estimate ``dh`` loses ``(dh - d)' W (dh - d) / 2``, ``tr(W S) / 2`` on
        average. Since ``E[dh' W dh] = d' W d + tr(W S)``, keeping is priced at
        ``(dh' W dh - tr(W S)) / 2``, and its standard error is ``sqrt(4 d' W S W d + 2 tr((W S)^2))
        / 2``, with ``d' W S W d`` read as ``dh' W S W dh - tr((W S)^2)``, for the same reason, and
        floored at 0: ``dh`` put in for ``d`` reads its variance three times too large on a channel
        that has not moved (``validation/dither_channel_move.mac`` STEPs 4-5,
        ``proofs/dither_channel_move.v``).

        **Two expectations, not a decision rule.** Re-planning pays in expectation when
        ``d' W d > tr(W S)``, but comparing the two prices of one log selects on its error: the
        logs whose estimate reads a large move are the ones whose estimate errs most along ``W``,
        and they are the ones re-planned. On the budgeted plan of
        ``scripts/bench_channel_move.py``, 200 logs of each size, re-planning when the keep price
        beat the re-plan price lost 0.149 where always keeping lost 0.095, at 30 decisions, and
        0.100 and 0.043 where always re-planning lost 0.080 and 0.024, at 100 and 400. Re-planning
        on the estimate shrunk by ``1 - tr(W S) / dh' W dh``, or choosing on one half of the log
        and re-planning on the other, did no better than the better of the two throughout. Re-read
        the move on the decisions logged after the choice, such as those after a
        :class:`DriftAlarm` sounds, and the re-plan price is the re-solved plan's.
        :meth:`keep_or_replan` tests one price against the other at a stated rate of wrong
        re-plans.

        **How far they reach.** Both are second order in the move, and hold as far as ``W`` does:
        while the plan's active set stays as it is, and for a move small against the channel (see
        :meth:`chc.plan.CausalPlan.decision_weight`). With a move of 10-15% of the channel's
        entries, the kept plan lost 0.095 where the keep price at the true move reads 0.107. A
        plan re-solved on the estimate from 30 decisions lost 0.18 where the re-plan price read
        0.37, its box capping how far it moved; from 400 and 1600, 0.024 and 0.0060 against 0.026
        and 0.0066.

        Raises:
            ValueError: on a weight whose channel is not the move's shape.
        """
        if tuple(weight.channel_shape) != self.estimate.shape:
            raise ValueError(
                f"the weight reads a channel of shape {tuple(weight.channel_shape)}, the move is"
                f" of shape {self.estimate.shape}"
            )
        w = np.asarray(weight.matrix, dtype=np.float64)
        d = self.estimate.ravel()
        ws = w @ self.covariance
        trace, trace_squared = float(np.trace(ws)), float(np.trace(ws @ ws))
        leverage = max(float(d @ ws @ w @ d) - trace_squared, 0.0)
        return MovePrice(
            keep=(float(d @ w @ d) - trace) / 2.0,
            keep_error=math.sqrt(4.0 * leverage + 2.0 * trace_squared) / 2.0,
            replan=trace / 2.0,
        )

    def keep_or_replan(
        self,
        plan: CausalPlan,
        *,
        level: float = 0.05,
        steps: int = 10_000,
        tolerance: float | None = None,
    ) -> KeepOrReplan:
        """Keep ``plan`` after its one-step channel moved, or re-plan on the estimate: the plan
        re-solved on the estimate, and a test that re-plans only where re-planning pays, wrongly
        with probability at most ``level``. *Experimental.*

        **The re-solve.** :meth:`price` reads the move in the cost of the plan whose one-step map
        is the model's plus ``E u``, ``u`` the action the field takes: the map
        :meth:`chc.plan.CausalPlan.decision_weight` perturbs. The plan's problem is solved again
        on that map at ``E = dh``, the estimate, with its cost, box and rows, by
        :func:`chc.plan.causal_plan`'s descent from ``plan``'s actions, for at most ``steps``
        steps. The move does not enter the model's field: a field plus ``dh u / dt`` steps to the
        moved map only where the model is stepped by Euler's map, and under RK4 the move would
        pass through the step's stages. The re-solved plan's model is the moved map, and it
        carries no tube, since what ``plan``'s tube was read with is not kept. It is that map's
        own plan, not a second-order one: on the budgeted plan of
        ``tests/test_keep_or_replan.py`` it is SLSQP's minimiser within 1e-5.

        **The test.** With ``W`` the decision weight, ``d`` the move and ``S`` the estimate's
        covariance, re-planning pays in expectation when ``d' W d > tr(W S)``. The test's null is
        ``d' W d <= tr(W S)``, and its statistic is :attr:`KeepOrReplan.difference`,
        ``keep - replan = (dh' W dh - 2 tr(W S)) / 2``. With ``dh ~ N(d, S)``, ``dh' W dh`` is a
        mixture of noncentral chi-squares over the eigenvalues ``l_i`` of ``W S``, whose
        noncentralities ``c_i`` meet ``sum l_i c_i = d' W d``, so the null holds many laws. The
        p-value is read, by Imhof's inversion, at the one that puts all of ``tr(W S)`` on the
        largest eigenvalue, where the tail is heaviest: exactly so on one direction, where the
        tail grows with the move, and on eigenvalues alike, where only the sum counts; on two
        directions as the split moves (``validation/keep_or_replan.mac`` STEPs 3-4); and over
        154 spectra of 2 to 11 directions, each split at random and whole on every direction, at
        levels up to 0.25. At 0.3 a split read a tail 0.010 heavier, so ``level`` stops at 0.2.
        The test re-plans where the p-value is at most ``level``: where the difference exceeds
        :attr:`KeepOrReplan.margin`. At the least favourable move of 40 000 Gaussian estimates it
        re-planned on 0.05 of them. A Wald test on ``keep_error`` re-plans far less often than its
        level, since the keep price's error grows with the move it reads: on one direction, 0.0029
        at a nominal 0.05 (STEP 5).

        What the level holds: one read, a ``dh`` near normal, and ``S`` read as known. A caller
        who reads the test after every batch and re-plans at its first ``replan`` re-plans
        wrongly more often than ``level``: the test is not anytime-valid. Watch the channel with
        :class:`DriftAlarm`, which is, and read the move once, on the decisions after it sounds.

        **What it costs.** On the budgeted plan of ``scripts/bench_channel_move.py``, 200 logs of
        each size, the test at 0.05 re-planned on 0.020, 0.035, 0.215 and 0.915 of the logs of 30,
        100, 400 and 1600 decisions, and lost 0.102, 0.099, 0.084 and 0.0124, where always keeping
        lost 0.095 and always re-planning 0.184, 0.080, 0.024 and 0.0060. It forgoes the
        re-plans that would lose, as comparing the two prices does not (0.149 at 30 decisions),
        and is slow to take the ones that pay: at 400 decisions re-planning pays four times over,
        yet a log's keep price spreads as far as its mean, and a move twice the null's edge in
        standard errors clears a one-sided test at 0.05 about a quarter of the time.

        **The re-solve and the test read one log.** Where the test re-plans, the estimate read a
        move large along ``W``, and its error is likely large there too: the re-solved plan loses
        more than ``replan`` on average, most near the margin. At 100 decisions, the logs the test
        re-planned on lost more than keeping did. Re-solve on a move re-read from the decisions
        logged after the choice, ``later.keep_or_replan(plan).replanned``, and ``replan`` is the
        re-solved plan's again: chosen on one log and re-planned on the next, the test lost 0.096,
        0.093, 0.081 and 0.0147.

        Raises:
            ValueError: on a ``level`` outside ``(0, 0.2]``, a move whose shape is not the plan's
                one-step channel's (see :meth:`price`), and what
                :meth:`chc.plan.CausalPlan.decision_weight` refuses.
        """
        if not 0.0 < level <= _REPLAN_LEVEL:
            raise ValueError(
                f"level is a false re-plan rate in (0, {_REPLAN_LEVEL}], got {level}: above it the"
                " move the p-value is read at need not be the null's least favourable"
            )
        weight = plan.decision_weight(tolerance)
        price = self.price(weight)
        margin, p_value = _replan_test(weight, self, price, level)
        return KeepOrReplan(
            price=price,
            margin=margin,
            p_value=p_value,
            level=level,
            decision="replan" if p_value <= level else "keep",
            replanned=_replanned(plan, np.asarray(self.estimate), steps),
        )


def channel_move(
    log: DecisionLog,
    residual: ArrayLike,
    *,
    dither_scale: ArrayLike,
    forgetting: float = 1.0,
) -> ChannelMove:
    """How far the plant's one-step channel lies from the model's, read off the logged dither, with
    the older decisions forgotten at a constant rate. *Experimental.*

    ``residual`` and ``dither_scale`` are :func:`channel_drift_evalues`': per decision, the next
    state less the model's one-step prediction at the action as applied, and the standard deviation
    each action's dither was drawn with. With ``xi = dither_j / dither_scale_j``, decision ``t``
    reads entry ``(i, j)`` as the product ``z = residual_i xi_j / dither_scale_j``. On a plant whose
    one-step map is ``g(x) + B u`` plus noise, ``residual_i = c + sum_k d_ik dither_k``, with ``d``
    the plant's channel less the model's and ``c`` everything else: the model's error in ``g``, the
    policy's action through ``d``, and the noise. When the dither is ``N(0, dither_scale^2)`` and
    independent of ``c``, ``E[z] = d_ij`` whatever ``c`` holds, and ``c`` adds to the product's
    variance rather than to its mean (``validation/dither_channel_move.mac`` STEPs 1-2).

    The estimate is the products' mean under the weights ``forgetting^k``, ``k`` the decisions
    since, so the last decision weighs 1. Re-read as decisions arrive, it follows a channel that
    moves, and is worth ``(1 + forgetting) / (1 - forgetting)`` equally weighted decisions once the
    log is long (STEP 3); ``1``, the default, weighs every decision alike. The covariance is the
    products' own, weighted the same way and scaled so that it is unbiased when they share one:
    ``E[sum_t w_t^2 (z_t - dh)(z_t - dh)'] = sum_t w_t^2 [(sum_(s != t) w_s)^2 + sum_(s != t)
    w_s^2] Var(z) / (sum w)^2``, which is ``(n - 1) Var(z)`` for equal weights. The products'
    errors are uncorrelated across decisions, since each dither is drawn after everything before
    it, so it holds for noise that moves with the state as well; unequal variances leave a bias of
    order ``1 / effective_size`` under forgetting, and none under equal weights.

    :meth:`ChannelMove.price` reads the move in the cost of a plan: what keeping it costs, and what
    re-solving it on the estimate would.

    On the drift monitor's plant (``scripts/bench_channel_move.py``, 2000 paths), whose model has
    the drift wrong and whose noise is Laplace, the estimate of a move of 0.07 lay within 0.75 of
    its standard errors of it over 500 and 2000 decisions, at dithers of 0.3 and 1.0; its spread
    was 0.99-1.03 of its standard error, and ``estimate +- 1.96`` of them covered the move on
    0.943-0.955 of the paths. With the channel at 1.4 for the last 1000 of 4000 decisions, the
    intervals covered what each estimate follows on 0.960 of the paths without forgetting and
    0.951 forgetting at 0.995.

    What the estimate needs, and the function cannot check: :func:`channel_drift_evalues`'
    contract. A plant affine in the action over one step, since a response nonlinear in the action
    reads into the product; a dither drawn as stated and applied as logged; and, for the move to be
    one number per entry, a channel that does not move with the state over the log: the estimate
    is the one-step channel's average over the decisions, weighted as above, and a plant integrated
    over a step has a channel that carries the drift's Jacobian, to first order in the step.

    Raises:
        ValueError: on a log with no dither or with a clipped decision (see
            :meth:`DecisionLog.dither_draws`), fewer than two decisions, a residual without one row
            per decision or not finite, a ``dither_scale`` that is not positive or is neither a
            scalar nor one per action, a dither the chi-square test in :func:`channel_drift_evalues`
            rejects, a ``forgetting`` outside ``(0, 1]``, or one so close to 0 that a single
            decision carries all the weight.
    """
    dither = log.dither_draws()
    size = dither.shape[0]
    xi = dither if dither.ndim == 2 else dither[:, None]
    r = _residual_rows(residual, size)
    if size < 2:
        raise ValueError(f"{size} decisions: the estimate's covariance needs two at least")
    if not 0.0 < forgetting <= 1.0:
        raise ValueError(f"forgetting must lie in (0, 1], got {forgetting}")
    states, actions = r.shape[1], xi.shape[1]
    sigma = _entries(dither_scale, (actions,), "dither_scale")
    if not np.all(sigma > 0.0):
        raise ValueError(f"dither_scale must be positive, got {np.min(sigma)}")
    xi = _standardised_dither(xi, sigma)
    products = (r[:, :, None] * (xi / sigma)[:, None, :]).reshape(size, states * actions)
    w = forgetting ** np.arange(size - 1, -1, -1, dtype=np.float64)
    total, squares = float(w.sum()), w * w
    estimate = w @ products / total
    # Sums over the other decisions, as sums of positive terms: ``total - w_t`` cancels to nothing
    # when one weight carries almost all of it.
    others = _exclusive_sums(w)
    spread = float(np.sum(squares * (others * others + _exclusive_sums(squares))))
    if not spread > 0.0:
        raise ValueError(
            f"forgetting at {forgetting:g} leaves all the weight on the last decision: nothing is"
            " left to estimate the covariance from"
        )
    centred = products - estimate
    covariance = (centred.T * squares) @ centred * (float(squares.sum()) / spread)
    for array in (estimate, covariance):
        array.setflags(write=False)
    return ChannelMove(
        estimate=estimate.reshape(states, actions),
        covariance=covariance,
        effective_size=total * total / float(squares.sum()),
    )


def _null_law(
    weight: NDArray[np.float64], covariance: NDArray[np.float64]
) -> tuple[_Array, _Array]:
    """The law of ``dh' W dh`` at the null's least favourable move, ``dh ~ N(d, S)``: the
    eigenvalues of ``W S``, and the noncentralities that put all of ``tr(W S)`` on the largest."""
    mixture = _mixture_weights(weight, covariance)
    shifts = np.zeros_like(mixture)
    if mixture.size and mixture.max() > 0.0:
        top = int(np.argmax(mixture))
        shifts[top] = float(mixture.sum()) / float(mixture[top])
    return mixture, shifts


def _replan_test(
    weight: DecisionWeight, move: ChannelMove, price: MovePrice, level: float
) -> tuple[float, float]:
    """The margin ``keep - replan`` must exceed to re-plan at ``level``, and the p-value of the
    move read, both under the null's least favourable law (:meth:`ChannelMove.keep_or_replan`)."""
    w = np.asarray(weight.matrix, dtype=np.float64)
    d = move.estimate.ravel()
    quadratic = float(d @ w @ d)
    trace = 2.0 * price.replan
    mixture, shifts = _null_law(w, move.covariance)
    if not np.any(shifts):
        # no noise along W: dh' W dh is d' W d, and re-planning pays wherever it is positive
        return -trace, 0.0 if quadratic > 0.0 else 1.0

    def excess(q: float) -> float:
        return _chi_square_mixture_survival(q, mixture, shifts) - level

    # by Cantelli's inequality the quantile lies below mean + sqrt(variance (1 - level) / level)
    mean = float(np.sum(mixture * (1.0 + shifts)))
    variance = float(np.sum(2.0 * mixture**2 * (1.0 + 2.0 * shifts)))
    high = mean + math.sqrt(variance * (1.0 - level) / level)
    critical = high if excess(high) >= 0.0 else brentq(excess, 0.0, high, xtol=1e-12 * high)
    p_value = _chi_square_mixture_survival(quadratic, mixture, shifts)
    return (critical - 2.0 * trace) / 2.0, p_value


def _exclusive_sums(values: _Array) -> _Array:
    """``sum_(s != t) values_s`` for each ``t``, from the two sides, with nothing subtracted."""
    before = np.concatenate([[0.0], np.cumsum(values)[:-1]])
    after = np.concatenate([np.cumsum(values[::-1])[:-1][::-1], [0.0]])
    return before + after


def _growth(mean: float, variance: float) -> float:
    """The growth rate one fixed bet guarantees against every law on ``[-1, oo)`` with this mean
    and variance: ``sup_lam E log(1 + lam Y)`` at the two-point law, which is the worst case (lab
    AG2; the minimax property is proved by a quadratic minorant of ``log(1 + lam y)``)."""
    if mean <= 0.0 or math.isinf(variance):
        return 0.0
    if variance == 0.0:
        return math.log1p(mean)
    p = variance / (variance + (1 + mean) ** 2)
    return p * math.log(variance / (variance + mean * (1 + mean))) + (1 - p) * math.log1p(mean)


class _Level:
    """The level a centred experiment reads each reward against: ``(1 - rho) m_new + rho m_base``,
    with ``m_new`` and ``m_base`` the rewards of the zone's earlier decisions in the experiment,
    each averaged under its own policy's weight. In blocks those are the two arms' read means.
    While one weight has summed to nothing the level is the other's mean, and before any decision
    it is 1/2. A zone's level starts again at a drift alarm and at its DEPLOY, from which the
    deployed blocks of a ``rollback_baseline_share`` read their own.

    A decision's level reads only the decisions before it, in its batch and in earlier ones, so it
    is predictable: the mixture draws the decision's action after it, and the difference of the
    two weights has mean 0 given it. A start again keeps that, since whether and when it comes is
    read from the decisions before."""

    def __init__(self) -> None:
        # [weighted reward, weight] by [candidate, baseline], summed in the decisions' order
        self.sums = np.zeros((2, 2))

    def read(self, w_new: _Array, w_base: _Array, reward: _Array, rho: float) -> _Array:
        """Each decision's level, from the decisions before it; the sums then take the batch."""
        weights = np.stack([w_new, w_base])
        terms = np.stack([weights * reward, weights])
        running = np.cumsum(np.concatenate([self.sums[:, :, None], terms], axis=-1), axis=-1)
        self.sums = running[:, :, -1].copy()
        total, weight = running[0, :, :-1], running[1, :, :-1]
        seen = weight > 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / weight
        level = np.where(
            seen.all(axis=0),
            (1.0 - rho) * mean[0] + rho * mean[1],
            np.where(seen[0], mean[0], np.where(seen[1], mean[1], 0.5)),
        )
        return np.clip(level, 0.0, 1.0)


class _Carryover:
    """A score test of a reward on the actions ``1 .. lags`` decisions back.

    A decision's score ``s = (candidate - baseline) / logged`` is fixed by the logged law of its
    mode: given the past, it does not depend on any later reward unless that reward reads the
    action. Where no reward depends on an earlier action, the score of decision ``t - k`` is
    uncorrelated with the reward at ``t``. The test reads that covariance within each mode, with
    the score and the reward centred on the mode's own means, and drops a pair whose two decisions
    were logged in different modes: a mode's scores need not have mean zero (a deterministic
    candidate, once deployed, scores ``1 - baseline`` on every decision), and its rewards have their
    own mean, so a covariance pooled across modes reads the switch as carryover. Each lag's sum of
    ``(s_(t-k) - s_bar) (r_t - r_bar)`` over the modes, over the square root of the summed squares,
    is near a standard normal. The test reads after ``_CARRYOVER_FIRST`` pairs and at every
    doubling after, the ``m``-th read at level ``_CARRYOVER_LEVEL / (m (m + 1))`` split over the
    lags, so a zone's false warnings over its whole run stay within ``_CARRYOVER_LEVEL`` as far as
    the normal law holds. It warns once."""

    _MODES: ClassVar[tuple[GateMode, ...]] = ("shadow", "experiment", "deployed")

    def __init__(self, lags: int) -> None:
        self.lags = lags
        self.scores = np.zeros(0)  # the last ``lags`` scores, oldest first
        self.modes = np.zeros(0, dtype=np.int64)  # and the modes they were logged in
        # per mode and lag, sum s^i r^j at [i, j], s and r taken from the mode's first decision so
        # that a constant score sums to zero exactly
        self.sums = np.zeros((len(self._MODES), 3, 3, lags))
        self.origin = np.full((len(self._MODES), 2), np.nan)
        self.next_read = _CARRYOVER_FIRST
        self.reads = 0
        self.warned = False

    def add(
        self, scores: _Array, rewards: _Array, mode: GateMode
    ) -> tuple[int, float, float] | None:
        """Add a batch logged in ``mode``, and return the lag, the statistic and the p-value of the
        most significant lag where this read rejects; ``None`` otherwise."""
        code = self._MODES.index(mode)
        if rewards.size and np.isnan(self.origin[code, 0]):
            self.origin[code] = scores[0], rewards[0]
        joined = np.concatenate([self.scores, scores])
        modes = np.concatenate([self.modes, np.full(scores.size, code)])
        held = self.scores.size
        powers = np.arange(3)
        for k in range(1, self.lags + 1):
            first = max(0, k - held)
            if first >= rewards.size:
                continue
            ends = slice(held + first - k, held + rewards.size - k)
            same = modes[ends] == code
            s = joined[ends][same] - self.origin[code, 0]
            r = rewards[first:][same] - self.origin[code, 1]
            self.sums[code, :, :, k - 1] += np.power.outer(s, powers).T @ np.power.outer(r, powers)
        self.scores = joined[-self.lags :]
        self.modes = modes[-self.lags :]
        pairs = self.sums[:, 0, 0, 0].sum()
        if self.warned or pairs < self.next_read:
            return None
        while self.next_read <= pairs:
            self.next_read *= 2
        self.reads += 1
        m = self.sums
        count = m[:, 0, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s_bar = np.where(count > 0, m[:, 1, 0] / count, 0.0)
            r_bar = np.where(count > 0, m[:, 0, 1] / count, 0.0)
        covariance = (m[:, 1, 1] - count * s_bar * r_bar).sum(axis=0)
        # sum (s - s_bar)^2 (r - r_bar)^2, expanded in the raw sums
        weights = np.array([1.0, -2.0, 1.0])
        s_terms = weights[:, None, None] * s_bar[None] ** np.array([0, 1, 2])[:, None, None]
        r_terms = weights[:, None, None] * r_bar[None] ** np.array([0, 1, 2])[:, None, None]
        variance = np.zeros(self.lags)
        for i in range(3):
            for j in range(3):
                variance += (s_terms[i] * r_terms[j] * m[:, 2 - i, 2 - j]).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(variance > 0.0, covariance / np.sqrt(variance), 0.0)
        p = 2.0 * special.ndtr(-np.abs(z))
        lag = int(np.argmin(p))
        if p[lag] >= _CARRYOVER_LEVEL / (self.reads * (self.reads + 1) * self.lags):
            return None
        self.warned = True
        return lag + 1, float(z[lag]), float(p[lag])


class _BlockCarryover:
    """An exact test, for a gate in blocks, that a block's read mean does not move with the draw of
    the block before.

    The experiment's blocks pair up in the order they run, and each pair reads its first block's
    draw against its second block's read mean ``R``. With carryover of order at most the burn-in,
    ``R`` does not depend on the first block's draw, and the design drew that independently of
    every earlier block and of the second block's draw, so given those and ``R`` the draw's score
    ``s``, ``1 / rho`` or ``-1 / (1 - rho)``, has mean 0 (Liu and Zhong 2026, arXiv:2602.23257,
    Theorem 4.1). Each pair's ``1 + lam s (R - c) / A`` then has mean 1, for ``c`` the mean read of
    the second block's policy over the earlier pairs (the other policy's while it has none, and 1/2
    before any) and ``A = max(1 / rho, 1 / (1 - rho)) max(c, 1 - c)``, the most ``|s (R - c)|`` can
    be. Their products, mixed over the gate's bets ``lam`` of either sign, are a test martingale,
    which by Ville's inequality ever reaches ``1 / _CARRYOVER_LEVEL`` with probability at most that
    level: at any number of blocks, read after every pair, whatever the rewards' dependence.

    A pair's first read enters no ``c`` before the pair closes, since it moves with the draw the
    pair tests, and a batch outside the experiment ends an open pair. It warns once."""

    def __init__(self, rho: float) -> None:
        self.scale = max(1.0 / rho, 1.0 / (1.0 - rho))  # the largest |s|
        self.first: tuple[float, float] | None = None  # the open pair's first block: s, R
        self.blocks = np.zeros(2)  # the closed pairs' blocks of the candidate, of the baseline
        self.reads = np.zeros(2)  # and their read means, summed
        self.log_wealth = np.zeros((2, _BETS.size))  # bets on a draw that raises R, that lowers it
        self.contrast = 0.0  # the pairs' s (R - c), summed
        self.pairs = 0
        self.warned = False

    def add(
        self, scores: _Array, rewards: _Array, mode: GateMode
    ) -> tuple[float, float, int] | None:
        """Add a batch of blocks logged in ``mode``, and return the e-value, the pairs' mean
        ``s (R - c)`` and their number at the pair where the test rejects; ``None`` otherwise.
        Once it has rejected, it reads nothing more."""
        if self.warned or mode != "experiment":
            self.first = None
            return None
        sides = np.multiply.outer([1.0, -1.0], _BETS)
        for score, reward in zip(scores.tolist(), rewards.tolist(), strict=True):
            if self.first is None:
                self.first = score, reward
                continue
            (draw, earlier), self.first = self.first, None
            arm = int(score < 0.0)
            if self.blocks[arm]:
                level = self.reads[arm] / self.blocks[arm]
            elif self.blocks[1 - arm]:
                level = self.reads[1 - arm] / self.blocks[1 - arm]
            else:
                level = 0.5
            term = draw * (reward - level)
            self.log_wealth += np.log1p(sides * (term / (self.scale * max(level, 1.0 - level))))
            self.contrast += term
            self.pairs += 1
            for s, r in ((draw, earlier), (score, reward)):
                self.blocks[int(s < 0.0)] += 1.0
                self.reads[int(s < 0.0)] += r
            log_e = float(np.logaddexp.reduce(self.log_wealth.ravel()))
            log_e -= math.log(self.log_wealth.size)
            if log_e >= -math.log(_CARRYOVER_LEVEL):
                self.warned = True
                return math.exp(log_e), self.contrast / self.pairs, self.pairs
        return None


def _centred(
    level: _Level, w_new: _Array, w_base: _Array, r: _Array, rho: float
) -> tuple[_Array, _Array, _Array]:
    """Each reward read less its predictable level ``c``, under a mixture whose candidate share is
    ``rho``. There ``w_new - w_base`` lies in ``[-1 / (1 - rho), 1 / rho]`` and has mean 0, so
    ``x = (w_new - w_base)(r - c)`` has mean ``V_new - V_base`` and, over that box and rewards in
    ``[0, 1]``, lies in ``[-below, above]``, with ``below = max(c / rho, (1 - c) / (1 - rho))``
    and ``above = max((1 - c) / rho, c / (1 - rho))``, both at least 1."""
    c = level.read(w_new, w_base, r, rho)
    x = (w_new - w_base) * (r - c)
    below = np.maximum(c / rho, (1.0 - c) / (1.0 - rho))
    above = np.maximum((1.0 - c) / rho, c / (1.0 - rho))
    return x, below, above


def _sides(
    stream: ArrayLike | BlockBatch, burn_in: int
) -> tuple[tuple[_Array, _Array], tuple[_Array, _Array], tuple[float, float]]:
    """What the two one-sided e-processes read off ``stream``, as :func:`chc._eprocess._sequence`
    takes them, and the range of the mean: an observation with the floors 0 and 1, or a block's
    gate increments, ``D R`` and ``D (1 - R)``, each with the floor ``1 / (1 - rho)``."""
    if isinstance(burn_in, bool) or not isinstance(burn_in, int | np.integer):
        raise TypeError(f"burn_in must be a whole number, got {burn_in!r}")
    if not isinstance(stream, BlockBatch):
        if burn_in != 0:
            raise ValueError(
                f"burn_in = {burn_in} for a stream not in blocks: a burn-in is the start of a block"
            )
        x = _vector(stream, "stream")
        if x.size and not (np.min(x) >= 0.0 and np.max(x) <= 1.0):
            raise ValueError(f"observations must lie in [0, 1], got [{np.min(x)}, {np.max(x)}]")
        return (x, np.zeros_like(x)), (-x, np.ones_like(x)), (0.0, 1.0)
    periods = stream.reward.shape[1]
    if not 0 <= burn_in < periods:
        raise ValueError(
            f"burn_in must lie in [0, {periods}), so that a block has a period to read, got"
            f" {burn_in}"
        )
    if stream.logged.size and np.max(stream.logged) >= 1.0:
        raise ValueError(
            "a block logged at probability 1 was not drawn, so it reads no contrast: each block"
            " must have drawn its policy with both policies possible"
        )
    rho = np.where(stream.candidate, stream.logged, 1.0 - stream.logged)  # the candidate's chance
    weight = np.where(stream.candidate, 1.0 / rho, -1.0 / (1.0 - rho))
    read = stream.reward[:, burn_in:].mean(axis=1)
    floor = 1.0 / (1.0 - rho)
    return (weight * read, floor), (weight * (1.0 - read), floor), (-1.0, 1.0)


def betting_eprocess(
    stream: ArrayLike | BlockBatch,
    mean: float,
    *,
    alternative: Literal["greater", "less"] = "greater",
    burn_in: int = 0,
) -> _Array:
    """The gate's betting e-process against a mean, after each observation or block.
    *Experimental.*

    For observations ``x_t`` in ``[0, 1]`` and a ``mean`` ``m`` in ``(0, 1)``, ``"greater"`` bets
    that the mean exceeds ``m``. Each observation's increment is ``Y_t = (x_t - m) / m``, at least
    -1, and the e-process is the gate's: the mixture, with equal weights, over the twelve constant
    bets ``lam_k = 0.9 * 2^-k`` of ``prod_t (1 + lam_k Y_t)``. While each ``x_t``'s mean given the
    past is at most ``m``, it is a test supermartingale, so by Ville's inequality it ever reaches
    ``1 / alpha`` with probability at most ``alpha``: at any number of looks, whatever the law of
    the observations and their dependence. ``"less"`` bets that the mean falls short of ``m``, on
    ``Y_t = (m - x_t) / (1 - m)``, against the null that each mean is at least ``m``.

    A :class:`BlockBatch` holds the blocks of an experiment on policies, each of which drew the
    candidate with a probability ``rho`` in ``(0, 1)`` and logged the chance of its draw. There
    ``mean`` is a contrast ``m`` in ``[-1, 1]``, and the e-process reads the gate's own block
    increments: ``R``, the block's mean reward after its first ``burn_in`` periods, weighted by
    ``D = 1 / rho`` where the block ran the candidate and ``D = -1 / (1 - rho)`` where it ran the
    baseline. ``"greater"`` is the gate's DEPLOY e-process at the margin ``delta = m``, on
    ``Y = (D R - m) / (1 / (1 - rho) + m)``, and ``"less"`` its harm e-process at ``delta_harm =
    -m``, on ``Y = (D (1 - R) + m) / (1 / (1 - rho) - m)``. Given everything before a block, ``D R``
    has mean the block's read mean under the candidate less that under the baseline, whatever the
    rewards' dependence: the only randomness the argument uses is the design's draw (see
    :mod:`chc.gate`). The nulls are that every block's contrast, so read, is at most ``m``, or at
    least ``m``.

    The recursion, the null's mean of each factor and Ville's bound are checked in exact rationals
    in ``validation/betting_confidence_sequence.mac``.

    Args:
        stream: observations in ``[0, 1]``, one per time, or a :class:`BlockBatch`.
        mean: the mean the null is read at; in blocks, the contrast.
        alternative: ``"greater"`` or ``"less"``.
        burn_in: the periods at the start of each block that are not read; blocks only.

    Returns:
        The e-process after each observation or block, ``inf`` past ``exp(709)``, where a float
        overflows.

    Raises:
        ValueError: on observations outside ``[0, 1]`` or not finite, a ``mean`` outside ``(0,
            1)``, or in blocks outside ``[-1, 1]``, an ``alternative`` that is neither, a block
            logged at probability 1, which its design did not draw, or a ``burn_in`` that leaves no
            period of a block or is set for a stream not in blocks.
        TypeError: on a ``burn_in`` that is not a whole number.
    """
    above, below, _ = _sides(stream, burn_in)
    blocks = isinstance(stream, BlockBatch)
    if not (-1.0 <= mean <= 1.0 if blocks else 0.0 < mean < 1.0):
        within = "[-1, 1] for a contrast of blocks" if blocks else "(0, 1) for a stream"
        raise ValueError(f"mean must lie in {within}, got {mean}")
    if alternative == "greater":
        values, floor = above
        increments = (values - mean) / (floor + mean)
    elif alternative == "less":
        values, floor = below
        increments = (values + mean) / (floor - mean)
    else:
        raise ValueError(f'alternative must be "greater" or "less", got {alternative!r}')
    with np.errstate(over="ignore"):
        return np.exp(_log_eprocess(increments))


def ebh(e_values: ArrayLike, alpha: float = 0.05) -> NDArray[np.bool_]:
    """e-BH: which of ``K`` nulls to reject, from one e-value each, with the expected share of
    wrong rejections among those made at most ``alpha``, under any dependence between the
    e-values (Wang and Ramdas 2022, JRSSB 84(3), 822-852). *Experimental.*

    It rejects each null whose e-value is at least ``K / (alpha r)``, ``r`` the largest rank at
    which the ``r``-th largest e-value is at least ``K / (alpha r)``, and none where no rank is.
    A rejected null's e-value is at least ``K / (alpha R)``, ``R`` the rejections, so its share
    ``1 / R`` of them is at most ``alpha e / K``; summed over the true nulls, whose e-values have
    mean at most 1, the share is at most ``alpha`` in expectation
    (``validation/betting_confidence_sequence.mac``). :class:`DeploymentGate` reads it over its
    zones at every read.

    Args:
        e_values: one non-negative e-value per null; ``inf`` is one.
        alpha: the bound on the expected share of wrong rejections.

    Returns:
        One boolean per null, ``True`` where it is rejected.

    Raises:
        ValueError: on e-values that are not a vector, NaN or negative, or an ``alpha`` outside
            ``(0, 1)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    e = np.array(_real_numbers(e_values, "e_values"), dtype=np.float64)
    if e.ndim != 1:
        raise ValueError(f"e_values must be a vector, got shape {e.shape}")
    if np.isnan(e).any() or (e < 0.0).any():
        raise ValueError("e-values must be non-negative numbers, inf allowed")
    with np.errstate(divide="ignore"):
        return _ebh(np.log(e), alpha)


def confidence_sequence(
    stream: ArrayLike | BlockBatch,
    alpha: float = 0.05,
    *,
    burn_in: int = 0,
    resolution: float = 1e-3,
) -> tuple[_Array, _Array]:
    """After each observation or block, the means no betting e-process has rejected: a confidence
    sequence. *Experimental.*

    ``lower`` is the largest mean at which :func:`betting_eprocess`'s ``"greater"`` e-process has
    reached ``2 / alpha``, at that observation or before, and ``upper`` the smallest at which its
    ``"less"`` one has. While every observation's mean given the past is ``mu``, both e-processes
    at ``mu`` are test supermartingales, so by Ville's inequality the chance that ``[lower,
    upper]`` ever leaves ``mu`` out is at most ``alpha``, ``alpha / 2`` on each side: the interval
    may be read after every observation and acted on whenever it says so. It is the betting
    confidence sequence of Waudby-Smith and Ramdas (2024, JRSSB 86(1), 1-27), read with the gate's
    bets. Each side also holds on its own composite null: where every mean is at most ``mu``,
    ``lower`` ever passes ``mu`` with probability at most ``alpha / 2``, and ``upper`` likewise
    where every mean is at least ``mu``. Each factor of the first e-process is nonincreasing in the
    mean and each of the second nondecreasing (``validation/betting_confidence_sequence.mac``), so
    the means not rejected form an interval. A mean once rejected stays rejected, and the ends only
    move inward, as a running intersection's do.

    For a :class:`BlockBatch` the sequence is for the contrast, the candidate's read mean less the
    baseline's, and is read off the gate's own e-processes: ``lower`` from the DEPLOY e-process
    at each margin, ``upper`` from the harm e-process. It is design-based: it holds whatever the
    rewards' dependence, as long as every block's contrast given the blocks before is the same, as
    it is where the burn-in covers the plant's carryover (see :mod:`chc.gate`).

    The means are read on a grid with steps of at most ``resolution``, and each end is rounded
    outward to it, so the exact set lies within ``[lower, upper]``; it is never narrower than one
    step. A ``lower`` above ``upper`` says that no mean is left: the mean moved, or the
    one-in-``1 / alpha`` event happened. Not covered: observations without a known bound, a ratio
    of two means, and an outcome that arrives after the next look.

    Args:
        stream: observations in ``[0, 1]``, one per time, or a :class:`BlockBatch`.
        alpha: the chance that the sequence ever leaves the mean out.
        burn_in: the periods at the start of each block that are not read; blocks only.
        resolution: the largest step of the grid the means are read on.

    Returns:
        ``(lower, upper)``, one entry each per observation or block: ``0`` and ``1``, or in
        blocks ``-1`` and ``1``, while nothing is rejected.

    Raises:
        ValueError: on what :func:`betting_eprocess` refuses in ``stream`` and ``burn_in``, an
            ``alpha`` outside ``(0, 1)``, or a ``resolution`` outside ``(0, 0.5]``.
        TypeError: on a ``burn_in`` that is not a whole number.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not 0.0 < resolution <= 0.5:
        raise ValueError(f"resolution must lie in (0, 0.5], got {resolution}")
    above, below, ends = _sides(stream, burn_in)
    span = ends[1] - ends[0]
    grid = np.linspace(*ends, math.ceil(span / resolution - 1e-9) + 1)
    if not isinstance(stream, BlockBatch):
        grid = grid[1:-1]  # a mean of 0 or 1 is one no increment can be scaled at
    return _sequence(above, below, grid, ends, alpha)


@dataclass
class _Zone:
    plan: ZonePlan
    drift: DriftAlarm
    mode: GateMode = "shadow"
    improvement: _Evidence = field(default_factory=_Evidence)
    harm: _Evidence = field(default_factory=_Evidence)
    rollback: _Evidence | _RestartEvidence = field(default_factory=_Evidence)
    futility: _Evidence = field(default_factory=_Evidence)
    futile: bool = False  # the futility e-value crossed in this epoch; a crossing is a rejection
    decisions: int = 0
    carryover: _Carryover | _BlockCarryover | None = None
    level: _Level = field(default_factory=_Level)  # read only by centred increments


class DeploymentGate:
    """Shadow evidence per zone that ends in DEPLOY, HOLD, EXPERIMENT or ROLLBACK, read any time.

    Whenever the gate is read -- after every batch, or at a time chosen by looking at the data --
    and under the conditions in :mod:`chc.gate`:

    * the expected share of wrong DEPLOY decisions among those made so far is at most ``alpha``,
      under any dependence across zones; a DEPLOY is wrong when the candidate does not beat the
      baseline by more than ``delta`` over the decisions read, which says nothing of a contrast that
      turns after them. A zone deployed and later rolled back still counts among the DEPLOYs,
      its evidence frozen at the DEPLOY: the share among the zones still deployed at a read is not
      what is bounded;
    * each HOLD for harm, and each ROLLBACK on evidence, is wrong with probability at most
      ``alpha_harm``;
    * with drift e-values supplied, an unchanged channel alarms at most once per ``drift_arl``
      decisions on average;
    * with ``alpha_futility``, each futility stop is wrong with probability at most
      ``alpha_futility``; a stop is wrong when the candidate beats the baseline by more than
      ``delta + min_effect``.

    The rules, in order, for each zone at each read:

    1. a drift alarm: HOLD, and the zone's evidence opens a new epoch; ROLLBACK if deployed;
    2. selected by e-BH over every zone's e-value: DEPLOY;
    3. the harm e-value reaches ``1 / alpha_harm``: HOLD, and the zone retires;
    4. with ``alpha_futility``, the futility e-value has reached ``1 / alpha_futility`` in this
       epoch: SHADOW, back from an experiment, and the zone does not switch to EXPERIMENT again;
    5. in shadow, a verdict at ``min_effect`` would take longer than the ``horizon`` has left, and
       the mixture would gather evidence faster: EXPERIMENT;
    6. otherwise the zone stays where it is, in shadow or in the experiment.

    A deployed zone is watched by a rollback e-process on the baseline's weight. A retired zone
    reads HOLD from then on; a new candidate is a new hypothesis, for a new gate. :meth:`mode` says
    how to log a zone's next batch: under the baseline in ``"shadow"``, under
    ``(1 - rho) baseline + rho candidate`` in ``"experiment"``, and under the candidate once
    ``"deployed"``. The gate keeps its evidence in memory, and one caller updates it at a time.

    In blocks (``GateConfig.block_length``), each zone is fed a :class:`BlockBatch` and starts in
    ``"experiment"``, where each block runs the candidate with probability ``rho``. ``"shadow"``,
    after a futility stop, runs the baseline's blocks, and ``"deployed"`` the candidate's. Shadow
    blocks are no evidence for the candidate, so rule 5 sends a shadow zone back to the experiment
    as soon as it may enter one, and a deployed zone's rollback evidence has no baseline block to
    read: only a drift alarm rolls it back. With ``rollback_baseline_share = q``, ``"deployed"``
    runs the baseline's blocks with probability ``q``, logged at ``q``, and the candidate's at
    ``1 - q``, and the rollback reads them.

    Raises:
        ValueError: on no zones.
    """

    def __init__(self, plans: Mapping[str, ZonePlan], config: GateConfig) -> None:
        if not plans:
            raise ValueError("the gate needs at least one zone")
        self.config = config
        start: GateMode = "shadow" if config.block_length is None else "experiment"

        def carryover() -> _Carryover | _BlockCarryover | None:
            if config.block_length is not None:
                return _BlockCarryover(config.rho) if config.check_burn_in else None
            return _Carryover(config.carryover_lags) if config.carryover_lags else None

        def rollback() -> _Evidence | _RestartEvidence:
            unread = config.block_length is not None and config.rollback_baseline_share is None
            if not config.rollback_restart or unread:
                return _Evidence()
            return _RestartEvidence(config.rollback_restart, config.rollback_horizon)

        self._zones = {
            name: _Zone(
                plan,
                DriftAlarm(config.drift_arl),
                start,
                rollback=rollback(),
                carryover=carryover(),
            )
            for name, plan in plans.items()
        }

    def mode(self, zone: str) -> GateMode:
        return self._zones[zone].mode

    _claim_form: ClassVar[ClaimForm] = ClaimForm(
        what=(
            "the expected share of wrong DEPLOY decisions across zones, at most alpha at every "
            "read, by e-BH over each zone's e-process"
        ),
        object="population",
        premises=(
            ("propensities", "the propensities were logged at decision time, not fitted later"),
            ("no_spillover", "each zone's null holds given every zone's past"),
            ("no_carryover", "a decision's reward does not depend on earlier decisions"),
            ("rewards", "the rewards lie in [0, 1]"),
            ("steady_contrast", "the contrast holds still over the decisions read"),
        ),
    )

    def claim(self) -> Claim:
        """The gate's guarantee, as its evidence stands now, as one :class:`chc.claim.Claim`.
        *Experimental.*

        Carryover is tested where every zone runs the carryover check, and a warning refuses the
        claim; the rewards are checked, since a batch outside ``[0, 1]`` is refused."""
        checks = [zone.carryover for zone in self._zones.values()]
        tested = all(check is not None for check in checks)
        warned = [
            name for name, zone in self._zones.items() if zone.carryover and zone.carryover.warned
        ]
        config = self.config
        return self._claim_form.fill(
            {
                "propensities": "assumed",
                "no_spillover": "assumed",
                "no_carryover": "tested" if tested else "assumed",
                "rewards": "checked",
                "steady_contrast": "assumed",
            },
            scope={"zones": len(self._zones)},
            errors={
                "alpha": ("statistical", config.alpha),
                "alpha_harm": ("statistical", config.alpha_harm),
            },
            refusals=[f"carryover was warned of in {', '.join(warned)}"] if warned else [],
        )

    def update(self, batches: Mapping[str, ZoneBatch | BlockBatch]) -> dict[str, Verdict]:  # noqa: C901, PLR0912
        """Add each zone's batch to its evidence and return every zone's verdict.

        A zone without a batch keeps its evidence and still gets a verdict, since e-BH reads every
        zone's; a retired zone's batch is ignored. Every batch is checked before any is added. A
        gate in blocks reads each block as one decision, whose action is the policy drawn.

        Raises:
            KeyError: on a zone the gate has no plan for.
            TypeError: on a :class:`BlockBatch` for a gate not in blocks, or a :class:`ZoneBatch`
                for one that is.
            ValueError: on a batch whose logged propensities are not the mode's, blocks whose
                length is not ``block_length``, or drift e-values that change their number of
                detectors mid-run.
        """
        cfg = self.config
        unknown = sorted(set(batches) - set(self._zones))
        if unknown:
            raise KeyError(f"the gate has no plan for zones {unknown}")
        given = {z: b for z, b in batches.items() if self._zones[z].mode != "retired"}
        live = {z: self._decisions(z, b) for z, b in given.items()}
        for z, b in live.items():
            self._check(z, b, given[z].drift)
        alarms = {
            z: b.drift is not None and self._zones[z].drift.update(b.drift)
            for z, b in given.items()
        }
        for z, b in live.items():
            zone = self._zones[z]
            zone.decisions += given[z].reward.size
            w_new, w_base, r = b.candidate / b.logged, b.baseline / b.logged, b.reward
            if isinstance(zone.carryover, _BlockCarryover):
                found = zone.carryover.add(w_new - w_base, r, zone.mode)
                self._check_block_carryover(z, zone, found)
            elif zone.carryover is not None:
                self._check_carryover(z, zone, zone.carryover.add(w_new - w_base, r, zone.mode))
            if zone.mode == "deployed":
                share = cfg.rollback_baseline_share
                if share is None:
                    harm = ((w_base - w_new) * r - cfg.delta_harm) / (1 + cfg.delta_harm)
                else:
                    harm = self._randomised_harm(zone, w_new, w_base, r, share)
                zone.rollback.add(harm)
                continue
            if cfg.centred and zone.mode == "experiment":
                self._add_centred(zone, w_new, w_base, r)
            else:
                bound = 1.0 if zone.mode == "shadow" else 1.0 / (1.0 - cfg.rho)
                diff = w_new - w_base
                zone.improvement.add((diff * r - cfg.delta) / (bound + cfg.delta))
                zone.harm.add((diff * (1 - r) - cfg.delta_harm) / (bound + cfg.delta_harm))
                if cfg.alpha_futility is not None:
                    # The harm increment at the margin -(delta + min_effect): E[diff (1 - r)] is
                    # V_base - V_new, so this bets against V_new - V_base >= delta + min_effect.
                    worth = cfg.delta + cfg.min_effect
                    zone.futility.add((diff * (1 - r) + worth) / (bound - worth))
            if alarms[z]:
                zone.improvement.restart()
                zone.harm.restart()
                zone.futility.restart()
                zone.futile = False
                zone.level = _Level()

        # A zone's improvement evidence stops at DEPLOY or retirement, so e-BH reads stopped
        # e-values, and the deployed set is self-consistent at every read.
        log_e = np.array([zone.improvement.log_value for zone in self._zones.values()])
        selected = dict(zip(self._zones, _ebh(log_e, cfg.alpha), strict=True))
        verdicts: dict[str, Verdict] = {}
        for z, zone in self._zones.items():
            before, alarm, futile = zone.mode, alarms.get(z, False), zone.futile
            verdicts[z] = self._rule(zone, alarm, bool(selected[z]))
            if zone.mode != before or alarm or zone.futile != futile:
                _log.info(
                    "gate verdict",
                    extra={
                        "chc_event": "deployment_gate",
                        "zone": z,
                        "verdict": verdicts[z],
                        "mode": zone.mode,
                        "centred": cfg.centred,
                        "drift_alarm": alarm,
                        "futile": zone.futile,
                        "log_evidence": zone.improvement.log_value,
                        "log_harm": zone.harm.log_value,
                        "log_futility": zone.futility.log_value,
                        "log_rollback": zone.rollback.log_value,
                        "rollback_restart": cfg.rollback_restart,
                        "rollback_horizon": cfg.rollback_horizon,
                        "epoch": zone.improvement.epoch,
                        "decisions": zone.decisions,
                    },
                )
        return verdicts

    def _add_centred(self, zone: _Zone, w_new: _Array, w_base: _Array, r: _Array) -> None:
        """The experiment's increments, each reward read less its predictable level; harm and
        futility bet on ``-x``."""
        cfg = self.config
        x, below, above = _centred(zone.level, w_new, w_base, r, cfg.rho)
        zone.improvement.add((x - cfg.delta) / (below + cfg.delta))
        zone.harm.add((-x - cfg.delta_harm) / (above + cfg.delta_harm))
        if cfg.alpha_futility is not None:
            worth = cfg.delta + cfg.min_effect
            zone.futility.add((worth - x) / (above - worth))

    def _randomised_harm(
        self, zone: _Zone, w_new: _Array, w_base: _Array, r: _Array, q: float
    ) -> _Array:
        """A deployed zone's rollback increments in blocks that run the baseline with probability
        ``q``: the experiment's harm increments under a mixture whose candidate share is
        ``1 - q``. The block's weights are ``1 / (1 - q)`` on the candidate's blocks and ``1 / q``
        on the baseline's, so ``(w_new - w_base)(1 - r)`` has mean ``V_base - V_new`` given the
        past and is at least ``-1 / q``; centred, ``x`` is at most ``max((1 - c) / (1 - q),
        c / q)`` (``validation/gate_block_rollback.mac``)."""
        cfg = self.config
        if cfg.centred:
            x, _, above = _centred(zone.level, w_new, w_base, r, 1.0 - q)
            return (-x - cfg.delta_harm) / (above + cfg.delta_harm)
        return ((w_new - w_base) * (1.0 - r) - cfg.delta_harm) / (1.0 / q + cfg.delta_harm)

    def _check_carryover(
        self, name: str, zone: _Zone, found: tuple[int, float, float] | None
    ) -> None:
        if found is None:
            return
        lag, statistic, p_value = found
        _log.warning(
            "zone %r: the reward reads the action %d decisions back (z = %.2f, p = %.2g), so the"
            " gate's per-decision evidence certifies the myopic contrast, not that of running the"
            " candidate for good; run the gate in blocks, GateConfig(block_length=L, burn_in=b),"
            " with b at least the carryover's order",
            name,
            lag,
            statistic,
            p_value,
            extra={
                "chc_event": "gate_carryover",
                "zone": name,
                "lag": lag,
                "statistic": statistic,
                "p_value": p_value,
                "decisions": zone.decisions,
            },
        )

    def _check_block_carryover(
        self, name: str, zone: _Zone, found: tuple[float, float, int] | None
    ) -> None:
        if found is None:
            return
        e_value, contrast, pairs = found
        burn_in = self.config.burn_in
        _log.warning(
            "zone %r: a block's read mean moves with the policy of the block before (e = %.3g, so"
            " p <= %.2g, over %d pairs of blocks; %+.3g when the block before ran the candidate"
            " rather than the baseline), so the read periods still see that block and a DEPLOY"
            " would not certify the sustained contrast; raise burn_in, now %d, to at least the"
            " carryover's order",
            name,
            e_value,
            1.0 / e_value,
            pairs,
            contrast,
            burn_in,
            extra={
                "chc_event": "gate_carryover",
                "zone": name,
                "lag": 1,
                "e_value": e_value,
                "p_value": 1.0 / e_value,
                "contrast": contrast,
                "pairs": pairs,
                "burn_in": burn_in,
                "decisions": zone.decisions,
            },
        )

    def _decisions(self, name: str, batch: ZoneBatch | BlockBatch) -> ZoneBatch:
        """The batch as decisions: as given, or, in blocks, one per block."""
        length = self.config.block_length
        if length is None:
            if not isinstance(batch, ZoneBatch):
                raise TypeError(
                    f"zone {name!r}: a gate not in blocks reads a ZoneBatch, got"
                    f" {type(batch).__name__}"
                )
            return batch
        if not isinstance(batch, BlockBatch):
            raise TypeError(
                f"zone {name!r}: a gate in blocks of {length} periods reads a BlockBatch, got"
                f" {type(batch).__name__}"
            )
        if batch.reward.shape[1] != length:
            raise ValueError(
                f"zone {name!r}: blocks of {batch.reward.shape[1]} periods, where the gate's are"
                f" {length}"
            )
        return _per_block(batch, self.config.burn_in)

    def _check(self, name: str, batch: ZoneBatch, drift: _Array | None) -> None:
        zone, rho = self._zones[name], self.config.rho
        if zone.mode == "shadow":
            expected, policy = batch.baseline, "the baseline"
        elif zone.mode == "deployed" and self.config.rollback_baseline_share is not None:
            q = self.config.rollback_baseline_share
            expected = q * batch.baseline + (1.0 - q) * batch.candidate
            policy = f"the candidate, with the baseline's blocks at probability {q:g}"
        elif zone.mode == "deployed":
            expected, policy = batch.candidate, "the candidate"
        else:
            expected = (1.0 - rho) * batch.baseline + rho * batch.candidate
            policy = f"the mixture {1.0 - rho:g} baseline + {rho:g} candidate"
        gap = np.abs(batch.logged - expected) > _MATCH * expected
        if gap.any():
            worst = float(np.max(np.abs(batch.logged - expected) / np.maximum(expected, 1e-300)))
            raise ValueError(
                f"zone {name!r} is in {zone.mode} and must log under {policy}, but {int(gap.sum())}"
                f" of {gap.size} logged propensities differ from it (largest relative gap"
                f" {worst:.3g}, tolerance {_MATCH:g}); a propensity fitted after the fact is not"
                " a logged one"
            )
        detectors = zone.drift.detectors
        if drift is not None and detectors is not None and drift.shape[1] != detectors:
            raise ValueError(
                f"zone {name!r}: {drift.shape[1]} drift detectors, where the running"
                f" statistic has {detectors}"
            )

    def _rule(self, zone: _Zone, alarm: bool, selected: bool) -> Verdict:
        threshold = math.log(1.0 / self.config.alpha_harm)
        if zone.mode == "retired":
            return "hold"
        if zone.mode == "deployed":
            if alarm or zone.rollback.log_value >= threshold:
                zone.mode = "retired"
                return "rollback"
            return "deploy"
        if alarm:
            return "hold"
        if selected:
            zone.mode = "deployed"
            # The deployed blocks' level reads only them: the experiment's arm means need not be
            # the deployed regime's, and a stale level adds its error's square to the variance.
            zone.level = _Level()
            return "deploy"
        if zone.harm.log_value >= threshold:
            zone.mode = "retired"
            return "hold"
        if self._futile(zone):
            zone.mode = "shadow"
            return "shadow"
        if zone.mode == "shadow" and (
            self.config.block_length is not None or self._experiment_is_faster(zone)
        ):
            zone.mode = "experiment"
            return "experiment"
        return "shadow" if zone.mode == "shadow" else "experiment"

    def _futile(self, zone: _Zone) -> bool:
        """The futility e-value has reached ``1 / alpha_futility`` in this epoch. The flag stays up
        after the e-value falls back: a crossing rejects, and an experiment that re-entered on the
        way down would stop again."""
        level = self.config.alpha_futility
        if level is not None and zone.futility.log_value >= math.log(1.0 / level):
            zone.futile = True
        return zone.futile

    def _experiment_is_faster(self, zone: _Zone) -> bool:
        """Shadow cannot reach a lone e-BH selection at ``min_effect`` in the horizon left, and the
        mixture, which bounds both weights, would grow evidence faster. Both rates are the two-point
        bound, with the variance ``chi2`` in shadow and ``2 tv / min(rho, 1 - rho)`` under the
        mixture (lab AG2). A rule on the budget alone sent 99.8 % of slow nulls to EXPERIMENT."""
        cfg = self.config
        bound = 1.0 / (1.0 - cfg.rho)
        shadow = _growth(cfg.min_effect / (1 + cfg.delta), zone.plan.chi2 / (1 + cfg.delta) ** 2)
        spread = 2.0 * zone.plan.tv / min(cfg.rho, 1.0 - cfg.rho)
        mixture = _growth(cfg.min_effect / (bound + cfg.delta), spread / (bound + cfg.delta) ** 2)
        weight = _epoch_weight(zone.improvement.epoch)
        need = (
            math.log(_BETS.size * len(self._zones) / (cfg.alpha * weight))
            - zone.improvement.log_mixture
        )
        return mixture > shadow and max(need, 0.0) > shadow * (cfg.horizon - zone.decisions)
