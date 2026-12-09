"""Calibrated pessimism: a deep-ensemble residual whose disagreement, conformalised for coverage,
scores predictive uncertainty for the offline-safety penalty (its ``U`` term).

``chc.support`` scores *density distance* ``D((x,u),D)``; this module supplies the complementary
*calibrated predictive uncertainty* ``U(x,u)``. Fit K residuals as a deep ensemble; their member
disagreement is the epistemic uncertainty of the learned dynamics (large where the members, trained
on the same offline data, extrapolate apart), and split conformal turns it into interval widths that
cover with probability at least ``1 - alpha`` on data exchangeable with the calibration split, given
at least ``(1 - alpha) / alpha`` calibration transitions. Both plug into the same penalty channel of
:func:`chc.support.pessimistic_control` via ``penalty_trajectory(xs, us) -> scalar``, so model
exploitation is bounded, not merely discouraged.

A third scorer, :class:`WassersteinPenalty`, targets the *deployment-shift* failure mode rather than
in-distribution epistemic spread: a Wasserstein-1 distributionally-robust margin
(``radius * Sigma ||d r / d x||``) that keeps control where a small shift of the state distribution
cannot move the learned dynamics much.
"""

from __future__ import annotations

import itertools
import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, sparse, special
from scipy import linalg as scipy_linalg
from scipy.optimize import brentq, linprog
from scipy.stats import chi2
from scipy.stats import t as student_t

from chc import _units
from chc.claim import Claim, ClaimForm
from chc.cost import QuadraticCost
from chc.dynamics import Dynamics, HybridDynamics, LinearDynamics
from chc.dynamics_id import Integrator
from chc.frames import _real_entries, _real_numbers
from chc.integrate import rk4_step
from chc.residual import ContractiveResidual, LipschitzResidual, MLPResidual
from chc.train import fit_residual, one_step_mse

__all__ = [
    "ConfoundingBoundCurve",
    "ConfoundingRobustCertificate",
    "ConfoundingRobustClosedLoopCertificate",
    "ConfoundingRobustPenalty",
    "ContractiveRolloutCertificate",
    "EnsembleResidual",
    "EnsembleUncertainty",
    "GammaBenchmark",
    "GammaBenchmarkCertificate",
    "HorizonConformal",
    "LipschitzRolloutCertificate",
    "NestedCVaRPenalty",
    "NestedRiskCertificate",
    "ShardedEnsembleCertificate",
    "SplitConformal",
    "TimeVaryingRolloutCertificate",
    "WassersteinPenalty",
    "benchmark_gamma",
    "certified_horizon",
    "closed_loop_rollout_bound",
    "confounding_cost_bound_certificate",
    "confounding_robust_certificate",
    "confounding_robust_closed_loop_bound",
    "confounding_robust_closed_loop_certificate",
    "confounding_robust_inflation",
    "confounding_robust_radius",
    "constraint_margin",
    "contractive_rollout_bound",
    "contractive_rollout_certificate",
    "cvar_upper",
    "fit_ensemble",
    "gamma_benchmark_certificate",
    "gaussian_mixing",
    "horizon_errors",
    "linear_rollout_bound",
    "lipschitz_rollout_bound",
    "lipschitz_rollout_certificate",
    "mixing_penalty",
    "msm_worst_case_mean",
    "negative_control_gamma",
    "nested_risk_certificate",
    "sharded_ensemble_certificate",
    "support_calibrated_error",
    "time_varying_rollout_bound",
    "time_varying_rollout_certificate",
]


class EnsembleResidual(eqx.Module):
    """Deep ensemble of residuals: K members whose mean is the field, whose spread is uncertainty.

    Duck-types the ``Dynamics`` protocol -- ``__call__`` returns the member mean, so it drops into
    ``HybridDynamics.residual``. ``disagreement`` is the total variance across members (epistemic
    uncertainty of the learned part), ~0 where members agree and large where they extrapolate apart.
    """

    members: tuple[Dynamics, ...]

    def member_outputs(self, t: float | Array, x: Array, u: Array) -> Array:
        """Stack the K member vector fields at ``(t, x, u)`` -> shape ``(K, out_dim)``."""
        return jnp.stack([member(t, x, u) for member in self.members])

    def __call__(self, t: float | Array, x: Array, u: Array) -> Array:
        return jnp.mean(self.member_outputs(t, x, u), axis=0)

    def disagreement(self, t: float | Array, x: Array, u: Array) -> Array:
        """Total variance across members at ``(t, x, u)`` -- the epistemic uncertainty scalar."""
        return jnp.sum(jnp.var(self.member_outputs(t, x, u), axis=0))


def _member_mesh(n_members: int) -> Mesh:
    """Largest device mesh whose size divides ``n_members``, so every device holds whole members.

    A mesh that does not divide the member count makes JAX pad the leading axis, which trains
    phantom members to fill the shards; taking the largest divisor instead degrades to a
    single-device mesh (the CPU default) with no branch at the call site.
    """
    devices = jax.devices()
    size = max(d for d in range(1, len(devices) + 1) if n_members % d == 0)
    return Mesh(np.asarray(devices[:size]), ("member",))


def fit_ensemble(
    model: HybridDynamics,
    data: dict[str, Array],
    dt: float,
    n_members: int = 5,
    width: int = 16,
    depth: int = 2,
    bootstrap: bool = True,
    seed: int = 0,
    steps: int = 2000,
    lr: float = 1e-2,
) -> tuple[HybridDynamics, list[Array]]:
    """Fit K residuals into an ``EnsembleResidual`` (split keys + optional bootstrap), in parallel.

    Each member is a fresh ``MLPResidual`` (dims inferred from ``data = {x, u, x_next}``) trained by
    the same Adam recursion :func:`chc.train.fit_residual` runs. With ``bootstrap`` each member sees
    a row-resample of the data, so disagreement reflects both init randomness and data variation.
    Returns ``HybridDynamics(model.known, EnsembleResidual)`` and the per-member loss histories.

    The members are trained *together*: one stacked parameter pytree, ``jax.vmap`` over the member
    axis, ``jax.lax.scan`` over the Adam steps, and the stack sharded over the member axis of
    :func:`_member_mesh`. This is one XLA program rather than K x ``steps`` dispatches, and it is
    the same recursion -- :func:`sharded_ensemble_certificate` pins the agreement in ULP.
    """
    known = model.known
    data = _real_entries(data, ("x", "u", "x_next"))
    xs, us, x_next = data["x"], data["u"], data["x_next"]
    n = xs.shape[0]
    state_dim, control_dim, out_dim = xs.shape[1], us.shape[1], x_next.shape[1]

    split = jax.vmap(jax.random.split)(jax.random.split(jax.random.key(seed), n_members))
    k_init, k_boot = split[:, 0], split[:, 1]
    if bootstrap:
        rows = jax.vmap(lambda key: jax.random.randint(key, (n,), 0, n))(k_boot)
    else:
        rows = jnp.broadcast_to(jnp.arange(n), (n_members, n))
    stacked = eqx.filter_vmap(
        lambda key: MLPResidual(state_dim, control_dim, out_dim, width, depth, key=key)
    )(k_init)
    params, static = eqx.partition(stacked, eqx.is_inexact_array)
    optimizer = optax.adam(lr)

    def member_loss(member: Any, x: Array, u: Array, y: Array) -> Array:
        residual = eqx.combine(member, static)
        return one_step_mse(HybridDynamics(known=known, residual=residual), x, u, y, dt)

    @jax.jit
    def train(params: Any, x: Array, u: Array, y: Array) -> tuple[Any, Array]:
        def adam_step(carry: Any, _: None) -> tuple[Any, Array]:
            params, opt_state = carry
            loss, grads = jax.vmap(jax.value_and_grad(member_loss))(params, x, u, y)
            updates, opt_state = jax.vmap(optimizer.update)(grads, opt_state, params)
            return (jax.vmap(optax.apply_updates)(params, updates), opt_state), loss

        init = (params, jax.vmap(optimizer.init)(params))
        (params, _), history = jax.lax.scan(adam_step, init, None, length=steps)
        return params, history

    shard = NamedSharding(_member_mesh(n_members), PartitionSpec("member"))
    batch = jax.device_put((params, xs[rows], us[rows], x_next[rows]), shard)
    trained, history = train(*batch)

    members = tuple(
        cast(Dynamics, eqx.combine(jax.tree.map(operator.itemgetter(i), trained), static))
        for i in range(n_members)
    )
    return (
        HybridDynamics(known=known, residual=EnsembleResidual(members=members)),
        [history[:, i] for i in range(n_members)],
    )


_PARITY_ULP_BUDGET = 2000.0
"""Agreement budget in ULP of the working dtype: tight enough that a changed recursion, a
mis-derived key or a dropped bootstrap blows past it by orders of magnitude, loose enough to
absorb the reduction-order difference between K small programs and one batched one."""


@dataclass(frozen=True)
class ShardedEnsembleCertificate:
    """Evidence that the stacked, sharded ensemble fit *is* the serial per-member recursion."""

    n_members: int
    n_devices: int
    mesh_size: int
    dtype: str
    parity_steps: int
    parity_ulp: float
    loss_ulp: float
    shard_devices: int
    disagreement_ulp: float
    ok: bool


def sharded_ensemble_certificate(
    seed: int = 0,
    n_members: int = 8,
    n_samples: int = 96,
    parity_steps: int = 60,
    dt: float = 0.05,
) -> ShardedEnsembleCertificate:
    """Check :func:`fit_ensemble` against a serial oracle built from the untouched public trainer.

    Two claims, each pinned by the measurement that can falsify it. *Numerics*: every member of the
    stacked fit matches the member :func:`chc.train.fit_residual` produces from the same key and the
    same bootstrap rows, reported in ULP of the working dtype rather than as an absolute -- the
    threshold is a precision claim, so it is stated in the unit precision actually has. *Layout*:
    the member axis is genuinely distributed, so a stacked array committed to :func:`_member_mesh`
    and consumed by a jitted ``vmap`` comes back spanning the whole mesh; on a one-device host that
    is trivially 1, and the subprocess test forces eight.

    ``parity_steps`` is deliberately short. Adam on this loss is chaotic: past a few hundred
    steps a one-ULP difference in reduction order is amplified without bound (measured 6.6 ULP
    at 200 float32 steps, 7557 at 400), so a long-horizon parity threshold would be either
    vacuous or flaky. The equivalence certified is of the *recursion*, which a short horizon
    tests exactly.
    """
    known = LinearDynamics(jnp.array([[0.0, 1.0], [-1.0, -0.1]]), jnp.zeros((2, 1)))
    k_x, k_u = jax.random.split(jax.random.PRNGKey(seed))
    xs = jax.random.normal(k_x, (n_samples, 2))
    us = jax.random.normal(k_u, (n_samples, 1))
    x_next = jax.vmap(lambda x, u: x + dt * known(0.0, x, u))(xs, us)
    data = {"x": xs, "u": us, "x_next": x_next}

    seed_model = HybridDynamics(known=known, residual=MLPResidual(2, 1, 2, key=k_x))
    fitted, histories = fit_ensemble(
        seed_model, data, dt, n_members=n_members, seed=seed, steps=parity_steps
    )
    stacked = cast(EnsembleResidual, fitted.residual)

    oracle: list[Dynamics] = []
    oracle_losses: list[float] = []
    for member_key in jax.random.split(jax.random.key(seed), n_members):
        k_init, k_boot = jax.random.split(member_key)
        rows = jax.random.randint(k_boot, (n_samples,), 0, n_samples)
        member = MLPResidual(2, 1, 2, key=k_init)
        trained, history = fit_residual(
            HybridDynamics(known=known, residual=member),
            {"x": xs[rows], "u": us[rows], "x_next": x_next[rows]},
            dt,
            steps=parity_steps,
        )
        oracle.append(trained.residual)
        oracle_losses.append(float(history[-1]))

    unit = float(np.finfo(np.asarray(xs).dtype).eps)
    worst = 0.0
    for reference, candidate in zip(oracle, stacked.members, strict=True):
        pairs = zip(
            jax.tree.leaves(eqx.filter(reference, eqx.is_inexact_array)),
            jax.tree.leaves(eqx.filter(candidate, eqx.is_inexact_array)),
            strict=True,
        )
        for a, b in pairs:
            scale = max(float(jnp.max(jnp.abs(a))), unit)
            worst = max(worst, float(jnp.max(jnp.abs(a - b))) / scale)
    loss_gap = max(
        abs(float(h[-1]) - ref) / max(abs(ref), unit)
        for h, ref in zip(histories, oracle_losses, strict=True)
    )

    mesh = _member_mesh(n_members)
    probe = jax.device_put(jnp.zeros((n_members, 4)), NamedSharding(mesh, PartitionSpec("member")))
    spread = jax.jit(jax.vmap(lambda row: row + 1.0))(probe)
    shard_devices = len(spread.sharding.device_set)

    reference_spread = float(
        EnsembleResidual(members=tuple(oracle)).disagreement(0.0, xs[0], us[0])
    )
    stacked_spread = float(stacked.disagreement(0.0, xs[0], us[0]))
    spread_gap = abs(stacked_spread - reference_spread) / max(reference_spread, unit)

    mesh_size = int(mesh.devices.size)
    return ShardedEnsembleCertificate(
        n_members=n_members,
        n_devices=len(jax.devices()),
        mesh_size=mesh_size,
        dtype=str(jnp.zeros(()).dtype),
        parity_steps=parity_steps,
        parity_ulp=worst / unit,
        loss_ulp=loss_gap / unit,
        shard_devices=shard_devices,
        disagreement_ulp=spread_gap / unit,
        ok=(
            worst < _PARITY_ULP_BUDGET * unit
            and loss_gap < _PARITY_ULP_BUDGET * unit
            and spread_gap < _PARITY_ULP_BUDGET * unit
            and shard_devices == mesh_size
            and n_members % mesh_size == 0
        ),
    )


class EnsembleUncertainty(eqx.Module):
    """Predictive-uncertainty penalty ``U`` from an ensemble residual -- its member disagreement.

    Mirrors ``SupportModel.penalty_trajectory`` so it plugs into the same ``lam_unc`` channel of
    :func:`chc.support.pessimistic_control`. Penalises visiting states/actions where the learned
    dynamics are uncertain (members disagree) -- exactly where model exploitation happens.
    """

    ensemble: EnsembleResidual

    def penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """Total member disagreement over the visited ``(x, u)`` pairs (xs: (H,n), us: (H,m))."""
        return jnp.sum(jax.vmap(lambda x, u: self.ensemble.disagreement(0.0, x, u))(xs, us))


def cvar_upper(values: Array, alpha: float) -> Array:
    """Upper CVaR (superquantile) of equally-weighted ``values`` at level ``alpha``.

    Mean of the worst ``alpha`` fraction, with the exact fractional-tail weight rather than a
    rounded count, so it agrees with :func:`_top_tail_mean`'s convention and is continuous in
    ``alpha``. Differentiable: ``jnp.sort`` is a permutation, so this is a fixed linear functional
    of the order statistics almost everywhere. ``alpha = 1`` gives the mean, ``alpha -> 0`` the max.
    """
    n = values.shape[0]
    ordered = jnp.sort(values)[::-1]
    mass = alpha * n
    weights = jnp.clip(mass - jnp.arange(n), 0.0, 1.0)
    return jnp.sum(weights * ordered) / mass


class NestedCVaRPenalty(eqx.Module):
    """Time-consistent (nested) CVaR of the ensemble's disagreement, as a ``PenaltyModel``.

    :class:`EnsembleUncertainty` sums the member *variance* along the trajectory, which is a risk
    *neutral* aggregation: one very bad step averages away against many quiet ones. This replaces
    the aggregation with a nested conditional risk measure, ``rho_t = c_t + CVaR_alpha[rho_{t+1}]``
    (Ruszczynski 2010; Shapiro-Dentcheva-Ruszczynski 2021), evaluated on the per-member deviations
    ``||r_k - mean_k r_k||``. Same ``penalty_trajectory(xs, us) -> scalar`` shape, so it drops into
    the ``lam_unc`` channel of :func:`chc.support.pessimistic_control` unchanged.

    The distinction that matters is **which adversary the number prices**, and both are available:

    * ``penalty_trajectory`` (nested) -- the adversary re-picks the worst ``alpha`` fraction of
      members *at every step*, so a model may be wrong here and a different one wrong there.
    * ``static_penalty_trajectory`` -- the adversary must commit to one member for the whole
      horizon, then the tail is taken once over those horizon-summed scenarios.

    Nested is therefore never smaller (subadditivity of CVaR,
    ``Sum_t CVaR[c_t] >= CVaR[Sum_t c_t]`` -- a standard coherence property, not a result of this
    repo), and the gap is the price of time consistency. Time consistency is the reason to pay it:
    a plan optimal for the *static* measure at ``t = 0`` need not be the plan you would re-choose at
    ``t = 1`` after seeing the first step, so a receding-horizon controller that re-solves -- which
    is what :func:`chc.mpc.mpc_control` does -- can chase its own tail. The nested measure has no
    such gap by construction.

    HONEST SCOPE: with the members re-evaluated independently at each visited pair, the recursion
    collapses to ``Sum_t CVaR_alpha[c_t]``; this is the *aggregation* rule made risk-averse, not a
    dynamic-programming solve of a nested-risk MDP, and it does not certify a bound on the cost.
    """

    ensemble: EnsembleResidual
    alpha: float = eqx.field(static=True, default=0.2)

    def member_costs(self, xs: Array, us: Array) -> Array:
        """``(H, K)`` per-member deviation from the ensemble mean field at each visited pair."""

        def step(x: Array, u: Array) -> Array:
            outputs = self.ensemble.member_outputs(0.0, x, u)
            return jnp.linalg.norm(outputs - jnp.mean(outputs, axis=0), axis=-1)

        return jax.vmap(step)(xs, us)

    def penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """Nested: the tail is taken per step, so the worst members may differ across steps."""
        per_step = self.member_costs(xs, us)
        return jnp.sum(jax.vmap(lambda c: cvar_upper(c, self.alpha))(per_step))

    def static_penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """Static: one tail over horizon-summed per-member scenarios (time-INCONSISTENT)."""
        return cvar_upper(jnp.sum(self.member_costs(xs, us), axis=0), self.alpha)


@dataclass(frozen=True)
class NestedRiskCertificate:
    """Numeric evidence that the nested measure dominates the static one, and by how much."""

    nested: float
    static: float
    risk_neutral: float  # the same aggregation at alpha = 1, where every arm must coincide
    gap: float  # nested - static >= 0: the price of time consistency
    ok: bool


def nested_risk_certificate(
    xs: Array, us: Array, ensemble: EnsembleResidual, alpha: float = 0.2
) -> NestedRiskCertificate:
    """Check ``nested >= static >= risk-neutral``, and that ``alpha = 1`` collapses the three."""
    penalty = NestedCVaRPenalty(ensemble=ensemble, alpha=alpha)
    nested = float(penalty.penalty_trajectory(xs, us))
    static = float(penalty.static_penalty_trajectory(xs, us))
    neutral = NestedCVaRPenalty(ensemble=ensemble, alpha=1.0)
    mean_nested = float(neutral.penalty_trajectory(xs, us))
    mean_static = float(neutral.static_penalty_trajectory(xs, us))
    return NestedRiskCertificate(
        nested=nested,
        static=static,
        risk_neutral=mean_nested,
        gap=nested - static,
        ok=(
            nested >= static - 1e-6
            and static >= mean_nested - 1e-6
            and abs(mean_nested - mean_static) <= 1e-4 * max(1.0, abs(mean_nested))
        ),
    )


def _member_next_states(
    known: Dynamics, ensemble: EnsembleResidual, x: Array, u: Array, dt: float
) -> Array:
    """Per-member one-step next-state predictions -> shape ``(K, n)``."""

    def step(member: Dynamics) -> Array:
        return rk4_step(HybridDynamics(known=known, residual=member), 0.0, x, u, dt)

    return jnp.stack([step(member) for member in ensemble.members])


def _predictive_std(
    known: Dynamics, ensemble: EnsembleResidual, x: Array, u: Array, dt: float
) -> Array:
    preds = _member_next_states(known, ensemble, x, u, dt)
    return jnp.sqrt(jnp.sum(jnp.var(preds, axis=0)))


def _as_written(alpha: float) -> Fraction:
    """``alpha`` as written, its shortest decimal: ``0.3``, not the binary value just below it."""
    return Fraction(str(float(alpha)))


def _conformal_rank(n: int, alpha: float) -> int:
    """``ceil((n + 1)(1 - alpha))``, the rank of the score split conformal reads, in exact
    arithmetic: in floating point ``100 * (1 - 0.45)`` is 55.00000000000001 and asks for the 56th
    score where the 55th covers, and at ``n = (1 - alpha) / alpha`` such a rank passes ``n``."""
    return math.ceil((n + 1) * (1 - _as_written(alpha)))


class SplitConformal(eqx.Module):
    """Split-conformal calibration of the ensemble's next-state uncertainty (coverage guarantee).

    Calibrated on a held-out split: the normalised nonconformity score is
    ``s = ||x_next - mean|| / (sigma + eps)`` with ``sigma`` the ensemble predictive std; ``q_hat``
    is the ``k``-th smallest of the ``n`` scores, ``k = ceil((n + 1)(1 - alpha))``.
    ``interval_width = q_hat*(sigma + eps)`` has marginal coverage ``>= 1 - alpha`` on data
    exchangeable with the calibration split (measured by ``coverage``). That needs ``k <= n``, so
    ``n >= (1 - alpha) / alpha``: with fewer scores no finite width carries the guarantee, and
    :meth:`calibrate` refuses rather than read the largest score, which covers ``n / (n + 1)``.
    """

    model: HybridDynamics  # known + EnsembleResidual
    q_hat: Array
    dt: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    _claim_form: ClassVar[ClaimForm] = ClaimForm(
        what=(
            "marginal coverage of the next state by the calibrated interval, at least 1 - alpha "
            "by the split-conformal argument; coverage measures it on data given"
        ),
        object="realisation",
        premises=(
            ("exchangeable", "the data are exchangeable with the calibration split"),
            (
                "calibration_size",
                "the split holds at least (1 - alpha) / alpha scores, which calibrate enforces",
            ),
        ),
    )

    def claim(self) -> Claim:
        """The calibration as one :class:`chc.claim.Claim`. *Experimental.*

        The split's size is checked: :meth:`calibrate` refuses one too small."""
        return self._claim_form.fill(
            {"exchangeable": "assumed", "calibration_size": "checked"},
            scope={"steps": 1},
            level=1.0 - self.alpha,
            errors={"q_hat": ("statistical", float(self.q_hat))},
        )

    @classmethod
    def calibrate(
        cls,
        model: HybridDynamics,
        data: dict[str, Array],
        dt: float,
        alpha: float = 0.1,
        eps: float = 1e-6,
    ) -> SplitConformal:
        """Calibrate on ``data``'s transitions, held out from the ensemble's fit.

        Raises:
            TypeError: when ``model``'s residual is not an :class:`EnsembleResidual`.
            ValueError: when ``alpha`` is not in ``(0, 1)``, ``eps`` is not positive, or ``data``
                holds fewer than ``(1 - alpha) / alpha`` transitions.
        """
        if not isinstance(model.residual, EnsembleResidual):
            raise TypeError(
                "split conformal calibrates an ensemble's spread; the residual is a "
                f"{type(model.residual).__name__}"
            )
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha={alpha!r} is the share left uncovered, in (0, 1)")
        if not eps > 0.0:
            raise ValueError(
                f"eps={eps!r} must be positive: it keeps a score finite where the members agree"
            )
        known, ensemble = model.known, model.residual

        def score(x: Array, u: Array, x_next: Array) -> Array:
            mean = jnp.mean(_member_next_states(known, ensemble, x, u, dt), axis=0)
            sigma = _predictive_std(known, ensemble, x, u, dt) + eps
            return jnp.linalg.norm(x_next - mean) / sigma

        data = _real_entries(data, ("x", "u", "x_next"))
        scores = jax.vmap(score)(data["x"], data["u"], data["x_next"])
        n = int(scores.shape[0])
        rank = _conformal_rank(n, alpha)
        if rank > n:
            least = math.ceil((1 - _as_written(alpha)) / _as_written(alpha))
            raise ValueError(
                f"{n} calibration transitions cannot certify coverage {1.0 - alpha:.6g}: the "
                f"interval is the {rank}-th smallest score, so it needs at least {least} of them"
            )
        return cls(model=model, q_hat=jnp.sort(scores)[rank - 1], dt=dt, alpha=alpha, eps=eps)

    def interval_width(self, x: Array, u: Array) -> Array:
        """Calibrated prediction-interval half-width ``q_hat * (sigma(x,u) + eps)`` (scalar)."""
        ensemble = cast(EnsembleResidual, self.model.residual)
        sigma = _predictive_std(self.model.known, ensemble, x, u, self.dt)
        return self.q_hat * (sigma + self.eps)

    def coverage(self, data: dict[str, Array]) -> float:
        """Empirical coverage on ``data``: fraction of true next-states within the interval."""
        known = self.model.known
        ensemble = cast(EnsembleResidual, self.model.residual)

        def covered(x: Array, u: Array, x_next: Array) -> Array:
            mean = jnp.mean(_member_next_states(known, ensemble, x, u, self.dt), axis=0)
            return jnp.linalg.norm(x_next - mean) <= self.interval_width(x, u)

        data = _real_entries(data, ("x", "u", "x_next"))
        return float(jnp.mean(jax.vmap(covered)(data["x"], data["u"], data["x_next"])))

    def penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """Total calibrated interval width over the visited ``(x, u)`` pairs (a penalty)."""
        return jnp.sum(jax.vmap(self.interval_width)(xs, us))


def horizon_errors(
    model: Dynamics,
    states: ArrayLike,
    actions: ArrayLike,
    dt: float,
    horizon: int,
    *,
    stride: int | None = None,
) -> NDArray[np.float64]:
    """The ``(W, horizon, n)`` errors of the model's open loop over one unit's logged windows.

    Window ``i`` starts at ``t = i * stride`` (``stride`` defaults to ``horizon``, so the windows
    tile the log and each transition is in one) and runs the model's RK4 steps from the logged
    ``x_t`` under the logged ``u_t, ..., u_{t + horizon - 1}``. Its row ``k - 1`` is
    ``x_{t + k} - x_hat_{t + k}``, the plant's state less the open loop's at step ``k``.
    :meth:`HorizonConformal.calibrate` scores them.

    Args:
        model: the field the plan rolls out, read as :func:`chc.integrate.rollout` reads it.
        states: ``(T + 1, n)``, one unit's consecutive logged states.
        actions: ``(T, m)``, the actions logged between them.
        dt: the step.
        horizon: the window's number of steps, at least 1.
        stride: the steps between window starts, at least 1.

    Raises:
        ValueError: on states and actions of lengths that do not pair, a ``horizon`` or ``stride``
            below 1, entries that are not finite, or a log too short for one window.
    """
    xs = np.asarray(states, dtype=np.float64)
    us = np.asarray(actions, dtype=np.float64)
    stride = horizon if stride is None else stride
    if xs.ndim != 2 or us.ndim != 2 or xs.shape[0] != us.shape[0] + 1:
        raise ValueError(
            f"states {xs.shape} and actions {us.shape} must be (T + 1, n) and (T, m): one action "
            "between each two states"
        )
    if horizon < 1 or stride < 1:
        raise ValueError(f"horizon={horizon} and stride={stride} must both be at least 1")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(us))):
        raise ValueError("the states and actions must be finite")
    starts = np.arange(0, us.shape[0] - horizon + 1, stride)
    if starts.size == 0:
        raise ValueError(f"a log of {us.shape[0]} transitions holds no window of {horizon} steps")
    dtype = jnp.result_type(float)
    windows = np.stack([us[start : start + horizon] for start in starts])

    def open_loop(x0: Array, window: Array) -> Array:
        def body(x: Array, u: Array) -> tuple[Array, Array]:
            x_next = rk4_step(model, 0.0, x, u, dt)
            return x_next, x_next

        return jax.lax.scan(body, x0, window)[1]

    predicted = jax.vmap(open_loop)(
        jnp.asarray(xs[starts], dtype=dtype), jnp.asarray(windows, dtype=dtype)
    )
    logged = np.stack([xs[start + 1 : start + horizon + 1] for start in starts])
    return logged - np.asarray(predicted, dtype=np.float64)


def _horizon_scores(errors: ArrayLike, profile: Sequence[float]) -> NDArray[np.float64]:
    """Each window's ``max_k ||e_k|| / r_k``, refusing errors and a profile that do not pair."""
    found = np.asarray(errors, dtype=np.float64)
    radii = np.asarray(profile, dtype=np.float64)
    if radii.ndim != 1 or radii.size == 0:
        raise ValueError(f"the profile must be one radius per step, got shape {radii.shape}")
    if not np.all(np.isfinite(radii)) or not np.all(radii > 0.0):
        raise ValueError(
            "every radius of the profile must be positive and finite: a step of radius 0 scores "
            "every window past it at infinity"
        )
    if found.ndim != 3 or found.shape[1] != radii.size:
        raise ValueError(
            f"errors of shape {found.shape} must be (windows, {radii.size}, states), one row per "
            "step of the profile"
        )
    if not np.all(np.isfinite(found)):
        raise ValueError("the errors must be finite")
    return np.max(np.linalg.norm(found, axis=2) / radii, axis=1)


def mixing_penalty(
    mixing: Callable[[int], float], calibration: int, train_lag: int | None = None
) -> float:
    """``eta``, the coverage that split conformal pays on one beta-mixing series.

    Oliveira, Orenstein, Ramos and Romano (JMLR 2024, Theorem 4): on a stationary beta-mixing
    sequence, the score at a test index ``i`` falls within the empirical ``1 - alpha`` quantile of
    ``calibration`` consecutive scores with probability at least ``1 - alpha - eta``,
    ``eta = eps_cal + eps_train + delta_cal``, where ``eps_train = beta(i - n_train)`` and

    ``eps_cal = inf over (a, m, r) of sigma(a) sqrt(4 L / (n - r + 1)) + L / (3 m) + (r - 1) / n``

    with ``L = log(4 / (delta_cal - 4 (m - 1) beta(a) - beta(r)))``, ``2 m a = n - r + 1``,
    ``delta_cal > 4 (m - 1) beta(a) + beta(r)`` and
    ``sigma(a) = sqrt(1/4 + (2 / a) sum_{j < a} (a - j) beta(j))``. The theorem holds at every
    ``delta_cal > 0``, so this takes the least ``eta`` over every block ``(a, m, r)`` and a grid of
    ``delta_cal``: any point of it is a valid penalty, the least one the tightest found.

    Args:
        mixing: ``beta(j)``, the beta-mixing coefficient of the score sequence at a lag of ``j``
            scores, in ``[0, 1]`` (the supremum over events of the gap between the joint law of
            the past and the future and their product, Bradley's convention). A value outside
            ``[0, 1]`` is clipped into it. :func:`gaussian_mixing` gives a bound for windows of a
            stable Gaussian VAR(1).
        calibration: ``n``, the number of consecutive calibration scores.
        train_lag: the lag, in scores, from the last score the model or the profile was fitted
            on to the test window, which adds ``beta(train_lag)``; None where they were fitted on
            data independent of the series, which adds nothing.

    Raises:
        ValueError: on fewer than 2 calibration scores or a ``train_lag`` below 1.
    """
    if calibration < 2:
        raise ValueError(f"calibration={calibration}: a block needs two scores at least")
    if train_lag is not None and train_lag < 1:
        raise ValueError(f"train_lag={train_lag} must be at least 1, or None")
    n = calibration
    beta = np.clip(np.array([float(mixing(j)) for j in range(1, n + 1)]), 0.0, 1.0)
    lags = np.arange(1, n + 1, dtype=np.float64)
    first = np.concatenate([[0.0], np.cumsum(beta)])  # first[a - 1] = sum_{j < a} beta(j)
    second = np.concatenate([[0.0], np.cumsum(lags * beta)])
    blocks = [(a, m) for a in range(1, n // 2 + 1) for m in range(1, n // (2 * a) + 1)]
    a = np.array([block[0] for block in blocks])
    m = np.array([block[1] for block in blocks], dtype=np.float64)
    r = n + 1 - 2 * m.astype(np.int64) * a
    spread = np.sqrt(0.25 + 2.0 / a * (a * first[a - 1] - second[a - 1]))
    floor = 4.0 * (m - 1.0) * beta[a - 1] + beta[r - 1]
    least = math.inf
    for slack in np.geomspace(1e-9, 1.0, 241):
        log_term = math.log(4.0 / slack)
        total = (
            spread * np.sqrt(4.0 * log_term / (2.0 * m * a))
            + log_term / (3.0 * m)
            + (r - 1) / n
            + floor
            + slack
        )
        least = min(least, float(np.min(total)))
    return least + (0.0 if train_lag is None else float(np.clip(mixing(train_lag), 0.0, 1.0)))


def gaussian_mixing(
    state_matrix: ArrayLike, noise_covariance: ArrayLike, *, stride: int = 1, span: int = 0
) -> Callable[[int], float]:
    """A bound on the beta-mixing coefficient of a stable Gaussian VAR(1) ``s' = F s + w``,
    ``w ~ N(0, Q)``, at a lag of ``j`` windows that start ``stride`` steps apart and each span
    ``span`` steps: ``beta(j * stride - span)``, or 1 where the windows meet.

    For a stationary Markov chain ``beta(k)`` is the mean over the stationary law of the total
    variation from ``P^k(s, .)`` to it. By Pinsker's inequality and Jensen's, it is at most
    ``sqrt(E KL / 2)``, and for this chain ``E KL = -log det(I - S^-1 F^k S F^k') / 2``, ``S`` the
    stationary covariance: ``beta(k) <= sqrt(-log det(I - S^-1 F^k S F^k')) / 2``
    (``validation/tube_levels.mac``). On one state of correlation ``rho`` it is
    ``sqrt(-log(1 - rho^(2k))) / 2``.

    ``s`` must be the whole state the scores are read off: on a log under a policy with its own
    persistence, the policy's state belongs in it.

    Raises:
        ValueError: on a matrix that is not square, a covariance not of its size, not symmetric
            or not positive definite, a spectral radius of 1 or more, or ``stride`` below 1 or
            ``span`` below 0.
    """
    transition = np.atleast_2d(np.asarray(state_matrix, dtype=np.float64))
    covariance = np.atleast_2d(np.asarray(noise_covariance, dtype=np.float64))
    size = transition.shape[0]
    if transition.shape != (size, size) or covariance.shape != (size, size):
        raise ValueError(
            f"state_matrix {transition.shape} and noise_covariance {covariance.shape} must be "
            "square and of one size"
        )
    if not np.allclose(covariance, covariance.T) or np.min(np.linalg.eigvalsh(covariance)) <= 0:
        raise ValueError("noise_covariance must be symmetric and positive definite")
    if np.max(np.abs(np.linalg.eigvals(transition))) >= 1.0:
        raise ValueError("the chain is not stable: its spectral radius is 1 or more")
    if stride < 1 or span < 0:
        raise ValueError(f"stride={stride} must be at least 1 and span={span} at least 0")
    stationary = scipy_linalg.solve_discrete_lyapunov(transition, covariance)
    root = np.linalg.cholesky(stationary)

    def beta(j: int) -> float:
        k = j * stride - span
        if k <= 0:
            return 1.0
        carried = np.linalg.solve(root, np.linalg.matrix_power(transition, k) @ root)
        shares = np.clip(np.linalg.eigvalsh(carried @ carried.T), 0.0, 1.0)
        if np.any(shares >= 1.0):
            return 1.0
        return min(1.0, 0.5 * math.sqrt(-float(np.sum(np.log1p(-shares)))))

    return beta


_BALLS = {"tv": "total variation", "kl": "Kullback-Leibler divergence"}


def _two_point_kl(z: float, level: float) -> float:
    """``KL(Bernoulli(z) || Bernoulli(level))``, ``0 log 0 = 0``."""
    return float(special.rel_entr(z, level) + special.rel_entr(1.0 - z, 1.0 - level))


def _shift_gap(delta: float, shift: tuple[str, float] | None) -> Fraction | float:
    """``1 - beta``, ``beta`` the calibration law's level that every law in the shift's ball
    holds at ``1 - delta`` at least.

    ``delta`` without a shift and ``delta - eps`` under a total variation of ``eps``, both as
    written, in exact arithmetic; under a Kullback-Leibler radius ``rho > 0``, ``1 - beta`` for the
    root ``beta`` in ``(1 - delta, 1)`` of ``KL(Bernoulli(1 - delta) || Bernoulli(beta)) = rho``,
    solved in ``log(1 - beta)``, since the root lies within ``2e-7`` of 1 at ``delta = 0.01`` and
    ``rho = 0.1``. Not positive where no finite band holds the level.

    Raises:
        ValueError: on a ball other than ``"tv"`` and ``"kl"``, or a radius that is negative or
            not finite.
    """
    if shift is None:
        return _as_written(delta)
    kind, radius = shift
    if kind not in _BALLS:
        raise ValueError(f"shift={shift!r}: the ball is 'tv' or 'kl'")
    if not (math.isfinite(radius) and radius >= 0.0):
        raise ValueError(f"shift={shift!r}: the radius must be finite and at least 0")
    if kind == "tv" or radius == 0.0:
        return _as_written(delta) - _as_written(radius)
    held = 1.0 - delta

    def excess(log_gap: float) -> float:
        # in s = log(1 - beta), never forming 1 - beta from beta, which keeps it to 1e-16 / gap
        kept = math.log(held) - math.log1p(-math.exp(log_gap))
        return held * kept + delta * (math.log(delta) - log_gap) - radius

    # excess(s) >= held log(held) + delta log(delta) - delta s - rho, which is 1 at `deepest`
    deepest = (held * math.log(held) + delta * math.log(delta) - radius - 1.0) / delta
    return math.exp(brentq(excess, deepest, math.log(delta), xtol=1e-15))


def _too_few_windows(
    n: int, delta: float, rank: int, gap: Fraction | float, shift: tuple[str, float] | None
) -> str:
    """Why ``n`` windows give no finite scale at ``1 - delta``, ``gap`` the shift's
    :func:`_shift_gap`."""
    if shift is None:
        return (
            f"{n} calibration windows cannot certify a joint level {1.0 - delta:.6g}: the "
            f"scale is the {rank}-th smallest score, so it needs at least {math.ceil(1 / gap) - 1} "
            "of them"
        )
    level = (
        f"a joint level {1.0 - delta:.6g} for every law within {_BALLS[shift[0]]} {shift[1]:.6g}"
    )
    if isinstance(gap, Fraction) and gap <= 0:
        return (
            f"no number of calibration windows certifies {level}: a total variation of delta or "
            "more can move delta of the windows beyond any radius, so the band is infinite"
        )
    # past 1e15 windows the float gap no longer counts them
    need = f"at least {math.ceil(1 / gap) - 1}" if gap >= 1e-15 else "more than 1e15"
    return (
        f"{n} calibration windows cannot certify {level}: the scale is the {rank}-th smallest of "
        f"{n} scores, so the band is infinite; it needs {need} of them"
    )


def _kl_floor(level: float, rho: float) -> float:
    """The least probability, over every law within Kullback-Leibler ``rho`` of a law, of an event
    that law gives ``level``: the root ``z`` in ``(0, level)`` of
    ``KL(Bernoulli(z) || Bernoulli(level)) = rho``, and 0 where ``-log(1 - level) <= rho``."""
    if rho == 0.0:
        return level
    if -math.log1p(-level) <= rho:
        return 0.0
    return float(brentq(lambda z: _two_point_kl(z, level) - rho, 0.0, level, xtol=1e-15))


@dataclass(frozen=True)
class HorizonConformal:
    """One conformal scale for every step of a horizon: a simultaneous band ``scale * r_k``.

    *Experimental: it may change or be withdrawn in any release.* Each calibration window is
    scored by ``max_k ||x_{t+k} - x_hat_{t+k}|| / r_k`` over the horizon, ``r_k`` a fixed profile
    such as the plan's tube (``CausalPlan.uncertainty_tube[1:]``), and ``scale`` is the
    ``ceil((n + 1)(1 - delta))``-th smallest of the ``n`` scores. Cleaveland, Lee, Pappas and
    Lindemann (AAAI 2024, Theorem 3 and Corollary 1): on windows drawn i.i.d., a fresh window's
    every step lies within ``scale * r_k`` with probability at least ``1 - delta``, and, its
    scores tied with probability 0, at most ``1 - delta + 1 / (n + 1)``. The profile and the
    model must not be fitted on the calibration windows. Per step at ``1 - delta`` each, the
    steps together hold less; split ``delta / H`` per step (Bonferroni), they hold more than
    needed.

    On one series rather than i.i.d. windows, :meth:`calibrate` with ``mixing`` states
    ``1 - delta - eta``, ``eta`` from :func:`mixing_penalty`, and refuses where ``eta >= delta``.

    Under a distribution shift, :meth:`calibrate` with ``shift=("tv", eps)`` or
    ``shift=("kl", rho)`` holds ``1 - delta`` for every law ``P`` of the fresh window within that
    ball of the calibration windows' law ``P0``: a total variation ``sup_A |P(A) - P0(A)| <= eps``,
    or ``KL(P || P0) <= rho``. A ball on the windows' law holds the scores' law in it too, and the
    scores' is all the band reads. Cauchois, Gupta, Ali and Duchi (JASA 2024, Proposition 1 and
    Theorem 1): over such a ball an event of probability ``beta`` under ``P0`` keeps at least
    ``g(beta)``, the least ``z`` whose two-point divergence from ``beta`` is within the radius,
    and ``g`` is convex, so the ``k``-th smallest score holds a fresh window drawn from ``P``
    with probability at least ``g(k / (n + 1))``. The scale is therefore the
    ``ceil((n + 1) beta)``-th smallest score, ``g(beta) = 1 - delta``: ``beta = 1 - delta + eps``
    under total variation, exactly, and under KL the root ``beta > 1 - delta`` of
    ``KL(Bernoulli(1 - delta) || Bernoulli(beta)) = rho``
    (``validation/conformal_shift_budget.mac``). How to read the radius: it is the largest shift
    between the calibration windows and the deployed ones the band is to survive, stated by the
    caller; nothing here estimates it, and the band says nothing of a larger shift. A total
    variation of ``delta`` or more leaves no finite band, and :meth:`calibrate` refuses it, as it
    refuses too few windows for the shifted rank. A KL ball holds no law with mass where ``P0``
    has none, and a total variation ball does. On one series the ball bounds the fresh window's
    law given the calibration windows, and the level is ``g(beta - eta)``: ``1 - delta - eta``
    under total variation, less under KL.

    What it covers: windows of the policy that logged the calibration windows, under that
    policy's actions. Not the plan's own actions, which move the plant elsewhere; and it moves no
    number of the tube, which it reads as a profile only.
    """

    profile: tuple[float, ...]
    delta: float
    windows: int
    rank: int
    scale: float
    eta: float | None = None
    shift: tuple[Literal["tv", "kl"], float] | None = None

    _claim_form: ClassVar[ClaimForm] = ClaimForm(
        what="every step of a fresh window within scale times the profile, jointly",
        object="realisation",
        premises=(
            (
                "windows",
                "the calibration windows are i.i.d., or cut from one series that mixes at the "
                "rate given",
            ),
            ("held_out", "the model and the profile were not fitted on the calibration windows"),
            (
                "shift",
                "the deployed windows' law is the calibration windows', or within shift of it",
            ),
            ("enough_windows", "the windows reach the rank the level needs"),
        ),
        basis=("validation/conformal_shift_budget.mac",),
    )

    def claim(self) -> Claim:
        """The band as one :class:`chc.claim.Claim`. *Experimental.*"""
        enough = self.rank <= self.windows
        return self._claim_form.fill(
            {
                "windows": "assumed",
                "held_out": "assumed",
                "shift": "assumed",
                "enough_windows": "checked",
            },
            scope={"horizon": len(self.profile), "windows": self.windows},
            level=self.level,
            errors={"scale": ("statistical", self.scale)},
            refusals=[] if enough else ["too few windows for the rank the level needs"],
        )

    @property
    def band(self) -> tuple[float, ...]:
        """``scale * r_k`` at each step: every step's radius at the joint level."""
        return tuple(self.scale * radius for radius in self.profile)

    @property
    def level(self) -> float:
        """The joint level the band holds: ``1 - delta``, less ``eta`` on one series, for every
        law in the shift's ball where there is one; on one series under a KL ball,
        ``g(beta - eta)``, the least that ball leaves of the series' ``beta - eta``."""
        if self.shift is None or self.shift[0] == "tv" or self.eta is None:
            return 1.0 - self.delta - (self.eta or 0.0)
        held = 1.0 - float(_shift_gap(self.delta, self.shift)) - self.eta
        return _kl_floor(held, self.shift[1])

    @classmethod
    def calibrate(
        cls,
        errors: ArrayLike,
        profile: Sequence[float],
        delta: float = 0.05,
        *,
        mixing: Callable[[int], float] | None = None,
        train_lag: int | None = None,
        shift: tuple[Literal["tv", "kl"], float] | None = None,
    ) -> HorizonConformal:
        """Calibrate on ``errors``, ``(n, H, states)``, one row per window as
        :func:`horizon_errors` returns them, against ``profile``, one positive radius per step.

        Args:
            mixing: on windows cut from one series, ``beta(j)`` at a lag of ``j`` windows
                (:func:`mixing_penalty`); None where the windows are i.i.d.
            train_lag: with ``mixing``, the lag in windows from the data the model and the
                profile were fitted on to the test window (:func:`mixing_penalty`).
            shift: ``("tv", eps)`` or ``("kl", rho)``, the ball around the calibration windows'
                law whose every law the band holds at its level: a total variation ``eps``, or
                the divergence ``KL(P || P0)`` of the deployed law ``P`` from the calibration
                law ``P0`` (the class's docstring). The caller's bound on the shift, not an
                estimate. None, the default, reads no shift, and a radius of 0 reads the same
                band.

        Raises:
            ValueError: when ``delta`` is not in ``(0, 1)``, the errors and the profile do not
                pair, too few windows certify ``1 - delta``, ``train_lag`` is given without
                ``mixing``, or the series' ``eta`` is at least ``delta``; when ``shift`` names
                another ball or a negative or infinite radius, its radius leaves the band's
                scale infinite, at these windows or at any number of them (a total variation of
                ``delta`` or more), or on one series a KL ball leaves no level.
        """
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta={delta!r} is the share left uncovered, in (0, 1)")
        if train_lag is not None and mixing is None:
            raise ValueError("train_lag is read with mixing only: i.i.d. windows have no lag")
        scores = _horizon_scores(errors, profile)
        n = int(scores.size)
        gap = _shift_gap(delta, shift)
        rank = n + 1 - math.floor((n + 1) * gap)
        if rank > n:
            raise ValueError(_too_few_windows(n, delta, rank, gap, shift))
        penalty = None
        if mixing is not None:
            penalty = mixing_penalty(mixing, n, train_lag)
            if penalty >= delta:
                raise ValueError(
                    f"on one series {n} windows pay eta = {penalty:.4g} of coverage for their "
                    f"dependence, at least delta = {delta:.6g}: no joint level is left to state"
                )
            held = 1.0 - float(gap) - penalty
            if shift is not None and shift[0] == "kl" and _kl_floor(held, shift[1]) == 0.0:
                raise ValueError(
                    f"on one series {n} windows pay eta = {penalty:.4g} of coverage for their "
                    f"dependence, and a Kullback-Leibler ball of {shift[1]:.6g} can take all "
                    f"of the {held:.4g} left: no joint level is left to state"
                )
        return cls(
            profile=tuple(float(radius) for radius in profile),
            delta=float(delta),
            windows=n,
            rank=rank,
            scale=float(np.sort(scores)[rank - 1]),
            eta=penalty,
            shift=None if shift is None else (shift[0], float(shift[1])),
        )

    def covers(self, errors: ArrayLike) -> NDArray[np.bool_]:
        """Whether each window of ``errors``, ``(W, H, states)``, lies within the band at every
        step."""
        return _horizon_scores(errors, self.profile) <= self.scale


class WassersteinPenalty(eqx.Module):
    """Wasserstein-1 distributionally-robust penalty on the learned residual.

    Where ``SupportModel`` scores *in-distribution* density distance ``D`` and the ensemble scores
    epistemic *spread* ``U``, this scores sensitivity to a *distribution shift* of the states. It
    is a heuristic local-gradient margin, not the Wasserstein-1 worst case. Kantorovich-Rubinstein
    duality bounds the worst-case mean cost over a W1 ball of radius ``radius`` by the empirical
    mean plus ``radius`` times the cost's global Lipschitz constant, with equality only for
    special costs (Gao and Kleywegt 2023; Blanchet, Kang and Murthy 2019; Shafieezadeh-Abadeh,
    Esfahani and Kuhn 2015). The penalty is instead ``radius * Sigma_t ||d r / d x||_F``, the
    *learned* residual ``r``'s local gradient at each visited state (the known physics
    ``f_known`` is trusted, hence excluded), summed over the trajectory rather than averaged. So
    it is zero where the residual is stationary at every visited state, however far a shift of
    ``radius`` would move it; it grows with the horizon; and it is neither the global constant nor a
    bound on the worst case. For ``r = -cos(x)``, four states at ``x = 0`` and ``radius = 0.5`` it
    reads 0 where moving each state by the radius raises the mean by 0.122; at ``x = pi/2`` it
    reads 2.0 where ``radius`` times the global constant is 0.5. What it does: steer control away
    from states where the learned dynamics are locally steep. Satisfies the ``PenaltyModel``
    protocol, so it drops into the ``lam_unc`` channel of :func:`chc.support.pessimistic_control`
    unchanged; ``radius`` scales it.
    """

    residual: Dynamics
    radius: float = eqx.field(static=True)

    @classmethod
    def from_model(cls, model: HybridDynamics, radius: float) -> WassersteinPenalty:
        """Penalise the learned residual of a hybrid model (``f_known`` is trusted, so excluded)."""
        return cls(residual=model.residual, radius=radius)

    def local_lipschitz(self, x: Array, u: Array) -> Array:
        """The residual's local slope in ``x`` at one point: the Frobenius norm of ``d r / d x``,
        zero at a stationary point, below or above the global Lipschitz constant elsewhere."""
        jac = jax.jacobian(lambda z: self.residual(0.0, z, u))(x)
        return jnp.linalg.norm(jac)  # ||dr/dx||_F; = |grad r| for a scalar residual

    def penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """The local-gradient margin ``radius * Sigma_t ||d r/d x||_F`` over the visited ``(x, u)``
        pairs: a sum over the steps, not the W1 worst case."""
        return self.radius * jnp.sum(jax.vmap(self.local_lipschitz)(xs, us))


class ConfoundingRobustPenalty(eqx.Module):
    """Pessimism against a HIDDEN-CONFOUNDING effect error, for the general OC stack.

    :func:`chc.research.regret.confounding_robust_control` robustifies a scalar tracker; this lifts
    the same sensitivity radius into the multivariate hybrid solver. Under hidden confounding the
    control-effect matrix ``B`` is only partially identified: the offline estimate ``B_hat`` sits
    within a sensitivity half-width ``radius`` (the MSM ``Delta(Gamma)``) of the truth. An effect
    error times an action is a state error, so a per-step control ``u_t`` carries a per-step
    **transition** error
    ``||Delta_B @ u_t|| <= radius * ||u_t||``, and ``radius * Sigma_t ||u_t||`` accumulates that
    over a trajectory. Penalising it steers control away from *exploiting* a partially-identified
    effect with large actions -- the confounding analogue of :class:`WassersteinPenalty`'s
    deployment-shift margin. Satisfies the ``PenaltyModel`` protocol
    (``penalty_trajectory(xs, us) -> scalar``), so it drops into the ``lam_unc`` channel of
    :func:`chc.support.pessimistic_control` unchanged.

    HONEST SCOPE, and it now depends on which constructor was used. Plain
    ``ConfoundingRobustPenalty(radius=...)`` is an **identification-radius regulariser**: that
    inequality bounds the *state-transition* error, and converting that into a bound on the
    objective needs the sensitivity multiplier ``Delta J <= Sigma_t L_{V,t+1} * radius * ||u_t||``,
    which this path does not supply -- so ``lam_unc`` absorbs it as an unidentified scale.
    :meth:`certified` supplies it -- the adjoint norm ``||lambda_{t+1}||``, the RK4 injection gain
    and a second-order deviation tube -- and on that path ``lam_unc = 1`` *is* the bound rather than
    a knob. :func:`confounding_cost_bound_certificate` is the gate that can fail it.

    Either way the COEFFICIENT is derived from the MSM sensitivity rather than being an arbitrary
    actuation budget; ``Gamma`` and the CVaR-gap calibration remain the analyst's inputs, and it
    does NOT test for confounding.
    """

    radius: float = eqx.field(static=True)
    cost_to_go: Array | None = None  # (H,) ||lambda_{t+1}||; None keeps the unweighted regulariser

    @classmethod
    def from_sensitivity(cls, cvar_gap: float, gamma: float) -> ConfoundingRobustPenalty:
        """Radius = the bounded-density-ratio inflation ``(Gamma-1)/(Gamma+1) * cvar_gap``."""
        return cls(radius=confounding_robust_inflation(cvar_gap, 0.0, gamma))

    @classmethod
    def certified(
        cls,
        radius: float,
        dyn: Dynamics,
        x0: Array,
        us_reference: Array,
        dt: float,
        cost: QuadraticCost,
    ) -> ConfoundingRobustPenalty:
        """Supply the missing multiplier, so ``lam_unc = 1`` *is* the bound rather than a free knob.

        The radius bounds the per-step transition error; turning it into a bound on the
        objective needs ``Delta J <= Sigma_t L_{V,t+1} * radius * ||u_t||``, and ``L_{V,t+1}`` is
        locally the adjoint norm ``||lambda_{t+1}||``. That is a quantity the planner already
        computes, so leaving it to be absorbed by ``lam_unc`` was throwing away information, not
        avoiding an assumption. :func:`chc.adjoint.costate_norms` returns it along ``us_reference``.

        The first-order term alone is *not* an upper bound, and measuring rather than assuming is
        what showed it: at the optimum the Cauchy-Schwarz step is nearly tight, so the dropped
        curvature term -- positive, O(radius^2) -- pushes the realised worst case above it at every
        radius: an adversary reaches 1.014 of it at radius 0.005 and 1.69 at 0.2 on a two-lever
        oscillator, while the weights below hold at 0.995 and 0.953.
        :func:`chc.adjoint.perturbation_cost_weights` therefore carries the deviation tube and the
        cost curvature as well, which is why ``radius`` is an argument here: a second-order term
        cannot be folded into a radius-free weight.

        Three things this is and is not:

        * **Second order, exact for LQ.** For a linear plant with a quadratic cost the objective is
          exactly quadratic along a perturbation direction, so the expansion closes and the only
          slack left is Cauchy-Schwarz. A nonlinear plant adds the step's curvature, contracted
          with the costate, at the same order, and keeps an ``O(radius^3)`` remainder that nothing
          here bounds; :func:`confounding_cost_bound_certificate` measures whether it matters.
        * **At a reference.** The weights are frozen at ``us_reference``, which breaks the
          circularity of weights that depend on the plan that depends on the weights. Iterating
          (re-solve, re-weight) is available to the caller and is not done here, because a fixed
          point is a different claim from a bound at a named trajectory.
        * **Not a confounding test.** ``radius`` still comes from an assumed ``Gamma``.
        """
        from chc.adjoint import perturbation_cost_weights

        return cls(
            radius=radius,
            cost_to_go=perturbation_cost_weights(dyn, x0, us_reference, dt, cost, radius),
        )

    def penalty_trajectory(self, xs: Array, us: Array) -> Array:
        """Confounding pessimism ``radius * Sigma_t L_t ||u_t||`` (``xs`` unused).

        ``L_t`` is 1 when no weights were supplied -- the identification-radius regulariser -- and
        :func:`chc.adjoint.perturbation_cost_weights` when they were, on which path the sum is an
        upper bound on the cost gap rather than a scale-free direction, exact to its Cauchy-Schwarz
        slack, on a plant affine in the state. Elsewhere it is a bound to second order in the
        radius only: the ``O(radius^3)`` remainder is not bounded, and it takes over once the
        radius is not small against the field's curvature. On the field
        ``(x_2, -x_1 - 0.2 x_2 + k x_1^2) + u``, two levers, ``dt = 0.05``, 20 steps from
        ``(1, -0.5)``, the worst gap an adversary reached stayed below the sum while
        ``k * radius < 0.8``, met it at 0.8 (``k = 4``, radius 0.2), and passed it from
        ``k * radius = 1.2``: 1.30 times the sum at ``k = 4``, radius 0.3, 2.34 times at radius
        0.5, and 83 times at ``k = 8``, radius 0.5. Read it as a bound at a radius that large only
        after an adversary, as :func:`confounding_cost_bound_certificate` runs on an oscillator,
        has failed to pass it.
        """
        del xs  # the confounded effect error scales with the ACTION magnitude, not the state
        # smoothed L2 norm sqrt(||u||^2 + eps^2): ||u|| is non-differentiable at u=0 (NaN grad), and
        # a caller differentiating this penalty may start from us0=0 exactly on that singularity.
        # The penalised descent of chc.support does not: without linear rows it minimises the norm
        # unsmoothed, by its proximal map (ADR 0078), and only reads radius and cost_to_go from
        # here. eps is a millionth of the root-mean-square ||u_t|| over these very actions, the one
        # size of them every caller hands over, so the penalty reads the same in any units of the
        # actions; a fixed eps=1e-6 outweighed actions logged in millionths of their units. Stays
        # ABOVE ||u||, which is what an upper bound needs, by at most eps per step. All-zero
        # actions have no size, and there the floor is the smallest normal number, which keeps
        # their gradient zero, not NaN.
        squares = jnp.sum(us**2, axis=-1)
        relative = 1e-6**2 * jnp.mean(squares)
        per_step = jnp.sqrt(squares + jnp.maximum(relative, jnp.finfo(relative.dtype).tiny))
        if self.cost_to_go is not None:
            per_step = per_step * self.cost_to_go
        return self.radius * jnp.sum(per_step)


def lipschitz_rollout_bound(lipschitz: float, model_error: float, dt: float, horizon: int) -> float:
    """Certified H-step trajectory-error bound from a Lipschitz field via discrete Gronwall.

    Two Euler rollouts of an ``L``-Lipschitz field, one perturbed per step by ``<= model_error``,
    deviate by ``e_k`` obeying ``e_{k+1} <= (1 + L*dt)*e_k + dt*model_error``, ``e_0 = 0``, so

        ``e_H <= model_error * ((1 + L*dt)^H - 1) / L``   (``L>0``; the ``L->0`` limit is linear,
        ``model_error * dt * H``, no blow-up).

    Turns the CERTIFIED constant ``L`` of :class:`~chc.residual.LipschitzResidual` (plus the trusted
    known-field norm) into a *certified* pessimism radius that propagates a per-step error BUDGET
    through time. This COMPLEMENTS (does not replace) :class:`chc.support.SupportModel`: the support
    density-distance scores WHERE the one-step error ``model_error`` is large (off-support), and
    the bound propagates it (see :func:`support_calibrated_error`). ``model_error`` should be a
    one-step bound (a conformal upper quantile or a bounded-disturbance envelope), not a validation
    average. Machine-checked in ``proofs/lipschitz_rollout.v`` (``rollout_error_bound``); derived in
    ``validation/lipschitz_rollout.mac``. HONEST SCOPE: the bound is ``exp(L*T)`` (``T = H*dt``) --
    tight for small ``L*T`` (bounded-gain residual, short horizon, safety-critical), loose else; a
    contraction metric (:class:`~chc.residual.ContractiveResidual`, log-norm ``mu<0``) removes the
    exponential; the open loop assumes a FIXED action sequence -- for re-planning use
    :func:`closed_loop_rollout_bound`; for per-step ``L_k`` use :func:`time_varying_rollout_bound`.
    The recursion is explicit Euler's, so the bound holds for Euler rollouts only. Every plan of
    :func:`chc.plan.causal_plan` rolls out by RK4, and there it is not a bound: ``x' = x`` against
    ``x' = x + 0.1`` at ``dt = 1`` reads ``0.1, 0.3, 0.7`` where the RK4 gaps are ``0.1708, 0.6335,
    1.8866``. :func:`time_varying_rollout_bound`'s ``"rk4"`` recursion is the RK4 bound.

    Raises:
        ValueError: if ``lipschitz`` or ``model_error`` is negative, infinite or nan, if ``dt`` is
            not a finite positive step, or if ``horizon`` is not a whole number of steps. A
            negative budget, step or horizon reads a negative radius, which certifies every step.
            A bound past the float range is ``inf``.
    """
    _check_rates([lipschitz])
    _check_budget([model_error], dt)
    _check_horizon(horizon)
    if lipschitz <= 0.0:  # L -> 0: the Gronwall closed form degrades to the linear envelope
        return model_error * dt * horizon
    # ``(1 + L dt)^H - 1`` as ``expm1(H log1p(L dt))``: formed as written, the power rounds to 1
    # where ``L dt`` is below the precision, and the difference cancels to 0, a radius that
    # certified every step where the bound is ``model_error dt H``. Past the float range the
    # bound reads inf, and a zero budget keeps the two rollouts together however fast the field
    # grows.
    with np.errstate(over="ignore"):
        growth = float(np.expm1(horizon * np.log1p(np.float64(lipschitz) * dt)))
    return model_error * growth / lipschitz if model_error > 0.0 else 0.0


class _PerturbedField(eqx.Module):
    """A field with a fixed additive per-step error -- a model-error stand-in for the cert."""

    field: Dynamics
    perturb: Array

    def __call__(self, t: float | Array, x: Array, u: Array) -> Array:
        return self.field(t, x, u) + self.perturb


@dataclass(frozen=True)
class LipschitzRolloutCertificate:
    """Numeric evidence: the measured rollout deviation stays under the certified Gronwall bound."""

    lipschitz: float  # L = ||A||_2 (trusted known field) + certified residual constant
    model_error: float  # per-step field error eps injected into the learned part
    certified_bound: float  # Gronwall e_H <= eps*((1+L*dt)^H - 1)/L
    measured_deviation: float  # actual ||x_H - x~_H|| under Euler rollout from a shared start
    ok: bool  # measured <= certified bound (the guarantee holds)


def _euler_rollout(dyn: Dynamics, x0: Array, us: Array, dt: float) -> Array:
    """Explicit-Euler rollout ``x_{k+1}=x_k+dt*f`` -- matches the proven Gronwall recurrence."""
    x = x0
    states = [x0]
    for k in range(us.shape[0]):
        x = x + dt * dyn(0.0, x, us[k])
        states.append(x)
    return jnp.stack(states)


def lipschitz_rollout_certificate(
    seed: int = 0, state_dim: int = 2, horizon: int = 8, dt: float = 0.05, model_error: float = 0.1
) -> LipschitzRolloutCertificate:
    """Roll two fields differing by a bounded per-step error; confirm the deviation obeys the bound.

    The field is ``f_known + r`` with ``f_known`` a linear map of known spectral norm and ``r`` a
    :class:`~chc.residual.LipschitzResidual` with certified constant ``L_r``; ``L = ||A||_2 + L_r``
    upper-bounds its ``x``-Lipschitz constant. A fixed error of norm ``model_error`` is added each
    step (the learned part is the fragile one); the Euler deviation from a shared start stays under
    ``lipschitz_rollout_bound(L, model_error, dt, horizon)``.
    """
    k_a, k_res, k_x, k_p = jax.random.split(jax.random.PRNGKey(seed), 4)
    a_raw = jax.random.normal(k_a, (state_dim, state_dim))
    a_matrix = 0.5 * a_raw / jnp.linalg.norm(a_raw, 2)  # a known field with ||A||_2 = 0.5
    known = LinearDynamics(a_matrix, jnp.zeros((state_dim, 1)))
    residual = LipschitzResidual(state_dim, 1, state_dim, key=k_res)
    lipschitz = float(jnp.linalg.norm(a_matrix, 2)) + float(residual.lipschitz_constant())
    field = HybridDynamics(known, residual)

    direction = jax.random.normal(k_p, (state_dim,))
    perturb = (
        model_error * direction / jnp.linalg.norm(direction)
    )  # per-step error, norm = model_error
    perturbed = _PerturbedField(field, perturb)

    x0 = jax.random.normal(k_x, (state_dim,))
    us = jnp.zeros((horizon, 1))
    deviation = jnp.linalg.norm(
        _euler_rollout(field, x0, us, dt) - _euler_rollout(perturbed, x0, us, dt), axis=1
    )
    measured = float(jnp.max(deviation))  # e is monotone, so the max is e_H
    bound = lipschitz_rollout_bound(lipschitz, model_error, dt, horizon)
    return LipschitzRolloutCertificate(
        lipschitz=lipschitz,
        model_error=model_error,
        certified_bound=bound,
        measured_deviation=measured,
        ok=measured <= bound + 1e-9,
    )


def contractive_rollout_bound(
    contraction_rate: float, lipschitz: float, model_error: float, dt: float, horizon: int
) -> float:
    """UNIFORMLY BOUNDED explicit-Euler rollout radius for a CONTRACTING field (log-norm mu=-c<0).

    The discrete Euler contraction factor is ``q = sqrt(1+2*mu*dt+L^2*dt^2)`` (NOT ``1+mu*dt``;
    ``L`` = the full Lipschitz constant), since two Euler steps deviate by
    ``|d+dt*(f(x)-f(y))|^2 <= (1+2*mu*dt+L^2*dt^2)|d|^2`` (expanded in Maxima
    ``contractive_euler.mac``; Rocq ``contractive_euler.v`` proves only that the factor's square is
    nonnegative and, under the step condition, below 1). Contraction (``q<1``) needs the step
    ``dt<2c/L^2`` (sufficient, from
    the worst-case ``(mu,L)`` bounds); under it the discrete Gronwall bound
    ``e_H <= model_error*dt*(1 - q^H)/(1 - q)`` is capped at
    ``model_error*dt/(1-q)`` for ALL horizons -- no ``e^{L*T}`` blow-up -- tends to the continuous
    radius ``model_error/c`` as ``dt -> 0``. The payoff of a certified negative log-norm
    (:class:`~chc.residual.ContractiveResidual`) over the non-negative ``||.||``-Lipschitz of
    :class:`~chc.residual.LipschitzResidual`; the ``q < 1`` cap uses ``gronwall_bounded``. Returns
    ``+inf`` if not contracting or the step is too large (``dt >= 2c/L^2``), where Euler overshoots.

    Raises:
        ValueError: if ``contraction_rate`` is not finite, if ``lipschitz`` or ``model_error`` is
            negative, infinite or nan, if ``dt`` is not a finite positive step, or if ``horizon``
            is not a whole number of steps.
    """
    if not math.isfinite(contraction_rate):
        raise ValueError(
            f"contraction_rate={contraction_rate} is not a log-norm bound, which is finite"
        )
    _check_rates([lipschitz])
    _check_budget([model_error], dt)
    _check_horizon(horizon)
    c = contraction_rate
    # past the float range q^2 reads inf, or inf - inf, a nan: either way the step is too large
    # (1 - c dt)^2 + (L^2 - c^2) dt^2 is the factor's square with nothing cancelled: the expanded
    # 1 - 2 c dt + L^2 dt^2 left a rounding error of 1e-16 where q = 0, and its root, 1.5e-8, in q
    with np.errstate(over="ignore", invalid="ignore"):
        lip, step = np.float64(lipschitz), np.float64(dt)
        q_squared = float((1.0 - c * step) ** 2 + (lip - c) * (lip + c) * step**2)
    if c <= 0.0 or not 0.0 <= q_squared < 1.0:  # not contracting / step too large
        return float("inf")
    q = q_squared**0.5
    return model_error * dt * (1.0 - q**horizon) / (1.0 - q)


@dataclass(frozen=True)
class ContractiveRolloutCertificate:
    """Evidence a contractive residual has log-norm mu<0 and a flat (bounded) rollout radius."""

    contraction_rate: float  # certified |mu| = min softplus(eta) > 0
    empirical_one_sided: (
        float  # max_t <dr, dx>/||dx||^2 -- must be <= -contraction_rate (contracting)
    )
    measured_deviation: float  # ||x_H - x~_H|| under the contractive Euler rollout
    bounded_radius: (
        float  # eps*dt/(1-q) -- horizon-independent ceiling (-> eps/c as dt->0, vs e^{L*T})
    )
    lipschitz_blowup: (
        float  # the norm-Lipschitz radius at the same horizon (what contraction avoids)
    )
    ok: bool


def contractive_rollout_certificate(
    seed: int = 0, state_dim: int = 3, horizon: int = 60, dt: float = 0.05, model_error: float = 0.1
) -> ContractiveRolloutCertificate:
    """Confirm a :class:`~chc.residual.ContractiveResidual` contracts and its radius stays flat.

    Checks (i) the empirical one-sided Lipschitz ``<r(x)-r(y),x-y>/||x-y||^2 <= -rate`` (certified
    contraction), and (ii) the perturbed-rollout deviation stays under the BOUNDED explicit-Euler
    radius ``eps*dt/(1-q)`` (step ``dt<2c/L^2``) even as the horizon grows -- contrasted with
    the ``e^{L*T}`` that the same field's norm-Lipschitz ``L`` would incur (``lipschitz_blowup``).
    """
    k_model, k_x, k_p, k_a, k_b = jax.random.split(jax.random.PRNGKey(seed), 5)
    model = ContractiveResidual(state_dim, 1, key=k_model)
    rate = float(model.contraction_rate())

    def residual(x: Array) -> Array:
        return model(0.0, x, jnp.zeros(1))

    a = jax.random.normal(k_a, (200, state_dim))
    b = jax.random.normal(k_b, (200, state_dim))
    delta = a - b
    inner = jax.vmap(lambda p, q, d: (residual(p) - residual(q)) @ d)(a, b, delta)
    one_sided = float(jnp.max(inner / (jnp.sum(delta**2, axis=1) + 1e-12)))

    field = HybridDynamics(
        LinearDynamics(jnp.zeros((state_dim, state_dim)), jnp.zeros((state_dim, 1))), model
    )
    direction = jax.random.normal(k_p, (state_dim,))
    perturb = model_error * direction / jnp.linalg.norm(direction)
    perturbed = _PerturbedField(field, perturb)
    x0 = jax.random.normal(k_x, (state_dim,))
    us = jnp.zeros((horizon, 1))
    deviation = jnp.linalg.norm(
        _euler_rollout(field, x0, us, dt) - _euler_rollout(perturbed, x0, us, dt), axis=1
    )
    measured = float(jnp.max(deviation))
    lipschitz = float(model.lipschitz_constant())
    ceiling = contractive_rollout_bound(rate, lipschitz, model_error, dt, horizon)
    blowup = lipschitz_rollout_bound(  # the same field's norm-Lipschitz e^{L*T} envelope
        lipschitz, model_error, dt, horizon
    )
    return ContractiveRolloutCertificate(
        contraction_rate=rate,
        empirical_one_sided=one_sided,
        measured_deviation=measured,
        bounded_radius=ceiling,
        lipschitz_blowup=blowup,
        ok=one_sided <= -rate + 1e-6 and measured <= ceiling + 1e-6,
    )


# ---- The rollout bound, extended: time-varying budget, safety tightening, closed loop. ----


def _rk4_phi(z: float) -> float:
    """RK4's weight on a step's field error, ``1 + z/2 + z^2/6 + z^3/24``: ``1 + z phi(z)`` is
    RK4's stability polynomial."""
    # a float power that overflows raises OverflowError; numpy's scalar power is the same pow, and
    # reads inf
    w = np.float64(z)
    with np.errstate(over="ignore"):
        return float(1.0 + w / 2.0 + w**2 / 6.0 + w**3 / 24.0)


def time_varying_rollout_bound(
    lipschitz: list[float],
    model_error: list[float],
    dt: float,
    *,
    integrator: Integrator = "rk4",
) -> Array:
    """Per-step certified error tube ``e_0..e_H`` for time-varying ``L_k`` and BUDGET ``eps_k``.

    Two rollouts by ``integrator`` from one start, of an ``L_k``-Lipschitz field and of the field
    off by at most ``eps_k`` wherever step ``k`` reads it, stay within ``e_k`` of each other,
    ``e_0 = 0``:

    - ``"rk4"``, the integrator of :func:`chc.integrate.rollout` and so of every plan:
      ``e_{k+1} = e_k + dt (L_k e_k + eps_k) phi(L_k dt)``, ``phi(z) = 1 + z/2 + z^2/6 + z^3/24``,
      from bounding RK4's four stages one after another (Rocq ``rk4_rollout_error_bound``,
      ``validation/rk4_rollout.mac``). Its growth ``1 + z phi(z)`` is RK4's stability polynomial,
      and on a linear scalar field with a constant error the tube is the two rollouts' gap exactly;
    - ``"euler"``: ``e_{k+1} = (1 + L_k dt) e_k + dt eps_k`` (Rocq ``gronwall_var_comparison``), a
      bound on explicit-Euler rollouts only. On RK4 rollouts it is not one: ``x' = x`` against
      ``x' = x + 0.1`` at ``dt = 1`` reads ``0.1, 0.3, 0.7`` where the RK4 gaps are
      ``0.1708, 0.6335, 1.8866``.

    Unlike the constant-``L`` :func:`lipschitz_rollout_bound`, this exposes WHICH step / channel
    drives the growth -- feed :func:`certified_horizon` for the honest ``certified_until_step``.
    ``eps_k`` is a *budget*: it should be a CERTIFIED per-step bound (a conformal quantile, a
    bounded-disturbance envelope, or :func:`support_calibrated_error` combining a base error with
    :class:`chc.support.SupportModel`), not a validation-set average.

    Raises:
        ValueError: if an ``L_k`` is negative, infinite or nan. ``L_k`` bounds
            ``||f(x) - f(y)|| / ||x - y||``, which no field takes below zero; a contracting field's
            negative log-norm shrinks a tube only through :func:`linear_rollout_bound`'s matrices or
            :func:`contractive_rollout_bound`. In either recursion it can turn the radii negative,
            which would certify every step, and an infinite one reads ``inf * 0``, a nan. Also if
            an ``eps_k`` is negative, infinite or nan, which no budget is, or if ``dt`` is not a
            finite positive step.
    """
    return jnp.asarray(_tube(lipschitz, model_error, dt, integrator))


def _tube(
    lipschitz: Sequence[float], model_error: Sequence[float], dt: float, integrator: str
) -> NDArray[np.float64]:
    if integrator not in ("rk4", "euler"):
        raise ValueError(f"integrator={integrator!r} is neither 'rk4' nor 'euler'")
    _check_rates(lipschitz)
    _check_budget(model_error, dt)
    e = 0.0
    tube = [0.0]
    for lk, ek in zip(lipschitz, model_error, strict=True):
        if integrator == "rk4":
            e = e + dt * (lk * e + ek) * _rk4_phi(lk * dt)
        else:
            e = (1.0 + lk * dt) * e + dt * ek
        tube.append(e)
    return np.asarray(tube)


def _check_rates(lipschitz: Sequence[float]) -> None:
    """Refuse a step rate no norm takes."""
    negative = [lk for lk in lipschitz if not 0.0 <= lk < math.inf]
    if negative:
        raise ValueError(
            f"lipschitz={negative[0]} is not a norm-Lipschitz bound, which is finite and never "
            "negative or nan"
        )


def _check_horizon(horizon: int) -> None:
    """Refuse a horizon that is not a count of steps."""
    if not (isinstance(horizon, (int, np.integer)) and horizon >= 0):
        raise ValueError(f"horizon={horizon!r} is not a number of steps, a whole number >= 0")


def _check_budget(model_error: Sequence[float], dt: float) -> None:
    """Refuse a step budget or a step no tube can be read on."""
    bad = [ek for ek in model_error if not 0.0 <= ek < math.inf]
    if bad:
        raise ValueError(
            f"model_error={bad[0]} is not a per-step error budget, which is finite and never "
            "negative or nan"
        )
    if not 0.0 < dt < math.inf:
        raise ValueError(f"dt={dt} is not a step, which is finite and positive")


def _within(tube: NDArray[np.float64], tolerance: float) -> int:
    """The steps a tube keeps within ``tolerance``: those before its first radius not shown within
    it. A radius that is not a finite number is within no tolerance, ``inf`` included, so a nan or
    an overflow ends the prefix: a comparison with nan is false, and reading the steps above the
    tolerance instead counted every nan radius within it."""
    radii = tube[1:]
    outside = np.flatnonzero(~(np.isfinite(radii) & (radii <= tolerance)))
    return int(outside[0]) if outside.size else tube.size - 1


def _check_tolerance(tolerance: float) -> None:
    if not tolerance >= 0.0:
        raise ValueError(
            f"tolerance={tolerance} is not a radius, which is never negative or nan; inf keeps "
            "every finite radius"
        )


def certified_horizon(
    lipschitz: list[float],
    model_error: list[float],
    dt: float,
    tolerance: float,
    *,
    integrator: Integrator = "rk4",
) -> int:
    """The largest step ``H`` whose certified error ``e_H`` stays within ``tolerance``.

    Past it the plan is flagged uncertain; ``e`` is monotone, so this is the first crossing. A
    radius that overflows to ``inf`` is within no tolerance, ``inf`` included. The tube is
    :func:`time_varying_rollout_bound`'s for ``integrator``, which raises as it does; a
    ``tolerance`` that is negative or nan raises too.
    """
    _check_tolerance(tolerance)
    return _within(_tube(lipschitz, model_error, dt, integrator), tolerance)


def linear_rollout_bound(state_matrix: ArrayLike, model_error: list[float], dt: float) -> Array:
    """The RK4 error tube ``e_0..e_H`` of a field affine in the state, ``x' = A x + g(t, u)``.

    Two RK4 rollouts from one start, of the field and of the field off by at most ``eps_k``
    wherever step ``k`` reads it, under the same actions, stay within

        ``e_k = sum_{j<k} eps_j g_{k-1-j}``,  ``g_m = dt sum_i ||R(dt A)^m c_i(dt A)||_2``,

    ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`` being RK4's stability polynomial and ``c_1..c_4`` the
    weights its stages put on the field's errors, ``(1 + z + z^2/2 + z^3/4)/6``,
    ``(2 + z + z^2/2)/6``, ``(2 + z)/6`` and ``1/6``, which sum to ``phi``: one step's gap is
    exactly ``R(dt A) e + dt sum_i c_i(dt A) delta_i`` (``validation/rk4_rollout.mac``). The
    matrices, not a norm of ``A``, carry the growth, so a contracting ``A`` shrinks the tube where
    a norm-Lipschitz one could only widen it; on a scalar ``A = L >= 0`` it is
    :func:`time_varying_rollout_bound`'s RK4 tube.

    Raises:
        ValueError: if ``state_matrix`` is not a finite square matrix, an ``eps_k`` is negative,
            infinite or nan, or ``dt`` is not a finite positive step.
    """
    if np.ndim(state_matrix) != 2:
        raise ValueError(f"state_matrix of shape {np.shape(state_matrix)} is not square")
    return jnp.asarray(_linear_tube(state_matrix, model_error, dt))


def _linear_tube(
    state_matrix: ArrayLike,
    model_error: Sequence[float] | NDArray[np.float64],
    dt: float,
    *,
    integrator: Integrator = "rk4",
) -> NDArray[np.float64]:
    """:func:`linear_rollout_bound`'s tube, or, given an ``(H, n, n)`` sequence, the tube of a field
    whose state matrix at step ``k`` is ``state_matrix[k]``: ``x' = A_k x + g_k(t)`` over step
    ``k``, as a field affine in the state is under the plan's action at that step. Step ``j``'s
    error then reaches step ``k`` through ``R(dt A_{k-1}) ... R(dt A_{j+1}) c_i(dt A_j)``, and the
    tube sums those gains' norms. A sequence of one matrix repeated gives the one matrix's tube
    to the bit. Under ``integrator="euler"`` the rollouts are Euler's (:func:`_step_parts`).

    ``model_error`` may also be ``(H, S)``, one error for each of a step's ``S`` stages, where each
    stage reads the field at its own state (:func:`chc._decision.tube._field_errors`): step ``j``'s
    stage ``i`` then reaches step ``k`` through ``R(dt A_{k-1}) ... R(dt A_{j+1}) c_i(dt A_j)``
    alone, and the tube sums each stage's gains' norms times its own error. One step's error is ``dt
    sum_i c_i(dt A) delta_i``, exactly, on a field affine in the state
    (``validation/rk4_stage_term.mac`` (1)), so this bounds its norm by Minkowski's inequality, as
    the gains' norms bound the steps' sum. Every stage's error equal to the step's reads the one
    error's tube, to rounding."""
    a_matrix = np.asarray(state_matrix, dtype=float)
    steps = a_matrix[None] if a_matrix.ndim == 2 else a_matrix
    if steps.ndim != 3 or steps.shape[1] != steps.shape[2]:
        raise ValueError(f"state_matrix of shape {a_matrix.shape} is not square")
    if a_matrix.ndim == 3 and steps.shape[0] != len(model_error):
        raise ValueError(
            f"{steps.shape[0]} state matrices for {len(model_error)} steps: one a step is needed"
        )
    if not np.all(np.isfinite(steps)):
        raise ValueError("state_matrix holds a value that is not finite")
    _check_budget([float(error) for error in np.ravel(model_error)], dt)
    eye = np.eye(steps.shape[1])
    parts = [_step_parts(dt * step, eye, integrator) for step in steps]
    errors = np.asarray(model_error, dtype=float)
    if errors.ndim == 2:
        return _staged_tube(parts, errors, eye, dt)
    # gains[j][lag]: the norm of what step j's error adds to step j + 1 + lag
    if a_matrix.ndim == 2:
        gains = [_gains([parts[0][0]] * errors.size, parts[0][1], eye, dt, errors.size)]
        gains *= errors.size
    else:
        gains = [
            _gains([growth for growth, _ in parts[j + 1 :]], parts[j][1], eye, dt, errors.size - j)
            for j in range(errors.size)
        ]
    # each step's gains in the order of their lags, reversed against the errors, as one matrix's
    # tube reads its own: the same additions in the same order, so a repeated matrix keeps its bits
    return np.array(
        [0.0]
        + [
            float(np.array([gains[k - 1 - lag][lag] for lag in range(k)])[::-1] @ errors[:k])
            for k in range(1, errors.size + 1)
        ]
    )


def _staged_tube(
    parts: Sequence[tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]],
    errors: NDArray[np.float64],
    eye: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """:func:`_linear_tube`'s tube of ``(H, S)`` stage errors, ``parts`` each step's matrix and
    stage weights (:func:`_step_parts`), one for every step or one a step."""
    count, stages = errors.shape
    if stages != len(parts[0][1]):
        raise ValueError(
            f"{stages} errors a step for a step of {len(parts[0][1])} stages: one a stage is needed"
        )
    tube = np.zeros(count + 1)
    for j in range(count):
        part = parts[0] if len(parts) == 1 else parts[j]
        growths = (
            [parts[0][0]] * count if len(parts) == 1 else [growth for growth, _ in parts[j + 1 :]]
        )
        power = eye
        for lag in range(count - j):
            tube[j + 1 + lag] += dt * sum(
                np.linalg.norm(power @ weight, 2) * error
                for weight, error in zip(part[1], errors[j], strict=True)
            )
            if lag < count - j - 1:
                power = growths[lag] @ power
    return tube


def _rk4_parts(
    z: NDArray[np.float64], eye: NDArray[np.float64]
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    """RK4's step matrix ``R(z)`` of a field affine in the state, ``z = dt A``, and the weights
    ``c_1(z) .. c_4(z)`` its four stages put on the field's errors."""
    z2 = z @ z
    z3 = z2 @ z
    growth = eye + z + z2 / 2.0 + z3 / 6.0 + z3 @ z / 24.0
    weights = (
        (eye + z + z2 / 2.0 + z3 / 4.0) / 6.0,
        (2.0 * eye + z + z2 / 2.0) / 6.0,
        (2.0 * eye + z) / 6.0,
        eye / 6.0,
    )
    return growth, weights


def _step_parts(
    z: NDArray[np.float64], eye: NDArray[np.float64], integrator: Integrator
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    """The step matrix of a field affine in the state, ``z = dt A``, and the weights its stages
    put on the field's errors, under ``integrator``: RK4's (:func:`_rk4_parts`), or the Euler
    map's, ``I + z`` and its one stage's ``I``: ``x + dt (A x + g + delta)`` is off the step of
    ``A x + g`` by ``dt delta`` exactly (``validation/euler_tube.mac``)."""
    if integrator == "euler":
        return eye + z, (eye,)
    return _rk4_parts(z, eye)


def _gains(
    growths: Sequence[NDArray[np.float64]],
    weights: tuple[NDArray[np.float64], ...],
    eye: NDArray[np.float64],
    dt: float,
    count: int,
) -> NDArray[np.float64]:
    """``dt sum_i ||G_lag ... G_1 c_i||_2`` for each lag below ``count``, ``G_l`` being
    ``growths[l - 1]``: the norm of one step's error up to ``count - 1`` steps on."""
    gains = np.empty(count)
    power = eye
    for lag in range(count):
        gains[lag] = dt * sum(np.linalg.norm(power @ weight, 2) for weight in weights)
        if lag < count - 1:
            power = growths[lag] @ power
    return gains


_TUBE_COVERAGE = 0.95
"""The probability with which a plan's tube holds the plant's own error at each step, where it is
given the plant's one-step noise (:func:`chc.plan.causal_plan`'s ``noise``)."""


def _noise_persistence(
    persistence: float | ArrayLike, covariance: NDArray[np.float64]
) -> float | NDArray[np.float64]:
    """``persistence`` as the tube carries the noise of ``covariance`` by it: a lag-1 correlation,
    in ``[-1, 1]``, or the ``(n, n)`` coefficient ``Phi`` of a VAR(1), refused where it is not
    finite, not of the state's size, or not the coefficient of a stationary noise of that
    covariance, whose innovation's covariance ``S - Phi S Phi'`` has no negative eigenvalue."""
    matrix = np.asarray(persistence, dtype=np.float64)
    if matrix.ndim == 0:
        if not -1.0 <= float(matrix) <= 1.0:
            raise ValueError(
                f"noise_persistence={float(matrix)} is not a correlation, which lies in [-1, 1]"
            )
        return float(matrix)
    states = covariance.shape[0]
    if matrix.shape != (states, states) or not np.all(np.isfinite(matrix)):
        raise ValueError(
            "noise_persistence is a lag-1 correlation or a VAR(1) coefficient: an "
            f"{(states, states)} matrix of numbers, not an array of shape {matrix.shape}"
        )
    remainder = covariance - matrix @ covariance @ matrix.T
    scale = max(float(np.max(np.abs(np.linalg.eigvalsh(covariance)))), 1e-300)
    if float(np.linalg.eigvalsh(0.5 * (remainder + remainder.T))[0]) < -1e-9 * scale:
        raise ValueError(
            "noise_persistence is not the VAR(1) coefficient of a stationary noise of this "
            "covariance: noise - Phi noise Phi' has a negative eigenvalue"
        )
    return matrix


def _noise_covariance(noise: ArrayLike, states: int) -> NDArray[np.float64]:
    """``noise`` as the ``(n, n)`` covariance of the plant's one-step error, a number being each
    state's variance with none shared; refused where it is not finite, not of the state's size, or
    not a covariance, which is symmetric with no negative eigenvalue."""
    matrix = np.asarray(noise, dtype=float)
    if matrix.ndim == 0:
        matrix = matrix * np.eye(states)
    if matrix.shape != (states, states):
        raise ValueError(
            f"noise is a variance or the one-step error's covariance of shape {(states, states)}, "
            f"not an array of shape {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("noise holds a value that is not finite, and a covariance holds none")
    scale = float(np.max(np.abs(matrix)))
    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.max(np.abs(matrix - matrix.T)) > 1e-12 * scale or eigenvalues[0] < -1e-12 * scale:
        raise ValueError(
            "noise is not a covariance, which is symmetric with no negative eigenvalue; its "
            f"eigenvalues run from {eigenvalues[0]:.6g} to {eigenvalues[-1]:.6g}"
        )
    return matrix


@dataclass(frozen=True)
class _NoiseRead:
    """The sampling error of a tube's noise read off a log (:func:`chc._decision.tube._noise_read`).

    ``covariances`` and ``carries``, ``(J, n, n)``: the noise's covariance ``S`` and its VAR(1)
    coefficient ``Phi`` read with each of ``J`` groups of the log's units left out, a
    delete-a-group jackknife. ``level``, ``(n, n)``: the covariance of the noise's mean over the
    log, which the fitted drift absorbs and the plant's own noise does not share."""

    covariances: NDArray[np.float64]
    carries: NDArray[np.float64]
    level: NDArray[np.float64]


def _studentised(sizes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per step, the factor on the noise's part of the gap's standard deviation that carries the
    read's own sampling error: ``t_nu(q) / t_inf(q)``, ``q`` the tube's two-sided quantile and
    ``nu = 2 / v``, ``v`` the jackknife's variance of ``log`` of each size over the ``(J, ...)``
    ``sizes`` its ``J`` replicates read. A variance read on ``nu`` degrees of freedom,
    ``s^2 chi2_nu / nu``, has ``Var(log) = psi_1(nu / 2) = 2 / nu + O(nu^-2)``, and a Gaussian over
    its read scale is Student's ``t_nu`` (``validation/noise_read_tube.mac``). A size every
    replicate reads alike, or one they do not read as a number, gives 1. ``nu`` is at least 1: a
    size its replicates scatter over by more than a factor ``e`` is one the log does not read, and
    ``t_nu`` grows without bound below Cauchy's. A norm bound over a pendulum's 40 steps read
    replicates 1e112 to 1e119 apart, and ``t_nu`` scaled the tube past the largest float."""
    count = sizes.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):  # a size read as no number reads nan
        logs = np.log(sizes)
        spread = (count - 1) / count * np.sum(np.square(logs - logs.mean(axis=0)), axis=0)
    degrees = np.full(spread.shape, math.inf)
    np.divide(2.0, spread, out=degrees, where=spread > 0.0)
    degrees = np.maximum(degrees, 1.0)
    level = 0.5 + _TUBE_COVERAGE / 2.0
    return np.asarray(student_t.ppf(level, degrees) / student_t.ppf(level, math.inf))


def _noise_tube(
    rate: NDArray[np.float64],
    noise: NDArray[np.float64],
    persistence: float | NDArray[np.float64],
    dt: float,
    horizon: int,
    field: NDArray[np.float64] | None = None,
    read: _NoiseRead | None = None,
    *,
    integrator: Integrator = "rk4",
) -> NDArray[np.float64]:
    """The radii ``r_0..r_H`` within which a plant off the plan's own step by ``w_k`` at each step
    stays at each step with probability :data:`_TUBE_COVERAGE`, ``w_k`` Gaussian of covariance
    ``noise = S`` and AR(1) at ``persistence = rho``: ``Cov(w_i, w_j) = rho^|i - j| S``; or, given
    an ``(n, n)`` ``persistence = Phi``, a VAR(1), ``w_{k+1} = Phi w_k + eta_{k+1}``, whose
    ``Cov(w_{k+1}, w_k) = Phi S`` lets each direction of the noise persist at its own rate.
    ``field``, ``s_0..s_H``, adds at each step a Gaussian independent of the noise, of standard
    deviation ``s_k`` along one direction, the noise's widest, where it widens the radius most:
    the radius is that of ``P_k`` with ``s_k^2`` added to its largest eigenvalue, and under a norm
    bound that of ``p_k I`` so widened past the first step.

    The gap ``e_{k+1} = M e_k + w_k`` from ``e_0 = 0`` has covariance ``P_k``, with
    ``P_{k+1} = M P_k M' + M C_k + C_k' M' + S`` and ``C_{k+1} = rho (M C_k + S)``, ``C_k`` the
    gap's covariance with ``w_k`` (``validation/predictive_tube.mac``), and under the VAR(1)
    ``C_{k+1} = (M C_k + S) Phi'`` (``validation/var_noise_tube.mac``). On a state matrix ``A``,
    ``M = R(dt A)``, RK4's step of a field affine in the state, and the gap is that field's to first
    order; on an ``(H, n, n)`` sequence of them, ``M_k = R(dt A_k)`` at step ``k``, as on a field
    affine in the state whose slope moves with the plan's action, and the recursion is the same with
    ``M_k`` in place of ``M``. Under ``integrator="euler"`` the plan steps by the Euler map, and
    ``R(z) = 1 + z`` in all of it (:func:`_step_parts`). There ``P_k`` is exact, and the radius
    is the exact 0.95 quantile of ``||e_k||``, a sum of ``P_k``'s eigenvalues times independent
    ``chi2_1`` (:func:`_noise_radius`).
    On a norm-Lipschitz bound ``L``, ``g = R(L dt)`` bounds the norm of the step's slope in the
    state, and ``p_{k+1} = g^2 p_k + 2 g c_k + q``, ``c_{k+1} = |rho| (g c_k + q)``, ``q`` the
    largest eigenvalue of ``S``, bounds ``P_k``'s largest, with ``||Phi||``, its largest singular
    value, for ``|rho|`` under the VAR(1). A Gaussian of covariance ``P`` on ``n``
    states lies within ``sqrt(chi2_n(level) lambda_max(P))`` of its mean with probability at least
    ``level``, and exactly ``level`` on one state or where ``P`` is a multiple of the identity:
    that radius is the bound's past the first step, where ``P_1 = S`` is exact and the radius is
    its exact quantile.

    Given the ``read`` of ``noise`` and ``persistence`` off a log, the radius carries their own
    error (:func:`_read_covariances`): the noise's part of each step's covariance at its
    studentised scale, and the offset by which the plant's noise misses the mean the fitted drift
    absorbed. Under a norm bound the offset reaches step ``k`` through ``d_k``, ``d_{k+1} = g d_k
    + 1``, and adds ``d_k^2 lambda_max(V)`` to the bound.
    """
    added = np.zeros(horizon + 1) if field is None else np.square(field)
    if rate.ndim != 0:
        return np.array(
            [
                _noise_radius(covariance, extra)
                for covariance, extra in zip(
                    _read_covariances(
                        rate, noise, persistence, dt, horizon, read, integrator=integrator
                    ),
                    added,
                    strict=True,
                )
            ]
        )
    z = float(rate) * dt
    growth = 1.0 + z if integrator == "euler" else 1.0 + z * _rk4_phi(z)
    variances = _bound_variances(growth, noise, persistence, horizon)
    first = noise
    if read is not None:
        scales = _studentised(
            np.array(
                [
                    _bound_variances(growth, np.asarray(covariance), carry, horizon)[1:]
                    for covariance, carry in zip(read.covariances, read.carries, strict=True)
                ]
            )
        )
        variances[1:] = scales * scales * variances[1:]
        widest = float(np.linalg.eigvalsh(read.level)[-1])
        if widest > 0.0:
            variances[1:] += np.square(np.cumsum(growth ** np.arange(horizon))) * widest
        first = scales[0] * scales[0] * noise + read.level
    level = float(chi2.ppf(_TUBE_COVERAGE, noise.shape[0]))
    radii = np.sqrt(level * np.maximum(variances, 0.0))
    if field is not None:
        eye = np.eye(noise.shape[0])
        radii = np.array(
            [
                _noise_radius(max(variance, 0.0) * eye, extra)
                for variance, extra in zip(variances, added, strict=True)
            ]
        )
    if horizon >= 1:
        radii[1] = _noise_radius(first, added[1])
    return radii


def _bound_variances(
    growth: float,
    noise: NDArray[np.float64],
    persistence: float | NDArray[np.float64],
    horizon: int,
) -> NDArray[np.float64]:
    """``p_0 .. p_H``, the norm bound's ``lambda_max(P_k)`` at a step's growth ``g``
    (:func:`_noise_tube`)."""
    variances = np.zeros(horizon + 1)
    largest, spread, cross = float(np.linalg.eigvalsh(noise)[-1]), 0.0, 0.0
    carry = (
        abs(float(persistence))
        if np.ndim(persistence) == 0
        else float(np.linalg.norm(np.asarray(persistence, dtype=np.float64), 2))
    )
    for step in range(1, horizon + 1):
        spread, cross = (
            growth * growth * spread + 2.0 * growth * cross + largest,
            carry * (growth * cross + largest),
        )
        variances[step] = spread
    return variances


def _read_covariances(
    rate: NDArray[np.float64],
    noise: NDArray[np.float64],
    persistence: float | NDArray[np.float64],
    dt: float,
    horizon: int,
    read: _NoiseRead | None,
    *,
    integrator: Integrator = "rk4",
) -> list[NDArray[np.float64]]:
    """:func:`_noise_covariances`, and, given the ``read`` of ``noise`` and ``persistence`` off a
    log, the gap's covariance with their own error carried.

    Each step's ``P_k`` is read at its studentised scale, ``s_k P_k s_k``, ``s_k`` diagonal, each
    state's entry the :func:`_studentised` factor of its own variance ``P_k[i, i]`` over the
    jackknife's replicates, each carried by the same step matrices: a state's scale moves with no
    other state's units, and its radius with its own alone (ADR 0059). The fitted drift absorbs
    the log's mean noise, so the plant's noise is off the plan by a constant ``mu`` beside
    ``w_k``, of covariance ``V = read.level``, independent of the plant's own noise: ``e_{k+1} =
    M_k e_k + w_k + mu`` adds ``D_k V D_k'``, ``D_{k+1} = M_k D_k + I`` from ``D_0 = 0``
    (``validation/noise_read_tube.mac``). Plug-in, ``S`` and ``Phi`` taken for the plant's own,
    the tube under a persistent recorded confounder held 0.944 a step over 16 logs of 2000 runs
    where its premises hold (ADR 0105)."""
    covariances = _noise_covariances(rate, noise, persistence, dt, horizon, integrator=integrator)
    if read is None:
        return covariances
    scales = _studentised(
        np.array(
            [
                [np.diag(covariance) for covariance in replicate[1:]]
                for replicate in (
                    _noise_covariances(
                        rate, np.asarray(covariance), carry, dt, horizon, integrator=integrator
                    )
                    for covariance, carry in zip(read.covariances, read.carries, strict=True)
                )
            ]
        )
    )
    slopes = rate if rate.ndim == 3 else np.broadcast_to(rate, (horizon, *rate.shape))
    eye = np.eye(noise.shape[0])
    offset, read_covariances = np.zeros_like(noise), [covariances[0]]
    for slope, scale, covariance in zip(slopes[:horizon], scales, covariances[1:], strict=True):
        offset = _step_parts(dt * np.asarray(slope), eye, integrator)[0] @ offset + eye
        shifted = offset @ read.level @ offset.T if read.level.any() else 0.0
        read_covariances.append(np.outer(scale, scale) * covariance + shifted)
    return read_covariances


def _noise_covariances(
    rate: NDArray[np.float64],
    noise: NDArray[np.float64],
    persistence: float | NDArray[np.float64],
    dt: float,
    horizon: int,
    *,
    integrator: Integrator = "rk4",
) -> list[NDArray[np.float64]]:
    """``P_0 .. P_H``, the covariance of the noise's part of the gap at each step, carried by RK4's
    step matrix of the state matrix ``rate``, or of ``rate[k]`` at step ``k`` given an
    ``(H, n, n)`` sequence (:func:`_noise_tube`); by the Euler map's, ``I + dt A``, under
    ``integrator="euler"``."""
    slopes = rate if rate.ndim == 3 else np.broadcast_to(rate, (horizon, *rate.shape))
    eye = np.eye(noise.shape[0])
    covariance, cross_matrix = np.zeros_like(noise), np.zeros_like(noise)
    covariances = [covariance]
    vector = np.ndim(persistence) != 0
    carry = np.asarray(persistence, dtype=np.float64)
    for slope in slopes[:horizon]:
        z = dt * slope
        z2 = z @ z
        step_matrix = (
            eye + z if integrator == "euler" else eye + z + z2 / 2.0 + z2 @ z / 6.0 + z2 @ z2 / 24.0
        )
        shared = step_matrix @ cross_matrix + noise
        covariance, cross_matrix = (
            step_matrix @ covariance @ step_matrix.T
            + step_matrix @ cross_matrix
            + cross_matrix.T @ step_matrix.T
            + noise,
            shared @ carry.T if vector else float(persistence) * shared,
        )
        covariances.append(covariance)
    return covariances


def _noise_radius(covariance: NDArray[np.float64], widest: float = 0.0) -> float:
    """The radius within which a Gaussian of covariance ``P`` lies around its mean with probability
    :data:`_TUBE_COVERAGE`: the root of the quantile of ``sum_i lambda_i chi2_1``, ``lambda_i``
    ``P``'s eigenvalues (Imhof 1961, :func:`_chi_square_mixture_survival`). ``widest`` adds a
    variance along ``P``'s widest direction, to its largest eigenvalue.

    The quantile lies between ``chi2_1(level) lambda_max`` and ``chi2_n(level) lambda_max``: the
    sum is at least its largest term and at most ``lambda_max chi2_n``. The second is the bound
    the radius once was, exact on one state and where the eigenvalues are equal, and up to
    ``sqrt(chi2_n / chi2_1)`` too wide where one dominates, 1.249 times on two states. On one
    state and on equal eigenvalues the sum is ``lambda_max chi2_n``, and the radius is the bound's,
    on one state ``sqrt(chi2_1(level) P)`` as before, to the bit. The search runs on the eigenvalues
    over the largest, so it reads no unit of the state.
    """
    values = np.clip(np.linalg.eigvalsh(covariance), 0.0, None).astype(np.float64)
    values[-1] += widest
    largest = float(values[-1])
    high = float(chi2.ppf(_TUBE_COVERAGE, values.size)) * largest
    if values[0] >= largest:
        return math.sqrt(high)
    low = float(chi2.ppf(_TUBE_COVERAGE, 1)) * largest
    weights, tail = values / largest, 1.0 - _TUBE_COVERAGE

    def excess(quantile: float) -> float:
        return _chi_square_mixture_survival(quantile, weights) - tail

    # the bracket's ends are the quantile itself where the sum is one term or its terms are equal,
    # and the inversion's rounding can put the root a hair outside them there
    top = high / largest
    if excess(top) >= 0.0:
        return math.sqrt(high)
    bottom = low / largest
    if excess(bottom) <= 0.0:
        return math.sqrt(low)
    root = brentq(excess, bottom, top, xtol=1e-14 * top, rtol=1e-12)
    return math.sqrt(largest * float(root))


def _chi_square_mixture_survival(
    q: float, weights: NDArray[np.float64], shifts: NDArray[np.float64] | None = None
) -> float:
    """``P(sum_k weights_k chi2_1 > q)``, by Imhof's inversion; the weights of either sign.
    ``shifts``, one per weight, makes each term noncentral, ``chi2_1(shifts_k)``: the square of a
    normal of mean ``sqrt(shifts_k)``, which adds ``shifts_k w u / (1 + w^2 u^2) / 2`` to the
    phase and ``exp(-shifts_k w^2 u^2 / (1 + w^2 u^2) / 2)`` to the amplitude, as Imhof writes it
    (``validation/keep_or_replan.mac``).

    The integrand ``sin(theta(u)) / (u rho(u))`` decays like ``u^(-1 - k/2)`` and oscillates, and
    with one or two terms a plain rule on ``[0, inf)`` misses the tail badly (0.0036 against 0.00053
    for one term at ``q = 30`` times its weight). Past ``u = 20 / omega``, ``omega = q / 2``, the
    phase is ``sum arctan(w u) / 2 - omega u``: a slowly moving amplitude times a pure oscillation,
    which QUADPACK's Fourier rule integrates to the end. Before it, the head is integrated a decade
    at a time past ``1000 / w_max``: where ``q`` is far below the largest weight, ``20 / omega`` is
    decades past the integrand's mass near 0, and one rule over the whole head missed that mass and
    read the survival 0.5 low (0.4992 for 0.9992 at ``q = 1e-6`` times a single weight).

    At ``q = 0`` nothing oscillates: the head runs to ``1000`` over the smallest weight and one rule
    takes the rest. With weights of both signs that is the law of a ratio of quadratic forms,
    ``P(x'Ax / x'Bx > c) = P(x'(A - cB)x > 0)`` (``validation/lift_rho_median_unbiased.mac``: two
    weights against the ``F(1, 1)`` closed form, and at ``q`` of either sign against the
    convolution). Below ``q = 0`` it is one less the survival of ``-q`` under the negated weights.
    """
    largest = float(np.max(np.abs(weights), initial=0.0))
    if largest <= 0.0:
        return 1.0 if q <= 0.0 else 0.0
    kept = np.abs(weights) > 1e-12 * largest
    weights = weights[kept]
    shift = None if shifts is None else shifts[kept]
    if q <= 0.0 and weights.min() > 0.0:
        return 1.0
    if q < 0.0:
        return 1.0 - _chi_square_mixture_survival(-q, -weights, shift)
    omega = 0.5 * q

    # each factor is at most 1: with many weights their product underflows to 0 where the product
    # of their inverses would overflow
    def amplitude(u: float) -> float:
        value = float(np.prod((1.0 + (weights * u) ** 2) ** -0.25)) / u
        if shift is None:
            return value
        square = (weights * u) ** 2
        return value * math.exp(-0.5 * float(np.sum(shift * square / (1.0 + square))))

    def phase(u: float) -> float:
        value = 0.5 * float(np.sum(np.arctan(weights * u)))
        if shift is None:
            return value
        return value + 0.5 * float(np.sum(shift * weights * u / (1.0 + (weights * u) ** 2)))

    cut = 20.0 / omega if omega > 0.0 else 1000.0 / float(np.min(np.abs(weights)))
    edges, edge = [0.0], 1000.0 / largest
    while edge < cut:
        edges.append(edge)
        edge *= 10.0
    edges.append(cut)
    head = sum(
        integrate.quad(
            lambda u: math.sin(phase(u) - omega * u) * amplitude(u),
            low,
            high,
            limit=2000,
            epsabs=1e-13,
            epsrel=1e-12,
        )[0]
        for low, high in itertools.pairwise(edges)
    )
    if omega == 0.0:
        # in units of the cut: QUADPACK's map of [cut, inf) to (0, 1] has a scale of 1, and on
        # weights -0.0038 and 0.75 it read -1.4e-13 for 1.8e-8 and warned
        rest, _ = integrate.quad(
            lambda s: math.sin(phase(cut * s)) * amplitude(cut * s) * cut,
            1.0,
            np.inf,
            limit=2000,
            epsabs=1e-13,
            epsrel=1e-12,
        )
        return min(max(0.5 + (head + rest) / math.pi, 0.0), 1.0)
    cosine, _ = integrate.quad(
        lambda u: math.sin(phase(u)) * amplitude(u),
        cut,
        np.inf,
        weight="cos",
        wvar=omega,
        limlst=200,
    )
    sine, _ = integrate.quad(
        lambda u: math.cos(phase(u)) * amplitude(u),
        cut,
        np.inf,
        weight="sin",
        wvar=omega,
        limlst=200,
    )
    return min(max(0.5 + (head + cosine - sine) / math.pi, 0.0), 1.0)


def closed_loop_rollout_bound(
    state_lipschitz: float,
    control_lipschitz: float,
    policy_lipschitz: float,
    model_error: float,
    dt: float,
    horizon: int,
) -> float:
    """Closed-loop rollout radius when the plan is RE-PLANNED each step by an ``L_pi``-Lipschitz pi.

    A state error perturbs the action, which perturbs the next state, so the growth rate is
    ``L_x + L_u*L_pi`` (not ``L_x`` alone): ``e_{k+1} <= (1 + dt(L_x + L_u*L_pi)) e_k + dt*eps``.
    Reduces to :func:`lipschitz_rollout_bound` with the combined constant, and so bounds Euler
    rollouts only, not the RK4 rollouts every plan of :func:`chc.plan.causal_plan` and
    :class:`chc.mpc.RecedingHorizon` makes, whose gap it can read below. CAVEAT: for a clipping /
    active-set / threshold MPC ``L_pi`` may be unbounded (not globally Lipschitz); use this only
    where the controller is Lipschitz (a fixed feedback gain, or a smooth relaxation).

    Raises:
        ValueError: if a Lipschitz constant is negative, infinite or nan: a negative one lowered
            the combined rate below the state's own. Otherwise as :func:`lipschitz_rollout_bound`.
    """
    _check_rates([state_lipschitz, control_lipschitz, policy_lipschitz])
    return lipschitz_rollout_bound(
        state_lipschitz + control_lipschitz * policy_lipschitz, model_error, dt, horizon
    )


def support_calibrated_error(base_error: float, scale: float, support_distances: Array) -> Array:
    """Per-step error BUDGET ``eps_k = base_error + scale * D(x_k, u_k)`` from a support distance.

    This COMBINES (does not replace) :class:`chc.support.SupportModel`: the certified rollout bound
    propagates a per-step budget through time, and the SupportModel says WHERE that budget is large
    (off-support, where the one-step model error grows). SupportModel scores the local risk, the
    Gronwall tube propagates it.
    """
    return base_error + scale * jnp.asarray(support_distances)


def constraint_margin(nominal_g: Array, lipschitz_g: float, error_radii: Array) -> Array:
    """Tightened constraint margin ``g(x_hat_k) + L_g * e_k`` for an ``L_g``-Lipschitz constraint.

    By Rocq ``constraint_tightening``, if this margin is ``<= 0`` at step ``k`` then the TRUE
    trajectory (within the certified radius ``e_k`` of the nominal ``x_hat_k``) satisfies
    ``g(x_k) <= 0`` -- the tube becomes a *robust feasibility* check. Admissible while all ``<= 0``.
    """
    return jnp.asarray(nominal_g) + lipschitz_g * jnp.asarray(error_radii)


@dataclass(frozen=True)
class TimeVaryingRolloutCertificate:
    """Evidence the time-varying tube is a valid, tighter-than-constant envelope with a cutoff."""

    certified_until_step: int  # largest k with e_k <= tolerance (honest planning horizon)
    varying_final: float  # e_H under the per-step budget
    constant_final: float  # e_H under the constant max-L bound (>= varying_final)
    safe_until_step: int  # largest k with the tightened constraint g(x_hat)+L_g*e_k <= 0
    ok: bool


def time_varying_rollout_certificate(
    seed: int = 0, horizon: int = 20, dt: float = 0.05, tolerance: float = 0.3
) -> TimeVaryingRolloutCertificate:
    """Rising per-step ``L_k`` + a bumpy budget: the tube stays under the constant-max-L bound.

    Identifies ``certified_until_step`` and the safety margin gives a ``safe_until_step`` cutoff.
    """
    key = jax.random.PRNGKey(seed)
    ramp = jnp.linspace(0.5, 3.0, horizon)  # L_k rising over the horizon
    lipschitz = [float(v) for v in ramp]
    budget = [float(0.05 + 0.05 * jnp.abs(jnp.sin(3.0 * v))) for v in ramp]  # eps_k, a bumpy budget
    varying = time_varying_rollout_bound(lipschitz, budget, dt)
    constant = time_varying_rollout_bound([max(lipschitz)] * horizon, budget, dt)
    until = certified_horizon(lipschitz, budget, dt, tolerance)
    nominal_g = -0.5 * jnp.ones(horizon + 1)  # a nominal margin of 0.5 to the constraint g <= 0
    margins = constraint_margin(nominal_g, 1.0, varying)  # L_g = 1
    safe = _last_safe_step(margins)
    _ = key
    return TimeVaryingRolloutCertificate(
        certified_until_step=until,
        varying_final=float(varying[-1]),
        constant_final=float(constant[-1]),
        safe_until_step=safe,
        ok=float(varying[-1]) <= float(constant[-1]) + 1e-9 and until <= horizon,
    )


def _last_safe_step(margins: Array) -> int:
    """The largest ``k`` whose tightened margins ``0..k`` are all ``<= 0``: the step before the
    first one past the constraint, the horizon where none is, -1 where step 0 already is. Up to
    0.18.0 the certificates read the first step past it, one step more than holds, and
    ``horizon + 1`` where every step held."""
    past = np.asarray(margins) > 0.0
    return int(np.argmax(past)) - 1 if past.any() else past.size - 1


def _outcome_vector(outcomes: ArrayLike) -> NDArray[np.float64]:
    """``outcomes``, one per unit, as a float64 vector: shape ``(n,)`` or the column ``(n, 1)``.

    The MSM bounds sort the outcomes, and a sort of a column moves nothing: its "top tail" was the
    last rows in input order. Any other shape is refused rather than read one way or another, and
    so is a non-finite outcome, which carried a nan to the bound."""
    y = np.asarray(_real_numbers(outcomes, "outcomes"), dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.size == 0:
        raise ValueError(
            f"outcomes must be one per unit, of shape (n,) or (n, 1); got shape {y.shape}"
        )
    if not np.isfinite(y).all():
        raise ValueError("outcomes must be finite")
    return y


def _top_tail_mean(outcomes: NDArray[np.float64], tau: float) -> float:
    """Mean of the top ``tau``-fraction (by mass) of ``outcomes`` -- the upper CVaR / superquantile.

    Exact fractional-tail correction: with ``m = tau * n`` real, average the largest ``floor(m)``
    points at full weight plus the next point at the fractional remainder, normalised by ``m``. This
    is the sharp tail mean the MSM worst-case puts weight ``Gamma`` on. NumPy float64 (like
    :mod:`chc.independence` / :mod:`chc.did`): a sharp quantile bound must not depend on the JAX
    ``jax_enable_x64`` flag.
    """
    y = np.sort(np.asarray(outcomes, dtype=np.float64))[::-1]  # descending
    n = int(y.shape[0])
    m = tau * n
    full = int(m)  # floor for m >= 0
    frac = m - full
    head = float(np.sum(y[:full]))
    if frac > 0.0 and full < n:
        head += frac * float(y[full])
    return head / m


def confounding_robust_inflation(cvar_upper: float, cvar_lower: float, gamma: float) -> float:
    """MSM confounding inflation ``(Gamma-1)/(Gamma+1) * (CVaR_up - CVaR_lo)`` over a point effect.

    Under a BOUNDED DENSITY-RATIO sensitivity model (the weight lies in ``[1/Gamma, Gamma]`` with
    mean 1 -- a marginal, covariate-unconditional special case of Tan's MSM, whose full form
    constrains the treatment-assignment odds with propensity/covariate-dependent bounds) the sharp
    worst-case ``E[wY]`` puts ``w=Gamma`` on the top-``tau`` tail (``tau=1/(Gamma+1)``,
    mean-preserving) and ``w=1/Gamma`` elsewhere. The gap over the nominal mean is this closed form
    (Maxima ``confounding_robust_cvar.mac``; Rocq ``msm_inflation_*``): ``0`` at ``Gamma=1`` (point
    ID), nonnegative, monotone in ``Gamma``. Dorn-Guo (2023); Oprescu et al., B-Learner (2023); Tan
    (2006).

    For a continuous lever the same closed form is the sharp bound per covariate value ``x`` on the
    mean outcome at one dose level under the continuous MSM (Jesson et al. 2022; Frauen, Melnychuk
    and Feuerriegel 2023, Thm 1), read on the tails of ``Y | x``. Read on a pooled sample it
    relaxes ``E[w | x] = 1`` to ``E[w] = 1``: still valid, and wider by ``sd(Y) / sd(Y | X)``,
    ``1 / sqrt(1 - R^2)`` in a Gaussian location model, 1.41 at ``R^2 = 0.5`` and 4.47 at 0.95
    (``validation/msm_level_bound.mac``); :func:`msm_worst_case_mean`'s ``covariates`` reads the
    residual's tails instead, and its ``covariate_form="quantile"`` the tails of ``Y | x`` about
    a linear conditional quantile.

    It bounds a level, not a slope: a contrast of two levels is bounded by the upper bound
    at one less the lower bound at the other (Frauen et al., Lemma 3). A channel radius spent as
    ``radius * ||u||`` (:class:`ConfoundingRobustPenalty`) is a structural sensitivity model of its
    own, not the MSM's bound.
    """
    # a nan passed `gamma < 1`, and an infinite Gamma read inf/inf, a nan half-width
    if not 1.0 <= gamma < math.inf:
        raise ValueError(f"MSM sensitivity Gamma must be >= 1 and finite, got {gamma}")
    return (gamma - 1.0) / (gamma + 1.0) * (cvar_upper - cvar_lower)


_CROSS_FIT_FOLDS = 5


def _covariate_design(outcomes: NDArray[np.float64], covariates: ArrayLike) -> NDArray[np.float64]:
    """``(1, covariates)``, one row per outcome, refused where too few outcomes lie outside each of
    the :data:`_CROSS_FIT_FOLDS` folds to fit its coefficients."""
    x = np.asarray(_real_numbers(covariates, "covariates"), dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = outcomes.size
    if x.ndim != 2 or x.shape[0] != n:
        raise ValueError(f"covariates must have one row per outcome, {n}; got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("covariates must be finite")
    design = np.column_stack([np.ones(n), x])
    if n - math.ceil(n / _CROSS_FIT_FOLDS) <= design.shape[1]:
        raise ValueError(
            f"cross-fitting {design.shape[1]} coefficients on {_CROSS_FIT_FOLDS} folds needs more "
            f"than {design.shape[1]} outcomes outside each fold; got {n} outcomes"
        )
    return design


def _cross_fitted(outcomes: NDArray[np.float64], covariates: ArrayLike) -> NDArray[np.float64]:
    """Each outcome's least-squares prediction from ``(1, covariates)``, fitted on the
    :data:`_CROSS_FIT_FOLDS` interleaved folds it is not in: a prediction fitted on its own row
    would read the residual's tails narrower than they are."""
    design = _covariate_design(outcomes, covariates)
    n = outcomes.size
    fold = np.arange(n) % _CROSS_FIT_FOLDS
    fitted = np.empty(n)
    for k in range(_CROSS_FIT_FOLDS):
        held = fold == k
        coefficients = np.linalg.lstsq(design[~held], outcomes[~held], rcond=None)[0]
        fitted[held] = design[held] @ coefficients
    return fitted


def _odds_weights(gamma: float, propensity: ArrayLike, n: int):
    """The weight box ``[e + (1 - e) / Gamma, e + (1 - e) Gamma]`` of each unit under Tan's
    (2006) marginal sensitivity model, which bounds the odds of the arm, ``e`` the propensity of
    the arm the outcome was observed under."""
    e = np.asarray(_real_numbers(propensity, "propensity"), dtype=np.float64)
    if e.ndim > 1 or e.size not in (1, n):
        raise ValueError(f"propensity is one number or one per outcome, {n}; got shape {e.shape}")
    if not ((e > 0.0) & (e < 1.0)).all():
        raise ValueError("propensity must lie in (0, 1)")
    e = np.broadcast_to(e, (n,))
    return e + (1.0 - e) / gamma, e + (1.0 - e) * gamma


def _box_worst_case(residuals, low, high) -> tuple[float, float]:
    """``max mean(w r)`` over ``w`` in ``[low, high]`` unit by unit with ``mean(w) = 1``, and the
    threshold ``q`` the optimum fills to: a fractional knapsack, the units with the largest
    ``r`` raised to ``high`` in turn until the weights' mean reaches 1. Its dual is
    ``mean(q + low (r - q) + (high - low) (r - q)_+)`` at that ``q``."""
    n = residuals.size
    order = np.argsort(-residuals, kind="stable")
    room = (high - low)[order]
    # low <= 1 <= high unit by unit, so the mass to place is in [0, sum(room)]
    mass = max(n - float(low.sum()), 0.0)
    before = np.cumsum(room) - room
    filled = np.clip(mass - before, 0.0, room)
    weights = low.astype(np.float64)
    weights[order] += filled
    last = int(np.searchsorted(before, mass, side="left")) - 1
    threshold = float(residuals[order][min(max(last, 0), n - 1)])
    return float(weights @ residuals) / n, threshold


def _weight_box(
    gamma: float, propensity: ArrayLike | None, n: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each unit's weight box: ``[1/Gamma, Gamma]``, or Tan's where a propensity is given."""
    if propensity is None:
        return np.full(n, 1.0 / gamma), np.full(n, gamma)
    return _odds_weights(gamma, propensity, n)


def _quantile_regression(
    design: NDArray[np.float64],
    outcomes: NDArray[np.float64],
    gamma: float,
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The coefficients ``beta`` minimising ``sum weights_i rho(outcomes_i - design_i beta)``,
    ``rho`` the pinball loss at level ``Gamma / (Gamma + 1)`` (Koenker and Bassett 1978): the
    linear program in ``(beta, u, v)`` with ``design beta + u - v = outcomes``, ``u, v >= 0``,
    solved by HiGHS. The costs are scaled so the least is 1: HiGHS cycles on degenerate programs
    whose costs lie below 0.1."""
    n, p = design.shape
    above, below = gamma / (gamma + 1.0), 1.0 / (gamma + 1.0)
    scale = float(np.min(weights)) * min(above, below)
    cost = np.concatenate([np.zeros(p), weights * (above / scale), weights * (below / scale)])
    identity = sparse.identity(n, format="csr")
    program = linprog(
        cost,
        A_eq=sparse.hstack([sparse.csr_matrix(design), identity, -identity], format="csr"),
        b_eq=outcomes,
        bounds=[(None, None)] * p + [(0.0, None)] * (2 * n),
        method="highs",
    )
    if program.status != 0:
        raise RuntimeError(f"the quantile regression's linear program failed: {program.message}")
    return np.asarray(program.x[:p], dtype=np.float64)


def _quantile_level_bound(
    outcomes: NDArray[np.float64],
    gamma: float,
    design: NDArray[np.float64],
    propensity: ArrayLike | None,
    *,
    cross_fitted: bool = True,
) -> tuple[float, NDArray[np.float64]]:
    """The upper MSM bound on the mean with a linear conditional quantile taken out of the tails,
    and the per-unit term whose mean it is: ``psi = q + lo (Y - q) + (hi - lo) (Y - q)_+``,
    ``E[w Y] <= E[psi]`` for any ``q(x)`` and any weight in ``[lo, hi]`` with ``E[w | x] = 1``,
    equal at the quantile of ``Y | x`` at level ``Gamma / (Gamma + 1)`` (Dorn and Guo 2023). ``q``
    is the quantile regression of ``outcomes`` on ``design`` weighted by ``hi - lo``, fitted on
    the :data:`_CROSS_FIT_FOLDS` interleaved folds each unit is not in (on every unit where not
    ``cross_fitted``). The bound is ``mean(psi)`` on the held units and never the program's
    optimum, so the solver's tolerance can cost sharpness and not validity."""
    if gamma == 1.0:
        return float(np.mean(outcomes)), outcomes.copy()
    q = _quantile_fit(outcomes, gamma, design, propensity, cross_fitted)
    term = _quantile_term(outcomes, q, gamma, propensity)
    return float(np.mean(term)), term


def _quantile_fit(
    outcomes: NDArray[np.float64],
    gamma: float,
    design: NDArray[np.float64],
    propensity: ArrayLike | None,
    cross_fitted: bool,
) -> NDArray[np.float64]:
    """:func:`_quantile_level_bound`'s ``q`` at ``Gamma > 1``, each unit's from the folds it is not
    in where ``cross_fitted``."""
    n = outcomes.size
    low, high = _weight_box(gamma, propensity, n)
    room = high - low
    if not cross_fitted:
        return design @ _quantile_regression(design, outcomes, gamma, room)
    fold = np.arange(n) % _CROSS_FIT_FOLDS
    q = np.empty(n)
    for k in range(_CROSS_FIT_FOLDS):
        held = fold == k
        fit = _quantile_regression(design[~held], outcomes[~held], gamma, room[~held])
        q[held] = design[held] @ fit
    return q


def _quantile_term(
    outcomes: NDArray[np.float64],
    q: NDArray[np.float64],
    gamma: float,
    propensity: ArrayLike | None,
) -> NDArray[np.float64]:
    """``psi = q + lo (Y - q) + (hi - lo) (Y - q)_+`` over ``Gamma``'s weight box, for any ``q``."""
    low, high = _weight_box(gamma, propensity, outcomes.size)
    residuals = outcomes - q
    return q + low * residuals + (high - low) * np.maximum(residuals, 0.0)


_RADIUS_STEPS_PER_DOUBLING = 4


def _quantile_running_max(
    outcomes: NDArray[np.float64],
    gamma: float,
    design: NDArray[np.float64],
    propensity: ArrayLike | None,
) -> float:
    """The quantile form's worst case read as :func:`confounding_robust_radius` reads it, for
    ``Gamma > 1``: the largest over ``k >= 1`` with ``Gamma_(k-1) < Gamma`` of ``psi``'s mean at
    ``min(Gamma_k, Gamma)`` with the quantile cross-fitted at ``Gamma_k = 2^(k/4)``. Each term
    grows with ``Gamma`` at its fixed quantile, and a larger ``Gamma`` adds terms, so the maximum
    grows with ``Gamma`` without exception."""
    best = -math.inf
    k = 1
    while 2.0 ** ((k - 1) / _RADIUS_STEPS_PER_DOUBLING) < gamma:
        fitted_at = 2.0 ** (k / _RADIUS_STEPS_PER_DOUBLING)
        q = _quantile_fit(outcomes, fitted_at, design, propensity, cross_fitted=True)
        term = _quantile_term(outcomes, q, min(fitted_at, gamma), propensity)
        best = max(best, float(np.mean(term)))
        k += 1
    return best


def _quantile_design(
    outcomes: NDArray[np.float64], covariate_form: str, covariates: ArrayLike | None
) -> NDArray[np.float64] | None:
    """The design the quantile form fits on, or None for the residualised form; refused where
    ``covariate_form`` names neither form or asks for the quantile with no covariates."""
    if covariate_form not in ("residualised", "quantile"):
        raise ValueError(
            f"covariate_form must be 'residualised' or 'quantile', got {covariate_form!r}"
        )
    if covariate_form == "residualised":
        return None
    if covariates is None:
        raise ValueError("covariate_form='quantile' fits a quantile on covariates; none were given")
    return _covariate_design(outcomes, covariates)


def _level_bound(
    outcomes: NDArray[np.float64],
    gamma: float,
    fitted: NDArray[np.float64],
    propensity: ArrayLike | None,
) -> tuple[float, NDArray[np.float64]]:
    """The upper MSM bound on the mean with a prediction ``fitted`` taken out of the tails and the
    weight box Tan's where a propensity is given, and the per-unit term whose mean it is (at the
    optimum's threshold, so the threshold's own error moves it at second order only)."""
    residuals = outcomes - fitted
    low, high = _weight_box(gamma, propensity, outcomes.size)
    value, q = _box_worst_case(residuals, low, high)
    term = fitted + q + low * (residuals - q) + (high - low) * np.maximum(residuals - q, 0.0)
    if propensity is None:
        # the box's closed form, with its fractional tail, as the pooled reading has it
        value = msm_worst_case_mean(residuals, gamma)
    return float(np.mean(fitted)) + value, term


def msm_worst_case_mean(
    outcomes: NDArray[np.float64],
    gamma: float,
    *,
    covariates: ArrayLike | None = None,
    propensity: ArrayLike | None = None,
    covariate_form: Literal["residualised", "quantile"] = "residualised",
) -> float:
    """Sharp MSM worst-case (upper) mean of ``outcomes`` over the ``[1/Gamma, Gamma]`` weight box.

    The confounding-robust *pessimistic* value a controller should plan against when the treated
    outcome sample may be confounded up to sensitivity ``Gamma``. Equals ``mean + inflation`` with
    the CVaR tails of :func:`confounding_robust_inflation`; reduces to the sample mean at
    ``Gamma=1``.

    The pooled sample's tails are sharp for a weight with ``E[w] = 1``; the MSM's weight has
    ``E[w | x] = 1`` for each covariate value, and its sharp bound reads the tails of ``Y | x``
    (Dorn and Guo, JASA 2023). ``covariates``, one row per outcome, take a prediction ``m(x)`` out
    of the tails: ``mean(Y) + inflation(Y - m(X))``, which stays valid for any fixed ``m`` since
    ``E[w m(X)] = E[m(X)]``, and is sharp where the residual's law does not move with ``x``. The
    prediction is least squares on ``(1, covariates)``, cross-fitted over 5 interleaved folds: one
    fitted on its own rows reads the residual's tails narrower than they are. With ``R^2`` the
    covariates' share of the outcome's variance, a Gaussian location model's bound narrows by
    ``sqrt(1 - R^2)``.

    ``propensity`` reads ``Gamma`` on Tan's (2006) scale for a binary lever, a bound on the odds of
    the arm, as :func:`benchmark_gamma` measures it: the weight ``e(x) / e(x, U)`` lies in
    ``[e + (1 - e) / Gamma, e + (1 - e) Gamma]``, ``e`` the probability of the arm the outcomes
    were observed under, one number or one per outcome. The bound is then the largest mean of
    ``w (Y - m(X))`` over those boxes unit by unit with ``mean(w) = 1``, a fractional knapsack; at
    one ``e`` its tail is still ``1 / (Gamma + 1)`` and its inflation ``(1 - e)`` times the box's
    (``validation/msm_level_bound.mac``). Without it the box ``[1/Gamma, Gamma]`` is that of a
    continuous dose, and on a binary lever's odds it overstates the inflation by ``1 / (1 - e)``.

    ``covariate_form="quantile"`` takes the conditional quantile of ``Y | x`` out of the tails in
    place of a mean, Dorn and Guo's quantile balancing. For any ``q(x)`` and a weight in the box
    ``[lo, hi]`` with ``E[w | x] = 1``, ``E[w Y] <= E[psi]``, ``psi = q + lo (Y - q) + (hi - lo)
    (Y - q)_+``, with equality at the quantile at level ``Gamma / (Gamma + 1)``, for the box and
    for Tan's alike. ``mean(psi) - mean(Y)`` is the pinball loss at that level weighted by ``hi -
    lo``, so ``q``, linear in ``(1, covariates)``, is a weighted quantile regression (Koenker and
    Bassett 1978), a linear program solved by HiGHS on the 5 folds each outcome is not in. The
    bound is ``psi``'s mean on the held outcomes and never the program's optimum: ``psi`` bounds
    the mean for any ``q``, so the solver's tolerance costs sharpness and not validity. It is
    sharp per ``x`` where that quantile is linear in the covariates and valid otherwise, and it
    reads a spread of ``Y | x`` that moves with ``x``, which the residualised form pools: at
    ``Gamma = 2`` the residualised inflation is 1.064 times the per-``x`` one on two equal cells
    of sd 0.3 and 3 and 1.25 on two-point cells, and on ``Y = 2X + (1 + 2X) eps``, ``X ~ U(0,
    1)``, its bound is 2.0998 where the per-``x`` one is 2.0908
    (``validation/msm_quantile_balancing.mac``). It costs 5 linear programs of ``n`` units each,
    one a fold, at each ``Gamma``, none at ``Gamma = 1``, where it is the mean. Its limits: a
    quantile that is not linear in the columns passed leaves it valid but wider than the per-``x``
    bound, and the columns must carry the basis expansion, as for the residualised form; each fold
    fits ``p + 1`` coefficients out of sample, which widens it as ``p`` grows; where the
    spread does not move with ``x`` it buys nothing over the residualised form, whose threshold
    is read in sample where its own is cross-fitted; and its growth with ``Gamma`` is checked, not
    proved. ``psi`` grows with ``Gamma`` at a fixed quantile, but the quantile is refitted at each
    ``Gamma`` and its sampling error moves the bound both ways: on 20 samples of 60 rows with two
    covariates and a heavy-tailed spread that moves with one, the bound fell between neighbouring
    values of ``Gamma`` 0.025 apart in 3 of them, by up to 0.038, and on 10 samples of 400 rows
    in none. :func:`confounding_robust_radius` reads its running maximum over ``Gamma``.

    ``outcomes`` are one per unit, of shape ``(n,)`` or the column ``(n, 1)``.

    Args:
        covariate_form: what ``covariates`` take out of the tails. ``"residualised"``, the
            default, a least-squares prediction of the mean; ``"quantile"``, *experimental*, a
            linear conditional quantile at level ``Gamma / (Gamma + 1)``, which needs
            ``covariates`` and reads ``propensity`` as the default does.

    Raises:
        ValueError: when ``outcomes`` have another shape, none, or one not finite, ``Gamma`` is
            below 1 or not finite, ``covariates`` do not have one row a outcome or are not
            finite, there are too few outcomes to cross-fit their coefficients,
            ``propensity`` is not one number or one per outcome in ``(0, 1)``, or
            ``covariate_form`` names neither form or is ``"quantile"`` without ``covariates``.
        RuntimeError: when HiGHS leaves a quantile regression unsolved.
    """
    # a nan Gamma reached the tail's length as nan, and an infinite one an empty tail
    if not math.isfinite(gamma):
        raise ValueError(f"MSM sensitivity Gamma must be finite, got {gamma}")
    # below 1 the weight box [1/Gamma, Gamma] is empty, and the sample mean came back as its bound
    if gamma < 1.0:
        raise ValueError(f"MSM sensitivity Gamma must be >= 1, got {gamma}")
    y = _outcome_vector(outcomes)
    design = _quantile_design(y, covariate_form, covariates)
    if design is not None:
        return _quantile_level_bound(y, gamma, design, propensity)[0]
    if covariates is not None or propensity is not None:
        fitted = np.zeros_like(y) if covariates is None else _cross_fitted(y, covariates)
        return _level_bound(y, gamma, fitted, propensity)[0]
    mu = float(np.mean(y))
    if gamma == 1.0:
        return mu
    tau = 1.0 / (gamma + 1.0)
    cvar_upper = _top_tail_mean(y, tau)  # mean of the worst (largest) tau-tail
    cvar_lower = (mu - tau * cvar_upper) / (1.0 - tau)  # complementary bottom (1-tau) mean
    return mu + confounding_robust_inflation(cvar_upper, cvar_lower, gamma)


def confounding_robust_radius(
    nominal_radius: float,
    outcomes: NDArray[np.float64],
    gamma: float,
    *,
    covariates: ArrayLike | None = None,
    propensity: ArrayLike | None = None,
    covariate_form: Literal["residualised", "quantile"] = "residualised",
) -> float:
    """Inflate a pessimism radius by the MSM confounding gap: ``rho0 + (worst_case - mean)``.

    The returned radius is never below ``nominal_radius`` (pessimism only grows under assumed
    confounding) and is monotone in ``Gamma``: the worst case is a maximum over the weight box
    ``[1/Gamma, Gamma]``, which holds the unit weight and grows with ``Gamma``. Rocq
    ``robust_radius_ge_nominal`` / ``robust_radius_monotone`` prove both for the closed form at a
    fixed tail gap; here the tail, and so the gap, moves with ``Gamma``, which those lemmas do not
    cover. Feeds :func:`chc.support.pessimistic_control` as a widened uncertainty budget.
    ``outcomes``, ``covariates`` and ``propensity`` are :func:`msm_worst_case_mean`'s, refused as
    it refuses them.

    Under ``covariate_form="quantile"`` the worst case refits its quantile at each ``Gamma``, and
    the refit can make it fall as ``Gamma`` grows (:func:`msm_worst_case_mean`), so the radius
    reads its running maximum over ``Gamma' <= Gamma``. The quantile is cross-fitted at each
    ``Gamma_k = 2^(k/4)``, ``k >= 1``, up to the first at or above ``Gamma``, and each fit's
    ``psi`` is read at ``min(Gamma_k, Gamma)``. ``psi`` bounds the worst case at its own
    ``Gamma' <= Gamma`` for any quantile, and the worst case grows with ``Gamma``, so each term is
    a valid bound below the one at ``Gamma``; at a fixed quantile ``psi`` grows with ``Gamma``,
    so the maximum grows with ``Gamma`` without exception. At each ``Gamma_k`` it is the largest
    of :func:`msm_worst_case_mean`'s bounds at ``Gamma_1, ..., Gamma_k``, never below the one at
    ``Gamma_k``. Between them, the top term reads the quantile fitted at the ``Gamma_k`` above
    ``Gamma``, which costs sharpness at second order in the level and not validity: on 10
    samples of 2000 rows of ``Y = 2X + (1 + 2X) eps``, ``X ~ U(0, 1)``, the radius's inflation
    read 0.13 %, 0.26 % and 0.01 % above the pointwise bound's at ``Gamma`` 2.2, 2.5 and 2.8, on
    average. On few rows two cross-fitted reads of one bound differ by more than that, and either
    can be the larger: on :func:`msm_worst_case_mean`'s 20 samples of 60 rows it read below the
    pointwise bound at 759 of 1620 values of ``Gamma``, by up to 0.12. It costs 5 linear programs
    a ``Gamma_k``, 35 at ``Gamma = 3``.

    Args:
        covariate_form: :func:`msm_worst_case_mean`'s, ``"residualised"`` by default.
            ``"quantile"``, *experimental*, takes a linear conditional quantile of the outcome out
            of the tails, at 5 linear programs, one a fold; it needs ``covariates``.
    """
    outcomes = _outcome_vector(outcomes)
    mu = float(np.mean(outcomes))
    design = _quantile_design(outcomes, covariate_form, covariates)
    if design is not None and math.isfinite(gamma) and gamma > 1.0:
        return nominal_radius + (_quantile_running_max(outcomes, gamma, design, propensity) - mu)
    worst = msm_worst_case_mean(
        outcomes,
        gamma,
        covariates=covariates,
        propensity=propensity,
        covariate_form=covariate_form,
    )
    return nominal_radius + (worst - mu)


@dataclass(frozen=True)
class ConfoundingRobustCertificate:
    """Evidence the closed-form MSM worst-case equals the brute-force sharp bound and behaves."""

    closed_form: float  # mean + (Gamma-1)/(Gamma+1)*(CVaR_up - CVaR_lo)
    brute_force: float  # max over integer weight assignments in the [1/Gamma, Gamma] box
    at_gamma_one: float  # worst-case at Gamma=1 (must equal the sample mean)
    sample_mean: float
    monotone: bool  # worst-case nondecreasing over a Gamma grid
    ok: bool


def confounding_robust_certificate(
    seed: int = 0, n: int = 8, gamma: float = 3.0
) -> ConfoundingRobustCertificate:
    """Confirm the CVaR closed form matches the sharp LP worst-case on a mean-preserving grid.

    Chooses ``(n, Gamma)`` so ``tau*n = n/(Gamma+1)`` is an integer, making the sharp box-LP
    optimum a pure top-``tau*n`` assignment (weight ``Gamma`` on the largest points, ``1/Gamma`` on
    the rest) that a brute-force sort computes exactly -- a real check, no LP solver needed.
    """
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n).astype(np.float64)
    mu = float(np.mean(y))
    closed = msm_worst_case_mean(y, gamma)

    tau = 1.0 / (gamma + 1.0)
    k = round(tau * n)  # integer by construction
    ys = np.sort(y)[::-1]  # descending
    brute = float((gamma * np.sum(ys[:k]) + (1.0 / gamma) * np.sum(ys[k:])) / n)

    grid = [1.0, 1.5, 2.0, 3.0, 5.0]
    vals = [msm_worst_case_mean(y, g) for g in grid]
    monotone = all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))

    at_one = msm_worst_case_mean(y, 1.0)
    ok = (
        abs(closed - brute) < 1e-12
        and abs(at_one - mu) < 1e-12
        and monotone
        and closed >= mu - 1e-12  # never optimistic
    )
    return ConfoundingRobustCertificate(
        closed_form=closed,
        brute_force=brute,
        at_gamma_one=at_one,
        sample_mean=mu,
        monotone=monotone,
        ok=ok,
    )


def confounding_robust_closed_loop_bound(
    state_lip: float,
    control_lip: float,
    policy_lip: float,
    base_error: float,
    control_magnitude: float,
    cvar_gap: float,
    gamma: float,
    dt: float,
    horizon: int,
) -> float:
    """Closed-loop rollout radius with the per-step budget inflated by MSM confounding.

    Composes the MSM confounding radius with the closed-loop replan tube: the growth rate is
    ``L_x + L_u*L_pi`` (re-planning feeds state error through an ``L_pi``-Lipschitz policy). The MSM
    half-width ``Delta_B = confounding_robust_inflation(cvar_gap, 0, gamma)`` is an *effect* (``B``)
    error; the per-step *state-transition* error it induces is ``||Delta_B * u_k|| <=
    control_magnitude*Delta_B``, so the budget is ``eps_k = base_error + control_magnitude*Delta_B``
    (the action multiplier makes the units match -- effect error times control is a state error).
    ``gamma=1`` recovers the plain closed-loop tube. Rocq ``closed_loop_confounding_monotone``: the
    tube is monotone in the confounding at every horizon. Like :func:`closed_loop_rollout_bound`, it
    bounds Euler rollouts only, not a plan's RK4 one.
    """
    inflated = base_error + control_magnitude * confounding_robust_inflation(cvar_gap, 0.0, gamma)
    return closed_loop_rollout_bound(state_lip, control_lip, policy_lip, inflated, dt, horizon)


@dataclass(frozen=True)
class ConfoundingRobustClosedLoopCertificate:
    """Evidence confounding widens the closed-loop tube and shortens the certified-safe horizon."""

    nominal_radius: float  # Gamma=1: the plain closed-loop tube (no confounding)
    robust_radius: float  # Gamma>1: a wider tube
    nominal_safe_step: int  # certified-safe horizon with no confounding
    robust_safe_step: int  # <= nominal: confounding erodes the safe horizon
    radius_monotone: bool  # tube nondecreasing over a Gamma grid
    horizon_monotone: bool  # safe horizon nonincreasing over a Gamma grid
    ok: bool


def confounding_robust_closed_loop_certificate(
    gamma: float = 3.0, horizon: int = 25, dt: float = 0.05
) -> ConfoundingRobustClosedLoopCertificate:
    """Show the MSM-inflated closed-loop tube widens and its safe horizon shrinks with Gamma.

    A re-planning controller (``L_pi``-Lipschitz policy) on an ``L_x``/``L_u`` plant, a nominal
    margin to a constraint ``g <= 0``: as the assumed MSM sensitivity ``Gamma`` grows the
    confounding-inflated tube eats the margin sooner, so the safe planning horizon contracts.
    """
    state_lip, control_lip, policy_lip = 1.0, 0.5, 1.5  # L_cl = 1.0 + 0.5*1.5 = 1.75
    base_error, cvar_gap, control_magnitude = 0.05, 0.4, 0.8  # ||u_k||: effect error -> state error
    nominal_g, lipschitz_g = -0.6, 1.0  # margin 0.6 to the constraint g <= 0
    l_cl = state_lip + control_lip * policy_lip

    def tube_and_safe(g: float) -> tuple[float, int]:
        inflated = base_error + control_magnitude * confounding_robust_inflation(cvar_gap, 0.0, g)
        tube = time_varying_rollout_bound([l_cl] * horizon, [inflated] * horizon, dt)
        margins = constraint_margin(nominal_g * jnp.ones(horizon + 1), lipschitz_g, tube)
        return float(tube[-1]), _last_safe_step(margins)

    nominal_radius, nominal_safe = tube_and_safe(1.0)
    robust_radius, robust_safe = tube_and_safe(gamma)
    grid = [1.0, 1.5, 2.0, 3.0, 5.0]
    radii, safes = zip(*(tube_and_safe(g) for g in grid), strict=True)
    radius_monotone = all(radii[i] <= radii[i + 1] + 1e-9 for i in range(len(radii) - 1))
    horizon_monotone = all(safes[i] >= safes[i + 1] for i in range(len(safes) - 1))
    return ConfoundingRobustClosedLoopCertificate(
        nominal_radius=nominal_radius,
        robust_radius=robust_radius,
        nominal_safe_step=nominal_safe,
        robust_safe_step=robust_safe,
        radius_monotone=radius_monotone,
        horizon_monotone=horizon_monotone,
        ok=(
            robust_radius >= nominal_radius - 1e-9
            and robust_safe <= nominal_safe
            and radius_monotone
            and horizon_monotone
        ),
    )


class _ControlChannelOffset(eqx.Module):
    """``f(t, x, u) + M u`` -- the support model's admissible field error, made concrete.

    ``||M u|| <= ||M||_2 ||u||``, so a spectral-norm ball of radius ``r`` around zero is exactly the
    set the per-step bound allows. Distinct from :class:`_PerturbedField`, whose offset is constant
    in ``u`` and therefore models a *drift*, not a mis-identified effect.
    """

    field: Dynamics
    offset: Array  # (n, m)

    def __call__(self, t: float | Array, x: Array, u: Array) -> Array:
        return self.field(t, x, u) + self.offset @ u


def _project_spectral(matrix: Array, radius: float) -> Array:
    """Nearest point of ``{M : ||M||_2 <= radius}`` -- singular values clipped, vectors kept."""
    u, s, vt = jnp.linalg.svd(matrix, full_matrices=False)
    return (u * jnp.clip(s, 0.0, radius)) @ vt


@dataclass(frozen=True)
class ConfoundingBoundCurve:
    """Predicted vs adversarially realised cost gap, radius by radius. ``ok`` iff none exceeded."""

    radii: tuple[float, ...]
    predicted: tuple[float, ...]
    realised: tuple[float, ...]
    ratio: tuple[float, ...]  # realised / predicted; > 1 is the bound failing
    first_order_ratio: tuple[float, ...]  # the same against the first-order term alone
    worst_ratio: float
    ok: bool


def confounding_cost_bound_certificate(
    radii: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
    horizon: int = 20,
    dt: float = 0.05,
    restarts: int = 6,
    ascent_steps: int = 250,
    seed: int = 0,
) -> ConfoundingBoundCurve:
    """Try to break :meth:`ConfoundingRobustPenalty.certified`, and report where it bends.

    A two-lever damped oscillator, planned to optimality, then *attacked*: the adversary picks the
    control-channel error ``M`` with ``||M||_2 <= radius`` that moves the objective most, by
    projected gradient ascent from several starts on both signs of ``Delta J``. Random sampling was
    the first version and it is not good enough -- in four parameters it underestimates the worst
    case by enough to hide a violated bound.

    Two ratios are reported because they answer different questions. ``ratio`` is the certificate:
    realised over the full second-order weight, and ``ok`` demands every entry stay at or below one.
    ``first_order_ratio`` is the diagnostic that motivated the second-order term: it exceeds one at
    every radius, which is why ``||lambda||`` alone was a calibrated *estimate*, not a bound.
    """
    system = LinearDynamics(a_matrix=jnp.array([[0.0, 1.0], [-1.0, -0.2]]), b_matrix=jnp.eye(2))
    cost = QuadraticCost(
        Q=jnp.eye(2), R=0.05 * jnp.eye(2), Qf=5.0 * jnp.eye(2), x_target=jnp.zeros(2)
    )
    x0 = jnp.array([1.0, -0.5])

    from chc.adjoint import perturbation_cost_weights
    from chc.control import projected_gradient_solve
    from chc.cost import total_cost

    us = projected_gradient_solve(
        system, x0, jnp.zeros((horizon, 2)), dt, cost, -3.0, 3.0, steps=30_000
    ).actions
    base = total_cost(system, x0, us, dt, cost)
    # radius 0 zeroes the tube, so the weights collapse to exactly the first-order term.
    first_order = perturbation_cost_weights(system, x0, us, dt, cost, 0.0)

    def gap(offset: Array) -> Array:
        return (
            total_cost(_ControlChannelOffset(field=system, offset=offset), x0, us, dt, cost) - base
        )

    @eqx.filter_jit
    def attack(start: Array, radius: float, sign: float) -> Array:
        step = radius / 5.0

        def ascend(offset: Array, _: None) -> tuple[Array, None]:
            grad = jax.grad(lambda m: sign * gap(m))(offset)
            scale = jnp.maximum(jnp.linalg.norm(grad), 1e-12)
            return _project_spectral(offset + step * grad / scale, radius), None

        final, _ = jax.lax.scan(ascend, _project_spectral(start, radius), None, length=ascent_steps)
        return jnp.abs(gap(final))

    key = jax.random.key(seed)
    starts = jax.random.normal(key, (restarts, 2, 2))
    predicted, realised, first_ratio = [], [], []
    for radius in radii:
        weights = perturbation_cost_weights(system, x0, us, dt, cost, radius)
        per_step = radius * jnp.linalg.norm(us, axis=1)
        predicted.append(float(jnp.sum(weights * per_step)))
        worst = max(float(attack(start, radius, sign)) for start in starts for sign in (1.0, -1.0))
        realised.append(worst)
        first_ratio.append(worst / float(jnp.sum(first_order * per_step)))
    ratio = tuple(r / p for r, p in zip(realised, predicted, strict=True))
    return ConfoundingBoundCurve(
        radii=tuple(radii),
        predicted=tuple(predicted),
        realised=tuple(realised),
        ratio=ratio,
        first_order_ratio=tuple(first_ratio),
        worst_ratio=max(ratio),
        ok=max(ratio) <= 1.0,
    )


# --- Gamma is unfalsifiable only if nobody benchmarks it ---


def _logistic_fit(
    design: NDArray[np.float64],
    treated: NDArray[np.float64],
    ridge: float = 1e-6,
    steps: int = 60,
    tol: float = 1e-10,
) -> NDArray[np.float64]:
    """Ridge-penalised logistic regression by IRLS -- the propensity model benchmarking needs.

    Newton on the penalised log-likelihood; the ridge is on the slopes only, so an intercept-only
    model is unpenalised and the fit stays invariant to shifting the outcome's base rate. Each
    slope's ridge is scaled by its column's variance, so the fit reads the same in any units and
    from any origin of the covariates: added as a constant, it outweighed a covariate logged in
    millionths of its units and set its slope near zero. Each Newton step solves for the slopes
    about the columns' means under that step's weights and recovers the intercept from them: in
    the Hessian of the raw columns a column's spread drowns in the rounding of its offset, and one
    constant but for 1e-11 of its size left it singular. A column whose spread is rounding
    (:mod:`chc._units`) is zeroed about its mean, so its slope is exactly zero, and its ridge scale
    is 1. ``design``'s first column is the intercept's.
    Converges in a handful of steps on the well-separated designs a benchmark sweeps, and the
    iteration is stopped on the coefficient step rather than the likelihood, which is what a caller
    comparing two *nested* fits needs: the difference of two half-converged logits is not an odds
    ratio.
    """
    columns = design[:, 1:]
    measured = _units.centred_np(columns)
    penalty = ridge * measured.scales
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(steps):
        probability = 1.0 / (1.0 + np.exp(-design @ coefficients))
        weights = np.clip(probability * (1.0 - probability), 1e-12, None)
        residual = treated - probability
        mean = weights @ columns / np.sum(weights)
        centred = np.where(measured.rounding, 0.0, columns - mean)
        hessian = centred.T @ (centred * weights[:, None]) + np.diag(penalty)
        slopes = np.linalg.solve(hessian, centred.T @ residual - penalty * coefficients[1:])
        step = np.concatenate([[np.sum(residual) / np.sum(weights) - mean @ slopes], slopes])
        coefficients = coefficients + step
        if float(np.max(np.abs(step))) < tol:
            break
    return coefficients


@dataclass(frozen=True)
class GammaBenchmark:
    """``Gamma`` expressed in units of the confounding the OBSERVED covariates actually carry."""

    names: tuple[str, ...]
    implied_gamma: tuple[float, ...]  # the odds-ratio range each covariate alone induces
    quantile: float  # of the per-unit logit gap; 1.0 is the MSM's own sup and is n-dependent
    strongest: str
    strongest_gamma: float
    assumed_gamma: float
    multiples_of_strongest: float  # log(assumed)/log(strongest): odds ratios compose, so log scale


def benchmark_gamma(
    treated: NDArray[np.float64],
    covariates: NDArray[np.float64],
    assumed_gamma: float,
    names: Sequence[str] | None = None,
    quantile: float = 0.95,
    ridge: float = 1e-6,
) -> GammaBenchmark:
    """Price an assumed MSM ``Gamma`` against the observed covariates, in MSM units.

    ``Gamma`` is the analyst's input. It is unfalsifiable; it is not *uncalibrated*.
    The MSM bounds the assignment odds ratio between the true propensity and the modelled one
    uniformly over units, and dropping an observed covariate produces exactly such a pair -- so

        ``Gamma_j = exp( quantile_i | logit e(x_i) - logit e_{-j}(x_i) | )``

    is the sensitivity a confounder as strong as covariate ``j`` would generate, measured rather
    than assumed.

    **``quantile = 1.0`` is the MSM's own quantity and it is not the default, because it grows
    with the sample.** The model bounds the odds ratio *uniformly* over units, so the sup is the
    faithful statistic -- but under an unbounded covariate the sup is an extreme order statistic.
    Measured on a standard-normal design, the sup runs ``309 -> 382 -> 397 -> 734`` as ``n`` goes
    ``500 -> 4000 -> 32000 -> 128000``, while the 95th percentile sits at ``22, 24, 19, 19`` and
    the median at ``2.7, 3.0, 2.7, 2.8``. A benchmark that quadruples because more data arrived is
    not a benchmark, so the default reports a quantile and says which one; pass ``quantile=1.0``
    when the uniform bound is the point and the covariates are bounded.

    ``multiples_of_strongest`` then reads ``Gamma`` as "an unobserved confounder ``k`` times as
    strong as the strongest thing we did observe", on the log scale odds ratios compose in. A
    ``k`` far below 1 is an assumption nobody should be impressed by; a ``k`` far above 1 is one
    the analyst has to defend.

    SCOPE. Per-covariate and one-at-a-time: this is the *marginal* strength of each covariate, not a
    policy-level aggregation over a set of them, and the two differ whenever covariates are
    correlated. Dropping a covariate from the propensity is a benchmark, not a claim that the
    unobserved confounder resembles it. The propensity is logistic-linear in the columns as passed;
    a benchmark is only as good as that model, which is why the covariates should already carry the
    basis expansion the analyst believes.

    ``ridge`` penalises each slope of the propensity in units of its column's variance, so an
    implied ``Gamma`` reads the same in any units and from any origin of the covariates.
    """
    if not assumed_gamma >= 1.0:
        raise ValueError(f"MSM sensitivity Gamma must be >= 1, got {assumed_gamma}")
    if not 0.0 < quantile <= 1.0:
        raise ValueError(f"quantile must lie in (0, 1]; got {quantile}")
    x = np.asarray(_real_numbers(covariates, "covariates"), dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"covariates must be 2-D (n, p); got shape {x.shape}")
    if x.shape[1] == 0:
        raise ValueError("benchmarking needs at least one observed covariate")
    t = np.asarray(_real_numbers(treated, "treated"), dtype=np.float64).ravel()
    # one nan read every covariate's implied Gamma as 1, no confounding at all
    if not (np.isfinite(x).all() and np.isfinite(t).all()):
        raise ValueError("the treatment and the covariates must be finite")
    labels = tuple(names) if names is not None else tuple(f"x{j}" for j in range(x.shape[1]))
    if len(labels) != x.shape[1]:
        raise ValueError(f"got {len(labels)} names for {x.shape[1]} covariates")

    design = np.column_stack([np.ones(x.shape[0]), x])
    full_logit = design @ _logistic_fit(design, t, ridge)
    # The gap compares two INDEPENDENT fits, so dropping a column that carries no signal leaves a
    # residue at rounding scale rather than exactly zero. That residue must be snapped away here
    # and not at the division below: exp() turns 1e-16 into 1 + 1e-16, log() turns it back, and the
    # ratio then reports a confounding strength of 1e16 with a straight face. The floor is the
    # backward-stability scale of the matvec that produced the logits, sqrt(n) * eps * |logit|.
    noise = (
        float(np.sqrt(design.shape[0]))
        * float(np.finfo(np.float64).eps)
        * max(1.0, float(np.max(np.abs(full_logit))))
    )
    implied = []
    for j in range(x.shape[1]):
        reduced = np.delete(design, j + 1, axis=1)
        gap = np.abs(full_logit - reduced @ _logistic_fit(reduced, t, ridge))
        spread = float(np.quantile(gap, quantile))
        implied.append(float(np.exp(spread)) if spread > noise else 1.0)

    best = int(np.argmax(implied))
    strongest = implied[best]
    return GammaBenchmark(
        names=labels,
        implied_gamma=tuple(implied),
        quantile=quantile,
        strongest=labels[best],
        strongest_gamma=strongest,
        assumed_gamma=assumed_gamma,
        # log(1) = 0 would divide: a covariate that moves the odds not at all sets no scale, and
        # saying so beats reporting a finite multiple of nothing.
        multiples_of_strongest=(
            float("inf") if strongest <= 1.0 else float(np.log(assumed_gamma) / np.log(strongest))
        ),
    )


def negative_control_gamma(  # noqa: C901, PLR0912
    outcomes: NDArray[np.float64],
    tol: float = 1e-9,
    gamma_max: float = 1e6,
    *,
    level: float | None = None,
    covariates: ArrayLike | None = None,
    propensity: ArrayLike | None = None,
    covariate_form: Literal["residualised", "quantile"] = "residualised",
) -> float:
    """Smallest ``Gamma`` whose MSM interval covers zero on a KNOWN-NULL outcome.

    The other half of calibration, and the half that can refute. On an outcome whose true effect is
    zero, any nonzero mean is confounding, so the smallest ``Gamma`` whose interval over the
    population covers zero is a **lower bound on the confounding actually present**. That transfers
    to the outcome of interest only when the control is U-comparable, confounded by the same
    unobserved causes (Lipsitch, Tchetgen Tchetgen and Cohen 2010). A control confounded by more
    than the outcome overstates the outcome's ``Gamma``, and one confounded by less understates it
    (Baitairian et al., arXiv 2510.16560).

    Without ``level`` this returns that ``Gamma`` read off the sample: a **point estimate** of it,
    not a refutation. The sample's mean is never exactly zero, so it reads above 1 on every sample
    of an unconfounded null, 1000 of 1000 at each size from 30 to 1600, and it holds the
    population's ``Gamma`` on about half of the samples of a confounded one. Monotonicity of the
    MSM inflation in ``Gamma`` makes the search a bisection, exact to ``tol``.

    With ``level`` it returns a one-sided lower confidence bound on it, and the bound is what
    refutes: assuming less confounding than it is refuted by the data at ``level``. It is the
    smallest ``Gamma`` at which the binding endpoint, widened by ``z`` of its standard errors,
    reaches zero, ``z`` Student's ``t`` quantile of ``n - 1`` degrees of freedom at
    ``(1 + level) / 2``: half the miss goes to each endpoint, since which one binds is read off the
    sample's sign, and at ``Gamma = 1`` the bound leaves 1 exactly where the two-sided ``t`` test of
    a zero mean rejects. The endpoint is the mean of
    ``y / Gamma + (1 - 1/Gamma) (q + (Gamma + 1) (y - q)_+)`` at the sample's upper
    ``1/(Gamma + 1)`` quantile ``q`` (Rockafellar and Uryasev 2000), so its standard error is that
    term's over ``sqrt(n)``, the quantile's own error dropping out at first order. The same
    bisection searches the widened endpoint. On 1000 samples a cell at ``level = 0.95``, of normal
    noise and of exponential noise skewed either way, the bound read above 1 on 4.8 % to 6.2 % of
    an unconfounded null at sizes 100 to 1600, and held the population's ``Gamma`` on at least
    94.6 % under planted biases of 0.2 and 0.5 standard deviations. The level is asymptotic: at
    ``n = 30`` under the exponential's skew the null read above 1 on 8.1 % and 8.5 %, and a bias's
    ``Gamma`` held on 91.1 % at worst. Under Student-``t`` noise of 2 degrees of freedom, which has
    no variance, the null read above 1 on 3.0 % to 4.9 %, and a bias's ``Gamma`` held on 93.5 % to
    96.0 %.

    Returns ``inf`` when no ``Gamma`` up to ``gamma_max`` reconciles the null -- the endpoint
    saturates at the extreme order statistic as ``Gamma -> inf``, so a sample whose values all share
    the mean's sign cannot be pulled across zero by a bounded density ratio at all, and the negative
    control has refuted the model class instead of calibrating it (at ``level``, where given).

    The interval is NOT symmetric about the mean, and which endpoint has to travel depends on the
    sign of the estimate: a positive estimate is reconciled by the *lower* endpoint reaching zero, a
    negative one by the upper. Reflecting the sample by ``-sign(mean)`` maps both onto the single
    upper-endpoint routine :func:`msm_worst_case_mean` computes, which is why the sharp CVaR tails
    are used in the direction that actually binds rather than the convenient one.

    ``covariates`` and ``propensity`` are :func:`msm_worst_case_mean`'s. Without ``covariates`` the
    reading falls as they explain more of the control outcome, at the same confounding: a null of
    mean 0.2 and residual spread 1 reads 1.285, 1.194, 1.119 and 1.058 at ``R^2`` 0, 0.5, 0.8 and
    0.95 (``validation/msm_level_bound.mac``), a property of the covariates and not of the
    confounding; with them it reads 1.285 at each. At ``level`` the endpoint's standard error is
    that of each unit's prediction plus its residual's term, and leaves out the prediction's own
    error, which enters at first order only where the residual's law moves with the covariates.
    ``outcomes`` are :func:`msm_worst_case_mean`'s, refused as it refuses them.

    ``covariate_form="quantile"`` reads the endpoint with :func:`msm_worst_case_mean`'s quantile
    form, refitting the quantile at each ``Gamma`` the bisection visits: 5 linear programs a
    ``Gamma``, about ``5 log2(gamma_max / tol)`` in all, 250 at the defaults. At ``level`` the
    endpoint's standard error is its ``psi``'s over ``sqrt(n)``: the quantile's own error moves
    the endpoint at second order (Dorn, Guo and Kallus, JASA 2025). ``psi`` grows with ``Gamma``
    at a fixed quantile, but the quantile is refitted at each, so the endpoint need not be
    monotone; the bisection then returns one ``Gamma`` at which it crosses zero.

    Args:
        covariate_form: :func:`msm_worst_case_mean`'s, ``"residualised"`` by default.
            ``"quantile"``, *experimental*, needs ``covariates`` and costs 5 linear programs at
            each ``Gamma`` the search visits.
    """
    # a nan returned gamma_max, as if it were the confounding measured
    y = _outcome_vector(outcomes)
    if not (tol > 0.0 and 1.0 <= gamma_max < math.inf):
        raise ValueError(
            f"tol must be positive and gamma_max at least 1 and finite, got {tol} and {gamma_max}"
        )
    if level is not None and not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    if level is not None and y.size < 2:
        raise ValueError("a confidence bound needs at least two outcomes to read a spread from")
    design = _quantile_design(y, covariate_form, covariates)
    mu = float(np.mean(y))
    if mu == 0.0:
        return 1.0
    reflected = -np.sign(mu) * y  # mean is now -|mu| < 0; the binding endpoint is the upper one
    if covariates is not None or propensity is not None:
        z = 0.0 if level is None else float(student_t.ppf(0.5 + 0.5 * level, y.size - 1))
        if design is not None:

            def bound(gamma: float) -> tuple[float, NDArray[np.float64]]:
                return _quantile_level_bound(reflected, gamma, design, propensity)
        else:
            fitted = (
                np.zeros_like(y) if covariates is None else _cross_fitted(reflected, covariates)
            )

            def bound(gamma: float) -> tuple[float, NDArray[np.float64]]:
                return _level_bound(reflected, gamma, fitted, propensity)

        def endpoint(gamma: float) -> float:
            value, term = bound(gamma)
            if level is None:
                return value
            return value + z * float(np.std(term, ddof=1) / math.sqrt(y.size))

        if level is not None and endpoint(1.0) >= 0.0:
            return 1.0
    elif level is None:
        if float(np.max(reflected)) < 0.0:
            return float("inf")

        def endpoint(gamma: float) -> float:
            return msm_worst_case_mean(reflected, gamma)
    else:
        z = float(student_t.ppf(0.5 + 0.5 * level, y.size - 1))

        def endpoint(gamma: float) -> float:
            return msm_worst_case_mean(reflected, gamma) + z * _msm_endpoint_se(reflected, gamma)

        if endpoint(1.0) >= 0.0:
            return 1.0
    low, high = 1.0, gamma_max
    if endpoint(gamma_max) < 0.0:
        return float("inf")
    while high - low > tol * max(1.0, low):
        mid = 0.5 * (low + high)
        if endpoint(mid) >= 0.0:
            high = mid
        else:
            low = mid
    return high


def _msm_endpoint_se(outcomes: NDArray[np.float64], gamma: float) -> float:
    """Standard error of :func:`msm_worst_case_mean`: its influence term's spread over ``sqrt(n)``.

    The endpoint is the mean of ``y / Gamma + (1 - 1/Gamma) (q + (y - q)_+ / tau)``, ``tau = 1 /
    (Gamma + 1)``, at the point ``q`` that weighs the top ``tau`` of the sample, the one
    :func:`_top_tail_mean` reads fractionally: that ``q`` minimises the mean over ``q``
    (Rockafellar and Uryasev 2000), so its own error moves the endpoint at second order only."""
    y = _outcome_vector(outcomes)
    tau = 1.0 / (gamma + 1.0)
    q = float(np.sort(y)[::-1][min(int(tau * y.size), y.size - 1)])
    term = y / gamma + (1.0 - 1.0 / gamma) * (q + np.maximum(y - q, 0.0) / tau)
    return float(np.std(term, ddof=1) / math.sqrt(y.size))


@dataclass(frozen=True)
class GammaBenchmarkCertificate:
    """Falsifiable gates for :func:`benchmark_gamma` and :func:`negative_control_gamma`."""

    strengths: tuple[float, ...]
    implied_by_strength: tuple[float, ...]
    monotone_in_strength: bool
    null_covariate_gamma: float
    ranks_with_truth: bool
    sizes: tuple[int, ...]
    sup_by_size: tuple[float, ...]
    quantile_by_size: tuple[float, ...]
    null_by_size: tuple[float, ...]
    null_floor_scaled: float  # median of log(null_gamma)*sqrt(n): bounded iff the floor is root-n
    sup_growth: float  # max/min of the sup over the sample sizes swept
    quantile_growth: float  # the same ratio for the reported quantile
    quantile_is_stabler: bool
    biases: tuple[float, ...]
    calibrated_gamma: tuple[float, ...]
    endpoint_residual: float  # |binding endpoint| at the calibrated Gamma, worst over the sweep
    calibration_monotone: bool
    unreconcilable_is_infinite: bool
    ok: bool


def gamma_benchmark_certificate(
    strengths: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    sizes: Sequence[int] = (500, 4000, 32000),
    biases: Sequence[float] = (0.1, 0.2, 0.4),
    quantile: float = 0.95,
    samples: int = 4000,
    seed: int = 0,
) -> GammaBenchmarkCertificate:
    """Check that the benchmark measures confounding strength and that the calibration binds.

    Five gates, each able to fail:

    1. **Monotone in strength.** A covariate whose logit coefficient grows induces a larger implied
       ``Gamma``. A benchmark that does not order confounders by strength orders nothing.
    2. **The null covariate's score is a root-``n`` noise floor.** Dropping a coefficient that is
       truly zero must not manufacture sensitivity beyond sampling noise -- and "beyond sampling
       noise" is a rate, not a constant, so the gate is that ``log(Gamma_null) * sqrt(n)`` stays
       bounded as ``n`` grows rather than that a single draw sits below a fixed number. Measured on
       six seeds per size, that product runs ``2.1, 4.0, 5.0, 4.4`` at ``n = 1000 .. 64000`` while
       ``Gamma_null`` itself falls ``1.069 -> 1.017``; a single draw of ``1.27`` at ``n = 4000`` is
       inside that distribution, which is exactly why one draw cannot be the gate.
    3. **Ranking.** On one design carrying strong / weak / null covariates, the implied ``Gamma``
       ranks them in that order.
    4. **The reported quantile is stabler in ``n`` than the sup.** This is the measurement the
       default rests on, so it is run rather than remembered: the sup is an extreme order statistic
       under an unbounded covariate and grows with the sample; the quantile should not.
    5. **The negative control lands on the endpoint, and grows with the planted bias.** At the
       returned ``Gamma`` the binding interval endpoint sits at zero to solver tolerance, and a
       larger planted bias needs a larger ``Gamma`` -- plus ``inf`` when the sample cannot be
       reconciled at all.
    """
    rng = np.random.default_rng(seed)

    def draw(n: int, beta: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x = rng.standard_normal((n, beta.shape[0]))
        p = 1.0 / (1.0 + np.exp(-(x @ beta)))
        return (rng.uniform(size=n) < p).astype(np.float64), x

    implied_by_strength = []
    for strength in strengths:
        treated, x = draw(samples, np.array([float(strength), 0.0]))
        implied_by_strength.append(
            benchmark_gamma(treated, x, 2.0, quantile=quantile).implied_gamma[0]
        )
    monotone = bool(np.all(np.diff(implied_by_strength) > 0.0))

    treated, x = draw(samples, np.array([1.5, 0.4, 0.0]))
    ranked = benchmark_gamma(treated, x, 2.0, names=("strong", "weak", "null"), quantile=quantile)
    null_gamma = ranked.implied_gamma[2]
    ranks = bool(
        ranked.implied_gamma[0] > ranked.implied_gamma[1] > ranked.implied_gamma[2]
        and ranked.strongest == "strong"
    )

    sup_by_size, quantile_by_size, null_by_size = [], [], []
    for n in sizes:
        treated, x = draw(int(n), np.array([1.5, 0.4, 0.0]))
        sup_by_size.append(benchmark_gamma(treated, x, 2.0, quantile=1.0).strongest_gamma)
        at_quantile = benchmark_gamma(treated, x, 2.0, quantile=quantile)
        quantile_by_size.append(at_quantile.strongest_gamma)
        null_by_size.append(at_quantile.implied_gamma[2])
    null_floor_scaled = float(
        np.median([np.log(g) * np.sqrt(n) for g, n in zip(null_by_size, sizes, strict=True)])
    )
    sup_growth = float(max(sup_by_size) / min(sup_by_size))
    quantile_growth = float(max(quantile_by_size) / min(quantile_by_size))

    calibrated, residuals = [], []
    for bias in biases:
        null_outcome = rng.standard_normal(samples) + float(bias)
        gamma = negative_control_gamma(null_outcome)
        calibrated.append(gamma)
        # positive mean: the LOWER endpoint is the one that has to reach zero
        residuals.append(abs(-msm_worst_case_mean(-null_outcome, gamma)))
    calibration_monotone = bool(np.all(np.diff(calibrated) > 0.0))
    unreconcilable = negative_control_gamma(np.abs(rng.standard_normal(samples)) + 1.0)

    ok = bool(
        monotone
        and ranks
        and null_floor_scaled < 12.0
        and quantile_growth < sup_growth
        and calibration_monotone
        and max(residuals) < 1e-6
        and np.isinf(unreconcilable)
    )
    return GammaBenchmarkCertificate(
        strengths=tuple(float(s) for s in strengths),
        implied_by_strength=tuple(implied_by_strength),
        monotone_in_strength=monotone,
        null_covariate_gamma=float(null_gamma),
        ranks_with_truth=ranks,
        sizes=tuple(int(n) for n in sizes),
        sup_by_size=tuple(sup_by_size),
        quantile_by_size=tuple(quantile_by_size),
        null_by_size=tuple(null_by_size),
        null_floor_scaled=null_floor_scaled,
        sup_growth=sup_growth,
        quantile_growth=quantile_growth,
        quantile_is_stabler=bool(quantile_growth < sup_growth),
        biases=tuple(float(b) for b in biases),
        calibrated_gamma=tuple(calibrated),
        endpoint_residual=float(max(residuals)),
        calibration_monotone=calibration_monotone,
        unreconcilable_is_infinite=bool(np.isinf(unreconcilable)),
        ok=ok,
    )
