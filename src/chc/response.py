"""A channel's response to its spend: how its return rises with what is spent, how long the spend
carries over, and what the return is per unit spent.

Every family is a standard shape ``g`` of spend in units of its own scale ``K``,
``h(spend) = g(spend / K)``, with ``K`` in currency and every other parameter dimensionless. A
change of currency therefore moves ``K`` and nothing else, and every number read off a curve -- a
value, a slope per unit of spend, an inflection or a tangency in spend -- moves with it exactly.

**Bounded families** (:class:`Saturation`) start at ``h(0) = 0``, increase and rise to a ceiling of
1; a channel's coefficient carries the size of the return, the curve only its shape.

* Concave from zero spend: :class:`MichaelisMenten`, :class:`Exponential` (Mitscherlich's law, the
  monomolecular curve), :class:`Tanh`, :class:`Arctan`, :class:`Algebraic` and :class:`HalfNormal`.
* A shape parameter, S-shaped over part of its range: :class:`Hill` (the log-logistic),
  :class:`Weibull`, :class:`Logistic` and :class:`Gompertz`, both normalised to 0 at 0,
  :class:`Richards`, :class:`ChapmanRichards`, :class:`GammaCDF`, :class:`LogNormalCDF`,
  :class:`BurrXII`, and :class:`BetaCDF` and :class:`Kumaraswamy`, which reach the ceiling at ``K``.

**Unbounded baselines** (:class:`Response`): :class:`Logarithmic` and :class:`Power`, the constant
elasticity. **Not monotone, apart:** :class:`Ricker`, the inverted U of ad fatigue; nothing below
about envelopes applies to it.

A floor is not a shape. At zero spend a floor is the plant's base, so Janoschek's curve is
:class:`Weibull` with a floor, and ADBUDG (Little 1970) and Morgan--Mercer--Flodin are
:class:`Hill` with one.

**Why the envelope.** On an S-shaped curve ``h'(0) = 0`` wherever the curve starts convex, so zero
spend on a channel is a stationary point, and a planner started at zero can stop there and report
convergence. The concave envelope (:class:`Envelope`) is the tangent from the origin up to the
spend ``A`` where it touches the curve, ``h(A) = A h'(A)``, and the curve beyond it. Planned
against, it has no such trap, its plan is a warm start for the true curve, and its value bounds the
true optimum, so the gap between the two certifies the plan. :func:`relax` swaps every such curve in
a model for its envelope, and :func:`chc.plan.causal_plan` plans the relaxed model first whenever it
is given no warm start. The inflection and the tangency are in closed form where one exists and
found as a root otherwise (``validation/response_curves.mac``).

**Carryover** (:class:`Adstock`). A period's adstock is the spend of the ``length`` periods up to
it, weighted by lag, ``a_t = sum_{l < L} w_l s_{t - l}``, with nothing spent before the series:
:class:`GeometricAdstock`, :class:`DelayedAdstock`, whose carryover peaks after the spend, and
:class:`WeibullAdstock`. The length is the kernel's own, never a share of the series, so logging
another period moves no earlier value; ``normalized`` has no default, since packages differ on it
and every coefficient fitted through the kernel moves with it. :class:`Channel` is a channel's
return, ``coefficient * curve(kernel(spend))``, adstock first.

**The return**, in the outcome's units unless ``revenue_per_kpi`` turns a KPI into revenue:
:func:`contribution`, the channel's return in a window's periods; and per currency unit spent,
:func:`roi`, the incremental return on a window's spend, carryover included;
:func:`marginal_roi`, the return on one more unit spread over the window; and
:func:`steady_state_marginal_roi`, the slope of a period's return once the adstock of a constant
spend has settled. A coefficient is none of them: through a long geometric kernel of
retention ``r`` a unit of spend on a linear channel returns ``1 / (1 - r)`` times what it returns
in its own period, and on a saturating curve the return per unit moves with the spend.

**PyMC-Marketing, mapped** (``scripts/pymc_marketing_reference.py`` runs its transforms beside
these). ``geometric_adstock`` and ``delayed_adstock`` with ``l_max`` are :class:`GeometricAdstock`
and :class:`DelayedAdstock` with ``length = l_max``; the CDF ``weibull_adstock`` with ``l_max``
carries one weight more, :class:`WeibullAdstock` with ``length = l_max + 1`` and its ``lam`` as
``scale``. ``LogisticSaturation``, ``(1 - e^{-lam x}) / (1 + e^{-lam x})``, is
``tanh(lam x / 2)``: concave from zero, so :class:`Tanh` with ``K = 2 / lam``, not
:class:`Logistic`. ``tanh_saturation`` with ``b`` and ``c`` is ``b`` times :class:`Tanh` with
``K = b c``, ``michaelis_menten`` with ``alpha`` and ``lam`` is ``alpha`` times
:class:`MichaelisMenten` with ``K = lam``, ``hill_function`` is :class:`Hill`,
``hill_saturation_sigmoid`` is a multiple of :class:`Logistic`, and ``root_saturation`` is
:class:`Power`. Neither PyMC-Marketing nor Meridian is a dependency: each would bring a
probabilistic-programming stack for a few closed forms, and neither has the envelope.

HONEST SCOPE:

* :meth:`Saturation.inflection`, :meth:`Saturation.tangency` and :class:`Envelope` read concrete
  parameters: a fitted curve, not one inside a trace. Every curve itself traces, differentiates and
  compiles, and its parameters are leaves a fit can move. So does every kernel.
* :class:`BetaCDF` has no derivative in its shapes ``a`` and ``b``, since JAX's ``betainc`` has
  none; asking for one raises. :class:`Kumaraswamy` is its closed-form counterpart.
* Spend is nonnegative. Below zero a family's value is not defined, and a curve, a pure function
  that traces, does not check: an adstock kernel, a :class:`Channel` through it, and the readings
  of the return refuse a negative spend. A bare curve called below zero returns ``nan`` from
  :class:`BetaCDF` and :class:`GammaCDF` and 0 from :class:`LogNormalCDF`. The families that raise
  spend to a shape (:class:`Hill`, :class:`Weibull`, :class:`BurrXII`, :class:`Kumaraswamy`,
  :class:`ChapmanRichards`) return ``nan`` at a shape that is not whole and a positive number at
  an even one, the sign lost (``Hill(1, 2)(-1)`` is 0.5), Kumaraswamy's ``nan`` past ``-K``.
  :class:`MichaelisMenten`, and Hill and BurrXII at an odd shape, fall to ``-inf`` at ``-K`` and
  return a positive number past it (BurrXII ``nan``). Every other family, and every other shape,
  returns a negative number, which far enough below zero can overflow to ``-inf`` or ``nan``
  (:class:`Exponential`, :class:`Weibull`, :class:`Gompertz`).
* A curve that rises from zero spend like ``z^m`` has its slopes of order above ``m`` infinite
  there unless ``m`` is whole: the slope itself below shape 1 (:class:`Hill`, :class:`Weibull`,
  :class:`ChapmanRichards`, :class:`BurrXII`, :class:`Kumaraswamy`, :class:`GammaCDF`,
  :class:`BetaCDF`, and :class:`Power`), the curvature below shape 2. Each is read a machine epsilon
  of the scale off zero instead: finite, so a zero weight on it, as in a period no spend reaches, is
  nothing rather than ``nan``, and the slope still steeper there than anywhere past it. A number
  read through one, such as a decision weight in a parameter that turns that spend on, is large
  and finite, not infinite. Every slope finite at zero spend is the curve's own.
* In single precision the numeric tangencies are good to single precision.
* The readings of the return take concrete numbers: they report on a fitted channel, not on one
  inside a trace. :func:`roi` and :func:`marginal_roi` count a :class:`Channel`'s whole tail,
  the series extended with periods of no spend; ``tail=False`` cuts the carryover at the series'
  end. To count spend after the series too, extend it with that spend.
* Meridian's forms are not mapped yet, nor run beside these.
"""

from __future__ import annotations

import abc
import functools
import math
import numbers
from collections.abc import Callable
from typing import ClassVar, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.custom_derivatives import SymbolicZero
from jax.scipy.special import betainc, betaln, erf, gammainc, gammaln, ndtr, xlog1py, xlogy
from jax.typing import ArrayLike
from scipy.optimize import brentq

from chc.frames import _real_numbers

__all__ = [
    "Adstock",
    "Algebraic",
    "Arctan",
    "BetaCDF",
    "BurrXII",
    "Channel",
    "ChapmanRichards",
    "DelayedAdstock",
    "Envelope",
    "Exponential",
    "GammaCDF",
    "GeometricAdstock",
    "Gompertz",
    "HalfNormal",
    "Hill",
    "Kumaraswamy",
    "LogNormalCDF",
    "Logarithmic",
    "Logistic",
    "MichaelisMenten",
    "Power",
    "Response",
    "Richards",
    "Ricker",
    "Saturation",
    "Tanh",
    "Weibull",
    "WeibullAdstock",
    "contribution",
    "marginal_roi",
    "relax",
    "roi",
    "steady_state_marginal_roi",
]

Model = TypeVar("Model")


def _real(value: ArrayLike) -> Array:
    return jnp.asarray(value, dtype=float)


def _require(
    name: str, value: Array, low: float, high: float = math.inf, *, low_included: bool = False
) -> None:
    """Refuse a parameter outside ``(low, high]``, or ``[low, high]`` when ``low_included``."""
    if jnp.ndim(value) != 0:
        raise ValueError(
            f"{name} has shape {jnp.shape(value)}; each parameter is one number, so several "
            "channels take several curves and kernels"
        )
    if isinstance(value, Tracer):
        return  # a fit's own parameterisation keeps a traced value in range
    number = float(value)
    above = number >= low if low_included else number > low
    if not (above and number <= high and math.isfinite(number)):
        interval = f"{'[' if low_included else '('}{low}, {high}{']' if high < math.inf else ')'}"
        raise ValueError(f"{name}={number} is outside {interval}")


def _lambert_root(rate: float) -> float:
    """The positive root of ``e^u - 1 = rate * u``, for ``rate > 1``.

    With ``t = u + 1/rate`` the equation is ``t e^{-t} = e^{-1/rate} / rate``, so the root is the
    gap between Lambert W's two real branches there. Near ``rate = 1`` both round to -1 and the gap
    to nothing, so it is found instead where ``(e^u - 1 - u) / u``, which rises from 0 and is summed
    term by term below 1, meets ``rate - 1``: the root is ``2 (rate - 1)`` to first order.
    """
    excess = rate - 1.0

    def gap(u: float) -> float:
        if u >= 1.0:
            return (math.expm1(u) - u) / u - excess
        term, total, n = 0.5 * u, 0.0, 2
        while total + term != total:
            total += term
            n += 1
            term *= u / n
        return total - excess

    # (e^u - 1 - u) / u >= u / 2, and e^u = 1 + rate u <= (1 + rate) u <= (1 + rate) e^{u/2} past 1
    high = min(2.0 * excess, 2.0 * math.log1p(rate))
    return brentq(gap, 0.0, high, xtol=1e-15 * high, rtol=4 * math.ulp(1.0))


def _first_turned(gap: Callable[[float], float], low: float, high: float) -> float:
    """The least double in ``(low, high]`` where a rising ``gap`` is positive, given
    ``gap(low) < 0 < gap(high)``.

    A root search stops within its tolerance, four ulps at the least, and a curve that bends into
    its ceiling within a few ulps of it turns its slope by more than a tolerance an ulp: 2.6e-4 for
    a Kumaraswamy at ``a = 1000``. So the root is bracketed again around the search's answer,
    doubling the step from one ulp, and halved down to adjacent doubles.
    """
    guess = brentq(gap, low, high, xtol=1e-15 * low)
    step = math.ulp(guess)
    if gap(guess) > 0.0:
        high = guess
        while (below := high - step) > low and gap(below) > 0.0:
            high, step = below, 2.0 * step
        low = max(low, below)
    else:
        low = guess
        while (above := low + step) < high and gap(above) <= 0.0:
            low, step = above, 2.0 * step
        high = min(high, above)
    while (middle := low + 0.5 * (high - low)) not in (low, high):
        if gap(middle) > 0.0:
            high = middle
        else:
            low = middle
    return high


def _off_zero(base: Array, exponent: Array) -> Array:
    """``base``, but a machine epsilon where it is 0 and the power of it is not above 0, and, where
    the power is below 0, no nearer zero than the base at which it reaches ``eps * max``."""
    info = jnp.finfo(jnp.result_type(base, exponent))
    below = exponent < 0.0
    # eps * max leaves the slope room to multiply the power by its exponent and the tangents
    floor = jnp.where(below, (info.eps * info.max) ** (1.0 / jnp.where(below, exponent, -1.0)), 0.0)
    return jnp.where((base == 0.0) & (exponent <= 0.0), info.eps, jnp.maximum(base, floor))


@jax.custom_jvp
def _power(base: Array, exponent: Array) -> Array:
    """``base ** exponent`` for ``base >= 0``, with every slope of it finite at and near zero.

    A power below 1 rises from zero with an infinite slope, and the chain rule multiplies that by
    whatever zero meets it into ``nan``: a period no spend reaches, the slope of ``spend / K`` in
    ``K`` at zero spend. Each slope is a power one lower, so a power not above 0 at a zero base,
    which only a slope meets, is read a machine epsilon off zero, where it is finite. A positive
    power is exact at zero, and so is every slope that is finite there.

    Near zero a power below 0 passes the largest double before the base reaches it: the curvature
    of a Hill of slope 0.49 at ``z = 1e-215``, where a fast kernel's tail leaves a plan's spend, is
    ``z^-1.51``, about ``1e325``. The tangents that meet it there are small enough that the product
    is finite, but ``inf`` times them is not, and a zero tangent makes it ``nan``. Such a power is
    read at the base where it is ``eps * max``; a power at or above 0, the curve's own value, stays
    exact.
    """
    return _off_zero(base, exponent) ** exponent


@_power.defjvp
def _power_jvp(primals: tuple[Array, Array], tangents: tuple[Array, Array]):
    base, exponent = primals
    base_dot, exponent_dot = tangents
    value = _power(base, exponent)
    at = _off_zero(base, exponent)
    # the slope in the exponent is the value times log(base), so 0 where the value is
    log = jnp.log(jnp.where(at > 0.0, at, 1.0))
    return value, exponent * _power(base, exponent - 1.0) * base_dot + value * log * exponent_dot


@jax.custom_jvp
def _expm1(x: Array) -> Array:
    """``expm1``, whose slope is ``exp(x)`` computed as such.

    jax's own rule reads it as ``expm1(x) + 1``, which cancels as ``expm1(x)`` nears -1: off by
    1.7e-4 at ``x = -30`` and 6 % at -35, and 0 from ``-54 log 2 = -37.43``, where ``expm1`` rounds
    to -1. That is the tail of every curve written as ``-expm1(-u)``, where it moved a
    Kumaraswamy's tangency at ``a = 1000``. jax takes ``exp(x)`` only for an expm1 asked for
    ``AccuracyMode.HIGHEST``, which also lets the compiler pick another implementation of the value.
    """
    return jnp.expm1(x)


@_expm1.defjvp
def _expm1_jvp(primals: tuple[Array], tangents: tuple[Array]):
    (x,), (x_dot,) = primals, tangents
    return jnp.expm1(x), jnp.exp(x) * x_dot


def _density(power: Array, rest: Callable[[Array], Array], z: Array) -> Array:
    """``z^power exp(rest(z))``: through logarithms away from zero, so that neither factor
    overflows, and through :func:`_power` at zero, so that its slopes there are finite. At zero a
    power above 1 makes the density and its slope 0 whatever ``exp(rest)`` is, and that can pass a
    double, as the beta's ``1/B(a, b)`` does at ``a = b = 1000``, so it is not taken there."""
    zero = z == 0.0
    at, away = jnp.where(zero, z, 0.0), jnp.where(zero, 0.5, z)
    scale = jnp.exp(jnp.where(power > 1.0, 0.0, rest(at)))
    return jnp.where(zero, _power(at, power) * scale, jnp.exp(xlogy(power, away) + rest(away)))


@jax.custom_jvp
def _gamma_cdf(shape: Array, z: Array) -> Array:
    return gammainc(shape, z)


@functools.partial(_gamma_cdf.defjvp, symbolic_zeros=True)
def _gamma_cdf_jvp(primals: tuple[Array, Array], tangents: tuple[Array, Array]):
    # JAX's own slope in z is exp((a - 1) log z - z - lgamma(a)), which is 0 * -inf = nan at zero
    # spend for a = 1, where the curve is the exponential and its slope 1
    shape, z = primals
    shape_dot, z_dot = tangents
    value = _gamma_cdf(shape, z)
    slope = jnp.zeros_like(value)
    if not isinstance(shape_dot, SymbolicZero):
        slope = slope + jax.jvp(lambda a: gammainc(a, z), (shape,), (shape_dot,))[1]
    if not isinstance(z_dot, SymbolicZero):
        slope = slope + _density(shape - 1.0, lambda at: -at - gammaln(shape), z) * z_dot
    return value, slope


@jax.custom_jvp
def _beta_cdf(a: Array, b: Array, z: Array) -> Array:
    return betainc(a, b, z)


@functools.partial(_beta_cdf.defjvp, symbolic_zeros=True)
def _beta_cdf_jvp(primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]):
    # the slope in z as for the gamma CDF; JAX has none in a and b, and a zero would be a wrong one
    a, b, z = primals
    a_dot, b_dot, z_dot = tangents
    if not (isinstance(a_dot, SymbolicZero) and isinstance(b_dot, SymbolicZero)):
        raise ValueError(
            "BetaCDF has no derivative in its shapes a and b (JAX's betainc has none); fit them "
            "without one, or use Kumaraswamy, its closed-form counterpart"
        )
    value = _beta_cdf(a, b, z)
    if isinstance(z_dot, SymbolicZero):
        return value, jnp.zeros_like(value)
    density = _density(a - 1.0, lambda at: xlog1py(b - 1.0, -at) - betaln(a, b), z)
    return value, density * z_dot


class Response(eqx.Module):
    """A response curve: the return on a channel as a function of its spend, zero at zero spend.

    ``h(spend) = standard(spend / scale)``, with ``scale`` in currency.
    """

    scale: eqx.AbstractVar[Array]

    @abc.abstractmethod
    def standard(self, z: Array) -> Array:
        """The curve with spend in units of ``scale``."""

    def __call__(self, spend: ArrayLike) -> Array:
        return self.standard(jnp.asarray(spend, dtype=float) / self.scale)

    def __check_init__(self) -> None:
        _require("scale", self.scale, 0.0)


class Saturation(Response):
    """A bounded response: zero at zero spend, increasing, and rising to a ceiling of 1."""

    _support: ClassVar[float] = math.inf  # where the curve reaches its ceiling, in scales

    @abc.abstractmethod
    def _standard_inflection(self) -> float:
        """Where the curve turns from convex to concave, in scales; 0 if it is concave from 0."""

    def _standard_tangency(self) -> float:
        """Where the tangent from the origin touches the curve, ``g(z) = z g'(z)``, in scales.

        ``(g - z g')' = -z g''``, so ``g - z g'`` falls from 0 while the curve is convex and rises
        once it is concave: the touching point is its one root past the inflection. A curve convex
        up to the end of its support has no root: the chord from the origin meets its ceiling at
        the corner there, between the curve's slope on the left and the ceiling's 0 on the right.
        """
        start = self._standard_inflection()
        if start == 0.0:
            return 0.0
        slope = jax.grad(self.standard)

        def gap(z: float) -> float:
            at = _real(z)
            return float(self.standard(at) - at * slope(at))

        if gap(start) >= 0.0:
            # the convex stretch is within rounding of none, or the curve is convex up to the
            # corner at the end of its support, where the gap reads the ceiling's
            return start
        end = start
        for _ in range(64):
            end = min(2.0 * end, self._support)
            if end == self._support:
                break
            if gap(end) > 0.0:
                return _first_turned(gap, start, end)
        else:
            raise RuntimeError(f"{self!r}: no tangency within {end} scales")
        # Past its support a curve is flat at 1, where the gap jumps to 1, so a bracket that ends
        # there holds the jump, and a root search stops at it, short of a root inside or of the
        # corner. Walk towards the end instead, halving the distance, for a point inside where the
        # gap has turned. A curve that turns closer to the corner than a double resolves has none,
        # and the corner is its tangency.
        for halving in range(1, 64):
            inside = end - (end - start) * 2.0**-halving
            if inside >= end:
                break
            if gap(inside) > 0.0:
                return _first_turned(gap, start, inside)
        return end  # the gap turns only at the corner where the curve meets its ceiling

    def inflection(self) -> float:
        """Where the curve turns from convex to concave, in spend; 0 if it is concave from zero.

        Below it ``h'' > 0``, so a plan's first-order conditions do not certify it there.
        """
        return float(self.scale) * self._standard_inflection()

    def tangency(self) -> float:
        """The spend where the tangent from the origin touches the curve; 0 if it is concave.

        For a curve convex up to the end of its support, that end, where the chord from the origin
        meets the ceiling at a corner: the beta and Kumaraswamy CDFs at ``b = 1``.
        """
        return float(self.scale) * self._standard_tangency()

    def nonconvexity(self) -> float:
        """The most the envelope rises above the curve, ``max (envelope - curve)``; 0 if concave.

        A number of the shape alone, on the curve's scale of a ceiling of 1, so a change of
        currency leaves it. A plan made on envelopes loses at most a channel's coefficient times
        this where it leaves the channel inside its chord (:mod:`chc.allocation`). Hill's at slope
        2, 3 and 5 is 0.0674, 0.1547 and 0.2920; it rises to 1, a step's, as the slope grows, and
        falls as ``0.1619 (n - 1)^2`` as the slope ``n`` falls to 1, where the curve turns concave
        (``validation/envelope_nonconvexity.mac``).
        """
        touch = self._standard_tangency()
        if touch == 0.0:
            return 0.0
        chord = float(self.standard(_real(touch))) / touch
        slope = jax.grad(self.standard)

        def rise(z: float) -> float:
            return float(slope(_real(z))) - chord

        # the excess chord z - g rises while g' < chord and falls from where g' = chord, below the
        # inflection, to the tangency, where g' = chord again: the first crossing is its peak. A
        # curve convex up to the end of its support bends into its ceiling there, at a corner whose
        # slope is the ceiling's 0, so the bracket ends just inside, on the curve's own slope
        bend = min(self._standard_inflection(), math.nextafter(self._support, 0.0))
        if rise(0.0) >= 0.0 or rise(bend) <= 0.0:
            return 0.0  # the convex stretch is within rounding of none
        peak = brentq(rise, 0.0, bend, xtol=1e-15 * bend)
        # the excess is 0 at the origin, so its most is never below 0; at the peak it is the
        # difference of two values equal to rounding where the convex stretch is that short, and
        # it can round below 0 there
        return max(chord * peak - float(self.standard(_real(peak))), 0.0)


class Envelope(Saturation):
    """The concave envelope of a saturation curve: the least concave curve on or above it.

    Linear from the origin to the tangency ``A``, where ``h(A) = A h'(A)``, and the curve beyond
    it; the curve itself when it is concave. Planned against, it bounds the return any plan on the
    curve can reach, and its plan is the warm start that keeps a planner off zero spend.
    """

    curve: Saturation
    # the tangency, in scales: a leaf, so that envelopes of different curves of one family share a
    # tree structure, and one compiled program serves every draw of a posterior
    touch: Array

    def __init__(self, curve: Saturation) -> None:
        self.curve = curve
        self.touch = _real(curve._standard_tangency())

    # equinox declares a module's fields writable to a type checker, as it passes no frozen_default,
    # but freezes them after __init__; a property is how it documents implementing an AbstractVar
    @property
    def scale(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.curve.scale

    def standard(self, z: Array) -> Array:
        # the touching point is held fixed: there g = z g', so its own derivative drops out of the
        # chord's, and a slope in the curve's parameters is exact. A concave curve touches at 0
        # and its chord is never read; 1 stands in for it so that the division is defined
        bent = self.touch > 0.0
        at = jnp.where(bent, self.touch, 1.0)
        chord = self.curve.standard(at) / at
        return jnp.where(bent & (z < self.touch), chord * z, self.curve.standard(z))

    def _standard_inflection(self) -> float:
        return 0.0


def relax(model: Model) -> Model:
    """``model`` with every saturation curve in it that starts convex replaced by its envelope.

    ``model`` is any pytree holding curves: a plant, a tuple of curves, one curve. A curve concave
    from zero is left as it is, and when no curve starts convex the answer is ``model`` itself, so
    ``relax(model) is model`` says there is nothing to relax. :func:`chc.plan.causal_plan` reads it
    that way, and starts its descent from the relaxed problem's plan.
    """
    relaxed = False

    def swap(node: object) -> object:
        nonlocal relaxed
        if isinstance(node, Saturation):
            envelope = Envelope(node)
            if envelope.touch > 0.0:
                relaxed = True
                return envelope
        return node

    answer = jax.tree_util.tree_map(swap, model, is_leaf=lambda node: isinstance(node, Saturation))
    return answer if relaxed else model


def _touches(curve: Saturation, start: ArrayLike) -> Array:
    """Where the chord from each point ``(z0, g(z0))`` of ``start``, in scales, touches the curve.

    The tangency from the origin (:meth:`Saturation._standard_tangency`) from any start: the gap
    ``g(z) - g(z0) - (z - z0) g'(z)`` has slope ``-(z - z0) g''(z)``, so it falls from 0 while the
    curve is convex and rises once it is concave, and the touching point is its one root past the
    inflection. The chord to it and the curve beyond are the concave envelope of the curve from
    ``z0`` on. A start from the inflection on is its own touch, and so is every start on a curve
    concave from zero.

    Every start is bisected at once, to the least double where the gap is positive, as
    :func:`_first_turned` closes on it. A bisection reads only the gap's sign, so the jump a curve
    with an end to its support makes where it meets its ceiling is no trap for it: a gap that turns
    only there touches at that corner.
    """
    inflection = curve._standard_inflection()
    if inflection == 0.0:
        return _real(start)
    touch = _bisected_touches(curve, _real(start), _real(inflection), curve._support)
    if not bool(jnp.all(jnp.isfinite(touch))):
        raise RuntimeError(f"{curve!r}: no tangency within 2^64 times its inflection")
    return touch


@eqx.filter_jit
def _bisected_touches(curve: Saturation, start: Array, inflection: Array, support: float) -> Array:
    slope = jax.vmap(jax.grad(curve.standard))
    below = start < inflection
    base = curve.standard(start)

    def gap(z: Array) -> Array:
        # a start from the inflection on reads as turned everywhere, so both loops settle it at once
        return jnp.where(below, curve.standard(z) - base - (z - start) * slope(z), 1.0)

    bend = jnp.full_like(start, inflection)
    if math.isinf(support):

        def short(state: tuple[Array, Array]) -> Array:
            high, doublings = state
            return jnp.any(gap(high) <= 0.0) & (doublings < 64)

        def widen(state: tuple[Array, Array]) -> tuple[Array, Array]:
            high, doublings = state
            return jnp.where(gap(high) <= 0.0, 2.0 * high, high), doublings + 1

        high, _ = jax.lax.while_loop(short, widen, (2.0 * bend, jnp.asarray(0)))
    else:
        high = jnp.full_like(start, support)  # past its support the curve is flat at 1, and turned
    found = gap(high) > 0.0

    def unsettled(bracket: tuple[Array, Array]) -> Array:
        low, high = bracket
        middle = low + 0.5 * (high - low)
        return jnp.any((middle != low) & (middle != high))

    def halve(bracket: tuple[Array, Array]) -> tuple[Array, Array]:
        low, high = bracket
        middle = low + 0.5 * (high - low)
        above = gap(middle) > 0.0
        return jnp.where(above, low, middle), jnp.where(above, middle, high)

    _, high = jax.lax.while_loop(unsettled, halve, (bend, high))
    # where the convex stretch from the start is within rounding of none, the inflection
    touch = jnp.where(gap(bend) >= 0.0, bend, high)
    return jnp.where(below, jnp.where(found, touch, jnp.nan), start)


class MichaelisMenten(Saturation):
    """``z / (1 + z)``: half the ceiling at ``K``. :class:`Hill` at slope 1."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return z / (1.0 + z)

    def _standard_inflection(self) -> float:
        return 0.0


class Exponential(Saturation):
    """``1 - e^{-z}``: Mitscherlich's law, the monomolecular curve; ``1 - 1/e`` of the ceiling at
    ``K``."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return -_expm1(-z)

    def _standard_inflection(self) -> float:
        return 0.0


class Tanh(Saturation):
    """``tanh(z)``. PyMC-Marketing's ``LogisticSaturation`` with ``lam`` is this with
    ``K = 2 / lam``."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        # XLA's tanh falls by an ulp here and there on its way to 1; this form rises, and is closer
        return -_expm1(-2.0 * z) / (1.0 + jnp.exp(-2.0 * z))

    def _standard_inflection(self) -> float:
        return 0.0


class Arctan(Saturation):
    """``(2/pi) arctan(z)``: half the ceiling at ``K``, and the slowest approach to it here."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return 2.0 / jnp.pi * jnp.arctan(z)

    def _standard_inflection(self) -> float:
        return 0.0


class Algebraic(Saturation):
    """``z / sqrt(1 + z^2)``, which is ``x / sqrt(K^2 + x^2)`` in spend."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return z / jnp.hypot(1.0, z)

    def _standard_inflection(self) -> float:
        return 0.0


class HalfNormal(Saturation):
    """``erf(z)``: the half-normal CDF with standard deviation ``K / sqrt(2)``."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return erf(z)

    def _standard_inflection(self) -> float:
        return 0.0


class Hill(Saturation):
    """``z^n / (1 + z^n)``: half the ceiling at ``K``, the log-logistic CDF (Hill 1910).

    S-shaped for ``slope > 1``, with inflection ``((n - 1)/(n + 1))^{1/n}`` and tangency
    ``(n - 1)^{1/n}``; :class:`MichaelisMenten` at ``slope = 1``. With a floor it is ADBUDG and
    Morgan--Mercer--Flodin.
    """

    scale: Array = eqx.field(converter=_real)
    slope: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("slope", self.slope, 0.0)

    def standard(self, z: Array) -> Array:
        below = z <= 1.0
        # z^n below 1 and z^-n above it, so no power overflows; each branch sees 1 in the other's
        # range, where its slope is finite
        rising = _power(jnp.where(below, z, 1.0), self.slope)
        falling = jnp.where(below, 1.0, z) ** -self.slope
        return jnp.where(below, rising / (1.0 + rising), 1.0 / (1.0 + falling))

    def _standard_inflection(self) -> float:
        n = float(self.slope)
        return ((n - 1.0) / (n + 1.0)) ** (1.0 / n) if n > 1.0 else 0.0

    def _standard_tangency(self) -> float:
        n = float(self.slope)
        return (n - 1.0) ** (1.0 / n) if n > 1.0 else 0.0


class Weibull(Saturation):
    """``1 - exp(-z^k)``: the Weibull CDF, ``1 - 1/e`` of the ceiling at ``K``.

    S-shaped for ``shape > 1``, with inflection ``((k - 1)/k)^{1/k}``; the tangency is ``u^{1/k}``
    at the positive root of ``e^u - 1 = k u``. :class:`Exponential` at ``shape = 1``; with a floor,
    Janoschek's curve (1957).
    """

    scale: Array = eqx.field(converter=_real)
    shape: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("shape", self.shape, 0.0)

    def standard(self, z: Array) -> Array:
        # e^-z^k rounds to 0 once z^k passes 746, so the curve is its ceiling there and its slope
        # 0, which the slope e^-z^k k z^(k - 1) already reads short of it. The power taken further
        # overflows, k z^(k - 1) first, and the chain rule meets it with that 0 into nan
        past = self.shape * jnp.log(z) > math.log(746.0)
        return jnp.where(past, 1.0, -_expm1(-_power(jnp.where(past, 1.0, z), self.shape)))

    def _standard_inflection(self) -> float:
        k = float(self.shape)
        return ((k - 1.0) / k) ** (1.0 / k) if k > 1.0 else 0.0

    def _standard_tangency(self) -> float:
        k = float(self.shape)
        return _lambert_root(k) ** (1.0 / k) if k > 1.0 else 0.0


class Logistic(Saturation):
    """The logistic ``1 / (1 + e^{-s (z - 1)})`` moved and stretched to run from 0 at zero spend to
    1, with its midpoint and inflection at ``K``. Always S-shaped."""

    scale: Array = eqx.field(converter=_real)
    steepness: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("steepness", self.steepness, 0.0)

    def standard(self, z: Array) -> Array:
        s = self.steepness
        return (jax.nn.sigmoid(s * (z - 1.0)) - jax.nn.sigmoid(-s)) / jax.nn.sigmoid(s)

    def _standard_inflection(self) -> float:
        return 1.0


class Gompertz(Saturation):
    """Gompertz's ``exp(-b e^{-z})`` moved and stretched to run from 0 at zero spend to 1.

    ``b`` is the displacement: the inflection is at ``log b``, so the curve is S-shaped for
    ``b > 1`` and concave from zero otherwise.
    """

    scale: Array = eqx.field(converter=_real)
    displacement: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("displacement", self.displacement, 0.0)

    def standard(self, z: Array) -> Array:
        b = self.displacement
        # exp(-b e^-z) - e^-b, written so that neither a small b nor a large z cancels
        return jnp.exp(-b * jnp.exp(-z)) * -_expm1(b * _expm1(-z)) / -_expm1(-b)

    def _standard_inflection(self) -> float:
        return max(math.log(float(self.displacement)), 0.0)


class Richards(Saturation):
    """Richards' generalised logistic ``(1 + nu e^{-s (z - 1)})^{-1/nu}``, normalised to 0 at 0.

    The inflection is at ``K`` for every asymmetry ``nu``. :class:`Logistic` at ``nu = 1``; as
    ``nu -> 0`` it tends to :class:`Gompertz` with ``b = e^s`` and scale ``K / s``.
    """

    scale: Array = eqx.field(converter=_real)
    steepness: Array = eqx.field(converter=_real)
    asymmetry: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("steepness", self.steepness, 0.0)
        _require("asymmetry", self.asymmetry, 0.0)

    def standard(self, z: Array) -> Array:
        s, nu = self.steepness, self.asymmetry
        # log1p(nu e^{-s (z - 1)}) as the softplus of its logarithm, which cannot overflow: at zero
        # spend the product passes a double once s + log nu does 709.8, which reads the floor as 0
        # and the slope there as 0 times inf
        level = jnp.log(nu) + s
        top = jax.nn.softplus(level)
        floor = jnp.exp(-top / nu)
        t = s * z
        # How far the curve's logarithm has risen since zero spend, times nu: softplus(level) less
        # softplus(level - t). Up to t = 1 it is written log1p(sigmoid(level - t) expm1(t)), which
        # is 0 at zero spend and does not cancel near it; the curve less its floor, divided by
        # 1 - floor, carried the floor's rounding, one ulp apart between a scalar and a vector,
        # up 35 times where nu = 177 and s = 0.001. Past t = 1, expm1(t) would overflow, and the
        # difference cancels by no more than its own size.
        near = t <= 1.0
        rise = (
            jnp.where(
                near,
                jnp.log1p(jax.nn.sigmoid(level - t) * _expm1(jnp.where(near, t, 0.0))),
                top - jax.nn.softplus(level - t),
            )
            / nu
        )
        # The curve above its floor: floor * expm1(rise) up to a rise of 1, past it the curve less
        # its floor, which neither cancels by more than a bit nor overflows where the floor
        # underflows.
        low = rise <= 1.0
        above = jnp.where(
            low,
            floor * _expm1(jnp.where(low, rise, 0.0)),
            jnp.exp(-jax.nn.softplus(level - t) / nu) - floor,
        )
        return above / -_expm1(-top / nu)

    def _standard_inflection(self) -> float:
        return 1.0


class ChapmanRichards(Saturation):
    """``(1 - e^{-z})^p``, the Chapman--Richards growth curve.

    S-shaped for ``power > 1``, with inflection ``log p``; the tangency is the positive root of
    ``e^z - 1 = p z``. :class:`Exponential` at ``power = 1``.
    """

    scale: Array = eqx.field(converter=_real)
    power: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("power", self.power, 0.0)

    def standard(self, z: Array) -> Array:
        return _power(-_expm1(-z), self.power)

    def _standard_inflection(self) -> float:
        return max(math.log(float(self.power)), 0.0)

    def _standard_tangency(self) -> float:
        p = float(self.power)
        return _lambert_root(p) if p > 1.0 else 0.0


class GammaCDF(Saturation):
    """The gamma CDF with unit rate, ``P(a, z)``. S-shaped for ``shape > 1``, with inflection at
    the mode ``a - 1``; :class:`Exponential` at ``shape = 1``."""

    scale: Array = eqx.field(converter=_real)
    shape: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("shape", self.shape, 0.0)

    def standard(self, z: Array) -> Array:
        return _gamma_cdf(self.shape, z)

    def _standard_inflection(self) -> float:
        return max(float(self.shape) - 1.0, 0.0)


class LogNormalCDF(Saturation):
    """``Phi(log z / sigma)``: the log-normal CDF with median ``K``. Always S-shaped, with
    inflection at the mode ``e^{-sigma^2}``."""

    scale: Array = eqx.field(converter=_real)
    sigma: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("sigma", self.sigma, 0.0)

    def standard(self, z: Array) -> Array:
        positive = z > 0.0
        # the log at zero spend is -inf; the branch that reads it sees 1 instead
        return jnp.where(positive, ndtr(jnp.log(jnp.where(positive, z, 1.0)) / self.sigma), 0.0)

    def _standard_inflection(self) -> float:
        return math.exp(-(float(self.sigma) ** 2))


class BurrXII(Saturation):
    """``1 - (1 + z^c)^{-k}``, the Burr XII CDF, with ``slope`` ``c`` and ``tail`` ``k``.

    S-shaped for ``slope > 1``, with inflection ``((c - 1)/(c k + 1))^{1/c}``. :class:`Hill` at
    ``tail = 1``; the tail sets how slowly the last of the ceiling arrives, as ``z^{-c k}``.
    """

    scale: Array = eqx.field(converter=_real)
    slope: Array = eqx.field(converter=_real)
    tail: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("slope", self.slope, 0.0)
        _require("tail", self.tail, 0.0)

    def standard(self, z: Array) -> Array:
        below = z <= 1.0
        # log(1 + z^c) as c log z + log(1 + z^-c) above 1, since z^c passes a double early: from
        # z = 2.30 at c = 850, where a tail of 0.001 has the curve at 0.51, not its ceiling. Each
        # branch sees 1 in the other's range, where its slope is finite
        rising = jnp.log1p(_power(jnp.where(below, z, 1.0), self.slope))
        at = jnp.where(below, 1.0, z)
        falling = self.slope * jnp.log(at) + jnp.log1p(at**-self.slope)
        return -_expm1(-self.tail * jnp.where(below, rising, falling))

    def _standard_inflection(self) -> float:
        c, k = float(self.slope), float(self.tail)
        return ((c - 1.0) / (c * k + 1.0)) ** (1.0 / c) if c > 1.0 else 0.0


class BetaCDF(Saturation):
    """The beta CDF ``I_z(a, b)`` on ``[0, K]``, and the ceiling beyond ``K``.

    S-shaped for ``a > 1``, with inflection at the mode ``(a - 1)/(a + b - 2)``; at ``b = 1`` it is
    ``z^a``, convex up to ``K``, where it touches its envelope. ``b >= 1``, since below 1 the curve
    would rise ever faster into its ceiling. No derivative in ``a`` or ``b`` (JAX's ``betainc``
    has none); :class:`Kumaraswamy` has them.
    """

    scale: Array = eqx.field(converter=_real)
    a: Array = eqx.field(converter=_real)
    b: Array = eqx.field(converter=_real)

    _support: ClassVar[float] = 1.0

    def __check_init__(self) -> None:
        _require("a", self.a, 0.0)
        _require("b", self.b, 1.0, low_included=True)

    def standard(self, z: Array) -> Array:
        inside = z < 1.0
        return jnp.where(inside, _beta_cdf(self.a, self.b, jnp.where(inside, z, 0.5)), 1.0)

    def _standard_inflection(self) -> float:
        a, b = float(self.a), float(self.b)
        # a + b - 2 cancels near a = b = 1, and at b = 1 could put the mode past the corner; the
        # two differences are exact there, and their sum is never below the numerator
        return (a - 1.0) / ((a - 1.0) + (b - 1.0)) if a > 1.0 else 0.0


class Kumaraswamy(Saturation):
    """``1 - (1 - z^a)^b`` on ``[0, K]``, and the ceiling beyond ``K``: Kumaraswamy's closed-form
    counterpart of :class:`BetaCDF`.

    S-shaped for ``a > 1``, with inflection ``((a - 1)/(a b - 1))^{1/a}``; ``b >= 1``, as for the
    beta CDF.
    """

    scale: Array = eqx.field(converter=_real)
    a: Array = eqx.field(converter=_real)
    b: Array = eqx.field(converter=_real)

    _support: ClassVar[float] = 1.0

    def __check_init__(self) -> None:
        _require("a", self.a, 0.0)
        _require("b", self.b, 1.0, low_included=True)

    def standard(self, z: Array) -> Array:
        inside = z < 1.0
        at = jnp.where(inside, z, 0.5)
        return jnp.where(inside, -_expm1(self.b * jnp.log1p(-_power(at, self.a))), 1.0)

    def _standard_inflection(self) -> float:
        a, b = float(self.a), float(self.b)
        return ((a - 1.0) / (a * b - 1.0)) ** (1.0 / a) if a > 1.0 else 0.0


class Logarithmic(Response):
    """``log(1 + z)``: concave and unbounded, a baseline."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return jnp.log1p(z)


class Power(Response):
    """``z^rho``, ``0 < rho <= 1``: constant elasticity ``rho``, concave and unbounded.
    PyMC-Marketing's ``RootSaturation``."""

    scale: Array = eqx.field(converter=_real)
    exponent: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("exponent", self.exponent, 0.0, 1.0)

    def standard(self, z: Array) -> Array:
        return _power(z, self.exponent)


class Ricker(Response):
    """``z e^{1 - z}``: rises to its peak of 1 at ``K`` and falls after it, the inverted U of ad
    fatigue. Not monotone, so no envelope, and a plan's concavity arguments do not reach it."""

    scale: Array = eqx.field(converter=_real)

    def standard(self, z: Array) -> Array:
        return z * jnp.exp(1.0 - z)


def _check_spend(series: Array) -> None:
    """Refuse a spend series with a period that is not a finite nonnegative number. A traced series
    is a plan's or a fit's own variable, which its constraints keep in range, and is not read."""
    if isinstance(series, Tracer):
        return
    # read in NumPy: inside a trace, JAX operations on a concrete series are traced too
    flat = np.asarray(series).reshape(-1)
    finite = np.isfinite(flat)
    if not finite.all():
        at = int(np.argmin(finite))
        raise ValueError(
            f"spend is {float(flat[at])} in period {_period(series, at)}; a period's spend is a"
            " finite number, and a period with none is 0"
        )
    if (flat < 0.0).any():
        at = int(np.argmin(flat))
        raise ValueError(
            f"spend is {float(flat[at])} in period {_period(series, at)}; spend is nonnegative"
        )


def _period(series: Array, at: int) -> str:
    if series.ndim == 1:
        return str(at)
    period, column = divmod(at, series.shape[1])
    return f"{period} of column {column}"


def _length(length: int) -> None:
    if not (isinstance(length, int) and length >= 1):
        raise ValueError(f"length={length!r} is not a whole number of periods, at least 1")


class Adstock(eqx.Module):
    """A carryover kernel: ``a_t = sum_{l < L} w_l s_{t - l}``, the spend of the ``length`` periods
    up to a period weighted by lag, with nothing spent before the series.

    A period's adstock reads those ``L`` periods and no others, so appending periods to a series
    moves no earlier value, and ``normalized`` divides by the kernel's own sum, never the series'.
    It has no default: packages differ on it, and every coefficient fitted through the kernel moves
    with it.
    """

    length: eqx.AbstractVar[int]
    normalized: eqx.AbstractVar[bool]

    @abc.abstractmethod
    def _unnormalized(self) -> Array:
        """The ``(length,)`` weights before normalising, lag 0 first."""

    def weights(self) -> Array:
        """The ``(length,)`` weights, lag 0 first."""
        weights = self._unnormalized()
        return weights / jnp.sum(weights) if self.normalized else weights

    def __call__(self, spend: ArrayLike) -> Array:
        """The adstock of a ``(T,)`` spend series, or of each column of a ``(T, C)`` one.

        Raises:
            ValueError: on a series of another shape, with no periods, or with a period whose spend
                is negative or not finite; a traced series is not read.
        """
        series = jnp.asarray(spend, dtype=float)
        if series.ndim not in (1, 2):
            raise ValueError(f"spend has shape {series.shape}; a kernel reads a (T,) or (T, C) one")
        if series.shape[0] == 0:
            raise ValueError("spend has no periods; a kernel reads at least one")
        _check_spend(series)
        weights = self.weights()

        def carry(column: Array) -> Array:
            return jnp.convolve(column, weights)[: column.shape[0]]

        return carry(series) if series.ndim == 1 else jax.vmap(carry, 1, 1)(series)

    def __check_init__(self) -> None:
        _length(self.length)


class GeometricAdstock(Adstock):
    """``w_l = r^l``: each period keeps ``retention`` of the carryover it received."""

    retention: Array = eqx.field(converter=_real)
    length: int = eqx.field(static=True, kw_only=True)
    normalized: bool = eqx.field(static=True, kw_only=True)

    def __check_init__(self) -> None:
        _require("retention", self.retention, 0.0, 1.0, low_included=True)

    def _unnormalized(self) -> Array:
        # a running product, since the slope of r ** 0 at r = 0 is 0 * inf
        return jnp.cumprod(jnp.full(self.length, self.retention).at[0].set(1.0))


class DelayedAdstock(Adstock):
    """``w_l = r^{(l - d)^2}``: the carryover peaks ``delay`` periods after the spend (Jin, Wang,
    Sun, Chan and Koehler 2017)."""

    retention: Array = eqx.field(converter=_real)
    delay: Array = eqx.field(converter=_real)
    length: int = eqx.field(static=True, kw_only=True)
    normalized: bool = eqx.field(static=True, kw_only=True)

    def __check_init__(self) -> None:
        _require("retention", self.retention, 0.0, 1.0)
        _require("delay", self.delay, 0.0, low_included=True)

    def _unnormalized(self) -> Array:
        return self.retention ** ((jnp.arange(self.length, dtype=float) - self.delay) ** 2)


class WeibullAdstock(Adstock):
    """``w_0 = 1`` and ``w_l = prod_{j=1}^{l} (1 - F(j))``, ``F`` the Weibull CDF of ``shape`` and
    ``scale``: the share of the carryover that survives each lag. The scale is in periods, not a
    share of the series."""

    shape: Array = eqx.field(converter=_real)
    scale: Array = eqx.field(converter=_real)
    length: int = eqx.field(static=True, kw_only=True)
    normalized: bool = eqx.field(static=True, kw_only=True)

    def __check_init__(self) -> None:
        _require("shape", self.shape, 0.0)
        _require("scale", self.scale, 0.0)

    def _unnormalized(self) -> Array:
        # 1 - F(j) = exp(-(j / scale)^shape), so the product is the exponential of a running sum
        lags = jnp.arange(1, self.length, dtype=float)
        hazard = jnp.cumsum((lags / self.scale) ** self.shape)
        return jnp.exp(-jnp.concatenate([jnp.zeros(1), hazard]))


class Channel(eqx.Module):
    """A channel's return on its spend, ``coefficient * curve(kernel(spend))``: adstock first.

    ``coefficient`` is in the outcome's units per unit of the curve, so the return is in the
    outcome's units, revenue or a KPI.
    """

    kernel: Adstock
    curve: Response
    coefficient: Array = eqx.field(converter=_real)

    def __check_init__(self) -> None:
        _require("coefficient", self.coefficient, -math.inf)

    def __call__(self, spend: ArrayLike) -> Array:
        return self.coefficient * self.curve(self.kernel(spend))


def _series(spend: ArrayLike) -> Array:
    series = jnp.asarray(_real_numbers(spend, "spend"), dtype=float)
    if series.ndim != 1:
        raise ValueError(f"spend has shape {series.shape}; a return is read one channel at a time")
    _check_spend(series)
    return series


def _read(
    channel: Callable[[Array], Array],
    spend: ArrayLike,
    window: slice,
    tail: bool | int,
    reading: Callable[[Array, Array, float], float],
) -> float:
    """``reading`` of the series, the window's periods and what the window spent, each extended by
    ``tail``'s periods of no spend."""
    series = _series(spend)
    inside = jnp.zeros_like(series).at[window].set(1.0)
    spent = float(jnp.sum(series * inside))
    if not spent > 0.0:
        raise ValueError(f"the window {window} spends {spent}; its return per unit is undefined")
    carried = channel.kernel.length - 1 if isinstance(channel, Channel) else None

    def extended(periods: int) -> float:
        after = jnp.zeros(periods, dtype=series.dtype)
        return reading(jnp.concatenate([series, after]), jnp.concatenate([inside, after]), spent)

    if isinstance(tail, bool | np.bool_):
        if tail and carried is None:
            raise TypeError(
                f"tail=True reads the kernel's length, and the channel is a "
                f"{type(channel).__name__}, not a Channel; pass the periods to extend by, or "
                "tail=False to cut the carryover at the series' end"
            )
        periods = carried if tail and carried is not None else 0
    elif isinstance(tail, numbers.Integral) and tail >= 0:
        periods = int(tail)
    else:
        raise ValueError(f"tail={tail!r} is not True, False or a whole number of periods")
    return extended(periods)


def contribution(
    channel: Callable[[Array], Array],
    spend: ArrayLike,
    window: slice = slice(None),
    *,
    revenue_per_kpi: float = 1.0,
) -> float:
    """The channel's return in the window's periods, carried over from all the spend before them.

    What a decomposition attributes to the channel in those periods, in the outcome's units, or in
    revenue through ``revenue_per_kpi``. The return the window's own spend causes, wherever it
    falls, is instead :func:`roi` times what the window spent.
    """
    return revenue_per_kpi * float(jnp.sum(channel(_series(spend))[window]))


def roi(
    channel: Callable[[Array], Array],
    spend: ArrayLike,
    window: slice = slice(None),
    *,
    revenue_per_kpi: float = 1.0,
    tail: bool | int = True,
) -> float:
    """The incremental return on the window's spend, per currency unit, carryover included.

    The channel's return over the whole series, less its return with the window's spend removed,
    over what the window spent. ``channel`` is any function of a ``(T,)`` spend series returning a
    ``(T,)`` series of returns. ``revenue_per_kpi`` turns a KPI into revenue; at 1 the outcome is
    revenue.

    ``tail`` extends the series with periods of no spend, so the carryover past its end is counted:
    ``True``, the default, by the kernel's length less one, all of a :class:`Channel`'s tail; a
    whole number by that many periods, for a channel of another kind, whose kernel's length the
    function does not know; ``False`` by none. With ``False`` the carryover counted is what falls
    inside the series, and near the series' end the cut is most of the return: through a long
    unnormalised geometric kernel of retention ``r`` and a linear curve, a last period's spend is
    credited with ``1`` of the ``1 / (1 - r)`` it returns, a tenth at ``r = 0.9``; on a
    Michaelis--Menten curve at retention 0.9 and length 30, the last of 52 periods reads 0.0003
    where its whole tail reads 0.0165. A window whose carryover ends inside the series reads the
    same either way. Spend after the series is not counted: extend the series with it.

    Raises:
        TypeError: ``tail=True``, the default, on a channel that is not a :class:`Channel`.
        ValueError: a spend that is not a nonnegative finite ``(T,)`` series, a window that spends
            nothing, or a ``tail`` that is not ``True``, ``False`` or a whole number.
    """

    def read(series: Array, inside: Array, spent: float) -> float:
        removed = series * (1.0 - inside)
        return revenue_per_kpi * float(jnp.sum(channel(series) - channel(removed))) / spent

    return _read(channel, spend, window, tail, read)


def marginal_roi(
    channel: Callable[[Array], Array],
    spend: ArrayLike,
    window: slice = slice(None),
    *,
    revenue_per_kpi: float = 1.0,
    tail: bool | int = True,
) -> float:
    """The return on one more currency unit, spread over the window in proportion to its spend.

    The derivative of the channel's return over the whole series along the window's spend, over
    what the window spent: the limit of scaling the window's spend by ``1 + e``, where a step of
    finite size would move the number on a curved response. Carryover is counted as in
    :func:`roi`, ``tail`` included: at retention 0.9 and length 30, the last of 52 periods reads
    0.0156 with its whole tail, and 0.0003 with ``tail=False``, 52 times less.

    Raises:
        TypeError, ValueError: as :func:`roi`.
    """

    def read(series: Array, inside: Array, spent: float) -> float:
        _, slope = jax.jvp(lambda path: jnp.sum(channel(path)), (series,), (series * inside,))
        return revenue_per_kpi * float(slope) / spent

    return _read(channel, spend, window, tail, read)


def steady_state_marginal_roi(
    channel: Channel, level: float, *, revenue_per_kpi: float = 1.0
) -> float:
    """The return on one more currency unit a period, once ``level`` a period has been spent for
    longer than the kernel remembers.

    The adstock settles at ``level * sum(w)``, so a period's return is ``b h(level * sum(w))`` and
    its slope in the level ``b h'(level * sum(w)) sum(w)``: through a long unnormalised geometric
    kernel of retention ``r``, ``b h'(level / (1 - r)) / (1 - r)``.
    """
    _require("level", _real(level), 0.0, low_included=True)
    total = jnp.sum(channel.kernel.weights())
    slope = jax.grad(channel.curve)(_real(level) * total)
    return revenue_per_kpi * float(channel.coefficient * slope * total)
