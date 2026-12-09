# An economic objective

The planners of the stable tier minimise a set-point cost, `½(x − x*)ᵀQ(x − x*) + ½uᵀRu`. A
business often states its decision otherwise. Revenue is a price times the riders it keeps. A
margin is a value per unit sold less a cost per unit of a lever. A guardrail bounds a sum of
outcomes over a whole day, such as the day's accepted share of requests. None of these is a set
point, and a target set far above reach does not state them either: on a channel affine in a price,
the tracking plan rests on the faces of the box, while revenue peaks inside it.

[`chc.economic`](../api/economic.md) (experimental) states such a decision and plans it.

## What it states

- **A value a period**, `BilinearValue`: `a_kᵀy_k + b_kᵀu_k + u_kᵀC_k y_k`. `a` is what a unit
  of each outcome is worth. `b` is what a unit of each lever is worth, negative where it costs.
  `C` is what a lever times an outcome is worth: a fare factor times the riders who pay it, at the
  list fare. Each weight is the same in every period, or given for each.
- **A response**, `AffineResponse`: the outcomes over the horizon, `y = y0 + G u`, affine in the
  levers. A fitted linear channel gives one. `AffineResponse.from_plant` reads one off the mean
  path of a `LinearGaussianPlant`, where a lever moves a state that carries into later periods.
- **A guardrail**, `OutcomeSum`: a weighted sum of the outcomes over the horizon, at least
  `lower` and at most `upper`.
- **Rows on the levers**, `chc.control.LinearConstraint`, and a box on each lever.

On the response the value is a quadratic in the levers, `V(u) = aᵀy0 + (Gᵀa + b + K y0)ᵀu +
uᵀK G u`, with `K` the block diagonal of the `C_k`. Its Hessian is `K G + (K G)ᵀ`.

## A worked decision

Track R of causaldyn-bench prices rides on a fleet simulator the project did not write: a fare
factor for each of 8 zones and 96 periods of 15 minutes, each on `[0.6, 2]`. The decision is the
most revenue in a day while the day's accepted share of requests stays within 1 percentage point of
the status quo's. With `fares` the list fare of a rider, `(96, 8)`, `requests` the day's requests,
`s0` the status quo's accepted share, and `response` the accepted riders affine in the factors:

```python
import numpy as np
from chc.economic import BilinearValue, OutcomeSum, economic_plan

revenue = BilinearValue(product_weight=fares[:, :, None] * np.eye(8))
share = OutcomeSum(
    np.ones(8),
    lower=(s0 - 0.01) * requests.sum(),
    upper=(s0 + 0.01) * requests.sum(),
)
plan = economic_plan(revenue, response, 0.6, 2.0, outcome_sums=[share])
plan.actions, plan.certificate.status, plan.certificate.gap
```

A guardrail on the lower side only drops `upper`. `tests/test_economic.py` plans this decision on
a synthetic day of that shape, and holds the plan to a Lagrangian bisection where the zones and
periods do not interact, and to its optimality conditions where they do.

## What the certificate says

`EconomicCertificate` reads the plan, not the solver that found it.

- `max_eigenvalue` is the largest eigenvalue of the value's Hessian over the levers the box lets
  move. The value is concave where it is at most `concavity_tolerance`, the rounding of the
  Hessian and of its eigenvalues.
- `gap` bounds how far the plan's value is below the best plan's. It is a Lagrangian bound: the
  Lagrangian is concave and at least the value where the rows hold, so its first-order bound over
  the box bounds the best value. The bound holds at any multipliers of the right signs, and it is
  zero at the optimum with its own multipliers. A solve stopped short loosens it, and never voids
  it.
- `violation` is how far the plan breaks its worst row, as a share of how far the levers can move
  that row across the box.

The status is `certified` where the gap is within `1e-9` of the value's scale over the box and the
violation within `1e-9`. It is `uncertified` where the value is concave but either is above its
tolerance; the gap still bounds the loss. It is `refused` where the largest eigenvalue is above its
tolerance. A refused plan has no actions, and the reason names the eigenvalue. A revenue convex in
the price is refused, and so is one whose zones' cross effects outweigh each zone's own curvature:
a local search cannot certify a best plan there.

## What it does not say

The certificate compares plans on the response as given. What the response gets wrong about the
plant, its fit's error among it, is not in the certificate. The value is linear in the outcomes
given the levers, so where the response's noise has mean zero, the value of the mean outcomes is
the mean value. The plan is made once, before the horizon starts.

The closed forms the planner is held to are derived in `validation/economic_plan.mac`: one zone
with its price inside the box, two coupled zones, a guardrail that binds, the eigenvalues the
planner refuses by, and the gap. Why the planner is in the experimental tier, and what it does not
reuse, is in
[ADR 0179](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0179-an-economic-value-is-planned-only-where-it-is-concave.md).
