# ADR 0179 — An economic value is planned only where it is concave

**Status:** accepted, 2026-12-09. Experimental. `prescribe`, `QuadraticCost` and every stable
name are unchanged, and no number moves.

## Context

causaldyn-bench's Track R prices rides on a fleet simulator the project did not write. Its
decision is the most revenue in a day, the sum over zones and periods of the fare factor times the
list fare times the riders, while the day's accepted share of requests stays within 1 percentage
point of the status quo's, with every factor on `[0.6, 2]`. The library could not state it.

- Every planner that fits a channel and certifies a plan minimises a set-point quadratic,
  `QuadraticCost`. None has a term linear in an outcome, or the product of a lever and an outcome,
  which revenue is.
- Their constraints bound a state at every step, or a sum of the levers. None bounds a sum of the
  outcomes over the horizon, which the guardrail is.
- A target set far above reach does not state revenue either. On a channel affine in the factor
  the tracking plan rests on the faces of the box, while a zone's revenue peaks inside it.

On a response affine in the levers, `y = y0 + G u`, a value `a_kᵀy_k + b_kᵀu_k + u_kᵀC_k y_k` a
period is a quadratic in the levers with Hessian `K G + (K G)ᵀ`, `K` the block diagonal of the
`C_k` (`validation/economic_plan.mac`, STEP 1). Revenue is concave in a price where the riders
fall as it rises. A response fitted from logs may say otherwise: a weak instrument can give a
price slope of the wrong sign, and cross effects between zones can outweigh a zone's own. A local
search on such a value returns a stationary point that nothing certifies.

## Decision

- **A new module, `chc.economic`, in the experimental tier.** `BilinearValue` holds `a`, `b` and
  `C`, each for every period or for each. `AffineResponse` holds `y0` and `G` as `(H, p)` and
  `(H, p, H, m)` arrays. `OutcomeSum` bounds a weighted sum of the outcomes over the horizon on one
  or both sides. Rows on the levers reuse `chc.control.LinearConstraint`. `economic_plan` returns
  an `EconomicPlan` with an `EconomicCertificate`.
- **Concave or refused.** The planner computes the largest eigenvalue of the Hessian over the
  levers the box lets move. A lever the box fixes moves nowhere, and by Cauchy interlacing the
  block's largest eigenvalue is never above the whole Hessian's. Above `16 n eps` times the
  Frobenius norm of the Hessian's terms in absolute value, the plan is refused: status
  `refused`, no actions, and a reason that names the eigenvalue. This follows the refused
  `PlanRegretBound`, and `Prescription`, which gives no schedule where it refuses.
- **The certificate reads the plan, not the solver.** Its `gap` is a Lagrangian bound on the best
  value less the plan's (STEP 6). It holds at any multipliers of the right signs, and it is zero at
  the optimum with its own. Its `violation` is the worst row's miss as a share of that row's reach
  over the box. The plan is `certified` where the gap is within `1e-9` of the value's scale over
  the box and the violation within `1e-9`, and `uncertified` otherwise.
- **The solver is dense and the library's own.** Mehrotra's predictor-corrector solves the
  quadratic in each lever's box as its unit, and the active set it ends on is solved exactly. Both
  plans are read by the certificate, and the one with the smaller gap is returned. The solver uses
  NumPy and SciPy's linear algebra only. Two of its details are there because the tests' random
  instances failed without them. The room under each lever's top is carried apart from `1 - z`,
  whose digits cancel as `z` nears 1, where the barrier then divided by zero. The solve starts on
  the central path: started off it, its steps cycled between the box's faces on one lever and three
  sides, and the plan stayed uncertified. Each case is pinned as a test example.
- **One constructor, from a `LinearGaussianPlant`.** `AffineResponse.from_plant` reads the
  response off the plant's mean path, which is exactly affine in the levers. There is no
  constructor from a `CausalDynamicsFit` or a `Prescription`. Their dynamics are continuous in time
  and may hold a learned nonlinear residual, so an affine response from them would be a
  linearisation, and the certificate would certify the linearisation. A caller with a fitted linear
  channel passes its offset and matrix.
- **No `claim()`.** The claim registry covers the stable and evolving modules. The certificate
  gains a claim when a decision path reads it, or when the module leaves the experimental tier.

## Consequences

- Track R's decision is one call: the revenue as `BilinearValue(product_weight=fares[:, :, None]
  * np.eye(8))`, the guardrail as `OutcomeSum(np.ones(8), lower=(s0 - 0.01) * day,
  upper=(s0 + 0.01) * day)` with `day` the day's requests, and the box `0.6, 2.0`
  (`docs/concepts/economic-objective.md`). `tests/test_economic.py` plans it on a synthetic day
  of 96 periods and 8 zones. Where the zones and periods do not interact, it matches
  a Lagrangian bisection on the guardrail's multiplier. Where they do, it meets its optimality
  conditions. The interior point settles after 13 and 16 steps.
- The certificate compares plans on the response as given. What the response gets wrong about the
  plant, its fit's error among it, is not in the certificate.
- The Hessian is dense, `(H m)²`, and each step factors it: `768²` for Track R. The structure of a
  response that is static or carries one period is not used.
- A fitted response that makes the value non-concave is refused. A caller treats the refusal as a
  finding about the fit, not as a plan.

## Alternatives

- **Linear and bilinear terms in `QuadraticCost` and `prescribe`.** Rejected for now: both are in
  the stable tier, and the pessimism and the error tube of `prescribe` are stated for a tracking
  cost. The planner can move there once a scored run has used it.
- **SciPy's `minimize` as the solver.** Rejected: neither SLSQP nor trust-constr certifies its
  answer. On 139 random instances with a row repeated at another scale, SLSQP failed on 23, and
  where it reported success it stopped up to 33 short of the optimum, which it reached with the
  repeats left out. At a stopping tolerance of `1e-12` on the value, its line search failed on 10
  of 600 random instances of the tests. On three of those, trust-constr came within `3e-7` to
  `2.4e-6` of the optimum, above the planner's gap tolerance. The tests use SLSQP as an independent
  check, at a stopping tolerance of `1e-10` and on instances without repeated rows.
- **A KKT residual as the certificate.** Rejected: a residual needs a scale to be read against,
  and it bounds no value. The gap is in the value's own units, and it bounds what the plan may
  lose.
- **A guardrail on each period.** Rejected: Track R's guardrail is on the day's share, a sum over
  the horizon. A per-period bound is a `LinearConstraint` row, or an `OutcomeSum` whose weight is
  zero outside one period.
