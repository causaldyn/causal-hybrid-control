# ADR 0176 — A dither designed for the directions a log never moved

**Status:** accepted, 2026-12-09. Experimental. No stored field, record field, schema version or
number of an existing function moves.

## Context

`CausalDynamicsFit.unmoved` names the directions of the channel that the log never moved. Along
them the fit holds the channel to the log, which is not an estimate (ADR 0054). A typical case is
two levers that were always set together: the log moves their sum and never their difference.
`dither_covariance` (ADR 0139) and `probe_design` (ADR 0166) design excitation from a prior that
the caller gives, and `dither_size` serves the marketplace fit only. No function read a fit and
said which dither identifies what it lacks, and at what cost.

## Decision

- **One function, `chc.experiment.unmoved_dither(fit, cost, *, periods, target=None,
  budget=None)`**, experimental. It returns `UnmovedDither`: the dither's covariance a
  transition, its cost `tr(C V)`, the predicted `channel_error`, the route and gap of the
  optimum, an orthonormal basis of the unmoved lever directions, the prior precision `P` and the
  weight `lambda Q` it solved, and the white dither `v I` with the same predicted error and its
  cost.
- **The prior comes from the fit, with no information along `unmoved`.** For state `i`, the fit's
  robust covariance `S_i` of the channel's row is read only on the complement `A` of the unmoved
  span: the precision is `A (A' S_i A)^-1 A'`. This is zero along the unmoved span whatever `S_i`
  holds there. Multiplied by the state's noise `s_i^2` (the mean square of its moment residual),
  it is the log's Gram of the lever residuals. `P0` is its mean over the states. `unmoved` holds
  raw coefficient moves (`_kept` returns the scaled null vectors times the scale, and
  `_unmoved_parameters` pushes them through the raw actions); they are orthogonal only once
  scaled by `_parameter_size`. `A` is their complement in raw coordinates, since `S_i` is the raw
  coefficients' covariance and an identified functional is one that reads nothing of the raw
  span. With the second lever in units a hundred times the first's, a complement taken in the
  scaled coordinates missed the span, and the second log read 1.33 to 1.73 times the prediction.
- **The target is the fit's own `channel_error`.** A dither `V` for `periods` transitions adds
  `periods V / s_i^2` to each state's precision. So the predicted error is
  `channel_error^2 = s^2 tr((P0 + periods V)^-1) / m = tr(Q (P + V)^-1)`, with `P = P0 / periods`
  and `Q = s^2 I / (m periods)`. The prediction is for a fit of a log that holds the fitted
  log's information and the dither's: the same policy run again for as many transitions with the
  dither added. Any finite target makes `P + V` full rank, so the design restores the rank.
- **The design is `dither_covariance` at the right multiplier.** The least `tr(C V)` at
  `tr(Q (P + V)^-1) <= target^2` is convex. Its KKT conditions are those of `dither_covariance`
  at the weight `lambda Q`, so the function finds `lambda` by Brent's method in `log lambda`.
  With `budget`, `lambda` is the one whose cost is the budget, and the design is the least error
  at that cost. `dither_covariance`'s optimum moves into the private `_dither_optimum`, which both
  call; its own numbers do not move.
- **Cost and the isotropic comparison.** Cost is `tr(C V)` a transition, with `C` from the
  caller, as in `dither_covariance`. "An isotropic dither of equal information" is the white
  dither `v I` whose predicted `channel_error` equals the design's. Its cost is `v tr C`.
- **The closed form on a rank-deficient prior.** `dither_covariance`'s closed form
  `M* = C^-1 # Q` still holds where `M* - P >= 0`, also for a singular `P`. Where the log moved
  its directions more than the target asks, the bound binds and the numeric route solves it. As
  `P` grows along its range, the optimum tends to a closed form: `C^-1 U K^-1 S K^-1 U' C^-1`,
  `K = U' C^-1 U`, `S = K # (lambda U' Q U)`, `U` an orthonormal basis of the unmoved span. A unit
  of precision along the unmoved span costs the Schur complement `K^-1`. On one direction `d`,
  the design costs `1 / (d' C^-1 d tr C)` of the white dither: 1/2 for two levers that cost
  alike. `validation/dither_unmoved.mac` derives the limit and the Schur bound with a KKT
  certificate, gives two finite-prior optima in rationals and at 40 digits, and gives a singular
  prior that the closed form clears. The tests compare the Python values with these.
- **The fits it reads are narrow.** It refuses a fit that is not identified, not on an adjustment
  set (`method != "orthogonal"`), not Euler, weighted, read under `clusters` or `periods`, or with a
  channel that moves with the state (`channel_degree > 0`). On an affine channel a dither adds
  `V (x) Psi`, `Psi` the features' second moment, which the `m x m` problem does not hold. Under
  clusters, periods or an instrument, the dither's information is not `periods V / s^2`.

## Consequences

- The result is by construction (R19): no environment that CHC did not write has levers that move
  together with a known channel. On CHC's synthetic log (two levers set to one value, 2,000
  transitions, five seeds, target `channel_error` 0.004), the design costs 0.565 to 0.584 of the
  white dither at `C = I`. At `C = [[2, 1], [1, 1]]` it costs 0.153 to 0.159. A second log, the
  same policy plus the designed dither, reads `identified=True` with no direction unmoved. Its
  `channel_error` is 0.989 to 1.033 times the prediction over the ten cases, and 0.989 to 1.049
  with the second lever logged in units a hundred times the first's, where the design costs 0.500
  and 0.327 of the white dither, its Schur limit. The plan's kill
  margin, a design within 5 % of the white dither's cost, is not met at either cost.
- A fit with no unmoved direction is also accepted. The design then is the least-cost dither to
  reach the target. Where the log alone reaches it, the design is `V = 0`.
- A fit with every direction unmoved reads `identified=False` and has no noise scale. The
  function refuses it. A caller who can state a noise and a prior uses `dither_covariance`.

## Alternatives

- **A target on the error along the unmoved directions only.** This would make `Q` the projector
  onto the unmoved span. `Q` would then be singular, which `dither_covariance` refuses, and a
  new solver would be needed. The design would also leave the predicted `channel_error`, which
  the done-when criterion compares, outside the objective. Rejected: the plan names
  `channel_error` as the target.
- **A prior per state, without pooling.** The predicted error would be a sum of `n` traces with
  different priors, which is not `dither_covariance`'s problem. Under homoskedastic noise the
  priors are the same Gram. The pooled form keeps one convex problem with a closed form.
- **Read the noise from `fit.defect`.** Rejected: the defect keeps the adjustment set's push,
  which the field holds at its mean. On the test's log it read 2.2 for state 0's noise, where
  the moment residual read 0.01.
