# ADR 0177 — A schedule is read by fitted Q and doubly robust over episodes

**Status:** accepted, 2026-12-09. Experimental: `evaluate_plan(method="dr")`,
`evaluate_plan(method="fqe")`, `certify_evaluation(method="dr")` and
`certify_evaluation(method="fqe")`, given a schedule (`docs/api/index.md`). Amends ADR 0023, where
only `"pdis"` read a schedule. No public name, signature, stored field or number of an existing
reading moves, and `Prescription.evaluate` reads `"pdis"` alone, as before.

## Context

ADR 0023 let a plan be an `AffineSchedule` and let `"pdis"` alone read it, over episodes. `"dr"`
and `"fqe"` read the stationary law of a loop held for ever, which a schedule that ends does not
have. A finite-horizon fitted Q was deferred there as "an estimator of its own, with its own
interval", and ADR 0095 lists a doubly robust form over episodes as not built.

Per-decision importance sampling pays for reading any plan in variance. Its weight's second moment
grows with the horizon. A deterministic plan is read through weights smoothed by `tau`, whose cost
`tau^2 beta` the model subtracts and the interval carries, times `model_error`. On a
linear-Gaussian loop neither is needed. Each step's Q function of an affine schedule is quadratic
in `(x, u)`, so a backward least-squares fit on the quadratic features is exact, and its error is
sampling alone. A doubly robust form over that fit uses the weights only to correct it.

## Decision

- **`"fqe"` and `"dr"` read a schedule over episodes**, as `"pdis"` does: logs `x (E, H + 1, n)`
  and `u (E, H, m)`, for the expected cost over the logged horizon from the logs' initial states,
  each step against its own target. `certify_evaluation` takes `horizon` and `initial` for both.
  `"mis"` still refuses a schedule.
- **`"fqe"` is backward fitted Q.** From the last step to the first, it fits the step's cost plus
  the next step's fitted value by least squares on the quadratic features of `(x, u)`,
  `1 + d + d (d + 1) / 2` of them for `d = n + m`. The next step's value is the plan's mean of its
  fitted Q in closed form, the plan's covariance added to the actions' products, so a
  deterministic plan is read directly. The estimate is the first step's fitted value averaged over
  the logged starts. Collinear features, as a fixed start gives, are fitted by least norm under
  numpy's rank rule: the fit is exact on the logged support, which is all the estimate reads. A
  step with no more episodes than features raises `ValueError`.
- **`"fqe"`'s certificate is each step's restricted chi-square.** The estimate is a mean of the
  costs under weights linear in the features. Their second moment is `1 + chi^2_phi`, the
  restricted chi-square of the plan's law of `(x, u)` against the logger's over the features
  (`validation/schedule_fitted_q.mac`, F4). For two Gaussian laws it is
  `1 + |d|^2 + ||M - I||_F^2 / 2` in the logger's whitened coordinates, `d` the plan's mean less
  the logger's and `M` the plan's second moment about the logger's mean. Both laws are carried from
  the initial law under the model. The form is read on the logger's support: a direction the
  logger never moves, such as a fixed start's, is left out where the plan does not move it either,
  and refused by name where it does. `n / (1 + chi^2_phi)` against `min_effective` ends the
  certified horizon, as `"pdis"`'s count does.
- **`"dr"` is fitted Q plus each step's weighted temporal-difference residual**, under `"pdis"`'s
  per-decision weights, each step's normalised to mean one, and its certificate is `"pdis"`'s. A
  deterministic plan is read through the weights smoothed by the `tau` with the most effective
  episodes, against the plan's own fitted Q. The residual's mean under the smoothed weights is then
  zero where the fit is right, whatever `tau`. Where the fit is wrong it is `-tau^2` times the
  fit's error in its curvature in the action (F3). So nothing is subtracted, `model_correction` is
  0 and `model_error` carries nothing. The term is first order in the fit's error, and the interval
  carries it.
- **The intervals are the delta method's over independent episodes**, as `evaluate_plan`'s
  `"pdis"` reads them. An episode's influence is its start's fitted value less the estimate, for
  `"dr"` plus its weighted residual less the step's mean, plus the fit's own influence: the
  estimate's derivative in each step's coefficients, carried from step to step through each step's
  Gram (F4). Without the last term `"dr"`'s interval misses the smoothing's first-order term, and
  `"fqe"`'s misses the fit's whole error.
- **Experimental**, listed in `docs/api/index.md` as four entries `function(method="value")`.
  Nothing else in the library reads them. `Prescription.evaluate` keeps `"pdis"` alone, with its
  bootstrap over units (ADR 0049, ADR 0095), and `prescribe` takes no new keyword.

## Consequences

- `validation/schedule_fitted_q.mac` derives the oracle on one state and one action. F1: the exact
  value, backward through quadratic Q functions and forward by the Lyapunov recursion, equal as
  polynomials in every symbol at `H = 3`. F2: fitted Q's fixed point is Q's coefficients under
  the logger's law, in exact rationals. F3: the doubly robust value under smoothed weights, with a
  fit off by any quadratic, is `J - tau^2 sum_t D_t[u^2]`, as polynomials at `H = 2`; the weights
  alone read `J + tau^2 beta`. F4: the weights of fitted Q's estimate, and the two routes to the
  restricted chi-square. F5: the numbers the tests pin, `J = 61760301/25000000` and
  `1 + chi^2_phi` = 1.502592, 1.6006215 and 1.6601073 at the three steps. Every check passes
  under Maxima 5.49.
- **The kill reading** (plan 39, OPE-3: coverage of at least 0.93 at nominal 0.95 over 500 logs,
  and a median width below `"pdis"`'s where both certify; killed below 0.90 or at no narrower).
  `scripts/bench_evaluation.py schedule` reads 500 logs of each design. On the tests' market, a
  log is 3000 episodes of five steps from N((1, 0.5), 0.2 I) under the logger widened to variance
  1, scored against a target that moves every step. Three plans: a deterministic ramp of feedback
  gains, the open-loop kind a prescription is, and the ramp dithered at variance 0.25. F5's point
  is 2000 episodes of three steps. Every log certified for every method. The model is the true
  plant here; the one fitted to each log moves no coverage by more than 0.002 and no ratio by
  more than 0.001.

  Coverage at nominal 0.95; a width is the median over the logs, and a ratio the median of each
  log's width over `"pdis"`'s on the same log, with the model's correction trusted
  (`model_error=0`) and at the default (`model_error=1`):

  | design, plan | truth | `"pdis"` covers, width (0 / 1) | `"dr"` covers, ratio (0 / 1) | `"fqe"` covers, ratio (0 / 1) |
  |---|---|---|---|---|
  | market, ramp | 1.6379 | 0.962 / 1.000, 0.175 / 1.238 | 0.942, 0.60 / 0.085 | 0.948, 0.70 / 0.100 |
  | market, open loop | 3.0194 | 0.934 / 1.000, 0.696 / 2.382 | 0.948, 0.37 / 0.108 | 0.954, 0.34 / 0.100 |
  | market, dithered ramp | 2.4513 | 0.946, 0.156 | 0.956, 0.59 | 0.946, 0.72 |
  | point, deterministic | 2.4704 | 0.944 / 1.000, 0.152 / 0.365 | 0.942, 0.97 / 0.40 | 0.938, 0.97 / 0.40 |

  A dithered plan has a density, so nothing is smoothed and the two `"pdis"` readings are one.
  Every mean error of `"dr"` and `"fqe"` is within one of its standard errors of zero, the largest
  `"fqe"`'s on the ramp, -0.0010 ± 0.0014. Their root mean squared errors are 0.57 to 0.69 times
  `"pdis"`'s on the ramps, 0.21 and 0.20 on the open-loop schedule, and 0.98 and 0.99 at the
  point. Neither kill condition holds: the lowest coverage is 0.938, and every ratio is below
  one. Both methods are kept, experimental.

- `tests/misspecification/test_misspec_ope.py` reads a schedule on 200 logs of 2000 episodes of
  five steps per block; the rates are over 1000 logs, and each floor is that of `p0 = 0.95`
  (`validation/misspec_power.mac`, STEP 5: a block at the measured rate fails it with probability
  0.0003 to 0.0056). Under the model's `A[0, 0]` off by 0.1, `"dr"` covered 0.948 and `"fqe"`
  0.952: `"fqe"` reads no model, and `"dr"` reads it only for its certificate and its `tau`. With
  the ramp's offsets moved by 1, `"dr"` refused every log by `"pdis"`'s weights and `"fqe"`
  covered 0.939; moved by 3, both refused every log.
- **Off the class, a deterministic plan is outside `"dr"`'s contract.** On a plant that clips the
  action at 1, the ramp dithered, read without smoothing, was covered by `"dr"` on 0.949 of the
  logs, its weights right whatever the plant, by `"pdis"` on 0.946, and by `"fqe"`, which reads
  the fit alone, on 0.055. The ramp itself, deterministic, `"dr"` covered on none of 1000 logs,
  its `z` near 9. The smoothing moves its value by `-tau^2` times the fit's error in its
  curvature in the action, and off the class that error does not shrink with the logs.
  `"pdis"`, which subtracts the model's `tau^2 beta_hat` and carries all of it at
  `model_error=1`, covered every log, and `"fqe"` none. A test pins this edge, and the module's
  docstring states it.
- **Gymnasium, an environment result** (not CHC's plant, and no guarantee of the library's): the
  bench's Track O designs over episodes, Pendulum-v1 and MountainCarContinuous-v0 through their
  own `step`, 200 logs of 2000 episodes of ten steps under Track O's damped logger and
  disturbance, from the logger's stationary spread on the linearisation. The plan is the
  finite-horizon LQR schedule on the linearisation with Track O's offset, deterministic, and the
  truth its own 200 000 episodes through the same `step` (6.456 and 7.756, Monte Carlo standard
  errors 0.013 and 0.017). The actuator clipped on under 0.1 % of steps. `"pdis"` and `"dr"`
  refused every log, under the linearisation and under the plant fitted to each log: the weights'
  second moment over ten steps leaves too few effective episodes. `"fqe"` read every log and
  covered 0.960 and 0.950, its mean error 0.015 ± 0.010 and 0.004 ± 0.013. Where both certify
  there is nothing to compare here.
- `tests/test_evaluation.py` pins: both methods exact on logs without noise, the value to `1e-9`;
  the restricted chi-square at F5's point to `1e-9`, and against its Gram form on random laws;
  F5's value recovered within three standard errors over 60 logs; coverage, and width against
  `"pdis"`'s, for both methods and both kinds of schedule; `"dr"` certified by `"pdis"`'s weights;
  a fixed start; and the refusals.
- **Not done.** SCOPE-RL as an outside oracle, which plan 39 allows as oracle only: it is not
  installed, and installing it is a new dependency, the author's call. The plan's unit bootstrap
  or jackknife for the intervals: that bootstrap is `Prescription.evaluate`'s, which stays
  `"pdis"`-only. `evaluate_plan` reads intervals by the delta method over episodes, which are
  independent by construction, and the delta method's influence is the jackknife's first-order
  term.

## Alternatives

- **The bootstrap over units of `Prescription.evaluate` for these intervals.** Rejected: the
  methods are reached through `evaluate_plan`, whose episodes are independent. The delta method
  over them is exact to first order and costs one pass, where a bootstrap costs one fit per draw,
  each of `"dr"`'s with its `tau` search. The measured coverage is the check that first order is
  enough.
- **`"dr"` with the model's `tau^2 beta` subtracted, as `"pdis"` does.** Rejected: it puts the
  model's error back in the value, to first order. Reading the smoothing against the plan's own
  fitted Q leaves only the fit's error, which the logs shrink and the interval carries.
- **`"dr"` carrying its smoothing's correction, `tau^2` times the fitted curvature in the action,
  in its interval times `model_error`, as `"pdis"` carries the model's.** Not done, and not
  measured. On the class the correction is exact, and carrying it would widen `"dr"`'s default
  interval as `"pdis"`'s is widened, seven times its sampling interval on the ramp. Where the
  class is in doubt, `"pdis"` at its default is the reading that carries a correction.
- **The full chi-square of the two laws as `"fqe"`'s certificate.** Rejected: it is `"pdis"`'s
  weight second moment, infinite for a deterministic plan, and it refuses logs the fit reads well.
  Fitted Q's variance reads the second moment of its own weights, the restricted one.
- **A ridge, or a fixed cutoff, for collinear features.** Rejected: a ridge biases the fit on the
  class where it is exact. numpy's rank rule drops only what the logs never excite.
- **One Q function for every step.** Rejected: a schedule's Q changes with the step. One Q for a
  loop held for ever is ADR 0009's `"fqe"`.
