# Certificates

A plan without the evidence of where it may be trusted is half an answer. `causal_plan` returns
one object that carries both, so a caller cannot walk away with the actions and leave the
certificate behind.

## Scopes

Each certificate bounds one thing, on one object, under premises: some it checks on the data,
some it tests, and the rest it assumes. The other pages point here rather than repeat the claims.

Each row is a class with a `claim()` read ([`chc.claim`](../api/claim.md), experimental): what its
claims bound, on what object, each premise with what it says, and the files the argument rests on,
a Rocq proof, a Maxima derivation, a fuzzer or a test that measures it. Which premises one
certificate checked, tested or assumed is its own claim's, read off the instance:
`claim().decision_use` and `claim().unchecked`. The table is written from the classes'
`ClaimForm`s by `scripts/claims_table.py`, and a test fails when it is stale.

<!-- The table is written by scripts/claims_table.py; a test fails when it is stale. -->
| certificate | what it bounds | on what | its premises | basis |
|---|---|---|---|---|
| [`CausalPlan`](../api/plan.md#chc.plan.CausalPlan), from `causal_plan` | the gap between the plan's rollout on the model and on the plant, step by step, and the prefix that stays inside tolerance; the pendulum and BOPTEST case studies measure the tube's coverage | one realised path of the plant, with its noise (`realisation`) | `field_error`: the plant's field is within model_error of the model's along the plan, at the plan's own steps by its integrator's map (causal_plan's RK4, prescribe's Euler by default); `rate`: the rate bounds the field's slope in the state, or the field is affine in it and its state matrix is the rate; `noise`: where noise is given, the plant's next state is off the plan's step by a Gaussian noise of that covariance, AR(1) from step to step, which the tube holds with probability 0.95 at each step | `proofs/lipschitz_rollout.v`, `validation/rk4_rollout.mac`, `validation/predictive_tube.mac`, `validation/exact_tube.mac`, `validation/tube_level.mac`, `tests/test_predictive_tube.py`, `tests/test_exact_tube.py` |
| [`SafetyCertificate`](../api/plan.md#chc.plan.SafetyCertificate), from `certify_safety` | the leading steps at which the barrier condition holds under the identification radius, with the path and the deviation a plant in the radius can reach inside the safe set; and gamma_star, the largest sensitivity level at which every step still has an admissible action that meets the condition | the model's predicted path (`mean_path`) | `control_affine`: the model is affine in the action at the actions the audit reads; `radius`: the plant's channel is within the radius of the model's: under certify_safety by default a relative margin, the factor (Gamma - 1)/(Gamma + 1) on a share of the fitted channel, so even gamma_star = inf speaks only for effects within that share of the estimate; with sensitivity=, and under prescribe by default, an absolute radius under a sensitivity model of the channel, read at each step's state, for an Euler fit by adjustment. The deviation is exact for a model affine in the state whose channel error does not move with the state, and first order elsewhere; `drift`: the plant's drift is the model's, or within drift_error of it (experimental); without drift_error the deviation covers the channel's error alone; `room`: the room the deviation leaves is read exactly for an affine or quadratic h, or under the bound curvature= puts on h's bend, and to first order elsewhere (room_model); `between_steps`: the condition holds between the steps it is read at: the audit is a filter at the steps, not a proof that the safe set is invariant, and chc.reachability reads what the pointwise check misses | `proofs/barrier_feasibility.v`, `proofs/mathcomp/barrier_feasibility_lift.v` |
| [`PlanRegretBound`](../api/plan.md#chc.plan.PlanRegretBound), from `plan_regret_bound` | how far the plan's objective on the planning model, not the plant, is above the best plan its box allows | the model's predicted path (`mean_path`) | `curvature`: the modulus bounds the objective's curvature over the whole box: supplied, or read off an objective the model makes quadratic (certified); sampled at the plan and a few points it is a diagnostic, and negative it is refused | `proofs/constrained_plan_regret.v`, `validation/constrained_plan_regret.mac` |
| [`ExitProbability`](../api/barrier.md#chc.barrier.ExitProbability), from `exit_probability` | the chance that the closed loop of a LinearGaussianPlant under a state feedback, an AffinePolicy or a callable leaves {h >= -level} within steps steps from a known start, by Ville's inequality on Kushner's supermartingale (Cosner, Culbertson, Taylor and Ames, RSS 2023, Thm 5); an open-loop plan is refused | one realised path of the plant, with its noise (`realisation`) | `upper`: h is at most upper everywhere, as a QuadraticBarrier is; `drift_condition`: E[h(x') \| x] >= alpha h(x) + slack at every state the loop visits: read exactly at every state under an AffinePolicy, and at the states given under a callable; `noise`: the noise is independent of the past and of the state | `validation/exit_probability.mac`, `tests/test_exit_probability.py` |
| [`DecisionCertificate`](../api/decision.md#chc.decision.DecisionCertificate) | the prefix of the plan that the error tube and the barrier both certify, on a channel the graph identifies (trustworthy_steps) | one realised path of the plant, with its noise (`realisation`) | `identified`: the adjustment set, Perkovic et al.'s canonical one, identifies the levers' channel in the graph given; a lever the log never moves is held at its logged level, not identified; `graph`: the graph given is the plant's; `persistence`: the channel's residual does not persist within units, so the channel's error covers its bias; `field_error`: the field's error is within its first-order standard error, read at Student's t at the box's vertex where it is largest and at the state each planned step starts from, as an error independent of the noise; `rate`: the tube's rate bounds the field's slope in the state wherever the plan goes: it does at every state (global), where the fitted slope at each planned action carries the tube, and is read at the start alone otherwise (local); `noise`: the plan's one-step error on the log is the plant's noise, Gaussian and AR(1) from step to step, which the tube holds with probability 0.95 at each step; `radius`: where a barrier was audited, the plant's channel is within the radius of the fitted one, by default an absolute radius under a sensitivity model of the channel read at each step's state, and its drift is the fitted one's or within barrier_drift_error of it | `proofs/lipschitz_rollout.v`, `validation/rk4_rollout.mac`, `validation/predictive_tube.mac`, `validation/exact_tube.mac`, `validation/tube_level.mac`, `proofs/barrier_feasibility.v`, `proofs/mathcomp/barrier_feasibility_lift.v`, `fuzz/fuzz_graph.py`, `tests/test_predictive_tube.py`, `tests/test_exact_tube.py` |
| [`DitherCheck`](../api/decision.md#chc.decision.DitherCheck) | how far the channel the plan was made on is from the one the logged draw instruments, priced in the plan's regret | a fitted quantity (`estimate`) | `graph_and_class`: the graph and the model's class are right, so the two fits estimate one channel; `draw`: the logged draw moves the levers apart from anything the plant reads, and no confounder reaches it; `moved`: the log's actions moved every direction of the channel the regret weighs | `validation/confounded_log_equivalence.mac`, `validation/dither_check_size.py`, `validation/dither_hausman.mac`, `validation/dither_persistence.mac` |
| [`OmittedConfounderBound`](../api/dynamics_id.md#chc.dynamics_id.OmittedConfounderBound), from `omitted_confounder_bound` | how far a confounder the adjustment set left out, of the strength stated, could move a linear functional of the channel | a fitted quantity (`estimate`) | `strength`: the confounder is no stronger than cf_y, cf_d and rho state; `partially_linear`: the rate is partially linear in the levers' channel | `validation/omitted_confounder_bound.mac` |
| [`LagCheck`](../api/dynamics_id.md#chc.dynamics_id.LagCheck), from `lag_check` | whether the fit's moment residual moves with its levers some periods back | a fitted quantity (`estimate`) | `no_dead_time`: a period's lever moves the state over that period alone | no file yet |
| [`EvaluationCertificate`](../api/evaluation.md#chc.evaluation.EvaluationCertificate), from `certify_evaluation` | whether logs of this size can evaluate the plan: every weight's variance finite, read in closed form, and enough effective samples, before any cost is read | an expectation over a population or a law (`population`) | `model`: the plant is linear-Gaussian and the logger and the plan affine policies, as fitted; `weights`: the weights' second moment is finite, with enough effective samples; `fourth_moment`: the weights' fourth moment is finite, so the interval is consistent | no file yet |
| [`PlanEvaluation`](../api/evaluation.md#chc.evaluation.PlanEvaluation), from `evaluate_plan` | the plan's expected cost, in an interval at the stated level | an expectation over a population or a law (`population`) | `model`: the model the weights and the correction read is the plant's; `weights`: logs of this size can evaluate the plan (EvaluationCertificate); `logger`: the logs' actions read the plan's state and a randomisation of their own | no file yet |
| [`LoggerCheck`](../api/evaluation.md#chc.evaluation.LoggerCheck) | whether the logs' actions read the given columns and a randomisation of their own alone | an expectation over a population or a law (`population`) | `reads_given`: the levers read nothing but given and a draw of their own; `fresh_confounder`: no confounder the log does not hold, drawn afresh each period and Gaussian, moves both the levers and the plant | `validation/confounded_log_equivalence.mac` |
| [`DeploymentGate`](../api/gate.md#chc.gate.DeploymentGate) | the expected share of wrong DEPLOY decisions across zones, at most alpha at every read, by e-BH over each zone's e-process | an expectation over a population or a law (`population`) | `propensities`: the propensities were logged at decision time, not fitted later; `no_spillover`: each zone's null holds given every zone's past; `no_carryover`: a decision's reward does not depend on earlier decisions; `rewards`: the rewards lie in [0, 1]; `steady_contrast`: the contrast holds still over the decisions read | no file yet |
| [`SplitConformal`](../api/uncertainty.md#chc.uncertainty.SplitConformal) | marginal coverage of the next state by the calibrated interval, at least 1 - alpha by the split-conformal argument; coverage measures it on data given | one realised path of the plant, with its noise (`realisation`) | `exchangeable`: the data are exchangeable with the calibration split; `calibration_size`: the split holds at least (1 - alpha) / alpha scores, which calibrate enforces | no file yet |
| [`HorizonConformal`](../api/uncertainty.md#chc.uncertainty.HorizonConformal) | every step of a fresh window within scale times the profile, jointly | one realised path of the plant, with its noise (`realisation`) | `windows`: the calibration windows are i.i.d., or cut from one series that mixes at the rate given; `held_out`: the model and the profile were not fitted on the calibration windows; `shift`: the deployed windows' law is the calibration windows', or within shift of it; `enough_windows`: the windows reach the rank the level needs | `validation/conformal_shift_budget.mac` |
| [`LiftFit`](../api/lift.md#chc.lift.LiftFit), from `fit_lift` | each parameter of the channel fitted to the lift tests' gaps, in an interval | a fitted quantity (`estimate`) | `family`: the channel's response is of the template's families; `randomised`: each test's groups share everything but the channel's spend; `serial`: the gap's noise is independent across periods, or AR(1) where the fit read it so | no file yet |
| [`MisspecificationCost`](../api/misspecification.md#chc.misspecification.MisspecificationCost), from `misspecification_cost` | what choosing between two fits of one class costs the plan, to second order | a fitted quantity (`estimate`) | `same_rows`: the two fits read one log's rows; `second_order`: the fits are near enough for the second-order cost to reach; `moved`: the log's actions moved every direction of the channel the regret weighs | no file yet |
<!-- The end of the written table. -->

### Certificates without a claim yet

These bound something a decision may lean on, but no object of theirs has a `claim()` read; each
names the entry of `UNREGISTERED` in `tests/test_claim_registry.py` that says why.

- **LQ regret**, [`chc.regret`](../api/regret.md): the certainty-equivalent controller's regret,
  quadratic in the model's error, on a linear-quadratic plant, with the model's error inside the
  ball the bound computes; the gain-gap identity, the ball and the constant are Rocq
  `proofs/ce_explicit_constants.v`, at any dimension in `proofs/mathcomp/`.
  `certainty_equivalence_gap` returns a float, and so does `chc.lqr.linearized_regret_certificate`,
  which reads it on a linearisation: a float, the LQ certainty-equivalence regret bound of a
  linearisation about (x_star, u_star), which carries no claim() read; its premise, a model error
  that outweighs the plant's curvature there, is local and nothing checks it.
- **Interference regret**, [`chc.research.regret`](../api/research/regret.md): regret quadratic in
  the identification and exposure-map errors together, for a smooth cost and its minimiser; the
  algebra from its premise is Rocq `proofs/interference_regret.v`. `chc.research`: the research
  tier: each module carries one research result, `import chc` imports none of it, and no decision
  path reads one; among them the interference regret of `chc.research.regret`, whose premise, the
  planned policy within C (e_id + e_int) of the best one, is assumed and not proved.
- **Delay margin**, [`chc.delay`](../api/delay.md): the delay the loop tolerates,
  `arccos(a/K)/sqrt(K² − a²)`, for a scalar loop with one discrete delay, given the plant's rate `a`
  and a gain `K` larger than `a` in magnitude; the algebraic core is Rocq `proofs/delay_margin.v`,
  and the smallest crossing Maxima `validation/delay_margin.mac`, checked numerically.
  `chc.delay.DelayMarginCertificate`: a sweep of the delay across the closed form of `delay_margin`
  on a scalar loop it simulates, which checks the derivation; `delay_margin` itself returns a float,
  which carries no claim() read.

## Plan, audit, filter

"Safety" alone does not say which of three operations you get, so they are named apart:

- **plan** — [`causal_plan`](../api/plan.md). The box and linear constraints on the actions
  (budgets, rate limits) are in the solve, plus an *a-priori* Grönwall error tube that says how far
  ahead the plan may be trusted under its premises ([the scopes](#scopes)). The tube is computed
  from `lipschitz` and `model_error`; it does not enter the objective and does not move a single
  action. A `BarrierConstraint` does: passed as
  `barrier=`, the audit's own condition is held in the solve by augmented-Lagrangian rounds.
- **audit** — `certify_safety`. Given a barrier and a sensitivity level `Γ`, it prices a *finished*
  plan: where along it the safety guarantee survives unmeasured confounding, and `Γ*`, a ceiling
  for the problem along the plan's path rather than for the plan (below). Read-only by
  construction.
- **filter** — [`robust_safety_filter`](../api/barrier.md). It clips one nominal action into the
  certified interval at one state, online, for a scalar control.

A held barrier binds the *answer*, not every iterate as the box and the rows do, and the solver's
word is not taken for it: a solve stopped by its budget, or a condition no admissible action can
meet, comes back short of the condition, and `plan.safety` — the audit, run on the finished plan —
says so. The audit's verdict is the one to read, even on a plan solved under the barrier. The
design record is
[ADR 0002](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0002-barrier-in-the-solve.md).

## What each certificate says

- **The error tube** — the prefix of the plan whose error tube stays inside `tolerance`. The tube
  follows the plan's own steps, RK4's or Euler's, at a rate that bounds the norm of the field's
  slope in the state, or at the state matrix of a field affine in the state, whose step
  propagators carry it.
  `prescribe` says where its rate holds: `global` on a field affine in the state, `local` where
  the slope was read at the plan's start alone. `plan.certified_actions` is that prefix and nothing
  more. With no error model supplied the certificate reports `not_evaluated` rather than a vacuous
  full-horizon pass, and with an infinite `tolerance`, which holds every finite tube,
  `no_tolerance`; `causal_plan`'s default `tolerance` is 1, one unit of the state. The tube is a bound only where `model_error` bounds the field's error; the
  error `prescribe` supplies is a standard error, so there that part is a scale. The
  plant's own noise is the other part: given as `noise`, the tube adds the radius that holds it at
  each step with probability 0.95, and `prescribe` reads it off the plan's one-step error on the
  log (`tube_noise`, `tube_persistence`), carried from step to step as a VAR(1) whose coefficient
  is `tube_autoregression`, so that each direction of the noise persists at its own rate
  ([ADR 0105](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0105-the-tube-carries-the-noise-as-a-var1.md)).
  Where the channel's residual persists within units (`noise_persistence_p` at most 0.05), the
  noise the tube reads may not be the plant's, and a `tube` warning says so. Without the noise, on logs shaped like the BOPTEST
  case's, a tube of 0.05 K one step ahead trusted 6 to 13 steps, and the plant left it at the
  first step on 60% of draws; with it, the tube trusted 1 or 2 steps, where the plant's error
  allows 2 or 3
  ([ADR 0080](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0080-a-plan-s-tube-carries-the-plant-s-noise.md)).
  On 0.22.0 it holds the plant at the first step on 96% to 98% of draws and trusts 1.9 to 2.8
  steps on average by cell, 5 at most, where the plant's error allows 2 to 4.
  On a field affine in the state `prescribe` carries both parts by the fitted slope at each
  planned action, and the noise's radius is its exact 0.95 quantile at each step; elsewhere a
  bound on the slope's norm carries them, and the radius holds at least 0.95. `tube_mode` says
  which (`exact` or `bound`), and under `exact` `tube_state_noise` gives each state's own radius
  of the noise, in that state's units. The field's error `prescribe` supplies is the channel's
  and the drift's standard error together, read at the state each planned step starts from, where
  a plan that heads away from the log's states meets more of it, at its studentised quantile
  ([ADR 0104](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0104-the-tube-reads-the-field-s-error-where-the-plan-goes.md)),
  as one first-order term at the box's worst vertex, under Euler and `rk4` alike, its parts read
  from the fit's clusters or periods where it is given them
  ([ADR 0133](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0133-the-tube-reads-the-field-s-error-as-one-first-order-term.md)).
  The quickstart's plant stays within its tolerance for 3 weeks, and the certificate now trusts 3,
  where it trusted 1
  ([ADR 0096](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0096-the-tube-is-carried-by-the-field-s-step-matrices-at-its-exact-radius.md)).
- **The barrier** — for a control-affine plant and a safe set `{h >= 0}`, whether the barrier
  condition survives an identification radius on the effect, step by step, and `Γ*`: the largest
  level of the [marginal sensitivity model](gamma.md#two-models-one-symbol) at which every step
  along the plan's path still has an admissible action that meets the condition. It is a ceiling
  for the problem along that path, not for the plan: whether the plan's own actions meet it is
  `planned_certified`, which a plan can fail under a comfortable `Γ*`. The plan-level `Γ*` is the
  weakest step's, so one uncertifiable step sinks the plan. Its radius is the model's factor
  `(Γ-1)/(Γ+1)` times a share of the fitted channel, so at every level the identified set stays
  within that share of the estimate: `Γ* = ∞` says nothing of a channel the fit has wrong by more.
  Where the barrier is flat, as at the centre of a ball, the radius is zero at
  every level and the step's `Γ*` is `inf` or `nan`.
  Read so, `certify_safety`'s default `Γ*` is a relative margin, not a level of confounding: an
  estimate of 0.004 for an effect of 1 is certified at every level along a plan the effect takes
  out of the set. `sensitivity=ChannelSensitivity.from_fit(fit)` gives it a model's meaning, for an
  Euler fit by adjustment: a hidden confounder moves the levers' density by a factor within
  `[1/Γ, Γ]`, and the radius at each step's predicted state is the channel's sampling error plus
  the bias that allows, in the channel's own units. Over 200 confounded logs whose truth lay inside
  that radius, the relative margin certified a prefix the truth left the set within on 26–28 % of
  them, the absolute radius on none ([ADR 0111](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0111-gamma-star-from-a-sensitivity-model-of-the-channel.md)).
  `prescribe` reads its fit's own absolute radius by default, in the held solve and in the audit,
  and the relative margin where the fit gives none, an `rk4` fit's among them, or where
  `radius="relative"` asks for it; `radius="absolute"` refuses a fit that gives none. The
  certificate's `radius_model` says which
  ([ADR 0125](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0125-prescribe-reads-the-fit-s-absolute-radius-by-default.md)).
  `prescribe` fits and plans by `"euler"` when no integrator is given, whose fit gives the
  absolute radius; up to 0.21 its default was `"rk4"`
  ([ADR 0129](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0129-the-euler-fit-holds-the-adjustment-set-and-becomes-prescribe-s-default.md)).
  The radius is `(Γ-1)/(Γ+1)·cvar_gap` times the channel's operator norm at the plan's first
  state: `cvar_gap` is a share of the channel, 1 by default, so `Γ*` and the certified steps read
  the same in any units of the state or of the levers
  ([ADR 0085](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0085-gamma-star-s-gap-is-a-share-of-the-channel.md)).
  Under `prescribe` the audit reads each lever in units of its own largest action: the action set
  is the ellipsoid inside the box whose semi-axes those are, so `Γ*` and the certified steps read
  the same in any units of each lever
  ([ADR 0091](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0091-the-barrier-reads-each-lever-in-units-of-its-own-largest-action.md)).
  It reads each action from the log's mean action (`centre=`), where the fit's drift holds the
  channel: the action set, an action's size and the deviation tube are measured from there, so
  they read the same wherever a lever's zero is
  ([ADR 0132](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0132-the-barrier-certificate-is-sharp-centred-and-sound.md)).
  Where two bounds tie, as at the midpoint of a two-sided one, `prescribe` audits each and reports
  the weaker `Γ*`: an upper bound on the joint ceiling, because each bound's is reached by its own
  best action and no single action need reach both.
  A plant whose channel is in the radius is not at the model's states: under the plan's actions
  its path drifts from them. A step is certified only where `h - |∇h| e - κ e²/2` is not negative
  at its state and the next, `e` the deviation tube that the radius can open between the two paths
  (`SafetyCertificate.deviation`) and `κ` how far `h` bends down within it: 0 on an affine `h`,
  its Hessian's on a quadratic one, or the caller's `curvature`
  (`SafetyCertificate.room_model`). Read at the model's states alone, an exact radius of 0.1004 on
  a drift of 0.3 certified 60 of 60 steps along which the plant at the radius's edge reached
  `h = -0.132`
  ([ADR 0119](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0119-the-barrier-certificate-carries-the-plant-s-deviation.md)).
  The tube covers the channel's error alone. Given `drift_error=` (experimental;
  `prescribe(barrier_drift_error=True)` passes the fit's, read at Student's `t`), it also carries a
  bound on the drift's error, and a plant whose drift is within it of the model's is inside the
  promise too: on 20 calibrated logs of an unstable drift the true plant then stayed in the set on
  all 20, where it left on 1, at 24.85 certified steps of 30 on average, where there were 29.95.
  `Γ* = ∞` does not read that tube, so it can stand beside no certified step.
- **The exit probability** — `exit_probability` bounds the chance that a closed loop leaves
  `{h >= -level}` within `K` steps under the plant's noise, where a `QuadraticBarrier` holds in
  expectation, `E[h(x') | x] >= alpha h(x) + slack`. It reads the plant's noise, which the
  barrier above does not, and it is none of plan, audit and filter: `certify_safety` neither
  reads nor returns it. Under an `AffinePolicy` the slack is the condition's least margin over
  every state, exact; under a callable feedback it is the least over the states given, and
  the bound holds only where no state the loop visits has a smaller one. An open-loop plan is
  refused. The bound reads the noise through its covariance alone and is loose: on a scalar
  Gaussian loop 0.2025 against an exit probability of 0.0263 at one step, 0.896 against 0.420
  at ten ([ADR 0171](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0171-a-closed-loop-s-exit-probability-is-read-apart-from-the-barrier-s-audit.md)).
- **The optimality gap** — `plan_regret_bound` bounds how far a finished plan can be from the
  best one its own box allows on the planning model, from the plan's own gradient and with no
  optimum needed. It reads the plan's actions, not the solver's internals, so it prices a plan that
  came from anywhere — including one an operator edited by hand. It is a certificate where the
  curvature it divides by holds over the whole box: supplied by the caller, or read off a linear
  model's objective, which is quadratic, so one Hessian is the box's (`status="certified"`).
  Where the curvature is sampled at the plan and a few points of the box, the bound is a diagnostic
  (`"diagnostic"`): a pocket of negative curvature between the samples can hide a much cheaper
  plan. When the curvature read is negative no convexity argument applies, and the bound is `inf`
  rather than a fabricated number (`"refused"`). `prescribe`'s fitted channel reads the state, so
  its bound is a diagnostic. A plan solved under linear rows, a budget say, is priced against the
  box and those rows when they are passed as `constraints=`: a plan at the optimum under a binding
  budget read 0.0885 against the box alone and 4e-13 against the box and the row.
- **The regret guarantee** — [`chc.regret`](../api/regret.md) carries the LQ certainty-equivalence
  bound, quadratic in model error (Dean–Mania–Tu–Recht–Matni), and
  [`chc.research.regret`](../api/research/regret.md) its extensions. It holds on a linear-quadratic
  plant whose model's error lies inside the ball the bound computes.

`prescribe` gathers the tube, the barrier and the optimality gap into a `DecisionCertificate`,
beside the identification status, with the barrier's `radius_model` and `lever_range_step`: the
first step at which the plan sets a lever outside the range the log moved it in, where the fitted
channel is extrapolated and its error is not read, so the certified horizon and the barrier's
certified steps end there. The two axes are never merged: a plan can be fully certified
against a channel nothing identifies, which is a trustworthy tube around a meaningless action.
A lever the log never moves apart from what the states and the covariates predict is not
identified on that log, whatever the graph says: `prescribe` holds it at its logged level and the
certificate names it (`unmoved_levers`), and with every lever so there is no plan.

## Objectives are protected; constraints are not

The same effect error costs the two halves of a decision differently. Performance regret is
*second* order in the effect bias: an interior optimum has a vanishing gradient. The barrier margin
pays at *first* order, because a binding constraint has no envelope to protect it. The comparison
holds while the identification radius is smaller than the control channel, which is where any
usable controller lives; past it the safety guarantee is simply gone. So a budget sized for regret
is the wrong budget for safety.

## What the certificate is worth

`certify_safety` checks the barrier condition pointwise along the model's trajectory. Forward
invariance follows only when the condition holds on the whole safe set.
[`chc.reachability`](../api/reachability.md) computes the Hamilton–Jacobi answer the barrier only
approximates, on the same robust-margin algebra, and prices the difference: where the condition
holds on all of `{h >= 0}` the reachable tube *is* that set, and where it only holds pointwise,
`certified_but_unreachable` says how much the per-step reading over-promises. A per-step certified
prefix is a filter, not a proof. Both are read at the nodes of a grid: `valid_cbf` is the
condition at every node of `{h >= 0}`, and says nothing of the points between them.

## See it

- `uv run python scripts/reachability_demo.py` — the pointwise check against the true reachable
  tube, on the two-zone supply floor and on a double integrator where the barrier has relative
  degree 2.
- The [driver-supply case study](../case-studies/driver-supply.md) — `Γ*` tells a confounded plan
  from an adjusted one before either acts.
