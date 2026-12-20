# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). From 1.0.0 the stable tier follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); `chc.research` and the names marked
experimental may change in any minor release (`docs/api/index.md`).

## [Unreleased]

### Added

- **`chc.delay.predictor_shift`** (experimental): plan through a known input dead time. Given the
  state now and the `lag` actions already issued, it rolls the model through them to the state the
  next action will meet, plans there with any delay-free planner, and returns the action to issue,
  the plan, the prediction and `actions`, the issued actions then the plan, which a certificate
  reads from the present state. `validation/delay_predictor_shift.mac` shows the shift is the
  optimum of the plant augmented by its action history on the discrete LQ problem: with one step of
  lag on `x+ = 0.9 x + 0.5 u`, the shifted delay-free gain `1.36237033` gives `(1.22613330,
  0.68118517)`, the augmented Riccati gain, to 40 digits; the tests hold the library to it at
  1e-10. Before, `DelayedDynamics` delayed the state only and left a delayed control to the caller.
- `validation/decision_weight_projection.mac`: the plan move behind `chc.allocation.decision_weight`
  is the projection of the unconstrained moves on the budget's tangent space in the curvature
  metric, derived for three channels; for three Michaelis-Menten channels the exact best split's
  Jacobian equals it and the loss's Hessian equals the weight. A test holds the weight's
  coefficient block to Maxima's numbers.
- `validation/double_integrator_mintime.mac` derives the double integrator's minimum time that
  `chc.research.mintime.double_integrator_min_time` returns: the HJB residual on both sides of the
  switching curve, continuity across it, and `T(1, 1/2) = 2.62132034355964257320` by direct
  integration, which a test pins to 1e-12. It also shows `T` is only Hoelder-1/2 at the origin.
  A grid value function was tried and not added: on this plant a semi-Lagrangian value iteration
  read `T(1, 1/2)` 0.38 too high at 401 nodes an axis with the origin as the target, and with a
  ball of radius 1/20 its sup error fell at order 0.41-0.43 against the 0.5 it was held to.
- **`chc.research.effect_box`**, `box_readings`: a channel coefficient known only to an interval
  becomes one reading per corner of the box, for `minimax_allocate` and `cvar_allocate`. Regret is
  convex in the coefficients, so the worst over the box sits at a corner and the minimax split
  over the corners is the minimax split over the box. `validation/effect_box_vertex.mac` derives
  two Michaelis-Menten channels' best return in closed form and its convexity. More than six open
  intervals (64 readings) are refused.
- **`chc.economic`** (experimental), a planner for an economic value under guardrails on a
  horizon's sums. A period's value is `a_k'y_k + b_k'u_k + u_k'C_k y_k` (`BilinearValue`): what an
  outcome is worth, what a lever is worth or costs, and what a lever times an outcome is worth,
  such as a fare factor times its riders at the list fare. The outcomes are affine in the levers
  over the horizon (`AffineResponse`, an offset and a matrix, or a `LinearGaussianPlant`'s mean
  path through `AffineResponse.from_plant`). `OutcomeSum` bounds a weighted sum of the outcomes
  over the horizon, and `chc.control.LinearConstraint` rows bound the levers. `economic_plan`
  maximises the value within the box and the rows where it is concave in the levers, and refuses
  where it is not. Its `EconomicCertificate` gives the Hessian's largest eigenvalue, a duality gap
  that bounds the plan's shortfall from the best plan at any multipliers, and the plan's worst
  row violation; a refused plan has no actions, and the reason names the eigenvalue.
  `validation/economic_plan.mac` derives the closed forms the tests hold the plan to: one zone,
  two coupled zones, a guardrail that binds, the eigenvalues it refuses by, and the gap. The
  module states the decision of causaldyn-bench's Track R, a day's revenue over 8 zones and 96
  periods with the accepted share within a point of the status quo's and every factor on
  `[0.6, 2]` (ADR 0179). `prescribe` and `QuadraticCost` do not change.
- **`chc.claim`** (experimental), one reading of every certificate a decision rests on: what it
  bounds, on what object, over what scope, under which premises, and with which errors. A
  `Premise` is `checked` where the library verified it on the data, `tested` where a test of it
  was run, its p-value beside it, and `assumed` where nothing here checks it. A `Claim`'s
  `decision_use` is derived and never set: `refused` where a refusal stands (a certificate not
  evaluated or not finite, a check that failed, a test that rejected at 0.05), else
  `conditional`, with `unchecked` naming the premises not checked, else
  `certified_within_scope`. `Claim.to_json()` and `Claim.from_json()` give a strict JSON form,
  a number that is not finite written `"inf"`, `"-inf"` or `"nan"`. A `claim()` method
  (experimental) reads it off the stored fields of `DecisionCertificate`, `DitherCheck`,
  `SafetyCertificate`, `CausalPlan`, `PlanRegretBound`, `EvaluationCertificate`,
  `PlanEvaluation`, `LoggerCheck`, `DeploymentGate`, `SplitConformal`, `HorizonConformal`,
  `OmittedConfounderBound`, `MisspecificationCost`, `ExitProbability`, `LagCheck` and `LiftFit`.
  Each of the nine planted wrong certificates of `tests/mutants/chc_mutants.py` moves its
  object's claim. No stored field, record field, `SCHEMA_VERSION` or number moves: a decision
  record does not carry the claim, and a replay reads it again (ADR 0175).
- **`chc.experiment.unmoved_dither`** (experimental), the least-cost dither that moves the lever
  directions a fitted log never moved (`CausalDynamicsFit.unmoved`), at a target `channel_error`
  or at a cap on its cost `tr(C V)`. It builds the prior from the fit's channel covariance, with
  no information along the unmoved directions, and solves `dither_covariance` at the multiplier
  that reaches the target. It returns `UnmovedDither`: the covariance, its cost, the predicted
  `channel_error`, and the white dither of that error with its cost. By construction (R19): on
  CHC's log of two levers always set together, five seeds, the design costs 0.565 to 0.584 of
  the white dither's at `C = I` and 0.153 to 0.159 at `C = [[2, 1], [1, 1]]`. A second log, the
  same policy with the dither added, reads `identified=True` with no direction unmoved, at 0.989
  to 1.033 times the predicted `channel_error`, and 0.989 to 1.049 with the second lever logged
  in units a hundred times the first's. `validation/dither_unmoved.mac` extends
  `dither_covariance.mac`'s closed form to a prior of deficient rank: the Schur complement's limit
  and two optima at 40 digits (ADR 0176).
- **`Prescription.report()` prints the claims.** A "Claims" section, before the provenance, gives
  one line for each certificate the prescription carries: the decision's, the plan's error tube, the
  barrier audit a plan held under its constraints keeps, the logger check and the dither check,
  where each is present. A line says the claim's `decision_use`, why where it is refused, and the
  premises not checked, a tested one with its p-value. `explain()` keeps its meaning. No number
  moves.
- **`SKILL.md`, an Agent Skill for one decision**, also on the site as "The skill, step by step".
  Its blocks run in order: read the panel, state the graph, `prescribe`, read both certificate
  axes, evaluate from later logs, and write the record, which replays. Each step ends in the
  library's own check, and one gate reads "usable for a decision": no claim of the certificates
  the prescription carries refused, the descent converged, and the run in double precision. The
  report is `Prescription.to_json()`; where a step raises `PanelError`, `DecisionError` or
  `InfeasibleEvaluation`, it is a refusal with no schedule, the step, the exception's type and its
  words. `tests/test_skill.py` runs the blocks on a stand-in and sets seven refusals against the
  library's own verdicts. No public name and no record field moves.
- **`docs/schema/decision-record-v3.schema.json`**, the record `to_json` writes at schema version
  3, and the skill's refusal, in JSON Schema 2020-12. A test checks every record of the record
  suite against it: each conforms, and each key it declares is held by one of them.
- **`evaluate_plan` and `certify_evaluation` read a schedule by `"dr"` and `"fqe"`**
  (experimental), over episodes, as `"pdis"` does. `"fqe"` fits each step's Q backward by least
  squares on the quadratic features of `(x, u)`, exact on a linear-Gaussian loop, and is certified
  by each step's restricted chi-square of the plan's law against the logger's over those
  features; it reads no weight, so it evaluates a deterministic schedule directly. `"dr"` adds
  each step's temporal-difference residual of that fit under `"pdis"`'s weights, and is certified
  as `"pdis"` is. Both intervals are the delta method's over independent episodes, the fit's own
  influence included. Over 500 logs of 3000 episodes of five steps on the tests' market, each
  covered a schedule's value on 0.942 to 0.956 of them, nominal 0.95, at a median width 0.34 to
  0.72 times `"pdis"`'s with the model's correction trusted, its narrowest. Off the class, on a
  plant that clips the action, `"dr"` missed a deterministic schedule's value on every log, where
  `"pdis"`'s default interval held it. `Prescription.evaluate` still reads `"pdis"` alone, and no
  existing number moves (ADR 0177).
- **`chc.gate.confidence_sequence`, `betting_eprocess` and `ebh`** (experimental), the gate's
  evidence read on its own. `betting_eprocess` returns the gate's betting e-process against a mean
  after every observation in `[0, 1]`, or every block of a `BlockBatch`. `confidence_sequence`
  returns, after each, the interval of means at which neither one-sided e-process has reached
  `2 / alpha`: it may be read at every look and acted on at any. `ebh` is the e-BH the gate reads
  over its zones. In blocks both read the gate's own increments, its DEPLOY e-process at
  `delta = m` and its harm e-process at `delta_harm = -m`, so the interval is design-based.
  Over 2000 null streams of 5000, i.i.d. or blocks of AR(1) draws, it left the mean out on
  0.009 to 0.016 of them, and at `n = 1000` on Bernoulli streams it is 0.78 to 0.92 times as wide
  as the betting sequences of `ville` 0.1.0 and `confseq` 0.0.11. The arithmetic moved verbatim to a private NumPy-only module,
  `chc._eprocess`; no verdict, log record or number of the gate moves. "Confidence sequences",
  among the concepts, states what is covered and what is not (ADR 0178).

### Documentation

- **The Scopes table of "Certificates" is written from the claims.** Each row is one of the 16
  classes with a `claim()` read, from its `ClaimForm`: what it bounds, on what object, each premise
  with what it says, and the files the argument rests on. `scripts/claims_table.py` writes it, and
  a test fails when it is stale. The forms gain what the hand-written rows said and they lacked:
  `gamma_star` in `SafetyCertificate`'s, the integrator's map and the 0.95 noise level in
  `CausalPlan`'s, the canonical adjustment set and the first-order field error in
  `DecisionCertificate`'s (a premise `field_error`, assumed), the closed loops `ExitProbability`
  reads, and the arguments the gate, split conformal and the evaluation rest on. A basis also names
  the fuzzer and the tests that measure a coverage, and `PlanRegretBound`'s names
  `proofs/constrained_plan_regret.v`, which its docstring now cites. The LQ regret, the
  interference regret and the delay margin, which have no claim, keep their rows as a list under
  the table.
- **Every certificate has a claim or a reason.** A test reads the syntax tree of the stable and
  evolving modules: each public `*Certificate` class and `*_certificate` function has a `claim()`
  read, through the class it returns for a function, or an entry with its reason in
  `UNREGISTERED` (`tests/test_claim_registry.py`), 24 of them and one for the research tier.
- **An incentive budget by zone and day-part, end to end.** A case study on the plant of
  `chc.zones`, `scripts/zone_budget_demo.py`, states one decision in `prescribe`'s own words, with
  no keyword added: four incentives, four prices held at the list price, zone 0's open requests
  steered down a schedule over four day-parts, a floor under each neighbour's idle supply, and one
  `PeriodBudget` row per day-part at what the log shows the operator spending on zone 0. Six arms
  read 20 seeded logs under each matching law, and every schedule is run on the true plant: the
  adjusted fit, the unadjusted one, the shocks declared latent, an even split of the same budget,
  the logged operator, and `causal_plan` on the true plant. It prints the realised cost with 95 %
  intervals over the logs, the spend against the budget, the floors' breaches, the trusted steps,
  `gamma_star`, the planned cost against the realised one and each day-part's budget price; then
  writes the record, replays it, and prints the certificate fields float32 moves. A test holds the
  oracle under linear matching to the closed form of its convex program, within the bound its own
  descent guarantees. The plant is CHC's own, so every number is by construction. The page names
  four seams of the statement: one amount for every day-part, floors audited rather than held,
  since `budget_prices()` refuses a held plan, a state with no bound entering as
  `Constraint(lo=-inf)`, and a fit stepped by Euler's map rather than RK4's, the sampler's:
  `integrator="rk4"` at four zones outgrew 4 GB on a log of 16 days, its Newton matrix carrying
  a tangent for each of 1404 coefficients, and `prescribe` has no keyword that shrinks the
  channel's basis. On the run the page was written from, the certificate trusted no step on any of
  the 40 logs, its tube holding one step and its barrier none, and the plant bore it out: the
  adjusted schedule crossed a floor on 39 of them and paid 3.6 to 4.2 more than it planned. The
  adjusted arm lost to the unadjusted one under harmonic matching, 1.7 more on average and on 13
  of 20 logs, and won under linear matching by 1.1, an interval that holds zero; it beat the even
  split by 7.5 under linear matching and drew with it under harmonic matching.

### Fixed

- `validation/run_all.sh` fails a derivation that does not finish in time. It ignored
  `timeout`'s status, so a derivation cut off counted as complete, and SBCL can ignore SIGTERM
  inside a long simplification, so the run hung instead: `allocation_decision_weight.mac` STEP 2b
  under a local Maxima 5.50post. `timeout` now follows with SIGKILL after 30 s, and
  `RUN_ALL_TIMEOUT` sets the limit (900 s).
- **`prescribe(dither=)`'s check refuses a draw of zeros under the spline nuisance.** The
  instrument's relevance read its push as the first stage's fit of the actions less the
  nuisances' fit of that: two fits of one span of the states, in the spline's raw truncated
  powers and in the nuisances' orthonormal basis. For a draw of zeros their difference is
  rounding, and on logs of 500 transitions it reached 1.7e-14 to 3.8e-14 of the actions' size,
  above the rank cut of 64 eps, 1.4e-14. Whitened, it read relevances of 0.01 to 0.11, and the
  check tested a channel no draw instruments: 5 of 300 logs of `validation/dither_check_size.py`'s
  world at `s = 0`. The push is now the actions' fit on the first stage's columns that read the
  instrument, less their fit on its states' part, the same push but for rounding; a draw of zeros
  pushes exactly nothing, and all 300 logs are refused. At `s > 0`, on 32 logs at four strengths,
  the check's p-value, cost, its error, share and the instrumented fit are the same bit for bit,
  and each relevance moves by at most 1.7e-14 of itself. `prescribe(dither=)` stays experimental.
- **`prescribe`'s tube reads the field's error through BLAS.** The field's error as a quadratic in
  the action (`chc._decision.tube._field_quadratic`) was contracted in `np.einsum`'s own loop,
  which calls no BLAS. Over the log's rows, where `prescribe` reads the model error it solves the
  plan with, that loop held most of an adjusted decision's profile on a 40-day log of the
  four-zone plant in `chc.zones` (1880 transitions), and the incentive-budget case study ran
  past the docs job's limit a script. Two contractions now pass `optimize=True`, and the
  curvature is contracted in two steps, since einsum's path search keeps to its inputs' largest
  size and otherwise falls back to that loop. The read's three arrays move by at most 1.3e-14 of
  their largest entry and the tube by 1.2e-14 of itself; the schedule and every certificate field
  are the same bit for bit, but the experimental `tube_per_log_spread`, whose entries move by at
  most 8e-9, 1.5e-4 of one of its smallest, 5.4e-5.

### Documentation

- **Every stable name on one page.** "The stable names" lists the 158 names of the stable tier by
  module, each with the first sentence of its docstring and a link to its entry in the API
  reference. `scripts/stable_names_page.py` writes it from the modules' `__all__`, and a test fails
  when the page is stale or misses a name. `chc.plan.PriceStatus` gains the docstring it lacked.
- **The dither check's size at a weak draw.** `DitherCheck` states its size on a graph that is
  right as the logged draw weakens, over 2,000 logs at each of six strengths: 0.025 at a draw as
  large as the logger's other push, and 0.0005 to 0.001 from a tenth of it down, at a level of 5 %.
  The refusal for a draw without rank admits every draw that is not zero. The Anderson-Rubin test of
  `ivmodels` 0.10.0 on the same logs is the oracle, run apart from the library
  (`validation/dither_check_size.py`).

## [1.7.1] — 2026-12-11

A patch release of one fix, so that mixdyn can raise its floor past it.

### Fixed

- **`allocate(schedule=True)` plans a curve steep at zero spend through a fast kernel's tail.** A
  kernel of retention 0.008 carries a plan's spend into the 103 periods after it at down to
  `1e-213` of it, where a Hill of slope 0.49 has a curvature of `z^-1.51`, about `1e325`, past a
  double. The curvature of the schedule there is a sum of terms below `1e-100`, but `inf` times a
  tangent made it nan, and the Newton polish raised `LinAlgError`; mixdyn's `plan_flighting` met
  it on a posterior draw. The producer was `chc.response`'s power, whose slopes the 0.10.0 fix kept
  finite at a zero base only: a power below 0 is now read no nearer zero than the base where it
  reaches `eps * max`. A curve's own value, a power above 0, is unchanged, and so is a slope
  anywhere it is finite and below `eps * max`. The schedule's curvature agrees with Maxima's sum
  over the 107 periods at 60 digits within 6.2e-16 (`validation/response_curves.mac`, STEP 13).

## [1.7.0] — 2026-12-05

A default changes, as 1.6.0 announced, so a minor release. `GateConfig.rollback_restart` is 250
by default (*experimental*): a deployed zone's rollback reads a mixture of e-processes started
every 250 decisions after the DEPLOY, so it reads a turn long after the DEPLOY, and
`rollback_restart=0` keeps the reading of 1.6.0; ADR 0146's power and null cells are printed below
under both defaults, and no null cell exceeds `alpha_harm`. Fixed: `allocate`'s search no longer
keeps or drops a box by the last bit of its floors' sum; `RecedingHorizon` no longer compiles its
descent again at each new Python-float weight; and the research tier's
`dual_weighted_error_estimate` integrates the transition at fourth order, not first, with no rank
of P4's tables moved. Development moves to CPython 3.15 and the newest lock; no runtime floor
moves.

### Changed

- **`GateConfig.rollback_restart` is 250 by default** (*experimental*), the starts weighted as the
  drift alarm's epochs, as 1.6.0 announced, and its `FutureWarning` is gone. A deployed zone's
  rollback reads a mixture of e-processes started every 250 decisions after the DEPLOY, blocks in
  blocks, so it reads a turn long after the DEPLOY from the turn on. `rollback_restart=0` keeps
  the reading of 1.6.0 and before. The guarantee does not change: the restarted e-value is never
  below the one read since the DEPLOY less 0.1 (`validation/gate_rollback_restart.mac`), and
  Ville's inequality bounds a wrong ROLLBACK by `alpha_harm` as before. `None` is refused
  (`TypeError`). In blocks without a `rollback_baseline_share` the rollback has no evidence: the
  default is accepted there and reads as `0` does, and a `rollback_horizon` there is refused, as
  the restart it needed was. ADR 0146's 18 power cells and its 6 null cells, re-run at 400 paths
  each on 1.6.0's stream (`scripts/bench_gate_restart.py`, section `blocks`, setting `default`),
  1.6.0's default (`0`) → 1.7.0's, at `q` 0.1 / 0.2 / 0.3:
  - the lab's turn 40 blocks after the DEPLOY, rolled back within 360 blocks of it: centred
    0.3125 / 0.965 / 0.9975 → 0.315 / 0.965 / 0.9975; plain 0.0875 / 0.46 / 0.6175 → 0.0875 /
    0.4625 / 0.62; the medians stay 320 / 215 / 155 and 305 / 270 / 230 blocks;
  - order 1, 0.1 worse from the DEPLOY: centred, every path, after a median of 800 / 420 / 310 →
    775 / 420 / 310 blocks; plain, within 4000 blocks, 0.3875 / 0.6525 / 0.82 → 0.42 / 0.6675 /
    0.825, after a median of 2440 / 2130 / 1825 → 2485 / 2070 / 1800;
  - order 1, +0.1 for 100 blocks then 0.1 worse, within 1900 blocks of the turn: centred 0.895 /
    0.9975 / 1 → 0.915 / 0.9975 / 1, after a median of 1070 / 760 / 630 → 995 / 680 / 550; plain
    0.0875 / 0.20 / 0.3275 → 0.0925 / 0.2475 / 0.38, after a median of 1310 / 1355 / 1320 → 1370 /
    1380 / 1365; one path of 400 rolled back before the turn at `q` 0.3 plain, under both;
  - wrong rollbacks on order 1's null, plain and centred at each `q`: none of 400 in five cells
    and 1 in the sixth (`q` 0.3, plain), under both, at most 0.0025 against an `alpha_harm` of
    0.05.

  Each of these is the column ADR 0146 printed for `rollback_restart=250`, which the default now
  reads to the path. Per decision, measured for 1.6.0 at `rollback_restart=250`: a turn 10 000
  decisions after the DEPLOY was caught within 6000 on none of 200 paths → all 200. Neither the
  bench nor mixdyn builds a `GateConfig`, and their tests that read `chc.gate` pass on this
  release under `-W error::DeprecationWarning` (ADR 0146, amended).

### Fixed

- **`allocate`'s search keeps a box whose floors or caps spend the budget to within rounding.**
  The cut at the best plan's own rate leaves a half whose floors sum to the budget, and the test
  of whether a split of the budget fits in it was exact, so the last bit of that sum kept or
  dropped the half: in other currency units, or on a host whose kernels round differently, the
  same plan was searched in 2 boxes instead of 3. The test now allows the sum's rounding,
  `n * eps * |budget|` for `n` channels. Such a half holds one split, the one at its floors; on
  the case found the plan, its worth, bound and price read the same either way, and only `boxes`
  moved.

- **`RecedingHorizon` no longer compiles its descent again when a caller sets `lam_supp` or
  `lam_unc` to a new Python float between steps.** `equinox.filter_jit` makes a Python float a
  constant of the program, so each new weight compiled the penalised descent again, and the class
  docstring, which lists what compiles again, did not name it. `step` now hands both over as
  numpy `float64`, as `ConformalHorizon` hands over its weight (ADR 0172): after the first two
  steps a weight set anew before each step compiles nothing, and a new `lipschitz`,
  `model_error`, `noise`, `noise_persistence` or `tolerance` compiled nothing before either. No
  plan moves: at the same weights the plan is `causal_plan`'s at the Python floats to the bit, in
  float64 and float32, free and under a barrier.

- **`dual_weighted_error_estimate` integrated the transition at first order, not fourth.** Its
  RK4 read the model's closed-loop rate `a - b^2 V_xx/r` at the left node of each step in both
  inner stages, where they need it at the midpoint. For a rate that moves in time that leaves a
  local error `-a'(t_i) h^2/3`, so the scheme was first order (`validation/rk4_midpoint_order.mac`
  STEP 1; the average of the two nodes would leave `a''(t_i) h^3/12`, second order, STEP 3). The
  rate is now read off the network at each midpoint as well, and the transition is
  `_rk4_transition`. On `A(t) = f(t) M` against `expm(F(t) M)`, over 10 steps halved three times,
  the observed orders read 3.96, 3.99, 4.00 where they read 1.52, 1.35, 1.21; on the reduced
  matrix of a moving rate, against a tight-tolerance integration, 4.05, 4.03, 4.01 where they
  read 0.97, 0.99, 0.99. A path whose curvature moves is now scored to `9e-14` relative after
  Richardson's extrapolation, where it was `8e-6` off. A constant rate never moved, so the
  `2.509` of the affine path at `V_xx = P + 0.05` is unchanged. The P4 configurations (the
  anti-monotone game, eight horizons, five seeds, widths 32, 64 and 128, Adam and L-BFGS; `just
  paper-4` in `causaldyn-bench`, float32), each model scored both ways:
  - no rank moves: rank correlations `1.00` / `0.41` / `-0.67` for the estimate, the conditioned
    residual and the raw one; the estimate perfect in 28 of 30 configurations and `0.976` in the
    other two; the raw residual backwards in 15 of 15 Adam configurations and forwards in 13 of 15
    L-BFGS ones;
  - the estimate moves by at most `1.7%` of itself, at `T = 0.79` on L-BFGS width 64, seed 1
    (`942` to `926`); in the configuration of the first table, from `68.208` to `68.218` at
    `T = 0.79` and from `21.492` to `21.493` at `T = 0.76`, and its worst discrepancy from
    `0.0603` to `0.0601`: still the `6%` at an error of `72`;
  - the worst discrepancy under Adam from `0.1194` to `0.1192`: still `12%`;
  - the worst discrepancy under L-BFGS from `12.26` to `12.04`.

  Two numbers of the docstring do not reproduce at 1.6.0 with either scheme, and neither depends
  on the estimator: the tables of 2026-09-27 read L-BFGS's worst discrepancy as `80%` and
  conditioning perfect in none of the 30, where the solves at 1.6.0 read `12.26` (width 64, seed
  1, an estimate of `942` against an error of `71` at `T = 0.79`) and perfect in one (L-BFGS width
  128, seed 3). The first table's solves reproduce to its four printed digits; those tables read
  the worst Adam discrepancy as `0.1201`. The docstring now records both.

### Notes

- The development interpreter is CPython 3.15 (`.python-version`), and the single-version CI jobs
  move from 3.14 to 3.15; the fuzz job stays on 3.14, the newest CPython atheris ships wheels for.
  The lock takes the newest release of every package (jax 0.12.1 where Python 3.12 or later runs
  it, numpy 2.5.5, ty 1.2.0 among them), and every workflow action moves to its newest release.
  No runtime floor moves.
- **The programs a first `prescribe` compiles are counted.** After `jax.clear_caches()`, the
  quickstart's first `prescribe` compiled 717 programs on jax 0.12.1 and 723 on jax 0.10.2, the
  versions `uv.lock` resolves; a test holds each count as a ceiling, so a change that raises one
  says so here. A count, not a time.
- **A period in other units moves no decision, but for the barrier's audit.** The same log with
  its periods and `dt` in seconds and in minutes gives the same schedule, certified horizon,
  tube, cost and regret bound, and a channel and channel error 1/60 as large, to rounding;
  Euler's and RK4's steps scale exactly (`validation/time_units.mac`). A test planting a period
  of 0.1 in the fit fails on all three policies. `prescribe` audits and holds its bounds at a
  barrier rate `alpha = 1` per unit of time, whatever the unit, so in seconds the condition asks
  60 times less of a step: on the test's free policy at a floor of 0.8 the barrier cleared 2 of 3
  steps with `gamma_star` 10.51 in minutes and all 3 at every level in seconds. Audited at a rate
  of 1/60 per second it read 2 steps and 10.51, to the bit. The test is a strict xfail until the
  rate reads the period. Listing the levers in the other order moved nothing but on the log whose
  levers moved together, where the regret bound, a diagnostic, read 0.0183229 and 0.0183231 (a
  strict xfail too); the panel's columns in any order moved nothing, to the bit.
- **`ty` does not check `tests/`.** Run once on `tests/` at 9c78d52 with ty 0.0.109, it found
  3911 errors and 2 warnings, above the 200 a trial would fix; the count is recorded beside
  `[tool.ty.src]` in `pyproject.toml`.
- **`just mutants` exits 1 when a mutant survives**, so that a scheduled run of it fails, and
  `docs/build.sh` fails a changelog whose first section is not `## [Unreleased]`.

## [1.6.0] — 2026-11-25

A deprecation and one experimental addition, so a minor release; no parameter's default changes and
no number moves. A `GateConfig` whose rollback reads evidence and leaves `rollback_restart` unset
now warns that the default becomes `rollback_restart=250` in 1.7.0, and `rollback_restart=0` keeps
today's reading without the warning. Added, experimental: `prescribe(inner=)` hands the rounds of a
held barrier to `causal_plan`'s orthant or projected-Newton solve. `chc.allocation` and
`chc.decision` keep their engines in private packages, with every public name, record and number
unchanged. Fixed: `ConformalHorizon` over a controller with a barrier compiled the barrier's rounds
again at each new weight; it now compiles them once, and no plan moves. The rest is documentation.

### Added

- **`prescribe(inner=)`** (experimental), recorded as `inputs.inner`: how the rounds of a barrier
  held under `hold_constraints` are solved, `causal_plan`'s `inner` handed through. `"diagonal"`,
  the default, is every held plan's solve as before; `"orthant"` takes the held condition's kink
  at the log's mean action by its sides, and `"newton"` is projected Newton. Both step on the box
  alone: where the plan holds linear rows, a lever's `cap_per_step`, a budget or a combination of
  the levers the log kept at one level, its rounds take the descent, and a `WARNING` record
  (`chc_event="plan"`) says so. Refused without `hold_constraints`, as a name of no solve, and
  past Newton's 4096 actions. On the barrier test's held plan with one lever under the fit's
  absolute radius, the default rounds converged in 338 descent steps and `"orthant"` in 48, both
  certified on all 15 steps, the orthant plan 5.4e-7 costlier. `SCHEMA_VERSION` stays 3: a key is
  added and none changes meaning; a record written before it is refused by
  `Prescription.from_json`, which names `inputs.inner` (ADR 0144, amended).

### Changed

- **`chc.allocation` and `chc.decision` keep their engines in private packages.**
  `chc._allocation` holds the curves' worth, the cutting planes, the branch and bound and the three
  searches built on them; `chc._decision` holds the tube's reads and the record's JSON form. The
  code moved verbatim. Every public class and function is defined where it was, so no import path,
  `__module__`, signature, record field or number changes, and a record replays to the bit.
  `allocation.py` is 2 272 lines where it was 4 296, `decision.py` 5 443 where it was 6 747.
  `import chc` now also loads `chc._decision` and its two modules (ADR 0174).

### Deprecated

- **A `GateConfig` whose rollback reads evidence and leaves `rollback_restart` unset emits a
  `FutureWarning`**: not in blocks, or in blocks with a `rollback_baseline_share`. From 1.7.0 the
  default is `rollback_restart=250`, the starts weighted as the drift alarm's epochs. Pass
  `rollback_restart=0`, now accepted, to keep reading every decision since the DEPLOY; in blocks
  without a share the rollback reads no evidence, and nothing warns. Why: read since the DEPLOY, a
  candidate as good as the baseline for 5000 blocks and then 0.12 worse was rolled back within 3000
  blocks of the turn on 0.070 of 1000 paths, and per decision a turn 10 000 decisions after the
  DEPLOY was caught within 6000 on none of 200; started again every 250, on 0.340 and on all 200.
  The restarted e-value is never below the one read since the DEPLOY less 0.1, the later starts'
  weight (`validation/gate_rollback_restart.mac`), so no rollback comes later than that one's would
  at `1 / alpha_harm + 0.1`, 0.005 nats higher at an `alpha_harm` of 0.05. On ADR 0146's 18 power
  cells (shares 0.1 to 0.3, plain and centred, the lab's plant and the plants of order 1) it rolled
  back as often or more often, by up to 21 of 400 paths, and wrongly no more often: at most 1 of
  400 paths in a null cell, unset alike (ADR 0146, amended; `scripts/bench_gate_restart.py`).

### Fixed

- **`ConformalHorizon` over a controller with a barrier no longer compiles its rounds at each new
  weight.** A barrier's rounds weigh the uncertainty penalty by the controller's `lam_unc`, and
  held it as a static field of the module their compiled programs read. The numpy weight the hook
  hands over, which the penalised descent reads as an input, was a constant there: each new
  weight compiled the rounds' programs again, and equinox warned that a JAX array was set as
  static, which failed the plan where warnings are errors. After its first two plans
  a moving weight now compiles nothing, with a barrier as without one. A Python float `lam_unc`
  is a constant of the program as before, and no plan moves: at a fixed weight, with a barrier or
  not, and under the hook, the plans are the same bit for bit in float64 and float32.
  *Experimental.*

### Documentation

- **The barrier's drift-error room, read on 200 logs, and the default's calibration gap.** On the
  unstable drift's logs of seeds 0 to 199, each plan held and certified under the fit's own
  sensitivity at `gamma = 1.5`, the true plant stayed in the set over the certified steps on all
  200 with `barrier_drift_error`'s bound (Clopper-Pearson 0.982 to 1) and on 173 without it, 0.865
  (0.810 to 0.909): below the 0.95 the channel's radius states, since the default room does not
  carry the drift's sampling error. The default stays in 1.x: the bound shortens the certified
  steps there from 29.2 to 24.6 on average. The misspecification test keeps its rate of 0.9 on 20
  logs, the union of the room's two 0.95 statements. `certify_safety(drift_error=)` and
  `prescribe(barrier_drift_error=)` now state the gap and the bound's reach: at the held plans'
  states inside the log's spread the drift's own error was 0.71 to 0.85 of the bound, beyond it 1.45
  to 1.63 times it (ADR 0104). No value moves (ADR 0119, amended; `scripts/bench_drift_room.py`).
- **Why `PlanEvaluation` has no bias-corrected value.** ADR 0155 said the corrected value failed its
  rule; on three of the four designs the reported bias was 0.03 to 0.12 of the mean error's Monte
  Carlo error, where even an exact correction wins the comparison with probability 0.506 to 0.524,
  so the rule could not decide. The field stays out because it is `value - normalisation_bias`,
  both already fields and record keys, it has no interval of its own, and where windows persist it
  removes a half to a ninth of the bias (ADR 0095). The docstring states the groups' numbers. No
  value moves (ADR 0155, amended).

## [1.5.0] — 2026-11-25

New opt-in features, so a minor release; no parameter's default changes. Added, each opt-in or
experimental (one module in the research tier): the probe for a dynamic plan's whole decision, a
moving baseline for a switchback's design reading, a closed loop's K-step exit probability, a
pessimism weight moved by the losses it realises, a distribution-shift budget for the horizon band,
a plan's value under confounding that acts one step at a time with its breakdown `Gamma*`, a test
that keeps or re-plans after a channel moves, the nuisances' sieve chosen on the moment's score, and
a median-unbiased AR(1) coefficient for the lift fit. Fixes whose numbers move: the safeguarded
barrier rounds keep the projection where next states join (of 293 held plans, 13 cheaper and 12
certified on more steps, none worse); in the research tier, the explicit-constant certificate's
`empirical_radius` is bisected and its Lipschitz constant is bounded rather than sampled, so its
`rho`, `C` and conservatism move. The rest is documentation.

### Added

- **`chc.experiment.probe_design`** and `ProbeDesign`, experimental, also at the top level: the
  probe for a dynamic plan's whole decision. It chooses the covariance of a Gaussian probe drawn
  afresh each period in an LQR loop, at a cap on its power, so that the gain re-solved on a
  least-squares fit of `[A B]` loses the least. The criterion is Wagenmaker, Simchowitz and
  Jamieson's (ICML 2021), `Phi(U) / T` with `Phi(U) = tr(Wn Gamma(U)^-1) / 2`. The fit reads `B`
  off the probe alone and the closed loop off the state's excitation, so
  `Phi = (tr(Wn_xx Sx(U)^-1) + tr(F' Wn F U^-1)) / 2`, convex in `U`; a weight on the channel
  alone gives `dither_covariance`'s design (`validation/dynamic_probe_design.mac`). It reports the
  regret beside a white probe's of the same power, a certified gap, and what each probe adds to
  the average cost. On a two-lever plant whose gain leans on a weak, cheap lever, the design
  predicted 0.753 of the white probe's regret, and 400 runs of 2000 periods read 0.749 ± 0.018.
  At ten times the noise's power it leaves 0.942, where both static designs are no better than
  white. Closes the lifecycle's "not built" experiment design for a dynamic plan (ADR 0166,
  amending ADR 0011).

- **`read_switchback(se="design", baseline="moving")`**, opt-in, experimental: the design
  reading's moment estimator read against the reading `L` periods back, `baseline_lag`, `H` unless
  given, in place of each zone's first reading. That is the readings through `1 - S^L`, a
  lower-triangular Toeplitz filter, so the estimate stays unbiased for `tau_H` at any `L >= H`
  and its variance over the coins is Liang and Recht's eq. (2.5) of the filtered response and noise
  (`validation/switchback_moving_baseline.mac`); its plug-in reads `L` more lags. At the channel
  the noise's share of `T^2` times the variance falls by `8 ((T - L) gam_L - sum_(k>L) gam_k)`,
  `gam` the noise's autocovariance, and the lever's mean effect leaves it: the reading narrows
  where the outcome persists, ties with the first reading on white noise at the channel, and
  widens where the noise's autocovariance at `L` is negative. On `x' = 0.8 x + 2 u + eps`, i.i.d.
  `eps`, `tau_3`'s estimate over 60 periods spread 0.55 times as far, and its interval covered
  0.946 with a standard error 1.10 times its spread; on `x' = 2 u + eps`, `eps` an AR(-0.5), the
  channel's spreads 1.165 times as far. It refuses a lag below `H`, which would read the lever's
  own effect, and a run no longer than the lags its plug-in reads. The default, `"first"`, is
  unchanged (ADR 0168).

- **`exit_probability`**, opt-in, experimental: a bound on the chance that a closed loop leaves
  a barrier's safe set within `K` steps under the plant's noise, by Ville's inequality on
  Kushner's supermartingale as Cosner, Culbertson, Taylor and Ames state it (RSS 2023, Thm 5), in
  both of its forms (`validation/exit_probability.mac`). The barrier is a `QuadraticBarrier`,
  `upper - (x - c)'P(x - c)`, bounded above everywhere as the theorem needs, whose mean under any
  noise of covariance `S` is `h(m) - tr(P S)`. On a `LinearGaussianPlant` under an `AffinePolicy`
  the drift condition `E[h(x') | x] >= alpha h(x) + slack` is read exactly over every state;
  under a callable feedback, a safety filter say, at the states given. On `x' = 0.6 x + N(0,
  0.45^2)` and `|x| <= 1` the bound is 0.2025 where the exact exit probability is 0.0263 at one
  step, and 0.896 where it is 0.420 at ten. It refuses an open-loop plan (an `AffineSchedule`, a
  `CausalPlan`, a zero gain), a barrier with no upper bound and a loop on which the condition holds
  at no slack, and `certify_safety` neither reads nor returns it (ADR 0171).

- **`ConformalPessimism` and `ConformalHorizon`**, opt-in, experimental: a pessimism weight moved
  after each decision by the loss it realised, `step (loss - target)`, the conformal controller of
  Lekeufack, Angelopoulos, Bajcsy, Jordan and Malik (ICRA 2024). While its cap,
  `safe + window step (bound - target)`, has cut nothing, the mean loss after `n` decisions is at
  most `target + (cap - initial) / (step n)` on any sequence of losses; eventual safety, a weight
  of at least `safe` keeping every `window` consecutive losses at the target on average, keeps the
  cap from cutting, and a cut logs a warning (`validation/conformal_decision.mac`: every adversary
  over 10 decisions took at most 22/23 of the bound). A loss that rises again with the weight has
  no safe weight, and the weight then sits at its cap. `ConformalHorizon` sets a
  `RecedingHorizon`'s `lam_unc` to the weight before each plan, as a numpy float, so that a moving
  weight does not compile the descent again. On a plant whose gain drifts from the model's, a
  fixed `lam_unc = 0` missed its one-step prediction on 70 of 120 decisions; moved toward a target
  of 0.2, it missed on 16, within the bound of 0.24. `RecedingHorizon` does not change (ADR 0172).

- **`HorizonConformal.calibrate(shift=)`**, opt-in, experimental: a distribution-shift budget for
  the horizon's joint band. `shift=("tv", eps)` or `shift=("kl", rho)` holds `1 - delta` for every
  law of the deployed window within that total variation, or Kullback-Leibler divergence
  `KL(P || P0)`, of the calibration windows' law (Cauchois, Gupta, Ali and Duchi, JASA 2024): the
  scale is the `ceil((n + 1) beta)`-th score, `beta = 1 - delta + eps` in exact arithmetic, or
  the root above `1 - delta` of `KL(Bernoulli(1 - delta) || Bernoulli(beta)) = rho`
  (`validation/conformal_shift_budget.mac`). The radius is the caller's bound on the shift, not an
  estimate, and the library sets none. A total variation of `delta` or more, which leaves no
  finite band, and a radius whose rank passes the windows are refused, the latter with the count
  that would hold it: 19 for `eps = 0.05` at `delta = 0.1`, 31 for `rho = 0.05`. Where the lowest
  5 % of uniform scores move beyond every band, a total variation of exactly 0.05, the band at
  `delta = 0.1` held 0.90265 of 20,000 draws of 39 windows, its exact expectation 0.9, and the
  unshifted band 0.85135 (0.85). On one series the level is what the ball leaves of
  `beta - eta`: `1 - delta - eta` under total variation, less under KL. `shift=None`, the
  default, and a radius of 0 read the band as before (ADR 0170).

- **`chc.research.stepwise_confounding`**, new, research tier: a plan's value on a log with a
  discrete state and action, bounded under unobserved confounding that acts afresh each step
  (Bruns-Smith and Zhou, arXiv 2302.00662). `stepwise_robust_value` runs a robust fitted-Q
  evaluation whose step replaces the expectation of `reward + next value` by the MSM's sharp bound,
  `alpha E[Y] + (1 - alpha)` times the mean of the lowest `1 / (Gamma + 1)` of `Y`, `alpha = e +
  (1 - e) / Gamma` at the logged propensity: their `Lambda` is CHC's `Gamma`, and on one step the
  bound is `msm_worst_case_mean`'s with `propensity=` (`validation/stepwise_confounding.mac`).
  `stepwise_breakdown` bisects for `Gamma*`, the least level at which the lower value falls below a
  threshold or a baseline plan's nominal value, and reads `inf` where no level does. Both read the
  premise first, `persistence_check`'s test on the transitions' innovations within units, and
  refuse a log it rejects (`PersistentConfounding`). On a two-state plant confounded at MSM level 2
  the true value, `65/16`, lies in the bounds at `Gamma = 2`, `[31/8, 81/16]`, where the plain
  evaluation reads `41/9`; a confounder that persists with probability 0.9 is refused. The bounds
  are plug-in, with no sampling error (ADR 0173).

- **`ChannelMove.keep_or_replan(plan, level=0.05)`**, opt-in, experimental: keep a plan whose
  one-step channel moved, or re-plan on the move's estimate. It returns a `KeepOrReplan` with the
  re-solved plan, `price`'s two expectations, and a one-sided test of the null that re-planning
  does not pay, `d' W d <= tr(W S)`. The re-solve runs `causal_plan`'s descent on the plan's
  one-step map plus the estimate times the action taken: the map the decision weight perturbs,
  under RK4 and Euler alike. The test reads `keep - replan` against the null's least favourable
  law, all of `tr(W S)` as noncentrality on `W S`'s largest eigenvalue, by Imhof's inversion,
  which now takes noncentralities (`validation/keep_or_replan.mac`). It holds for one read at
  levels up to 0.2, where a scan of 154 spectra found that law the heaviest; it is not
  anytime-valid. On ADR 0019's budgeted plan, at 0.05, it re-planned on 2%, 3.5%, 21.5% and 91.5%
  of the logs of 30, 100, 400 and 1600 decisions and lost 0.102, 0.099, 0.084 and 0.0124, where
  keeping lost 0.095, always re-planning 0.184, 0.080, 0.024 and 0.0060, and comparing the two
  prices 0.149, 0.100, 0.043 and 0.0060. A Wald test on `keep_error` re-plans with probability
  0.0029 at a nominal 0.05 on one direction, and is not shipped (ADR 0167).

- **`fit_causal_residual(nuisance_choice="score")`**, opt-in, experimental: the three nuisance
  sieves of ADR 0120 read by the logs of the out-of-fold mean squares of the action's residual and
  of the moment's score, the target's residual less its fit on the action's, each column in its own
  units (`validation/sieve_choice_score.mac`). The default reads the target's own residual over
  its variance, where the channel times the action's noise drowns a push the polynomial misses:
  on `x' = -7 x + 8 u + 3 tanh(2 z)` it chose the spline on 28 of 60 logs, the score's rule on 60,
  and the channel's root mean square miss fell from 0.029 to 0.00083 under Euler and from 0.045 to
  0.0012 under RK4. On ADR 0120's designs no scatter moved by more than 1.4 of its paired errors.
  The default, `"prediction"`, is unchanged (ADR 0165). ADR 0165 also measures the media-mix
  plant's 1.07 against its true nuisances: the polynomial misses them, 0.70 of the sales row's
  noise variance and 0.27 of the spend's, yet its channel scattered 0.989 times the oracle's,
  because its misfit of the spend's clipped mean stays in the action's residual as variation the
  moment reads; the spline, which holds it, pays the estimation's 6 to 7 % and wins none of it
  back.

- **`fit_lift(ar_estimate="median_unbiased")`**, opt-in, experimental: the AR(1) coefficient of
  each test's noise read off its exact law (Andrews 1993, carried to the fit's residual maker) in
  place of iterated least squares, which reads low. The least-squares coefficient of the
  independent fit's residuals is a ratio of quadratic forms in the noise, whose law at each `rho`
  Imhof's (1961) inversion reads; the estimate is the `rho` at which that law has the statistic as
  its median, and `LiftFit.ar_interval` the exact equal-tailed interval at the fit's `level`
  (`validation/lift_rho_median_unbiased.mac`). The gaps are then fitted once through the
  Prais-Winsten transform at it. On a model linear in its parameters, four tests of 16 periods
  and 2000 draws a coefficient, the median bias was +0.002, +0.005, +0.001 and -0.003 at 0, 0.3,
  0.5 and 0.8 against the iterated reading's -0.032, -0.027, -0.026 and -0.014, and the 90%
  intervals covered 0.8975 to 0.907. On `fit_lift`'s go-dark worlds, 400 a coefficient, where
  the reading is first-order, the mean bias fell from -0.015..-0.025 to -0.007..+0.007 and the 90%
  intervals covered 0.870 to 0.892 (Monte Carlo SE 0.015); the channel's intervals and the check
  moved by at most 1.3 points. The default, `"least_squares"`, is unchanged (ADR 0163). The
  library's Imhof inversion now reads weights of either sign; its callers, all with non-negative
  weights, move by rounding only.

### Fixed

- **`causal_plan(outer="safeguarded")` keeps the projection where a barrier's next states join.**
  Where the safeguarded rounds stopped at the penalty's ceiling, the next states that then joined
  started their rounds at it, and the first of those could step to a far point of the condition,
  from which no projection held every step: on an unstable drift held under a `ChannelSensitivity`,
  40 of 91 start states near zero ended certified on 27 to 29 steps of 30 (ADR 0156). At each join
  of next states after a set of rounds the plan is now projected onto the held columns and the
  result kept as a candidate, by the rule the rounds' other candidates follow: more certified
  leading steps, or every step and a lower cost. The rounds go on from where the columns joined,
  step for step as before. On the 91 start states 36 plans move from 27 to 29 certified steps to all
  30 (30 plans under jax 0.4.30), none to fewer and none to a higher cost at the same steps. Of the
  293 plans held at a barrier in the library's planning tests, solved under the safeguarded rule, 12
  are certified on one more leading step and 13 cost 0.07 % to 4.3 % less on every step; the other
  268 are the same plans, and no status moves. Taking the projection in place of the rounds' plan,
  the candidate ADR 0156 named, made two plans certified on all 30 steps 0.87 % and 0.76 % costlier,
  and 56 of the 293 costlier by up to 3.8 %. The default rounds, `outer="halved"`, give the same
  plans bit for bit. A debug record, `chc_event="barrier_join"`, reports each join (ADR 0169,
  `validation/barrier_far_point_costs.mac`). *Experimental.*
- **`ce_explicit_constant_certificate`'s `empirical_radius` is bisected, not read off its
  multiples.** It was `rho` times the first multiple of the sweep, 0.25, 1, 4, 10, 20, 40 or 80,
  at which a draw destabilised the true plant, which brackets the first unstable radius from above
  only, by up to the step to the next multiple. On the scalar plants `(a, b, q, r)` =
  `(1, 1, 1, 1)`, `(1.2, 0.5, 1, 1)` and `(0.5, 1, 1, 0.1)` it read 10, 4 and 4 times `rho` where
  the loop first fails at 4.518, 3.277 and 2.327 times it (`validation/ce_explicit_constants.mac`
  STEP 9, every real root of the crossing polynomial); the third plant's loop is stable again past
  1.891, so no multiple from 10 up sees it fail. Each failing draw's direction is now bisected from
  the true plant to the least radius known to fail, to `1e-6 rho`, and the failing end kept; the
  three plants read their exact radii to that width. On the defaults `empirical_radius` moves from
  1.10418 to 0.859676 and `conservatism` from 20 to 15.571; every other field is bit-identical
  (ADR 0162).
- **`ce_explicit_constant_certificate`'s Lipschitz constant is a bound over the ball, not a
  sample.** `rho` and `C` rest on `||Khat - K|| <= L_K ||dB||` at every `dB` of the ball, and
  `L_K` was a maximum over sampled directions, which can only fall short of the supremum. On four
  plants with three or four states it did: along the top direction of the gain's derivative the
  ratio at the certified `rho` exceeded it, 1.822 against 1.760 on a 4-state plant and 0.855
  against 0.727 on a 3-state, 2-input one. `L_K` now comes from a non-local perturbation bound on
  the gain in the manner of Konstantinov, Petkov and Christov (1993) and Sun (1998): the first two
  Taylor terms computed as operators, the remainder held below the least positive root of a
  polynomial majorant along `B + t dB` (`validation/ce_gain_perturbation.mac`). `l_k_local` is
  the derivative's norm, computed; `l_k_ball` the bound at `rho` over `rho`; both Frobenius'. The
  new field `bound_radius`, after `rho`, is the largest radius at which the bound exists, and
  `rho` stops there; nothing sampled replaces it past that radius. On the defaults `rho` moves
  from 0.055209 to 0.036939, `l_k_ball` from 0.5672 to 0.8478, `C` from 136.52 to 304.96,
  `l_k_local` from 0.547654 to 0.547770, `empirical_radius` from 0.859676 to 0.859629 and
  `conservatism` from 15.571 to 23.271. On the scalar plant `(0.5, 1, 1, 0.1)` the loop's failing
  window, 4.56 to 7.95 times the new `rho`, falls between the default multiples, and
  `conservatism` reads 80 (ADR 0164).

### Documentation

- **`chc.reachability`'s `valid_cbf` reads the barrier condition at the grid's nodes, and says
  so.** `BarrierReachabilityGap` and `HigherOrderBarrierGap` said the condition held "at EVERY
  point" of the set, so the theorem applied; both gaps evaluate it at the nodes of their grid only,
  and solve the tube on the same nodes. No margin read off the nodes can make the claim true: on a
  21-node grid a smooth bump of radius 1/25 inside one cell leaves the barrier's value, gradient
  and Hessian at every node those of `h = 1`, and both gaps read `valid_cbf` and `ok` True, while
  the condition's residual is -46.9 between nodes and the drift carries a state where `h = 1` into
  a hole where `h = 1 - 4/e` (`validation/reachability_grid_blind.mac`). The fields, both
  functions, the module, `chc.research.sensitivity`, `docs/modules.md`,
  `docs/concepts/certificates.md` and `scripts/reachability_demo.py` now state the grid claim
  (ADR 0161). No value moves.

## [1.4.0] — 2026-11-21

A public status moves, so a minor release. A held barrier's rounds read `infeasible` only at a
first-order point and `no_progress` where they stalled, and their penalty's ceiling is an exact
count of growths. Fixes whose numbers move, each with its size below: `delay_estimate`'s `lo` and
`hi` hold the delay; `prescribe(dither=)`'s check holds the adjustment set's push in its
instrumented drift, so its p-value, cost, noise and share move wherever that set is not empty;
`fixed_point` reads a float32 solve at its rounding as converged; the banded fold design solves
the matrix it is given. One opt-in, experimental: `Prescription.evaluate(interval="jackknife")`.
`fit_causal_residual` warns on periods no two of which are one step apart. The rest is
documentation, each item with its measurement.

### Added

- **`Prescription.evaluate(interval="jackknife")`**, opt-in: both intervals read from the jackknife
  over the units in place of the bootstrap's draws. Each unit is left out in turn and the
  evaluation run again on the rest, each leave-out certified against `min_effective` scaled to the
  windows it keeps; the spread is CV3 about the estimate and the interval Student's `t` with the
  units less one (MacKinnon, Nielsen and Webb 2023), `degrees_of_freedom` the units less one,
  `bootstrap` None, `settings.interval` in the record. A leave-out the certificate refuses refuses
  the evaluation. On 2000 panels of 30 units of ten windows it covered 0.938 and 0.919 for the
  plan's value on the two-state market and the one-state unit where the bootstrap covered 0.917
  and 0.895, and 0.944 and 0.944 for the difference against 0.923 and 0.924, 1.08 to 1.13 times as
  wide: the best of twelve readings measured, and still short of 0.95 for the value. The default
  is unchanged. `chc.evaluation.UnitInterval` names the two readings. *Experimental* (ADR 0160).

### Changed

- **A held barrier reads `infeasible` only at a first-order point.** `causal_plan`'s barrier rounds
  read `infeasible` where their penalty reached its ceiling with some step still short of the
  condition after a round that stopped on its own rule, whatever the plan's first-order check
  said. That round's descent stops where no step buys its share of an objective the penalty
  inflates, so a stall read as a condition no plan meets: on an unstable drift held under a
  `ChannelSensitivity` with `outer="safeguarded"`, a round at a shortfall of 14 took no step, at
  a stationarity of 0.87 against a tolerance of 1.4e-6, and read `infeasible` of a condition
  SLSQP meets at every step. The rounds now read `infeasible` there only where the plan's
  stationarity is within its tolerance, as `converged` requires, and `no_progress` where it is
  not: the rounds stalled, which says nothing of the condition (ADR 0156). On a model holding a
  curve that starts convex the plan keeps that status, not the relaxed plan's. Of 293 plans held
  at a barrier in the library's planning tests, six move from `infeasible` to `no_progress`, five
  of them the same plan as before, and no status moves to or from `converged`; under
  `outer="safeguarded"`, 13 of the 100 plans of the misspecification barrier tests do, among them
  two integrator plans that read `infeasible` on 7 certified steps of 12 and now `no_progress`
  on 8. A true infeasibility can move as well: on a position held at relative degree 2, the
  lockfile's jax ends `no_progress`, jax 0.4.30 `infeasible`, and the audit certifies no step
  either way.
- **The rounds' penalty ceiling is a count of growths.** They gave up where the penalty times ten
  would pass 1e8 times its start, which compared seven chained growths with a product equal to
  them in exact arithmetic, so rounding decided between seven growths and eight: 25 and 19 of 44
  start states near zero on that drift. The rounds now grow the penalty eight times, to 1e8 times
  its start, wherever the ceiling stops them. Of the 293 plans it moves three: that position, by
  24 descent steps, and two start states of the drift, one certified on 29 steps of 30 where it
  was on 28, at a cost 0.56 % higher, the other 0.10 % cheaper.
- **`fit_causal_residual` warns where no two of its `periods` are one step apart.** Periods are
  whole numbers of steps, and the cosines read every step of the span, a step no transition
  starts in holding no score. Periods counted in a finer unit than the step, as days of a weekly
  log, were read silently as a span that many times longer; the fit now logs a WARNING naming the
  least spacing (`chc_event` `fit_period_spacing`). It does not refuse: a log in steps whose
  transitions are never adjacent is read correctly so. A log with gaps of which some two periods
  are one step apart reads without it, and no number moves.

### Fixed

- **`chc.games.fixed_point` reads a float32 solve at its rounding as converged.** `converged` was
  `residual <= tol`, and the default `tol = 1e-6` is 8.4 float32 epsilons, below the rounding of a
  relative residual: on the logs of `SharedStateMarket(seed=0..29)` 88 of 24,000 solves of the
  drivers ended at up to 2.0e-6, 16.6 epsilons, and read False on drivers at the float64
  equilibrium to rounding. The flag now reads the residual against `max(tol, 64 eps)`, `eps` the
  solve's dtype's; in float64 that is `tol` for any `tol` from 1.4e-14 up. The iteration still
  stops at `tol`, so no iterate, log or plan moves a bit. `SharedStateMarket` reads the flag in
  place of its own floor of the same value (ADR 0157).
- **`delay_estimate`'s `lo` and `hi` bound the delay, not only the response's peak.** They were a
  percentile bootstrap interval of the peak's location, which carries the peak's spread and not its
  distance from the delay: a delay between two samples peaks at the nearer one, up to half a step
  from it, and on a sharp peak every resample peaks there too. On `DelayOscillationTask`'s log, a
  delay of 3.33 steps, the interval was `[0.9, 0.9]` beside the true 1.0 (`[0.936, 0.959]` refined)
  and held the delay on 0 of 400 seeds; at a delay of 6.67 steps, on 0 of 400 too. The ends are now
  the whole steps the resampled peaks reach at the two percentiles, widened by half a step on each
  side and cut at zero (`validation/delay_interval_resolution.mac`): `[0.75, 1.05]` there, which
  held the delay on 400 of 400 seeds at both delays, refined or not, and on 200 of 200 at each of 15
  delays from 3 to 4 steps and at 6.67. The premise, that the delay lies within half a step of the
  step the response peaks at, is stated. The interval reads the whole step whether `refine` is on or
  not, and `lag` and `delay` do not move. A sharply identified lag no longer returns `lo == hi`.
  `DelayOscillationTask`'s delay-aware arm designs for the minimax over the wider interval, 0.769 of
  the delay, and its regret moves from 0.007 to 0.11 against the oracle's cost of 0.57. ADR 0158.
- **`prescribe(dither=)`'s check no longer rejects a right graph for a covariate that persists.**
  The instrumented fit conditioned on the states alone, its drift included, while the plan's fit
  holds the adjustment set's push in its drift. A covariate that persists leans on the state,
  since its past pushed it, so the instrumented drift read that lean into its slope, and the
  contrast priced the gap between the two drifts as a miss. Under `rk4` the drift also moved the
  instrumented channel, through RK4's growth factor. On `x' = 0.9 x + 0.5 u + 0.8 w + e`,
  `u = w + eta`, with `w` AR(0.9) and held by the graph, the lean is 0.154 of `w`'s push over five
  transitions a unit (`validation/dither_persistence.mac`), and the contrast rejected the right
  graph on 57 of 200 logs at 5 %. The instrumented fit's drift now holds the adjustment set's push,
  as the plan's fit's does, and its moment still reads the states alone: 1 of 200. On
  causaldyn-bench's persistent-confounder world, 200 panels a persistence, the true graph's
  rejection at 5 % reads 0.035, 0.010, 0.040 and 0.030 at a persistence of 0, 0.5, 0.8 and 0.95,
  against 0.000, 0.000, 0.085 and 0.265 before. The plan, its fit and its certificate do not move.
  The check's p-value, cost, noise and share move wherever the adjustment set is not empty
  (ADR 0159). `prescribe(dither=)` stays experimental.
- **`chc.research.regret.optimal_fold_partition`'s banded route solves the matrix it is given.**
  The circulant's band was cut where a weight fell to `1e-10`, so a spillover weight below that
  but above rounding left the band, and the dynamic program solved a truncated matrix and reported
  its objective: on a 10-unit cycle with spillovers `(1, 0.25, 1e-9)` at `x = 0.125` it read
  `12.000000000625` for a fold whose same-fold mass is `12.000000001625`, against the optimum
  `12.000000001375`. The band now keeps every offset above the rounding of the largest weight, and
  `objective` is the returned fold's mass on the full matrix.

### Documentation

- `sensitivity_analysis`'s robustness value is shown to be the `R^2` that moves the estimate by
  `q` of itself whatever the noise, so it reads the classical `t` under `robust=True` as well, by
  design: the confounding's move is least squares' algebra, and no standard error enters it
  (`validation/robustness_value_ovb.mac`). On 150 rows whose noise grew with the action, a
  confounder built at the reported value moved the estimate to nothing at `q = 1`; one built at
  the value the HC3 `t` would give left 0.46 of it. No number moves.
- `discover_lagged_parents`' false-edge figures are re-measured on the exact partial-correlation
  `t` that 1.2.0 adopted, by a script that reads them, `scripts/bench_discovery_false_edges.py`:
  0.96 % and 0.94 % of the candidates that are not parents entered, and 26.2 % and 26.8 % of the
  graphs of 300 and 1000 steps held a false edge, where Fisher's `z` read 26.4 % and 27.0 % on the
  same series. The docstring's 26 % and 27 % stand.
- `PlanEvaluation.normalisation_bias`'s closed form has its derivation in the repository,
  `validation/normalised_weights_bias.mac`: the ratio's first-order bias checked exactly on a
  two-point law, and the two-step number `tests/test_evaluation.py` pins, 0.006124667009156650510,
  as one Gaussian integral over the path in exact rationals. `value` stays the self-normalised
  estimate, with no bias-corrected field (ADR 0155).
- `DitherCheck` and ADR 0139 say why the check's power sits below the one-degree closed form
  (0.39 and 0.875 against 0.64 and 0.975 at `c = 0.15` and `0.27`). On 400 logs each the
  contrast followed the closed form, and the channel's level alone rejected 0.60 and 0.99. Priced
  in the plan's regret over all four parameters, with their covariance known, the test rejected
  0.54 and 0.905. Reading that covariance off the one log, as the largest of three reads, reads
  `tr(W S)` 1.4 to 1.6 times high and takes the rest. That read keeps the size at 0.025 where the
  known covariance gives 0.045. `scripts/bench_dither_power.py` measures each step, and
  `validation/dither_hausman.mac` STEP 5d gives the contrast's closed-form standard error.
- `Prescription.evaluate` states its unit bootstrap's coverage at 30 units of ten windows on 2000
  panels a plant: 0.917 and 0.895 for the plan's value on the two-state market and the one-state
  unit (Monte Carlo SE 0.006 to 0.007), 0.923 and 0.924 for the difference, the draws' spread 0.89
  to 0.93 of the estimate's. The 500 panels it quoted, 0.914 and 0.880, are the first 500 of these,
  reproduced to the bit. Student's `t` with the units less one, CR2 with it, the bootstrap-t and
  the wild cluster bootstrap restricted to the value tested (Rademacher's and Webb's weights) were
  measured on the same panels beside the corrections it named; none restored 0.95 for the plan's
  value on either plant. Docs only; no value moves. Since 0.19.0.

## [1.3.1] — 2026-11-18

### Fixed

- **`CappedExplorationPolicy.predicted_mass` is the optimum where the balance skips a round
  boundary.** `_self_consistent_mass` returned the balance `sqrt(K (T - n)/(A c)) - I0/c` of the
  first round `n` whose prefix sum reaches it, also where that balance lies below the mass the
  fill delivers before round `n`. There the cost falls up to that boundary and rises after it, so
  the boundary is the optimum. At `A = 1`, `K = 4`, `c = 1`, `I0 = 1`, `T = 3` and `cap = 3/2` it
  read `1` against the optimum `3/2`, and at the defaults, `T = 10**5` and `cap = 0.01` it read
  `60.729756` where the policy stops at `60.73`. `exploration_mass`, `cost` and the schedule were
  already the optimum and do not move.
- **The constant-cap quadratic is documented as a relaxation, not as the stopping mass.**
  `capped_exploration_policy` called the root of `A w^2 + (K/cap) w = K c T + K I0/cap` the exact
  mass and `S*/cap` the exact block length. The quadratic reads the stopping round as `S/cap`, but
  the round that delivers `S` is the integer `ceil(S/cap)`, and the exact mass lies between the
  quadratic's roots at the horizons `T - 1` and `T` (`validation/capped_exploration_schedule.mac`
  STEP 9). With the item above's `A`, `K`, `c`, `I0` and `T`, at `cap = 100` the optimum is
  `sqrt(8) - 1 = 1.828427` and the root is `2.449928`; at `cap = 4/5` the optimum is the schedule
  `(4/5, 1/5, 0)` at cost `83/9`, and the root is `1.321825`. The ceiling `K/(2 A c cap)` on what the cap-free form over-states holds
  for the relaxation; the exact mass's gap can pass it at a finite horizon, `0.635674` against
  `0.02` at `cap = 100`. Tests that compared the mass with the root to within one cap now check
  that bracket, and a new test checks the mass against a brute-force minimum over the box of
  per-round actions on horizons up to five.

## [1.3.0] — 2026-11-07

Two opt-in settings, the directional DLM form under sign constraints, the marketplace default
1.2.0 announced, and fixes. The barrier's room may read a bound on the drift's error, and a held
barrier's rounds may rest a one-lever action on the radius norm's kink; both are off by default,
every number to the bit as in 1.2.0. Numbers that move, each with its size below: the default
marketplace plan (`pessimistic_equilibrium_allocation` plans on `objective="expected"`, and refuses
a `response` there), `planned_cost_bias`'s bias (the two ways' sums read whole), the clustered
`t` and p-values of `interference_check` and `lag_check` and `estimate_network_effects`' clustered
errors at rounding (one private module reads every robust covariance), and the DLM on a model that
repeats a term. No name is removed or renamed.

### Added

- **`constrained_sample` takes the directional form, and the multiplicative one where its
  evolution variance is a variance** (`chc.dlm`, experimental). Up to 1.2.0 it refused every form
  but `"additive"`, the one that leaks, because its Gibbs blocks assumed an evolution that keeps
  the blocks apart, so holding a channel to a sign forced that form. `W_t` depends on the design,
  not on `y`, under every form, so the three blocks stay; the other states' draw given the
  constrained paths now conditions their innovation on the constrained ones: their evolution adds
  `K_t (c_t - c_(t-1))`, `K_t = W_uc W_cc^-1`, and its variance is `W_uu - K_t W_cu`
  (`validation/dlm_constrained_conditioning.mac`). On a level beside a drifting coefficient held
  while idle and a static one, eight steps with the variance learned, the directional form's
  draws match rejection from 1.5 million `backward_sample` draws within 1.6 Monte Carlo standard
  errors in every mean and 0.8% in every standard deviation, over five seeds; drawn without the
  coupling, the level's means missed by 5.6-6.4. With every discount 1 the directional draws
  equal the additive ones to `1e-12`, and the additive draws are unchanged to the bit. A
  multiplicative step whose `W_t` has a negative eigenvalue (blocks whose discounts differ, once
  they correlate) is refused naming the form, and so is a step whose `W_t` moves two constrained
  coefficients only together, as the directional form's does for two columns held constant, or at
  zero, beside a level alone (ADRs 0121, 0042).
- `certify_safety(drift_error=)`, `BarrierConstraint.drift_error` and `SafetyCertificate.drift_error`
  (experimental): the barrier's room may read a bound on the drift's error. The deviation tube
  carries it beside the channel's radius, a constant added to the field at every stage as the
  channel's error is, `e_{k+1} = ||dF/dx|| e_k + ||dF/dc|| (Delta_k ||D^+ (u_k - c)|| + drift_error)`,
  so a certified step also holds a plant whose drift is within it of the model's: exactly where the
  model is affine in the state and the error does not move with it (`validation/barrier_deviation_tube.mac`
  (5) to (7), RK4 and Euler), to first order in the tube's width where it does. The condition, and
  `gamma_star` with it, still read the model's drift. None reads the channel's error alone, every
  number to the bit as in 1.2.0; a negative or non-finite bound is refused (ADR 0119 amended, ADR
  0111 amended).
- `prescribe(barrier_drift_error=True)` (experimental), `DecisionCertificate.barrier_drift_error`,
  its record key `certificate.barrier_drift_error` and `inputs.barrier_drift_error`: the held
  barrier and the audit read the fit's `drift_error` times `t sqrt(n)`, `t` Student's at 0.975 on
  the channel's degrees of freedom and `n` the states, a bound read at the log's rows, not at the
  plan's states. The report says so in the barrier's line. Off by default; refused without a
  constraint and on a fit that gives no drift error. `SCHEMA_VERSION` stays 3: keys are added and
  none changes meaning. A record replays on the release that wrote it (ADR 0145): one written before
  the key is refused by `Prescription.from_json`, which names `inputs.barrier_drift_error`. On 20
  logs of an unstable drift (`xdot = 0.5 x + u`, a hidden confounder at `Gamma = 1.5`, RK4, each
  plan held under the fit's own sensitivity and a bound of 0.185 to 0.192), the true plant stayed in
  the set over the certified steps on all 20, least `h` +0.72, where without the bound it left on 1,
  least `h` -0.09. The price is the certified steps on that drift: 24.85 of 30 on average, where
  they were 29.95; by log 28, 25, 19, 22, 22, 20, 28, 26, 25, 26, 23, 22, 26, 24, 29, 28, 25, 21, 30
  and 28, where they were 30 but on one log 29; the cost 5.7 % higher on average (1.4 % to 11.5 %),
  and 5 of the 20 plans end `infeasible` where all ended `max_iterations`. On a stable drift (-1)
  every plan was certified on all 30 steps either way, at a cost 0.43 % higher on average (0.01 % to
  1.30 %). A plan held without the bound and only audited with it keeps about half its steps: 15.90
  on average on the unstable drift (14 to 17), 18.90 on the stable one (14 to 27).
- `causal_plan(inner="orthant")`, `RecedingHorizon(inner="orthant")` (experimental) and the value
  `"orthant"` of `InnerSolve`: a held barrier's rounds step by projected Newton with the radius
  norm's kink at the barrier's centre taken by its sides. Under a radius, a step's condition and the
  deviation tube both read `||D^+ (u - c)||`, which has a kink at `c`; the rollout's derivative
  reads no slope there and Newton's model no curvature, so a plan whose optimum rests actions on
  `c` stalled under both the default descent and `inner="newton"`. On a step with one lever, the
  orthant rounds cut each action's box at `c` on its side, let an action on `c` leave only toward a
  side where the round falls, and read the plan's first-order check there by the norm's
  subdifferential (`CausalPlan.stationarity` is the smaller of that reading and the masked one).
  On an unstable drift held under the fit's own `ChannelSensitivity` (three logs, 30 steps), the
  plans end `converged` 6.3e-8, 8.0e-8 and 4.2e-8 above SLSQP's cost, certified on all 30 steps,
  in 91, 2 814 and 1 880 descent steps, with 27, 27 and 29 actions on zero as SLSQP's; the default
  rounds end `max_iterations` 0.17 %, 1.54 % and 0.32 % above it, Newton's 0.69 %, 0.21 % and
  0.52 %. At 100 000 steps they return the same plans. With several levers a step, or no radius,
  the rounds are `inner="newton"`'s, bit for bit. It ships opt-in: of 227 plans the planning tests
  hold at a barrier it left 36 within 1e-9, made 90 cheaper at the same certified steps (up to
  81 %), certified 6 on more leading steps and none on fewer, and ended 67 `converged` that ended
  `max_iterations`, but made 95 costlier at the same certified steps, 93 that end `converged` by at
  most 7.5e-7 and two oscillator plans at a budget of 10 steps by 5.4 %. The default stays
  `"diagonal"`, every number to the bit as in 1.2.0 (ADR 0144 amended).
- `pessimistic_equilibrium_allocation` warns (`UserWarning`) where it plans through a fit whose
  `lack_of_fit` is below 0.01, as `fit_equilibrium` warned, and names the zones it holds at zero
  incentive with the attractiveness the fit read for each: on one log outside the fitted class the
  fit read −1.5e12 for such a zone, and its own warning names no zone.

### Changed

- **One robust covariance.** The small-sample factors, the clusters' sums (one way, two ways
  less their intersection, less any part below nothing), the periods' cosines and the degrees of
  freedom of the `t` read off them were stated in six places; one private module now reads them
  and returns each covariance with its kind, its number of independent terms `G`, its factor and
  its `df` (ADR 0053 and ADR 0062 amended). Each reader keeps its factor: CR1's
  `G / (G - 1) (N - 1) / (N - k)` for the channel's error and `estimate_network_effects`,
  `G / (G - 1)` alone for `interference_check`, `lag_check`, `persistence_check` and the tube's
  noise mean, `N / (N - 1)` over each arm of `shadow_price_effect`'s contrast. The channel's error,
  its influence, the tube's noise read, `persistence_check` and every HC3 error read to the bit what
  1.2.0 read. Where a copy took the factor at another point of the product, numbers move at
  rounding: `interference_check`'s and `lag_check`'s `t` and p-values and `shadow_price_effect`'s
  contrast covariance by at most 6 float64 eps; `estimate_network_effects`' clustered errors by 4
  float64 eps, and by up to 4e-7 of themselves in float32, where each cluster's scores are now
  summed in another order.
- **`chc.misspecification.planned_cost_bias`, and with it `prescribe(planned_cost_bias=True)`,
  read the two ways' sums whole** (experimental). A fit clustered two ways, as `prescribe` fits a
  panel of more than one unit over more than one period, gave the bias the two ways' covariance
  with its part below nothing taken away, as the channel's error reads it. Taking that part away
  adds a covariance to `S`, and the bias is linear in `S`: on 600 logs of 20 units over 4 periods
  the bias averaged +0.0079, 1.169 times the +0.0068 that `S` the parameters' covariance across the
  logs gives, 2.44 paired standard errors above it, and each dimension at its own small-sample
  factor read the same +0.0079. Read whole it averages +0.0071, 1.041 times, 0.58 standard errors
  above; it moved on 546 of the 600 logs. The quickstart's bias moves from +2.8435e-5 to
  +2.9763e-5. `bias_upper` keeps the clipped reads and is now the largest of them and the bias,
  never below it: the whole sums' bias was above every clipped read's on 37 of the 600 logs. Its
  quickstart value, +3.263e-5, does not move (ADR 0088 amended).
- **`pessimistic_equilibrium_allocation` plans on `objective="expected"` by default**, the flip
  1.2.0's warning announced. Called without `objective` it maximises the completions the fitted
  equilibrium expects under its own uncertainty, which reads no response. `response` defaults to
  None and may be left out; under `"expected"` a response given is refused with a `ValueError`
  naming it, so a call written for 1.2.0's default, a response and no `objective`, stops rather
  than return a plan that ignored the response. `objective="tilted"` with a response plans as
  1.2.0's default did, by the same code. Why: against the tilted plan the expected plan won more
  of the exact oracle's lift on markets 0-29, logs of 400 blocks: 0.971 against 0.948 in float64
  (more on 14 markets, less on 1, by 0.018) and 0.984 against 0.941 in float32 (more on 20, less
  on 1, by 0.015); on logs of 50 blocks 0.914 against 0.815 (more on 24, less on 2, by 0.031);
  never less than the naive plan, with no radius to choose. Outside the fitted class, where the
  fit warns, over 100 logs of 400 blocks with the attractiveness fixed while the demand moves, it
  won 0.88 on average against 0.76, at worst 0.71 against −1.19 (more on 46 logs, less on 8, by
  0.059 at most), with the fix below. It needs the fit's covariance: a hand-built
  `FittedEquilibrium` without one, or a fit whose sandwich is singular, is refused under the
  default where the tilted objective planned through it; pass `objective="tilted"` there
  (ADR 0137 amended).

### Removed

- The `FutureWarning` `pessimistic_equilibrium_allocation` emitted when called without
  `objective` (1.2.0): the default it announced is in place.

### Fixed

- **A term in two blocks of a single DLM is held, and logged** (`chc.dlm`, experimental). Two
  level blocks, a level beside a trend's, or one harmonic of a period in two seasonal blocks are
  read by every row only through their sum, so one copy minus another is read by no row. 1.2.0
  searched only a `GeoDLM` stack's national terms beside the geos' copies, so the directional
  form discounted these as if read: two levels at 0.95 failed with `FloatingPointError` at step
  421 of 1500, and a one-geo stack with a national level and harmonic beside its own differed from
  `forward_filter` on the same blocks by 0.87 of the largest covariance entry. `forward_filter`
  now finds them from the blocks, and `forward_filter_geos` finds them within the national blocks
  and within each geo's regional ones too; both log them as a warning (`chc_event="dlm_unread"`;
  `dlm_geo_unread` keeps its 1.2.0 meaning, a national term beside the geos' copies). The
  directional form holds them: the two levels run 1500 steps with what the filter knows on their
  difference at the prior's to `1e-10`, and a one-geo stack equals `forward_filter` on the same
  blocks to `1e-14` under every form. The additive and the multiplicative form grow them by
  `1 / delta` a step and refuse the step where the posterior's correlation eigenvalues span
  `1e13`, as before (the multiplicative form's refusal on 1.2.0's twin geo stack at step 448
  stays). Models with no repeated term filter as before, to the bit (ADR 0046).
- **The expected objective no longer reads a zone whose share underflows as holding drivers.**
  The drivers' closed-form Jacobians read each zone's share as `drivers / mass`, but the
  equilibrium solve stops at its tolerance, so a zone whose logit share is 0 kept drivers of
  that order, and the Jacobians multiplied them by the zone's value. On one of 100 logs outside
  the fitted class the fit read −1.5e12 for a zone it does not identify; the zone kept 3.1e-6
  drivers, the drivers' standard deviation in the expectation reached 1e5 rides, and the
  expected plan completed 2.1 rides where no incentive completes 10.9, losing 8.4 times the
  oracle's lift (it now wins 0.861 of it). The Jacobians read the best response's shares at the
  solved drivers, as the solve's own derivative does: the same at the fixed point, and exactly 0
  for such a zone. Markets 0-29 read the same shares to three decimals at 400 blocks in float64
  and float32 and at 50 blocks; outside the class two other logs moved by 0.006 and 0.004
  (ADR 0137 amended).
- **`transportability_regret_certificate` takes no log of a zero regret** (`chc.research`). It
  fitted both log-log slopes over every distance, so a regret of exactly zero at one of them took
  the log of zero, a `RuntimeWarning` that a warnings filter turns into an error: at the knife edge
  `rr = b_src**2`, where the CE-quadratic coefficient is zero and so is that regret at every
  distance, and where the target's effect is `rr / b_src`, whose optimal action is the source's
  (at `b_src = xt = 1`, `rr = 2`, `lip = 2`, the distance 0.5). `nontransport_slope` reads `nan`
  at the knife edge, as the module's other knife-edge readings do, and `exact_slope` is fitted over
  the distances where the regret is positive, `nan` where fewer than two are; elsewhere both read
  as before, to the bit. At the knife edge the exact regret is of fourth order: its slope reads
  3.96 over the default distances.

### Notes

- A misspecification test reads 20 logs of the unstable drift with the room reading the drift's
  error, and asserts the true plant stays in the set over the certified steps on at least 13, the
  floor of a rate of 0.9 by ADR 0115's binomial rule (it stayed in on 20). A second pins the log
  whose drift the fit misses by 1.5 of its errors: with the bound the plant stays in, least `h`
  +0.72. The barrier families also hold a plant whose drift is within a bound of the model's, at
  each edge of the radius, in the set over the certified steps, which a room of the channel alone
  does not (least `h` -0.53 on the integrator). `validation/misspec_power.mac` step 6 reproduces
  the floor of 13 and its power: 0.8 against a stay-in rate of 0.53 or less.

## [1.2.0] — 2026-11-07

Fixes, four opt-in settings and one deprecation. Numbers that move, each with its size below:
the default marketplace plan (`pessimistic_equilibrium_allocation`'s tilted objective now also
starts from the fitted game's optimum), `partial_corr_test`'s p-values (the exact `t`),
`estimate_network_effects`' standard errors (CR1 over clusters, HC3 without),
`planned_cost_bias` (the fit's own covariance), the DLM's directional form under a change of
units, and which Koopman lifts `koopman_lqr_gain` grants. `pessimistic_equilibrium_allocation`
warns that its default objective becomes `"expected"` in 1.3.0. No name is removed or renamed.

### Added

- `settings.plan_sha256` and `settings.clusters` in `PlanEvaluation.to_json()` (experimental): an
  evaluation names the decision it read, by a sha256 over the decision record's `schema_version`,
  `schedule` and `inputs` less `inputs.panel_sha256`, the rows in the order they were handed in,
  as JSON with sorted keys and no spaces (null from `evaluate_plan`, whose
  plan is no decision's), and the column a plan made on groups had the panel grouped by (null
  otherwise). `settings.panel_sha256` stays the panel's as handed in; `EVALUATION_SCHEMA_VERSION`
  stays 1, since both keys are new (ADR 0145).
- `GateConfig.rollback_restart` and `GateConfig.rollback_horizon` (experimental): a deployed zone's
  rollback evidence also starts again every `rollback_restart` decisions after the DEPLOY, blocks
  in blocks, and discards none. The rollback reads a mixture of e-processes started on that grid,
  each 1 until its start: one test supermartingale under the same null, so a wrong ROLLBACK keeps
  probability at most `alpha_harm`, and one number a bet carries it. The starts carry the drift
  alarm's epoch weights, or, with `rollback_horizon`, equal weights over the starts within it. In
  blocks of one period at a mean of 0.5, the baseline's blocks at 0.2, centred, a candidate that
  turned 0.12 worse 5000 blocks after its DEPLOY was rolled back within 3000 blocks on 0.340 of
  1000 paths every 250 blocks with the epoch weights and on 0.770 alike over 10 000, against
  0.070 unset; turned at the DEPLOY, on 0.929 and 0.732 against 0.925. A candidate that did not
  turn was rolled back within 8000 blocks on 6 of 1000 paths with the epoch weights, as unset, and
  on 4 alike, at an `alpha_harm` of 0.05, and the lab plant's six null cells on none of 1000 paths
  each. Per decision, a candidate +0.06 for 3000 decisions and -0.06 after was caught on 185 and
  198 of 200 paths against 3. Unset, every e-value and verdict is what it was; the gate's log
  records carry both settings beside `log_rollback` (ADR 0146 amended).
- `read_switchback` logs `switchback_unbounded` where the steady state's Fieller interval is the
  whole line, and only there, and `SwitchbackReading` says how often: on one zone at `a = 0.9`,
  1000 runs, 13.9 % of the jackknife's readings over 200 periods and 0.3 % over 400, 0.1 % and none
  uncorrected; none on 4 zones. The near-unit-root warning fired on every one of the 200-period
  runs on both paths, so it did not tell them apart (ADR 0143 amended).
- `causal_plan(outer="safeguarded")`, `RecedingHorizon.outer` (experimental) and the `OuterRule`
  type naming the two rules: a held barrier's augmented-Lagrangian rounds each get a fixed share
  of 333 steps, run until `steps` are spent (at
  most 30 rounds more than the full shares), and grow the penalty tenfold after every round whose
  measure fails to halve, its share run out or not, Birgin and Martínez's rule as they state it.
  Under the default `"halved"` rounds, each given half of the steps left, a plan whose every round
  runs out of its share never grows the penalty: on an unstable drift held under the fit's own
  `ChannelSensitivity` it stayed at its start over all 15 rounds, and at 100 000 steps the plan
  was certified on 27 steps of 30 where 10 000 certified 30. Safeguarded, the penalty grew 7 times
  there, and ten times the budget ran the same rounds further, shortening no plan's certified
  steps on the two logs measured and lowering one's cost 65.95203 → 65.95086. It ships opt-in
  because it moves plans both ways: of 218 plans the planning tests hold at a barrier it left 125
  within 1e-9, made 27 cheaper and 62 costlier at the same certified steps (by up to 43 %),
  certified 4 on fewer leading steps (two from 12 to 7, ending `infeasible` where the halved
  rounds certified all 12), and ended 18 converged plans `max_iterations`. Neither rule brings
  those unstable plans within 0.2 % of SLSQP's: its plan rests most actions at the deviation
  tube's kink at zero (ADR 0144, amended).
- `inputs.panel_sorted_sha256` in the decision record (experimental, as `Prescription.from_json`
  is): the panel's digest over its rows sorted by unit and period, which `from_json` checks in place
  of `inputs.panel_sha256`. `SCHEMA_VERSION` stays 3: a key is added and none changes meaning
  (ADR 0145).
- `PlannedCostBias.bias_upper` (experimental) and the record's
  `certificate.planned_cost_bias.bias_upper`: the largest bias over the reads of a fit's
  covariance, never below `bias`, and `bias` where the fit has one read; None for a bias read from
  a covariance given by hand. `report()` prints it where it is above the bias, and says that the
  first-order term is not read (ADR 0088).
- `estimate_network_effects` returns `df` (evolving), the degrees of freedom of the `t` its
  interval reads: `G - 1` over `G` clusters of `cid`, `N - 1` without (ADR 0062 amended).

### Changed

- **The default's plans move.** `pessimistic_equilibrium_allocation`'s tilted objective, the
  default, is ascended from the fitted game's exact optimum as well as from the even split, by the
  helper the expected objective uses, and keeps the plan better on its surrogate. One ascent from
  the even split stopped on a `min(demand, drivers)` kink short of what is reachable. On markets
  0-29, logs of 400 blocks, the tilted plan's share of the exact oracle's lift rose from 0.900 to
  0.948 in float64 and from 0.907 to 0.941 in float32; its surrogate fell on no market. In float64
  the share rose on 17 markets and fell on 3, by up to 0.079, each with a higher surrogate. On
  float32 market 18, where the tilted plan won 0.735 against the naive plan's 0.805, it wins 0.978.
  Logs of 50 blocks: 0.789 to 0.815; outside the fitted class, 100 logs: 0.733 to 0.762 (ADR 0137
  amended).
- **`chc.misspecification.planned_cost_bias`, and with it `prescribe(planned_cost_bias=True)`, read
  the fit's own covariance, not the largest of three reads** (experimental). A fit clustered two
  ways, as `prescribe` fits a panel of more than one unit over more than one period, gave the bias
  the read of the largest `tr(W S)` among the two ways' and each dimension's alone, and the largest
  of three noisy reads sits above each: on 600 logs of 20 units over 4 periods the bias averaged
  +0.0105 against +0.0068 with `S` the parameters' covariance across the logs. It now reads the two
  ways' covariance, +0.0079 there; the bias moves only where another read was the largest (477 of
  the 600 logs), and the quickstart's +2.84e-5 does not move. The docstring states the second-order
  expansion and that its first-order term is not read (-0.0047 on those logs) (ADR 0088).
- **`partial_corr_test` reads the partial correlation's exact `t` with `n - k - 2` degrees of
  freedom**, where it read Fisher's `z` with `max(n - k - 3, 1)`. Every p-value moves, and with it
  each discovered edge's stored p-value in `LaggedGraph` and in a decision record that names a
  discovered graph: at the `t`'s 0.01 point the `z` read the p-value 23 % low at 10 rows, 4.6 % at
  50 and 0.6 % at 400; on the 600-step series the discovery tests keep, the stored p-values moved
  by factors of 1.003 to 1.7e6, an edge whose `z` underflowed to 0 now keeps 6.5e-254, and the
  graphs, their digests and the pathways read the same (ADR 0151 amended,
  `validation/partial_corr_t.mac`).
- **`estimate_network_effects`' standard errors are CR1 over the clusters and HC3 without them.**
  The clusters' scores were summed with no small-sample factor, CR0, and the docstring read the
  interval at the normal's 1.96; without clusters the error was HC0, where the library's other
  regressions read HC3. The clustered errors now carry ADR 0053's factor
  `G / (G - 1) (N - 1) / (N - 2)`, so on a log of 300 rows they moved ×1.0368 at 15 clusters and
  ×1.1199 at 5, every row its own cluster reads HC1 (HC0 × 1.0034), and the HC3 error read 1.3 %
  above HC0; a 95 % interval reads `t(df)`'s quantile, 12 % wider than the normal's on the old
  error at 15 clusters and 37 % at 5. On 200 panels of 20 clusters, 2560 rows each, the direct
  effect's interval covered the truth 93.5 % of the time where it covered 90.0 %, the spillover's
  96.0 % where it covered 95.0 % (ADR 0062 amended). `cid` of one cluster is refused.
- **`koopman_lqr_gain` reads the state's closure residuals**, the first `state_dim` of
  `KoopmanModel.closure_residuals`, where it read every feature's. In one step a lift of degree 2
  or more does not close even on an exactly linear plant: on `x' = a x + b u` the `x^2` feature's
  residual is `sqrt(1 - a^4)` under the linear form and `1 - a^2` under the bilinear one, while
  the state's is zero (`validation/koopman_discrete_closure.mac`). The default degree-3 lift of
  `x' = 0.9 x + 0.5 u` was refused at 0.607, though it predicted the next state to round-off and
  its gain was the plant's LQR to 8e-9, and the refusal's remedies, a richer lift or
  `form="bilinear"`, could not help. Some lifts refused before are granted: on `x' = 0.9 x + 0.5 u`
  and `x' = 0.5 x + 0.5 u` every degree from 1 to 3 in both forms. On `x' = 2x - x^3 + u/10` at
  degree 3 the gain is now granted and `koopman_controller` refuses its loop (spectral radius
  1.14), where the gain was refused before; at degree 1 it is refused as before. `max_residual`
  keeps its default of 0.5, now on the state; `closure_residuals` keeps every feature's as a
  diagnostic; the refusal names the remedies that can close the state, and `KoopmanModel`'s
  docstring says what the bilinear form carries in one step (ADR 0093, amended).

### Deprecated

- Calling `pessimistic_equilibrium_allocation` without `objective` emits a `FutureWarning`: from
  1.3.0 the default is `"expected"`, and `response` a keyword that may be left out. Pass
  `objective="tilted"` to keep today's plans. Why `"expected"`: against the tilted plan with both
  starts it won more of the exact oracle's lift on 14 of markets 0-29 in float64 (0.971 against
  0.948; less on 1, by 0.018), 20 in float32 (0.984 against 0.941; less on 1, by 0.015) and 24 on
  50 blocks (0.914 against 0.815; less on 2, by 0.031), never less than the naive plan, with no
  radius to choose and no response read. It needs the fit's covariance: a hand-built
  `FittedEquilibrium` without one is refused under it.

### Fixed

- **The default DLM form no longer depends on a regressor's units, and its constant forecast
  holds the first step's evolution variance** (`chc.dlm`, experimental; both since
  `form="directional"` became the default in 0.20.0). The directional form dropped a block's
  directions below `1e-13` of the largest variance in the read covariance, which compares a
  level's units with a coefficient's: with spend in currency the coefficient's block fell under
  it and was never discounted. On a drifting coefficient beside a level, spend in units of
  `10^6`, 100 series of 156 steps, its 90% intervals covered 0.60 against 0.87 in units of 1,
  the one-step ones 0.81 against 0.89, and `S_T / V` read 3.0 against 1.36. In the tests'
  level-and-spend model, spend in units of `10^5` and up, or `10^-6` and down, moved the fit.
  The floor is now read in correlation units: every form follows a change of units or of
  coordinates inside a block to `1e-10` over `10^-8` to `10^8`, and fits at unit scale move by
  at most `8e-12`.
  `forecast(evolution="constant")` read the evolution variance off each step's window over the
  future rows, so spend held or at zero ahead stopped the coefficient's discount part-way: with
  spend held at 2 for 26 steps its standard deviation at the horizon read 0.040 against the
  documented 0.068, the predictive one 0.265 against 0.273. It now holds `W_(T+1)` at every step
  under every form, so directional forecasts with held or zero spend ahead get the documented,
  wider state bands. A regressor held while idle (`hold_when_idle=True`) is still not discounted
  at a step ahead where it is zero: `W` is read with it live and its row and column zeroed at
  those steps. Where it is idle at the first step ahead, that step's state variance can differ
  from the filter's own prior for it under the directional and the multiplicative form, through
  the cross-terms of `W` read with it live: on a level beside such a regressor idle for the
  first 4 of 13 steps ahead, the forecast's standard deviation at the horizon is 0.8% wider
  than before under the directional form and unchanged under the additive one, and the
  multiplicative form, which refused that forecast as not a variance, now gives it;
  `evolution="compounding"` still discounts it step by step (ADR 0121).
- **A `GeoDLM` term in both the national and the regional blocks is held, and logged**
  (`chc.dlm`, experimental). A national level beside each geo's level, or a harmonic beside the
  same harmonic, is read by each geo only through its sum with the geo's copy, so the national
  copy minus the sum of the geos' copies is read by no row; only regression columns were
  searched for such directions, and the directional form discounted this one as if read. A
  national level beside three geos' levels at 0.95 failed with `FloatingPointError` at step 448
  of 1500, saying the direction was held at its prior variance, with nothing logged before.
  `forward_filter_geos` now finds these directions from the blocks (a polynomial's terms up to
  the lower order, each harmonic's coordinates), logs them as a warning
  (`chc_event="dlm_geo_unread"`), and the directional form holds them: that stack runs 1500
  steps with what the filter knows on the direction at the prior's to `1e-10`. The other forms
  grow them by `1 / delta` a step, as any unread direction, and say so. Single models and stacks
  without such a term filter as before, to the bit. A single model is not searched for such a
  pair, so a one-geo stack with one now differs from `forward_filter` on the same blocks under
  the directional form (ADR 0046).
- **`Prescription.evaluate` reads a plan made on groups on its groups.** A plan from
  `prescribe(clusters=)` was evaluated on the panel's units one by one, so its weights read a
  unit's own lever against its group-mates' logged ones while its model correction read the
  grouped channel. On units in groups of four whose levers move their group-mates' state by 0.4
  where their own move it by 0.5, the value read 0.144 where the grouped plan's cost is 0.239 and
  the units' 0.383, and at `model_error=0` the interval covered neither; the default
  `model_error=1` widened each side by 0.64, which hid it. The panel is now grouped by the same
  column first, and the value is the grouped plan's own cost, read on each group's mean state;
  `min_effective` counts the groups' windows. On 200 panels of 150 groups the default
  `min_effective` refuses (certifiable horizon at most 3 of 4); at 30 the interval covers the
  group-mean cost on 0.861 (MC SE 0.025) of the 194 panels it reads. A plan made without
  `clusters` evaluates exactly as before (ADR 0155).
- **`Prescription.evaluate` evaluates a plan that holds a lever the log never moved.** The held
  lever entered the logger's fit, whose covariance had no spread in it, and every such plan was
  refused because "no smoothing in (0, 1.6e-16)" kept the weights' variance finite, a reason that
  named neither the lever nor the cause. The held lever now leaves the windows' actions, the
  logger and the smoothing; its price at its level is added to the plan's value and the logger's.
  On 150 units the evaluation equals the plan's on the moved lever alone, plus that price, to
  1e-9. A panel that moves the held lever, or keeps it at another level, and a logger that leaves
  a moved lever no spread given the state now raise a `DecisionError` naming the lever, where the
  second raised `InfeasibleEvaluation` naming the smoothing (ADR 0054).
- **The jackknifed switchback reading warned of no unit root past it.** Its near-unit-root check
  divided by `1 - a_hat` with no guard, so past 1 the ratio went negative: on a random walk over
  200 periods read at `Horizon(10)` it warned on none of the 156 runs of 400 whose `a_hat` was at
  or past 1, where the uncorrected reading warned on all. One check, infinite at or past 1, now
  serves the design, the plug-in and the jackknife, and the jackknife reads it at its jackknifed
  `a_J` with that estimate's own standard error, where its steady state is read: both readings
  warn on all 400. The warning's `a_hat` field holds `a_J` on the jackknife's path.
- **A replay takes the panel's rows in any order.** `Prescription.from_json` compared the digest
  of the rows in the order they were handed in, so the same rows reordered, as a reload by SQL
  without `ORDER BY` hands them, were refused as "a panel of other data" though they made the same
  decision to the bit. It now checks the rows sorted by unit and period; `inputs.panel_sha256` and
  `provenance.data_sha256` keep their meaning, are not compared after the replay, and the replay
  returned holds the panel's own. `Panel`'s `data_sha256` is unchanged.
- **`prescribe(clusters=)` gives the same decision whatever the order of the panel's rows.** Each
  group's mean summed its rows in the order they were handed in, and a sum's rounding moves with
  the order: on one grouped panel a shuffle moved the schedule by 8e-17 and the channel's error by
  an ulp, so a replay on the shuffled rows refused. The rows are summed sorted by unit and period;
  a panel whose rows were sorted by unit, or by period then unit, decides exactly as before.
- **A replay's refusal names what differs.** `Prescription.from_json` compares the panel's `seed`
  and `frequency` before it replays and refuses naming `provenance.seed` or `provenance.frequency`:
  another seed had run the whole replay and been refused as one that "does not give the record
  back", another frequency as other data. A column the panel does not have is refused under the
  input that names it (`inputs.levers`, `inputs.target`, `inputs.constraints`, `inputs.dither`,
  `inputs.adjustment`, ...), where it read `inputs`; a refusal that names its own field
  (`inputs.adjustment.kind`) is no longer prefixed a second time; and a `schema_version` of `3.0`,
  which equals 3, is refused as JSON's integer 3 is not.
- **Two functions given as `known` digest apart.** The record's `inputs.known` read a function by
  its type and its text, which is `<lambda>` for every lambda, so two lambdas that compute apart
  read one digest and a replay took either. A function is now also read by its code: its
  bytecode, the names it reads and its constants. Bytecode is the interpreter's, so a record made
  with a function replays on the Python minor that wrote it. A model of arrays digests as before.
- `prescribe(known=)` reads a known model whatever its truth value: a model that tested false (an
  empty container's `__len__`, say) was replaced by a zero model.
- `prescribe(nuisance_knots=)` and `fit_causal_residual(nuisance_knots=)` take a NumPy integer, as
  `seed` and `folds` do; the record holds it as JSON's integer.
- **`fit_causal_residual` reads a lever as never moved only where it keeps rounding of its size.**
  `CausalDynamicsFit.unmoved` cut at the square root of the working precision of the actions' raw
  size, 3.5e-4 in float32, where the rest of the library reads rounding as 64 eps
  (`chc._units.ROUNDING`): in float32 a lever logged at 293 of its units with a spread of 0.05, or
  at 1000 with 0.1, read as never moved, and the fit returned no channel. Both now read the
  channel, 1.0010 ± 0.0464 and 0.9609 ± 0.0226 against a truth of 1. The residual the cut reads
  is now refined by a second least-squares fit: the first keeps its coefficients' rounding, and a
  lever held at one level kept 90 eps of its size on 960 rows and up to 391 eps on 4000, which the
  new cut alone read as a move, and a plan as a lever set by a rule. A lever held at one level or
  set by the covariates exactly still reads unmoved: refined, it keeps at most 0.55 eps of its
  size, in float32 and float64, on logs of 100 to 30000 rows (ADR 0054 amended).
- **`callaway_santanna_inference` keeps never-treated units labelled 0.** It dropped every unit of
  group 0 as a first-period adopter before diff-diff saw it, so `never_treated=0`, R `did`'s and
  diff-diff's coding, dropped every never-treated unit: the default control raised RuntimeError and
  `control="never"` ValueError. It now reads as the same panel coded -1.
- **The DiD estimators refuse labels that do not say when.** A `control` other than `"notyet"` or
  `"never"` fell through to the not-yet-treated units in `callaway_santanna` and
  `callaway_santanna_inference`; it is refused. A boolean `group` was read as cohorts 0 and 1:
  `callaway_santanna` read nan, `twoway_fixed_effects_att` 0.2437 silently; all four estimators
  now refuse it. A `never_treated` inside the panel's periods hid that cohort, `never_treated=4`
  on 5 periods reading groups (2,) and 0.974 where the panel coded -1 reads (2, 4) and 1.0016; it
  is refused, and 0 stays allowed.
- **`fit_causal_residual(clusters=)` refuses pandas' `NA` as a missing label.** A `string` or
  `boolean` column holds it as itself, and its truth value raised TypeError in the sort; pandas is
  not a dependency, so `NA` is known by its type's name.
- **`fit_causal_residual` refuses `times=None` where `known` reads the time.** With no times every
  transition started at t = 0, so a known push that reads the time left its season in the rate the
  residual explains, and a policy that follows the season confounded the channel: 2.34 where it is
  1, 1.0003 with `times=`. The fit now reads `known` on the log's first eight transitions at t = 0
  and t = 1414.21 and refuses, naming `times=`, where the rate moves by more than rounding; a
  `known` that does not read the time fits as before, to the bit.
- **`partial_corr_test` holds its level with one or two degrees of freedom, and refuses fewer.** At
  one residual dimension the two residuals are collinear, and the floored `z` rejected every true
  null; at one degree of freedom 17 % to 18 % of them at 5 %. The exact `t` rejects 3.5 % to 5.6 %
  from 1 to 5 degrees of freedom (Monte Carlo SE 0.5 points) and 5.0 % from 15; below one degree
  of freedom it raises ValueError. `discover_lagged_parents` keeps at most `rows - 2` parents a
  target, so each test keeps one, and refuses a series that leaves fewer than 3 rows at `max_lag`.
- **`confounding_robust_radius(covariate_form="quantile")` grows with `Gamma`, as it says.** The
  quantile is refitted at each `Gamma`, and its sampling error made the radius fall between
  neighbouring `Gamma` 0.025 apart in 3 of 20 samples of 60 rows, by up to 0.038. The radius now
  reads the running maximum over `Gamma' <= Gamma` of bounds whose quantile is fitted on the grid
  `2^(k/4)`, each read at `min(2^(k/4), Gamma)`: no fall on those samples. At a grid value it is
  the largest of `msm_worst_case_mean`'s bounds up to it; between, on 2000 rows, it read 0.01 % to
  0.26 % above the pointwise bound on average. It costs 5 linear programs a grid value, 35 at
  `Gamma = 3` where it took 5. `msm_worst_case_mean`'s docstring states that its growth with
  `Gamma` under the quantile form is checked, not proved.
- **`sinkhorn` reads integer masses, and masses of another float type than the cost.** Integer
  supply and demand raised ValueError reading their type's rounding, and float32 masses beside a
  float64 cost failed in the scan, whose potentials changed type; all three are now cast to one
  float type, the plan the float masses' to the bit.
- **`BackdoorOLS` and `DoubleML` read a t statistic of nan, with a warning, where the effect and
  its error are both 0.** On an outcome of zeros `BackdoorOLS` raised ZeroDivisionError and
  `DoubleML` read +inf, the strongest evidence there is, for an effect of nothing; `DoubleML` also
  read +inf beside a negative effect of no error, now -inf.
- **`lag_check` and `persistence_check` refuse periods that no unit steps through.** Both read
  periods as whole numbers of steps, so codes on a coarser grid, 0, 7, 14 for weeks counted in
  days, left no transition one period apart, and each returned nan with no transitions or pairs and
  no word. On a log of two periods or more both now raise ValueError naming the least spacing
  within a unit; `lag_check` also refuses `lags` longer than any unit's run of consecutive
  transitions. `prescribe` reads a log with no pair as before, its persistence unread.
- **`information_lower_bound_certificate`'s `weighted_bayes_floor` and
  `best_weighted_bayes_floor` read above the Bayes regret they bound under a prior wide against
  `sqrt(rr)`.** Their quadrature cut the prior's span at `b = 0` alone; the integrands' poles at
  `b = +-i sqrt(rr)` put a spike `sqrt(rr)/prior_width` wide there, which the rule never sampled,
  and QUADPACK's own error estimate, 47 % below, was discarded. Under a prior `N(5, 30^2)` at
  `rr = 1e-3` and 100 units of information both read 6.50e-3, 2.16 times the Bayes regret
  3.01e-3; they now read 4.81e-4 and 5.06e-4, PARI/GP's 38-digit values to 1e-13
  (`validation/weighted_van_trees_wide_prior.gp`). The failure was not monotone in the width: at
  1000 times `sqrt(rr)` the floors read up to 200 times the Bayes regret, at 2000 they held, at
  3000 the closed form read 4.5e-11 where it is 1.6e-4. The quadrature now cuts at multiples of
  `sqrt(rr)` around `b = 0`, and a floor reads `nan` where QUADPACK's estimate on one of its
  means exceeds 1e-8 of it, the test `multivariate_van_trees_certificate`'s matrix floor already
  applied to its Gauss-Hermite rules; on 400 random priors (`rr` from 1e-9 to 10, widths from
  1e-3 to 1e3) one floor read `nan`, under a prior 2e7 times wider than `sqrt(rr)`. The values the
  tests pin move by at most 1.3e-15 of themselves, and the matrix floor not at all (ADR 0136,
  amended).
- **`local_highprob_regret_certificate` at the knife edge `rr = b^2`.** `band_over_floor` divided
  0 by 0, a `nan` with a `RuntimeWarning`, and `empirical_coverage` read 0 for a band of zero; one
  rounding off the edge, at `b = sqrt(0.5)`, the bands were near 1e-34, their coverage 0 and
  their ratio to the floor `2 log(2/delta)`, as if the band held. Within four units of rounding of
  `rr = b^2`, the test `information_lower_bound_certificate` has applied since 0.20.0 and now
  shares, both read `nan` with no warning, and the bands and the floor 0. The documented
  coverages 0.725, 0.967 and 0.911 are unchanged.
- **The dither check's p-value read about 0.5 where it is near 1.** The tail of a weighted sum of
  chi-squares, which the check's p-value and the tube's quantile read, integrated Imhof's head over
  one interval out to `40 / q`; where the statistic `q` is a hundred-thousandth of the largest
  weight or less, that interval runs decades past the integrand's mass near 0, QUADPACK missed the
  mass and warned, and the tail read 0.5 low: 0.4992 for 0.9992 at `q = 1e-6` times a single
  weight, and 0.4954 for 0.9970 on one of the dither test's 200 control logs (the closed form in
  Maxima agrees with the fix to 1e-12). The head is now integrated a decade at a time past
  1000 over the largest weight. Where the statistic is 0.04 of the largest weight or more, as at
  every quantile the tube and the regret law read, nothing moves.

### Documentation

- `certify_safety(sensitivity=)` states what its certificate covers: a plant with the model's
  drift and a channel within the radius. It said the true plant stayed in the set on 20 logs of 20.
  On 20 logs of an unstable drift at `gamma = 1.5` every plant the radius covers, the true channel
  and both edges, stayed in the set over the certified steps, and on 20 of a stable drift as well;
  the true plant, whose drift the fit misses by its sampling error (`drift_error` 0.094–0.098, the
  largest miss 1.7 of it), left the set on 1 of the 20 unstable logs, least `h` -0.09. A
  misspecification test holds the channel-only contract on those 20 logs (ADR 0119, amended).
- The 0.24.1 entry for `DecisionCertificate.tube_per_log_spread` quoted the quickstart's observed
  spread at step 3 as 0.0061 without naming its estimator. Over 200 logs, each plan deployed
  20 000 times, the standard deviation over logs of the share of paths the tube holds, less each
  log's binomial part `p(1 - p)/n`, is 0.0049 beside a mean reported spread of 0.0048 (ratio 0.97,
  bootstrap 95 % interval 0.88 to 1.09). 0.0061 matches that standard deviation with the binomial
  part kept: at 3 500 deployments a log it reads 0.0061.
- Notebook 02 says its last printed line, the one-step fit without noise, depends on the
  machine: 6.0e-06 on the x86-64 Linux machine that made the outputs, 3.1e-04 on an arm64 Mac,
  where it sits above the multi-step line; the noisy lines move by about 5 % and keep their order.
- Notebook 00 prints the version it runs on, 1.2.0, where its committed outputs read 0.24.0; the
  other notebooks, re-executed on the same machine, print what they printed before.
- `chc.research.mmm`'s module docstring quotes the start-state `gamma_c` its example recovers as
  the mean over seeds 0, 1 and 2, `(0.475, 0.179, 0.330)` for a truth of `(0.5, 0.2, 0.35)`, and
  `(0.473, 0.178, 0.332)` with the noise taken down to `1e-6`.
- The README's first screen says that "Production/Stable" and semantic versioning cover the stable
  tier: 155 of the 862 names the modules list in `__all__`, in 15 modules.
- CONTRIBUTING: a change stays inside its module's tier; a default moves one minor after it warns;
  the complexity ratchet; `CHC_MISSPEC_BLOCK` and `just mutants`.

### Notes

- **The misspecification tests of the channel's error, the off-policy intervals, the dither check
  and the lagged-lever check are sized for power.** Each reads 200 logs where it read 40 (20 for
  the dither check's power, 6 and 2 for the lag the check names, as before), from a block of seeds
  that `CHC_MISSPEC_BLOCK` names (CI reads block 0), and holds each count to the bound a binomial
  count at the rate it states crosses with probability 1/1000, where it held the share to three
  Monte Carlo standard deviations below it. The outcomes are counted apart: where the premises
  hold, the logs refused, warned on or rejected have a ceiling, so a certificate that says so on
  every log fails; where one fails, "holds or says so" stays the contract (ADR 0115, amended).
  A certificate planted wrong now fails its file on each of five blocks of seeds: the channel's
  error or an off-policy interval 0.8 times its own, the dither or the lagged-lever check's
  p-value 0.33 times its own; at 40 logs the first two passed with probability 0.82. The job's
  tests take 1.8 times their time before: 2980 s in one process on a loaded laptop, where the same
  files took 1690 s.
- Every barrier family of the misspecification tests also reads a plan its plant leaves the set
  under, and asserts that the audit's certified steps end before the plant leaves; an audit that
  certified every step passed 15 of the 16 barrier tests and now fails 16 of 32. One more test pins
  where the barrier's channel-only contract ends: a plant whose drift the fit misses by 1.5 of its
  errors leaves the set while the certificate stands.
- The dither check's misspecification test no longer sets the `chc` logger to ERROR for the rest
  of the process: a gate or tube test that counts the library's warnings and ran after it on the
  same worker saw none and failed (three gate tests after the dither file, five tests with the
  whole job in one process).
- A warning raised in a test fails it (`filterwarnings = ["error"]`, with two listed exceptions,
  each with its reason), and an unregistered marker fails the run (`--strict-markers`).
- CI runs the suite on macOS arm64, on Python 3.14.
- The reachability test that counts grid columns reads its barrier's edge halfway between two
  nodes (`1.0125 - x[0]`), where it was on a node and the count read the last bit of a jitted
  `linspace`.
- `just mutants`: plants each wrong certificate of `tests/mutants/chc_mutants.py`, a pytest plugin
  pytest does not collect, on the misspecification file that reads it, over five blocks of seeds,
  and says which the suite catches. `validation/misspec_power.mac` reproduces the tests' floors in
  exact rationals and computes each count's power at the rates measured.
- `just wheel`: release.yml's wheel job on this machine. It builds a commit's wheel, installs it
  beside the locked test dependencies in a copy whose `src/` is removed, and runs the suite there;
  `just rev=<commit> wheel <tests>` builds another commit.
- `tests/test_tier_boundary.py`: what a stable module imports from another tier is listed with
  the experimental entry of `docs/api/index.md` that allows it; every entry the page lists
  resolves; nothing outside `chc.research` imports it; the README's count of stable names is the
  modules' own. Ruff's C901, PLR0912 and PLR0915 hold, the 75 functions past their limits on
  2026-11-06 carrying a `# noqa`.

## [1.1.1] — 2026-11-07

A patch: no feature, and no signature moves. A decision record replays on another machine's
dependencies, as ADR 0145 promised, and one certificate field moves, in one corner, to the
guarantee it states.

### Fixed

- **A decision record replays on another machine's dependencies and device.**
  `Prescription.from_json` compared the whole replayed record with the stored one, so
  `run.versions` (jax, jaxlib, numpy, scipy), `run.backend` and `run.device_kind`, which a replay
  reads off the machine it runs on, refused every record after a patch upgrade of numpy, scipy or
  jax, or on another device, where ADR 0145's rule is that they are not asked. They are no longer
  compared. The library's own version and `run.x64` are still checked before the replay; a number
  that moves is still refused, naming the field and the versions that differ; and the replay
  returned holds this machine's versions and device.
- **A barrier's certified steps end where the certified horizon does, at the first step a lever
  leaves its logged range.** `prescribe` cut `certified_horizon` at `lever_range_step` and copied
  the barrier audit's count as it was, though the audit reads the fitted channel past the logged
  range, where its error is not priced: on a cubic plant logged within ±0.2 and planned at 0.4
  from the first step, the certificate read "barrier: certified steps 40 at gamma 1.5" while the
  true plant crossed the bound (least h −0.121 on one of three logs). `barrier_certified_steps` and
  its JSON now read 0 there; `plan.safety.certified_steps` keeps the audit's count; the report's
  barrier line says "not read past step k (the lever leaves the logged range)", and `gamma_star`
  keeps its number. `trustworthy_steps` does not move: the horizon already ended there.

### Documentation

- 1.0.0's migration note: `import chc` then `chc.<module>.<name>` reaches the 255 moved names
  outside `chc.research`; `import chc` loads no research module (ADR 0117), so the 166 inside it
  need `import chc.research.<module>` first.
- 1.1.0's notes: its defaults are compared with 1.0.0's to a tolerance (1e-9 relative, or the
  search's own), not pinned to the bit; with 4 donors the AR(1) plug-in's coverage falls to
  0.85–0.88 at the last post period by the batch of seeds, not to 0.852 alone.
- `chc.response` says what a bare curve returns below zero spend, where it had said "several
  return nan": `nan` from `BetaCDF` and `GammaCDF`, 0 from `LogNormalCDF`; from the families that
  raise spend to a shape (`Hill`, `Weibull`, `BurrXII`, `Kumaraswamy`, `ChapmanRichards`) `nan` at
  a shape that is not whole and a positive number at an even one (Kumaraswamy's `nan` past
  `-K`); `-inf` at `-K` from `MichaelisMenten`, and from `Hill` and `BurrXII` at an odd shape, and
  a positive number (BurrXII `nan`) past it; elsewhere a negative number, which can overflow far
  below zero. An adstock kernel, a `Channel` and the readings of the return refuse a negative
  spend, as before.
- `delay_estimate` states that its interval covered the true delay in 0 of 10 seeds on
  `DelayOscillationTask`'s log: it is an interval of the peak's location, not of the delay.
- `docs/lifecycle.md`: an evaluation's logger check logs at `INFO` (ADR 0136); it does not warn.
  The README and the site no longer call the library small. The quickstart says a replay gives the
  record back with the machine's dependencies and device aside. Notebook 09 reads the barrier's
  count from the plan's own audit and says why the certificate's is 0.

### Notes

- The misspecification job collects every test under `tests/misspecification/` by its path: the
  lagged-lever check's 10 tests carried no marker, so the job ran 55 of 65 and every leg of the
  matrix ran those 10.
- The gate's e-values and the blank-period readings are compared with stored values to 1e-9
  relative (1e-12 absolute for an exact zero) instead of a ten-digit digest, which hashed rounding
  noise: a fresh epoch's log e-value is 0 exactly and reads −3.6e-16 in floats, and a perturbation
  of every value by 1e-12 of itself moved the gate's digest every time.

## [1.1.0] — 2026-10-31

Four opt-in readings; no default moves: the tests compare each default's numbers with 1.0.0's to
a tolerance, 1e-9 relative or the search's own, not to the bit.

### Added

- `blank_period_inference(serial="ar1", ar_error="jackknife")` (experimental) and
  `BlankPeriodInference.ar_coefficient_variance`: the AR(1) intervals widen by the coefficient's
  donor-jackknife variance through the delta method, about the plug-in's centres. On factor panels
  at 0.95, 10 post periods, `alpha = 0.1`, 4 donors cover 0.895–0.912 at a last-period radius 13 %
  wider, where the plug-in falls to 0.85–0.88 at the last post period, by the batch of seeds; 19
  donors cover 0.903–0.916 against the plug-in's 0.884. It refuses fewer than three donors and
  costs `n_donors - 1` times the plug-in's fits (ADR 0148).
- `cvar_allocate(weights=)` (experimental): the worst share's mean weighs each reading, as a
  stacked posterior's draws are weighed; its boundary is a weighted quantile. Integer weights plan
  as the readings repeated, and a reading of weight 0 is left out of the share, its gain still read
  on the split (ADR 0149).
- `msm_worst_case_mean(covariate_form="quantile")`, and the same argument of
  `confounding_robust_radius` and `negative_control_gamma` (experimental): a cross-fitted linear
  quantile regression at level `Gamma / (Gamma + 1)` is taken out of the tails in place of a mean
  (Dorn and Guo's quantile balancing). Sharp per `x` where that quantile is linear in the
  covariates and valid otherwise. Where the spread of `Y | x` moves with `x` it reads it: on
  `Y = 2X + (1 + 2X) eps` at `Gamma = 2` the per-`x` bound is 2.0908, the residualised form's
  2.0998. It costs 5 linear programs a `Gamma`, about 250 for `negative_control_gamma` at its
  defaults (ADR 0150).
- `LaggedGraph.state_p_values`, `LaggedGraph.control_p_values` and `LaggedGraph.causal_graph()`
  (experimental): `discover_lagged_parents` keeps each edge's p-value, the shrink phase's last
  test of it given the target's other kept parents, nominal and not post-selection valid, and
  `causal_graph` unrolls the edges into a `CausalGraph` whose every edge is `discovered` by
  `partial_corr_test` with that p-value, which `prescribe(adjustment=)` writes into the decision
  record. A graph built by hand or by `TigramiteDiscovery` holds none, and `causal_graph` refuses
  it (ADR 0151).

## [1.0.0] — 2026-10-28

The surface freezes: what 0.24.1 warned about leaves, and from here the stable tier follows semantic
versioning. No default moves, and one number only where a solver stopped short (Fixed). To prepare,
run your suite on 0.24.1 with `-W error::DeprecationWarning`: every name under Removed warns there,
naming its replacement (ADR 0147).

### Removed

- **The 421 names the top level served since 0.8.0 with a `DeprecationWarning`.** `chc.<name>` is
  now an `AttributeError` and `from chc import <name>` an `ImportError`. Each imports from its
  module, which 0.24.1's warning names, as does `chc._MOVED` in 0.24.1's source; 166 of them are in
  `chc.research`. For example, `from chc import rollout` becomes
  `from chc.integrate import rollout`.
  The top level keeps its `__all__`, the lifecycle's names, and keeps importing every module a name
  came from outside `chc.research`, so `import chc` then `chc.<module>.<name>` still works for the
  other 255 (ADR 0016). `import chc` loads no research module (ADR 0117): for the 166, write
  `import chc.research.<module>` first, or `from chc.research.<module> import <name>`.
- **The eight renamed names**, deprecated in 0.20.0 and 0.21.0:
  `DecisionCertificate.identification_radius` → `channel_error`,
  `ConfoundingRobustLQRegretCurve.regret_bounds` → `second_order_regrets`,
  `highprob_regret_certificate` → `local_highprob_regret_certificate`,
  `NonlinearDwrCurve.denominator_against_result_55` → `denominator_against_closed_form`,
  `confounding_robust_lq_regret` → `confounding_robust_lq_second_order_regret`,
  `confounding_robust_lq_regret_matrix` → `confounding_robust_lq_second_order_regret_matrix`,
  `MultivariateActionFloor.floor` → `local_floor` and `MultivariateVanTreesCurve.floor` →
  `local_floor`. The old names are `AttributeError`s (ADRs 0128, 0130).
- **The two re-exports** `chc.research.sensitivity.confounding_robust_lq_regret` and
  `confounding_robust_lq_regret_matrix`: import the `second_order` names from the same module.
- **`chc.marketplace.DitherCheck`**, renamed `GradientDitherCheck` in 0.24.1 apart from
  `chc.decision.DitherCheck`, another test (ADR 0140).

### Changed

- **The decision record is `schema_version` 3.** `Prescription.to_json` no longer writes the
  certificate's `identification_radius`, which repeated `channel_error` since 0.20.0; every other
  key keeps its value. A reader of version 2 reads `channel_error`, which both versions write; a
  reader that checks the version refuses a version-3 record rather than find the key missing.
  `Prescription.from_json` replays version 3 only, so a record 0.24.1 wrote is refused, naming
  `schema_version`; a digest over the whole record moves (ADR 0130).
- **The stability promise.** From 1.0 the stable tier follows semantic versioning: a change that
  breaks it waits for the next major and gets a deprecation cycle first. The evolving tier may gain
  keyword arguments and change a default in a minor, with a changelog entry arguing why;
  `chc.research` and the names marked experimental may change or be withdrawn in any minor
  release (`docs/api/index.md`). The classifier is `Development Status :: 5 - Production/Stable`.

### Fixed

- **`plan_regret_bound(constraints=)` meets the maximum it bounds.** Its dual descent, L-BFGS-B
  from the linear program's multipliers, could stop well short where a lever meets its box: the
  dual's gradient bends there and the secant pairs taken across the bend spoil the search. On one
  three-lever, two-row problem the bound was 0.5218 against a maximum of 0.4332. The descent now
  restarts where it stopped while the dual still falls, at most 8 times; that problem meets its
  maximum, and 12 000 random problems are all within 3e-14 of it. A bound stopped short was valid
  before and is valid now; it is only tighter.

## [0.24.1] — 2026-10-28

0.24.0 was tagged but never reached PyPI: its wheel job failed on two tests, so nothing was
published. 0.24.1 is the first release of everything below.

The 1.0 surface completed and one review round's fixes; no default moves. The last minor before
1.0, which removes what ADR 0147 lists.

### Added

- `Prescription.from_json(record, panel, *, model=None)` (experimental): re-runs `prescribe` from
  the record's new `inputs` and returns only if it gives the record back to the bit; otherwise it
  raises `DecisionError` naming the field (another chc release or precision, other data, a missing
  or different known model, a missing input, or the first field the replay changed). A record
  replays on the chc release and the precision that wrote it (ADR 0145).
- `Prescription.to_json` gains the keys `inputs` (every `prescribe` argument that changes the
  result, the panel's digest, the graph with each edge's source, the known model's digest),
  `logger_check` and `dither_check`. Every key 0.23.0 wrote keeps its value; `SCHEMA_VERSION`
  stays 2, as a new key changes no key's meaning (ADR 0130).
- `chc.graph.EdgeProvenance` and `CausalGraph.from_edges(..., provenance=)`: an edge is asserted,
  discovered (with its test and p-value) or a known mechanism. Not part of the graph's equality.
- `prescribe(planned_cost_bias=True)` (experimental): the certificate's `planned_cost_bias` holds
  the planned cost, the second-order bias with its sign and the corrected cost, and
  `planned_cost_bias_reason` says why it is `None`. Opt-in, as it refits the channel with its
  influence rows (ADR 0088, ADR 0145). On the quickstart: planned cost 2.150022, bias +2.84e-5.
- `PlanEvaluation.to_json()` with `EVALUATION_SCHEMA_VERSION = 1`: the estimate, interval, level,
  certificate fields, the logger check and the evaluation's own settings, with the evaluated
  panel's `panel_sha256` (`Prescription.evaluate`) or the logs' `logs_sha256` (`evaluate_plan`).
- `inputs.panel_cluster` in the decision record: a replay on a panel that declares another cluster
  is refused, naming it.
- `GateConfig(rollback_baseline_share=q)` (experimental, needs `block_length`): a deployed zone of
  a gate in blocks runs the baseline in each block with probability q, and its rollback e-process
  reads their contrast after the burn-in, inverse-probability weighted (plain or `centred`).
  Before, only a drift alarm rolled such a zone back. On the lab plant a candidate that turns
  0.157 worse after its DEPLOY is rolled back on 96.5 % of paths at q = 0.2 (median 215 blocks,
  centred), against 0 %; wrong rollbacks 0 of 1000. Cost: q × the sustained gain a period
  (ADR 0146). Centred, the deployed blocks are read against a level that starts again at the
  DEPLOY, so the 96.5 % holds through the gate's own deploy (a level carried over from the
  experiment gave 52.5 %).
- `BlankPeriodInference.ar_check_p_value`: a portmanteau check of the AR(1) model on the donors'
  filtered gaps under `serial="ar1"`, reported, never a refusal. Size 2.5–4.9 %; power 62 %
  against an AR(2) alternative, weak against factors persisting at different rates.
- `chc._removals` lists everything that leaves at 1.0: the 421 top-level names, eight renamed
  names, two re-exports and the record's `identification_radius` key, each with its replacement.
  A test holds the list equal to the library's deprecation warnings, re-exports and record keys
  (ADR 0147). No behaviour changes.

### Changed

- Every public module of `chc` and `chc.research` declares `__all__`: its own classes,
  functions, constants and choice aliases. A star import no longer hands out a module's imports
  (`CausalGraph`, `Literal` or `np` from `chc.decision`); attribute access is unchanged, and a test
  holds each `__all__` to what its API page renders.
- `chc.marketplace.dither_check` refers its HC3 Wald statistic to a wild bootstrap by default
  (`reference="wild"`, `draws=1999`, `seed=0`; `reference="f"` keeps the F reference) and refuses
  fewer than 4 blocks per tested direction; `minimum_detectable` reads the reference's critical
  value and `dither_size` refuses a planned study below the floor. With the true fit at 5 %, the F
  reference rejected 10.0–14.5 % at 25–100 blocks; the bootstrap rejects 2.8–6.8 % at 44–400 (ADR
  0140). It stays experimental.
- `chc.marketplace.DitherCheck` is renamed `GradientDitherCheck`, apart from
  `chc.decision.DitherCheck`; the old name warns and leaves in 1.0 (ADR 0147).
- `pessimistic_equilibrium_allocation`'s keyword `equilibrium` has no default (it always refused
  `None`).
- `exact_congestion_allocation` and `per_driver_congestion_allocation` bisect the level without the
  budget in its scale; at the published budget the exact oracle moves by at most 3.5e-14.
- `Target(weight <= 0)` and `Lever(unit_cost < 0)` are refused, naming the field.
- The DiD estimators refuse a group that is neither `never_treated` nor a period `0..T-1`, naming
  its row: a unit first treated after the panel is labelled `never_treated` (TWFE and DID_M read
  `g >= T` as untreated; Callaway–Sant'Anna raised `IndexError`).
- `read_switchback(jackknife=True)` reads the steady state as `b_J / (1 - a_J)` with a delta-method
  standard error, the centre of its Fieller interval, and refuses `a_J >= 1`. The 0.23.0 entry's
  bias figures were sample means of a ratio with no mean: as medians, at a = 0.9 over 200 periods
  on one zone, uncorrected −0.96…−1.17, the 0.23.0 jackknife −0.62…−0.87, this one +0.07…+0.43.

### Fixed

- `blank_period_inference(serial="ar1")`'s intervals are the k-step AR(1) forecast's t prediction
  intervals from the blank innovations (normal innovations assumed; the test itself assumes no
  distribution). At AR 0.8 the 80 % intervals covered 70.3 % and now cover 79.6 %; at levels 90 %
  and 95 % they were unbounded with five blank periods and now cover 89.6 % and 94.8 %. The
  default reading is unchanged (ADR 0146).
- `msm_worst_case_mean`, `confounding_robust_radius` and `negative_control_gamma` read an `(n, 1)`
  column of outcomes as its vector; the first two read the last rows, not the largest (−0.087
  where the vector reads 0.529). Other shapes and non-finite outcomes are refused (a nan returned
  nan).
- `fit_causal_residual`: a log that moves no direction of the channel gives `identified=False` and
  `channel_error=None`, where it was identified with an error of 0.0; unmoved levers are logged at
  WARNING (event `fit_unmoved`), and missing or masked cluster labels are refused.
- `SharedStateMarket` damps its equilibrium solve by `congestion_damping` from β·c = 6 and raises on
  a solve that ends unconverged; at β·c = 20 it read 11.43 rides of 12. The published logs keep
  their bits.
- `sutva_allocation` and `pessimistic_equilibrium_allocation` refuse a radius that is nan, infinite
  or negative (a nan returned the even split or nan); `stackelberg_allocation` refuses an objective
  that is not finite at its start.
- At absurd budgets the exact optimum no longer falls (3.46 → 3.5 at 1e16) and per-driver rides no
  longer pass the drivers (12.116 → 12 at 1e15). `CongestionAllocation.shadow_price` is 0, not nan,
  where a budget cannot lower the level by one bisection step.
- `sinkhorn` refuses unequal totals and its dual is finite with a zero-mass zone;
  `marketplace_report` states an unconverged plan's miss instead of "100% served".
- `prescribe` reads every collection once. Neighbours given as iterators were consumed by the
  record: the interference check reported "not tested" (p nan where lists give 0.265) and the
  record did not replay.
- `DecisionCertificate.tube_per_log_spread` reads the field's error at the plan's actions under
  either form, the noise the fit absorbed and the radius's own read over logs. Quickstart step 3:
  0.0005 → 0.0047, observed 0.0061; a two-lever box form's last step 0.125 → 0.0074, observed
  0.0013 (it errs wide where the mean share passes 0.99). The report states the spread about the
  mean share.
- `trustworthy_steps` is 0 when the tube was read against `tolerance=inf` (it was the whole
  horizon), and the report says why.
- `Prescription.from_json` raises `DecisionError` naming `inputs.<key>` where a tampered record
  raised `ValueError`, `CyclicGraphError` or prescribe's message with no path;
  `PlanEvaluation.to_json` accepts keywords given as 0-d arrays.
- The tube's field part at the plan's actions no longer recompiles its rollout on every
  `prescribe` call.
- `dither_covariance` no longer emits a divide-by-zero `RuntimeWarning` for a prior with a zero
  eigenvalue (values unchanged).
- Reachability fractions are exact counts in float64 (0.7515527606 → 0.7515527950 for 121/161).
- The absolute-radius refusal under rk4 no longer repeats its advice.

### Documentation

- The `serial="ar1"` intervals hold their level at the true AR(1) coefficient; with it estimated,
  few donors or a long post period lower it (a measured table in the docstring and ADR 0146).
- `causal_plan(inner="newton")`: Newton's rounds converge where the round is smooth; a plan at rest
  at the barrier's centre (prescribe's log mean action) can end `max_iterations` under either
  inner solve.
- `WassersteinPenalty` describes the local-gradient margin it computes, not the W1 worst case.
- ADR 0139's dither power reads 400 logs: 0.39 at c = 0.15 and 0.875 at c = 0.27 (was 0.32 and
  0.68 on 60 and 40); `lag_check` states that it reads across groups and has little power with
  few; `docs/api/index.md` lists the 87 experimental entries, held by a test.

## [0.23.0] — 2026-10-27

Opt-in modes and fixes; no default moves.

### Added

- `pessimistic_equilibrium_allocation(objective="expected")`, opt-in: plans on the fit's expected
  completions under its own uncertainty, ascending from the even split and from the fitted game's
  exact optimum. On the benchmark's 30 markets of 400 blocks the share of the exact oracle's lift
  goes 0.900 → 0.971 (float64) and 0.907 → 0.984 (float32), the least 0.754 → 0.920 (float64);
  float32 market 18 goes 0.735 → 0.978. The default stays `"tilted"` (ADR 0137).
- `FittedEquilibrium.covariance` (the block-clustered sandwich of the attractiveness and the three
  market parameters; nan where unread or singular) and `FittedEquilibrium.demand_covariance`.
- `calibrate_budget_scale(logs, *, equilibrium=None)` and `BudgetScaleResponse`: the response along
  the logged split, and a weak model check (ADR 0137).
- `CongestionAllocation.shadow_price`: the budget's marginal value at the exact optimum.
- `stackelberg_allocation(..., start=)`.
- `SharedStateMarket.generate_logs(..., dither=h)` logs a zero-sum logit dither (balanced signs,
  block totals held); `dither=0.0` leaves the published logs bit for bit (ADR 0140).
- `chc.marketplace.dither_check` / `DitherCheck` (experimental): an HC3 Wald test of the fit's
  gradient in the zero-sum directions, F reference, with its minimum detectable error; 15 and 16
  rejections in 200 logs at a nominal 5% on two in-class markets. `dither_size` / `DitherSize`
  (experimental): the smallest dither with the stated power from a pilot, or more blocks where it
  costs more than `max_cost`.
- `SharedStateMarket(payment="per_driver")` (experimental) and `SharedStateMarket.spend`;
  `chc.games.per_driver_congestion_allocation` / `PerDriverAllocation`, a convex oracle with its
  dual bound and duality gap (below 1.3e-13 on markets 0-5).
- `DecisionCertificate.tube_per_log_spread`: the spread over logs of the share of paths the tube
  holds, in the JSON and the report; report only, it moves no radius (ADR 0138).
- `prescribe(tube_actions="plan")` (experimental), `TubeActions` and
  `DecisionCertificate.tube_actions`: the tube's field part read at the plan's own actions (ADR 0138).
- `chc.dynamics_id.lag_check` / `LagCheck` (experimental): names a lever read late; on dead time 2
  it rejects on 6 of 6 logs and names lag 2; its size on 60 control logs is 5 rejections at 5%.
- `channel_region(form="grid")` and `RegionForm` (experimental): Simpson et al. 2026's Theorem 2
  over a grid of 65 regularisers; median radius 7.06 → 4.76 at ridge 1e-6, coverage 1.000 for both.
- `prescribe(..., dither=)` (experimental, opt-in), `DitherCheck`, `DitherStatus` and
  `Prescription.dither_check`: the plan's channel against the one a logged random draw instruments,
  a Durbin-Wu-Hausman contrast priced in the plan's regret, with a report line; a rejection is
  logged as WARNING `chc_event="dither"`. `dither=None` is bit-identical (ADR 0139).
- `chc.experiment.dither_covariance` and `DitherDesign`: the correlated dither that minimises
  tr(CV) + tr(Q(P0+V)^-1); the matrix geometric mean in closed form, a numeric route with its
  duality gap where the prior binds. On the 2x2 example it is 16.0% below the best diagonal design.
- `read_switchback(..., jackknife=True)`: the half-panel jackknife for the state-aware and
  local-projection readings, with its own standard error and Fieller's interval for the steady
  state. On one zone at a = 0.9 over 200 periods the steady state's bias goes -0.68 → -0.12; on 16
  zones its coverage goes 0.82 → 0.93 (ADR 0143).
- `chc.regret.ce_regret_law` and `CERegretLaw`: the certainty-equivalent LQ regret's second-order
  generalised chi-square law, exact quantiles, P(destabilise) with a Clopper-Pearson bound, and a
  fourth-order validity share.
- `causal_plan(inner="newton")` and `RecedingHorizon(inner=...)` (experimental): a held barrier's
  rounds step by projected Newton on the box (Bertsekas 1982), the cost's Gauss-Newton matrix plus
  the penalty's Hessian, with Gauss-Newton and then the diagonal descent as fallbacks. On the SIR
  capacity plan (alpha 0.5), `max_iterations` at stationarity 1.7e-5 in 10 000 steps → `converged`
  at 1.5e-12 in 66. Box only; refuses support models, linear rows and more than 4096 actions. The
  default `"diagonal"` is unchanged, bit for bit (ADR 0144).
- `covariates=` (cross-fitted residualising) and `propensity=` (Tan's odds scale for a binary
  lever) on `msm_worst_case_mean`, `confounding_robust_radius` and `negative_control_gamma`.

### Changed

- `sutva_allocation` and `pessimistic_equilibrium_allocation` refuse a per-driver market.
- `confounding_robust_inflation`'s docstring says the bound is sharp per covariate value, and that
  the pooled sample is wider by 1/sqrt(1 - R^2).
- `regret_scaling`'s docstring says why it reads medians: the CE regret has no mean.

### Removed

- `oracle_allocation(steps=)`, deprecated in 0.22.0: passing it raises TypeError (ADR 0134, 0140).

### Fixed

- Under `integrator="rk4"` the tube's field part reads the field's error where each of RK4's four
  stages reads the field: at the stage's own state and drivers, under each box vertex, each stage
  carried by its own weight; a norm-bound tube reads the stages' largest. Before, it read the step's
  start only and dropped a dt^2 term. On 400 exact-flow logs the first step's misses went from rms
  1.07-1.19 / cover 0.89-0.92 to 1.00-1.03 / 0.93-0.94. The box form is now never narrower than
  `tube_actions="plan"` at the plan's actions under either integrator. Euler tubes are unchanged
  bit for bit (ADR 0141). The heating notebook's error bound at 07:00, read under
  `"rk4"`, moves 0.59 → 0.53 °C over the whole range and 0.30 → 0.33 °C inside the logged one.
- The tilt's "never a bonus" comment and ADR 0123 now state that the bonus survives relative to
  other zones on the budget simplex. No number moves.
- Docs: the media-mix numbers are re-measured on 0.22.0. The identified allocation gains +6.7%
  (was +4.2%), and the whole-horizon plan buys 1.5% more than the myopic rule, not 2.9% less;
  inflation 2.5-4.6x (was 2.5-15.4x).
- Docs: the pendulum case study's lever range and trusted step are re-measured: the plan leaves
  the logged range at its sixth step, and the certificate trusts the first step.
- Docs: the quickstart plant's adjusted channel reads 0.81, asserted 2.08 (was 0.84 / 2.15),
  under prescribe's Euler default; the causal-dynamics regret is 0.008 (was 0.014);
  `research.mmm` no longer says prescribe defaults to rk4.
- Docs: the BOPTEST-shaped tube is re-measured on 0.22.0. Under the rerun call it holds the plant
  at the first step on 0.944-0.975 of draws by cell, and 0.913 on the AR(0.99) cell, whose
  unlogged persistent disturbance is read in part as drift (noise read 0.056 K a step against the
  plant's 0.09 K); the tube's warning fires on every such log. The shortfall dates from 0.19.0's
  quadrature sum (0.950 → 0.909 on the same logs). ADR 0080 and 0105 carry dated lines.
- Docs: ADR 0111's held plans re-measured on 0.22.0: least true h median 0.505 → 0.423, and
  0.536 → 0.468 with a channel linear in the state; the truth stays inside on every log.
- The weighted van Trees floor no longer hands its integral a breakpoint at the interval's end: a
  prior mean of 1.9999999999999998 at width 0.05 put the kink at -39.99999999999999 standard
  deviations, and QUADPACK warned of bad integrand behaviour on a subinterval of no width.
- Tests: the sharp-share hypothesis test's reference no longer cancels near Gamma = 1 (it failed
  at Gamma = 1.000443760738591, relative error 1.19e-13 against 1e-13).

## [0.22.0] — 2026-10-26

### Changed

- **`prescribe` fits and plans by `"euler"` when no integrator is given** (ADR 0129), as 0.21.0
  announced; the `FutureWarning` is gone, and `integrator="rk4"` keeps 0.21's reading. The Euler
  fit gives the barrier an absolute radius, a bound on the channel's error, where the `"rk4"` fit
  gives a relative one: under a hidden confounder that moved the channel from 0.8 to about 0.41,
  held at `gamma = 2`, the `"rk4"` fit certified all 15 steps on six logs of six and the plant
  left the set; the Euler fit's held to margins of +0.38 to +0.42. A held plan mostly pays for
  it: the median held task cost rose in five worlds of seven, most under dead time (5.36 → 7.10).
  A log sampled from a plant in continuous time, such as the heating notebook's room, passes
  `"rk4"`.
- **The logger check's rejection is logged at INFO, not WARNING** (ADR 0136; ADR 0028 amended).
  The message and its fields do not change. Under an i.i.d. Gaussian latent confounder the logged
  path has exactly the law of an unconfounded loop whose channel is `b + cd/(d^2 + s^2)`, so every
  test that reads the log alone has power equal to its size, at every `n`. The check stays as a
  diagnostic of the logger's memory and of the columns it read.
- **The report's settings line names `nuisance_knots`** (`auto`, an integer or `none`), as the
  JSON does.
- **`drift_error` reads clusters and periods.** Given `clusters` or `periods`, a fit's
  `drift_error`, and the error of its adjustment set's push mean, are read from the cluster sums
  or the period cosines, as `channel_error` is; without them nothing moves. The tube is wider on
  short logs: the short-log bench's last step covers 0.974 (one lever, was 0.969) and 0.994 (two
  levers, was 0.985).
- **`FittedEquilibrium` has a new required field, `attract_se`**, so an instance built by hand
  passes it.
- **`hatchling` and `twine` are pinned to exact versions**, so a release builds the same
  artefact from the same tree.
- **The installation page names the conda-forge package**, `conda install causal-hybrid-control
  -c conda-forge`.

### Added

- **`chc.games.exact_congestion_allocation`** and `CongestionAllocation` (ADR 0134). They return
  the split of a lump-sum budget that completes the most rides through a logit congestion
  equilibrium, exactly: Berry's inversion, a Lambert W level shared by the unpaid zones, a
  vertex enumeration of the paid ones and a bisection on the level, with the vertex that
  certifies the optimum. Past 20 zones it refuses.
- **`FittedEquilibrium.attract_se`**: each zone's attractiveness standard error, from the
  Gauss–Newton covariance at the fit; `inf` where the logs do not identify it.
- **A floor on the Bayes regret itself** (ADR 0136). `InformationLowerBoundCurve` gains
  `weighted_bayes_floor` and `best_weighted_bayes_floor`, and `MultivariateVanTreesCurve` gains
  `weighted_bayes_floor`, by van Trees weighted by `C(b)` (Gill and Levit, Bernoulli 1995), beside
  the existing floors. At `rr = 0.5`, `b ~ N(0, 1)`, `I_n = 5` the regret's valid floor goes from
  0.0172 (0.230 of the Bayes regret) to 0.0489 (0.652) in closed form and 0.0596 (0.795) with the
  best weight; at `I_n = 1e4` both read 0.9997 of it. The matrix floor is `nan` where its
  Gauss–Hermite rule does not settle. `information_lower_bound_certificate(prior_width=0.25)`
  names the van Trees prior's width, which was fixed at 0.25.
- **`GateConfig(centred=True)`** (*experimental*, ADR 0135). The experiment reads each reward
  less a predictable level from the arms' earlier rewards, the doubly robust increment of
  Waudby-Smith et al. (2024); the guarantees hold, and shadow and deployed increments do not
  change. In blocks of one period at `mu = 0.5`, `s = 0.05`, an effect of 0.03 is deployed on
  200 of 200 paths at a median of 230 blocks, where 25 of 200 were within 3000. The gate's log
  records and `scripts/bench_gate.py` say which increments produced the e-values, under
  `centred`.
- **`GateConfig(check_burn_in=True)`** (*experimental*, ADR 0135): an exact randomisation test
  (Liu and Zhong, 2026) that a block's read mean does not move with the block before. It warns
  once per zone to raise `burn_in`, and moves no verdict. Its size was 1/400 where the burn-in
  covers the carryover and its power 400/400 where it does not. In blocks, set it beside
  `centred`.
- **`certify_safety(centre=, curvature=)`, `BarrierConstraint(centre=, curvature=)`,
  `SafetyCertificate.room_model` and `chc.plan.RoomModel`** (ADR 0132).

### Deprecated

- **`oracle_allocation(steps=...)` is deprecated**: the argument is ignored with a
  `DeprecationWarning` and leaves in 0.23.0. The ascent it ran is `chc.games.stackelberg_allocation`.

### Fixed

- **The channel's sensitivity radius is sharp** (ADR 0132). A confounder explains at most
  `(1 − 1/Γ)^2` of an action's variance, not `(Γ − 1)^2/Γ`, so `κ(Γ) = (Γ − 1)/sqrt(2Γ − 1)`: κ
  narrows by 1.05–4.0 at Γ 1.1–2.5, every Γ* under `sensitivity=` rises, and κ = 1 sits at
  Γ = 2 + √2, not 2. No finite level is refused: `certify_safety`, `BarrierConstraint` and
  `prescribe` no longer raise from Γ = (3 + √5)/2 on.
- **`prescribe`'s barrier reads each action from the log's mean action**, so Γ* and the certified
  steps no longer depend on where a lever's zero is. ADR 0091's example: Γ* 1.04 → ∞.
- **The barrier's room is read less half its curvature times the squared deviation** on a curved
  barrier. On a disk the first-order room certified a step whose plant reached `h = −0.10`.
  Affine barriers, which include all of `prescribe`'s, are unchanged bit for bit.
- **The tube's field part is one first-order term** (ADR 0133): the channel's error times the
  action's distance from the log's projected action, the drift's own error, their covariance and
  the push mean's, read at the box's vertex where it is largest. Before, the channel's and the
  inherited parts were added in quadrature from the mean action. At the far vertex, Euler:
  coverage 0.89–0.90 → 0.925–0.94 (rms z 1.18–1.19 → 1.04).
- **An rk4 fit's tube carries what its field inherits through the fixed point**, and the cross
  term rk4 adds. At the mean action on exact flows: coverage 0.70–0.80 → 0.935–0.95 (rms z
  1.53–1.88 → 1.02–1.03). Under an AR(0.8) push with periods, ±t13 coverage 0.75 (Euler) and 0.55
  (rk4) → 0.94.
- **`SharedStateMarket.oracle_allocation()` returns the exact optimum** (ADR 0134), where it ran
  a 1200-step ascent that stopped at a local maximum. Over markets 0–29 the 2500-step ascent fell
  short on 17 in float64 (by up to 0.215 rides) and 13 in float32 (0.303); market 1 at the default
  1200 steps: 10.55 → 11.22 rides.
- **`fit_equilibrium` stops where it has converged** (ADR 0134). It stopped on SciPy's default
  relative fall of the objective and reported `converged=True` at Bates and Watts' relative
  offsets up to 2.6. It now polishes by Levenberg–Marquardt and Gauss–Newton steps to an offset of
  1e-3, and `converged` says whether that held. Market 2's mean squared residual falls 2.1 %.
- **The marketplace planner holds a zone the fit does not identify at zero incentive**: one whose
  `attract_se` is infinite or exceeds its attractiveness. The polished fit had run such a zone's
  attractiveness freely, and the plan spent 3.1 of 6 on it in market 2's 50 blocks, winning 0.15
  of the lift; now 0.68. Over markets 0–29 at 50 blocks the worst share goes 0.150 → 0.507 in
  float64 and −0.564 → 0.155 in float32; the medians are the early stop's within noise. The tilt
  is unchanged and is re-measured in the docs: −0.022 ± 0.012 at 400 blocks and −0.057 ± 0.025 at
  50 over 30 markets.
- **`information_lower_bound_certificate` raises `ValueError`** for an `rr` or a `prior_width`
  that is not positive and finite, where it returned numbers.

## [0.21.0] — 2026-10-24

### Changed

- **More names say what they hold** (ADR 0130). `confounding_robust_lq_regret` and
  `confounding_robust_lq_regret_matrix` are `confounding_robust_lq_second_order_regret` and
  `confounding_robust_lq_second_order_regret_matrix`: they return `L_reg (eps + Delta)^2`, which the
  exact worst regret exceeds by 0.9 % at `Gamma = 1` and by 5–8 % at `Gamma` 1.5–5.
  `MultivariateActionFloor.floor` and `MultivariateVanTreesCurve.floor` are `local_floor`: the
  floor is read at one plant, and a Bayes action can go below it (0.075 against 0.333 at `b = 0`).
- **The benchmark row that leaves the logged confounder out is `predictive-omitted`**, beside
  `predictive-all`, in `PricingTask` and `InventoryTask`. There is no alias: reading `"predictive"`
  from a task's results is a `KeyError`. `leaderboard` and `leaderboard_multiseed` widen the name
  column to the longest name, 14 at the least. No number moves.
- **The quickstart, the README and the start-here notebook pass `integrator="euler"`**: their logs
  are weekly panels stepped by their one-step map. The quickstart's trustworthy prefix stays 3
  steps, its barrier's `gamma` now a level of the channel's sensitivity model. The heating notebook
  passes `integrator="rk4"`, since its room follows a law in continuous time, and the scripts that
  recorded measurements under `rk4` pass it too.
- **The marketplace's shares and its tilt are read over 30 markets**, not five: on 400 blocks the
  equilibrium-aware plan wins 77–100 % of the best plan's lift (median 94 %), 52–100 % on 50
  (median 85 %), and against a response of zero the tilt moves that share by −0.027 ± 0.016 and
  −0.064 ± 0.024. ADR 0123, which said the tilt added nothing on the fitted class, now says it
  costs share there, most in short logs, and stays as a hedge against a misspecified market.

### Deprecated

- **`prescribe`'s default integrator becomes `"euler"` in 0.22.0** (ADR 0129). Not given, it is
  `"rk4"`, and a `FutureWarning` says so. The Euler fit gives the barrier an absolute radius: where
  an unrecorded confounder moved the channel from 0.8 to about 0.41, held at `gamma = 2`, the `rk4`
  fit's relative radius certified all 15 steps on six logs of six, and the plant left the set on
  each (least margin -0.023 to -0.077); the Euler fit's absolute radius certified all 15 at margins
  +0.378 to +0.415. Its held plans mostly pay for that: the median held task cost rose in five of
  the six worlds whose plant the `rk4` plan kept in the set (7.10 against 5.36 under a dead time,
  4.70 against 4.17 at a saturating response) and fell under a persistent demand (4.44 against
  4.53); the rounds ended on their budget on 13 logs of 42. From 0.22.0 a default call with
  constraints at `gamma` at or past `(3 + sqrt 5)/2` raises. Pass `integrator="rk4"` to keep the
  current fit, or `"euler"` to plan by the map now.
- The old names of the two regret functions and of the two `floor` fields warn with a
  `DeprecationWarning` and leave in 1.0. At 1.0 `DecisionCertificate.to_json` stops writing
  `identification_radius`, and its `schema_version` moves to 3.

### Fixed

- **The Euler fit holds the adjustment set in its drift** (ADR 0129), as the `rk4` fit does: each
  covariate that is not a driver joins the drift regression in the nuisances' basis, held over the
  step, about its mean on the log, and leaves the returned field. On `x' = x + (-0.7 x + 0.8 u + z)`
  a confounder leaning on the state by 0.5 set the decay at -0.195 over 60 logs of 1000 transitions,
  its interval covering -0.7 on none (now -0.700, covering on 93 %); drawn apart from the state, it
  left the drift's error 99 times as wide. The channel and its error do not move. On the
  misspecification suite's plant the Euler plan's median regret fell from 0.990 to 0.0112 under a
  persistent demand (`rk4`: 0.0113) and from 0.0142 to 0.0018 well specified (`rk4`: 0.0018).
- **The tube reads what an Euler field inherits at the log's mean action** (ADR 0131): the mean of
  the adjustment set's push on the log, and the channel's error carried through the drift
  regression's target. The push's spread in the drift's residual had covered both. Holding the
  push took it out, and at a state 2.5 of the log's spreads from its mean the drift's miss read
  1.80 of its standard error in root mean square, `+-1.96` of it holding 0.72 of 40 logs; it now
  reads 1.06, holding 0.97. `drift_error` keeps its meaning, the regression's own error. A `"rk4"`
  fit reads as before.
- **The marketplace no longer calls its adjusted responses de-confounded.** The logging policy
  splits one budget by a softmax of every zone's demand, so a zone adjusted for its own demand
  keeps the confounding that runs through the others'. Against its logs rerun with incentives that
  do not follow demand, `calibrate_naive_causal` read up to 0.33 higher over 30 markets, and
  `calibrate_shared_state` 0.20 to 0.59: holding the block's total incentive takes out its
  randomised budget and keeps the part that follows the other zones' demand. The planner reads
  the response only through its tilt. The test that read a response's correlation with demand
  near zero as no confounding reads the responses against that rerun.

### Notes

- `LoggerCheck`, read as a stop, removed failed claims no more often than it refused sound ones in
  any of nine worlds of 200 panels, eight with a wrong graph (one-sided Fisher p 0.64 to 1, size
  0.058); its docstring and ADR 0028 say so. It stays an experimental report.

## [0.20.1] — 2026-10-24

### Fixed

- **`certainty_equivalence_gap` read the gap as a difference of two closed-loop costs**, and lost
  every digit below the rounding of the cost: it read 0.0 and -4.4e-15 where the gap is 2.15e-16
  and 3.4e-15, and 6.5e-5 of it at a gain error of 2e-3. It now solves the Lyapunov equation forced
  by `dK'(R + B'P*B)dK`, a sum of non-negative terms, to 1.1e-7 relative at 2.15e-16
  (`validation/ce_gap_cost_difference.mac`). `exposure_map_certificate` and
  `multivariate_interference_certificate` read their slope of 4 down to an error of 1e-4, where
  they took the logarithm of zero and of negative gaps.

## [0.20.0] — 2026-10-22

### Added

- **`SafetyCertificate.deviation`, the plant's deviation tube** (ADR 0119), and
  **`DecisionCertificate.radius_model` and `lever_range_step`**, in `to_json` and the report, which
  had used the relative radius's wording for an absolute one too.
- **`CausalGraph.adjustment_set(given=)`** for nodes every set holds, valid exactly when some
  observed superset of them is (checked by brute force on 5,243 random DAGs), and
  **`CausalGraph.lags`**, recorded by `unrolled`.
- **`ZoneDecision.bayes_action(prior)`**, the action that minimises the expected cost under the
  prior: the certainty-equivalent solve with its action weight raised by `(C'QC)∘S`.
- **`FittedEquilibrium.lack_of_fit` and `incentive_z`.** A pooled F test of each zone's residuals
  on a quadratic in demand and incentive, and a Vuong z of the fit against one with no incentive
  response. `fit_equilibrium` warns below 0.01; the planner refuses an `incentive_z` below 1.645.
- **A `persistent_treatment` warning** from `local_projection_irf` and `delay_estimate` where the
  treatment's own past predicts it beyond the controls (Ljung–Box at 1e-3): on 200 seeds it fired
  on every AR(0.9) and AR(0.2) treatment and on 0.5 % of white ones.
- **A `transitions` warning** where most units give no transition on the panel's step.
- **`RunProvenance.radius`**, also in its JSON: the radius the barrier read, `"absolute"` or
  `"relative"`, and None where no barrier was audited.
- **A scan for private labels.** A test fails on any result or section number from an unpublished
  research log in the library, its docs, `validation/`, `proofs/`, `scripts/`, `tests/` and
  `fuzz/`; cited sections of published sources still pass.

### Changed

- **The defaults 0.19.0 announced are the defaults** (ADRs 0125–0128). Each one's
  `FutureWarning` is gone.
- **`prescribe` reads its fit's own absolute radius on the channel** (`radius="auto"`, ADR 0125):
  `ChannelSensitivity.from_fit` at 0.95, at each planned step's predicted state, in the held solve
  and the audit alike. On logs with an unrecorded confounder held at γ = 2, the plant's least
  margin went from −0.19/−0.02/−0.14/+0.09 to +0.37/+0.43/+0.38/+0.44, with all 15 steps certified
  under both radii. Where the fit gives no absolute radius, the default `rk4` fit's among them, the
  barrier reads the relative one and an `INFO` record (`chc_event="radius"`) names why; `rk4`
  stays the default integrator. `radius="absolute"` raises on a fit that gives none;
  `radius="relative"` asks for the share. Under the absolute radius a γ of (3+√5)/2 or more is
  refused.
- **`causal_plan` and `RecedingHorizon` read the tube against `tolerance=1.0`**, one unit of the
  state. Up to 0.19 the default was `inf`, which read `no_tolerance`.
- **`fit_causal_residual` and `prescribe` read spline nuisances** (`nuisance_knots="auto"`,
  ADR 0127), the sieve chosen out of fold. On the misspecification gate's curved plant the channel's
  interval now covers on 39 of 40 logs, where the polynomial covered on none with a bias of 8.2
  errors. `nuisance_knots=None` keeps the polynomial, and the spline check still warns there.
  `RunProvenance.nuisance_knots` records `"auto"`.
- **`sensitivity_analysis` reads `std_error` and `e_value_ci` HC3** (`robust=True`, ADR 0127). On
  heteroskedastic logs the classical error's interval missed 22.5 % of the time, HC3's 5.6 %.
  `robust=False` keeps the classical error; the robustness value keeps the classical t.
- **`fit_lift` reads its errors as AR(1) by default** (`serial="ar1"`, ADR 0126). Over 200 worlds
  at persistence 0, 0.3, 0.5 and 0.8 its 5 % test rejects 7.0, 5.0, 7.0 and 3.5 % of true nulls,
  where `serial="independent"` rejected 4.0, 11.5, 16.0 and 29.5 %; 95 % intervals cover
  0.950–0.980.
- **`roi` and `marginal_roi` count the carryover past the window** (`tail=True`). The return of
  the last of 52 periods at retention 0.9 and length 30 reads 0.0165, not 0.000327. A response
  that is not a `Channel` raises `TypeError` unless `tail` is given, since its tail is unknown.
- **`pessimistic_equilibrium_allocation` requires `equilibrium=`**, a `FittedEquilibrium`; a call
  without it raises `TypeError` naming `fit_equilibrium`.
- **Undeclared text periods are refused** with a `PanelError` (ADR 0128), as the 0.19.0 warning
  said they would be. `frequency="observed"` reads them in sorted order.
- **Four names say what they hold.** `DecisionCertificate.identification_radius` is
  `channel_error`, `ConfoundingRobustLQRegretCurve.regret_bounds` is `second_order_regrets`,
  `highprob_regret_certificate` is `local_highprob_regret_certificate`, and
  `NonlinearDwrCurve.denominator_against_result_55` is `denominator_against_closed_form`.
  `DecisionCertificate.to_json` writes `channel_error` and still writes `identification_radius`.
- **Docstrings, comments, derivations and proof comments state the results they cite**, or name
  the public function, derivation or proof that holds them, instead of numbers from an
  unpublished research log. Four Rocq lemmas in `constrained_plan_regret.v`,
  `multivariate_van_trees.v` and `greedy_fill.v` are renamed to say what they state.
- **`DynamicLinearModel` and `GeoDLM` default to `form="directional"`** (ADR 0121): they discount
  only the directions the last `p` steps of `F` read. Component discounting inflated each block's
  variance apart from the blocks' correlation, so where the data resolve a sum better than its
  parts the intervals were wrong with no warning: 90 % intervals covered 1.000, 0.999 and 0.994
  beside a constant, prices held 26 weeks and a trend, and 0.82–0.87 beside a seasonal. Over the
  23 static worlds of the same grid the default covers 0.891–0.902. A truth that moves in a
  direction the data do not read is not widened for (0.823 against additive's 0.999). `"additive"`
  and `"multiplicative"` remain; `constrained_sample` needs `"additive"`.
- **`nuisance_knots` cross-fits three sieves** (a spline with the covariates' powers, one without,
  the polynomial alone) and keeps the best out of fold (ADR 0120). On heavy-tailed covariates a
  row past the outer knots read the powers at the power of its distance: at 500 rows `"auto"`
  scattered 14.8 times the polynomial on one t(3) log. It now scatters at most 1.01 times the
  polynomial wherever the polynomial is right, and 0.43–0.67 times on lognormal and t(3) logs.
- **`dml_point_and_se` and `estimate_effect_dml` cross-fit on five folds by default** (were two):
  the estimate's standard deviation falls from 0.0751 to 0.0579 at 200 rows, coverage 0.95–0.98.
- **`design_experiment` judges an experiment against the Bayes action**, not the
  certainty-equivalent one, in both arms (ADR 0124). Where the local regret model misses Monte
  Carlo by more than 25 %, or its own experiment does not pay, Monte Carlo chooses the
  allocation among none and the model's best at halving spends. At a unit cost of 0.07 it
  abstained, saying no experiment pays, where one unit was worth 0.59; it now runs that unit.
  A verdict's reason says what was scored.
- **The Koopman lift is centred and carries a constant** (ADR 0093 amended): its closure verdict
  and its controller no longer move with the state's offset (one verdict at levels 0, 1, 5 and
  273.15, which read refused, accepted, refused, refused), and `koopman_controller` refuses a law
  whose closed loop leaves the target. Gains, `channel` and `residuals` gain a row or column.
- **A held barrier's rounds share one budget of `steps` for each set of held next states** (a
  held plan takes at most twice `steps`, plus `steps` each time a next state joins), each round
  gets half of what is left, and a round its budget cut no longer grows the penalty. Each of up to
  31 rounds had its own `steps`, and a cut round grew the penalty tenfold: on an oscillator at
  `steps=10` the plan cost 134 % above the optimum; over steps 3–100 the worst is now 14.9 %.
- **A held plan that does not converge is the candidate the audit certifies over the most leading
  steps**: the rounds' iterates and the projection onto the longest leading run of steps a
  projection holds. It was the rounds' last iterate, which on a confounded integrator under the
  deviation tube met the condition at no step; now 7 and 8 of 12.
- **Held solves under a non-zero radius take longer**: the deviation tube ties each next state to
  every earlier action. A two-lever oscillator needs about 40,000 descent steps to converge, and at
  the default 10,000 ends `max_iterations`, every step certified.
- **`prescribe` ends the certified horizon at the first step that sets a lever outside its logged
  range**, recorded as `lever_range_step`; it had only warned.
- **A panel's undeclared numbered periods off every uniform grid are refused**, naming the row:
  one period at 3.3 or 3.0000001 silently removed a transition from every other unit (902 of 950
  left). `frequency="observed"` still ranks them.
- **Time-zone-aware stamps at more than one time of day are held as UTC instants** unless a
  calendar is declared: hourly stamps were refused across the autumn change ("appears twice") and
  lost a transition in spring. `panel["time"]` holds UTC for such columns.

### Deprecated

- The old names of the four renamed attributes and functions above warn with a
  `DeprecationWarning` and leave in 1.0.

### Removed

- **The paths the research modules left in 0.19.0** (ADR 0128): `chc.benchmark`,
  `chc.causal_bench`, `chc.deep_galerkin`, `chc.epidemic`, `chc.flagship`, `chc.galerkin`,
  `chc.koopman`, `chc.lalonde`, `chc.meanfield`, `chc.mintime`, `chc.mmm`, `chc.sensitivity`,
  `chc.spine`, `chc.surrogate`, `chc.symbolic` and `chc.transport` no longer import, and the
  research halves of `chc.regret`, `chc.games` and `chc.residual` are no longer served there.
  Import each from `chc.research.<module>`. The top level's deprecated names stay until 1.0.
- The `FutureWarning`s that announced the defaults above.

### Fixed

- **An instrument's first stage reads the state in the nuisances' own basis.** It was the
  polynomial in the state and the instrument, which a spline sieve without powers does not span,
  so a zero instrument read relevances 0.15, 0.10 and 0.055 and an identified channel. With no
  knots the first stage is the polynomial, bit for bit.
- **A held plan compiled its rounds' descent twice** whenever the rounds used both stopping
  tolerances: the tolerance was a Python number, and the compiled program was keyed on it. Each
  held problem now compiles the descent once; on the quickstart's held plan the compiled held
  programs fall from 14,531 to 8,370 HLO instructions. Plans are unchanged bit for bit in float64
  and float32.
- **`certify_safety` certifies a barrier step only where the plant's deviation tube keeps it in
  the set** (ADR 0119): `h - ||grad h|| e >= 0` at the step and the next state, `e` the tube of a
  plant whose channel is within the radius, read off the map the plan is rolled out by. The
  condition was read at the model's open-loop states alone, so a plan certified on every step let
  such a plant leave the set: worst `h` -0.13 to -0.50 on stable and integrating drifts with an
  exact absolute radius, and on 18 of 20 calibrated unstable logs (now none). The tube is a bound
  where the model is affine in the state and `h` affine, to first order elsewhere, and covers the
  channel's error only. The held solve holds the same condition.
- **`prescribe` under a declared calendar read `known` physics on steps counted from 1970**: a
  weekly season on a daily panel gave a channel of 3.48 where it is 1. Steps count from the
  panel's first period under every frequency.
- **`prescribe` reads a graph over the period a transition spans** (ADR 0122), the states at its
  start held. A logger that reads a constrained state (`c -> u`) was refused, which 0.18.0 had
  identified; it is identified again, the channel 0.828 and -0.008 for 0.8 and 0. A logger that
  reads the state its lever moves raised `CyclicGraphError`; draw it with
  `CausalGraph.unrolled(..., lags=1)`.
- **Under `integrator="rk4"` a covariate's push is held in the nuisances' basis**, not only its
  linear part: a curved push left the channel scattering 30.7 times its error, covered on 2.5 % of
  logs (now 0.98 and 97.5 %).
- **The nuisance check reads the move in its own paired-score error**, with a rounding floor and a
  t(ν) limit on few clusters or periods. It fired on heavy-tailed, exactly solved and few-period
  logs where the polynomial holds (5.7 to 49.5 on exact logs); now on none of them, and on 40 of
  40 logs of a curved plant.
- **A held plan read `converged` where its stationarity was beyond its tolerance** (3.9e-5 against
  1.4e-6 on an epidemic); `converged` now requires it within, and is read on the plan even where
  the budget cut the last round's descent (a floor read `max_iterations` at 5e-9 against 1.4e-6).
- **A model not affine in the action, or a path that overflows, is refused before a held solve**,
  not after it, and without the divide warning.
- **`finite_horizon_dlqr` returned a saddle's gains for a negative action weight**; it refuses
  where `r + b'Pb` is not positive definite at some step.
- **A float32 plan from NumPy float64 inputs raised JAX's truncation warning**; the start is read
  in JAX's precision.
- **The gate's carryover check is read within each mode.** A deterministic candidate with no
  carryover was warned of on 26 of 200 paths at base 0.4 and 123 at 0.6 (now 9 and 4); costs at
  lags 1, 3 and 5 are still warned of on every path.
- **`GateConfig` refuses a non-whole or boolean `horizon`, `block_length`, `burn_in` or
  `carryover_lags`** instead of failing later.
- **Channels and adstock kernels refuse negative or non-finite spend**: Hill read 0.1 and
  Michaelis–Menten -0.0002 on `[1, -1, 2]`. `roi` and `marginal_roi` accept `tail=np.bool_`, and
  their tail warning fires only where the tail moves the number, quoting both readings.
- **`fit_equilibrium` refuses malformed logs, fewer blocks than its parameters and non-positive
  demand**; the planner refuses a response or an equilibrium of another zone count (a JAX
  `TypeError` before). It warned of nothing on a market whose attractiveness does not move with
  demand (incentive error +0.53 on 2.5) and planned through incentives shuffled across blocks;
  the new fields flag 20 of 20 such logs and refuse 40 of 40.
- **`AllocationWeight.margin_sds` and `expected_regret` refuse a covariance that is not one**
  (NaN or `-I` read as an infinite margin).
- **An unresolved DLM direction raises `FloatingPointError` naming it** once the posterior
  correlations' eigenvalues span 1e13; the filter ran 1500 steps with `Q` at 1e25. `smooth` and
  `backward_sample` refuse an evolution variance that is not one (negative smoothed variances
  under the multiplicative form), an observation past the float range is refused without a
  `RuntimeWarning` first, and a boolean, text or subnormal discount, period, scale or dof is
  refused.
- **`refute_effect` refuses a `subset_fraction` outside (0, 1) or too small to fit.**
- **The research certificates' edges**: the information certificate reads its knife edge
  `rr = b²` by a tolerance (it read a slope of -0.964 for `nan` there),
  `confounded_turnpike_certificate` refuses a horizon below 2, `panel_estimator_certificate`
  refuses fewer than 10 draws or 40 bootstrap samples (a `nan` interval), the deep-Galerkin
  residuals read the stored trajectories and a boundary residual checks both ends, and the
  mean-field oracle also searches by projected gradient (its regrets read 2.88 low).
- **Two research floors and a plan diagnostic lost digits to subtraction.**
  `ensemble_control_certificate`'s floor at `rr = b0²` kept 1e-4 of its digits at a spread of
  1e-4, `causal_vs_predictive_certificate`'s predictive floor 2.7e-5 at a bias of 3.8e-6; both
  now read each action's shift from the reference directly (1.3e-13 and 3e-16 against exact
  rationals). A plan's stationarity reading overflowed and warned on a gradient past 1e154, and
  `adaptive_exploration_certificate` took the log of a zero regret at `rr = b²`, where its slopes
  are now `nan`.
- **Docstrings narrowed to what holds**: the Van Trees regret floor and the high-probability band
  are local (0.80 of the floor for a Bayes estimator; coverage 0.725 near the knife edge),
  `penalty_trajectory`'s second-order bound holds while the curvature times the radius is below
  0.8, a channel's error is conservative where a push lies outside the nuisances' span, and the
  marketplace's headline share is `fit_equilibrium`'s.

## [0.19.0] — 2026-10-19

### Added

- **`fit_lift(serial="ar1")` reads each geo test's noise as an AR(1).** Under AR(0.8) noise the
  independent check rejected the true channel on 30 % of worlds at 5 %; with `serial="ar1"` its
  size is 4.5–6.0 % and the coverage 95.5–98.5 % at persistence 0 to 0.8. `LiftFit.ar_coefficient`
  holds the estimate. The default is unchanged.
- **`fit_causal_residual(unconfounded=)` and `times=`.** An empty adjustment set that a graph
  proves enough (a randomised lever) is fitted as identified, with its errors and its tube;
  `prescribe` sets it from the graph. `times=` reads the known physics at each transition's start.
- **`sensitivity_analysis(robust=True)` reads its standard error HC3**, and `e_value_ci` with it:
  where the noise grew with the action the classical 95 % interval missed 22.5 % of 4000 logs of
  200 rows, HC3's 5.6 %. Left at `None` it reads the classical error and warns (`FutureWarning`)
  that 0.20.0 reads HC3. The robustness value keeps the classical `t`, on which its closed form
  is defined.
- **`fit_causal_residual(nuisance_knots=)` and `nuisance_shift`** (experimental). The nuisances
  were polynomials of a fixed degree: a lever set by `tanh` and a drift with `sin` in it left a
  channel 0.62 below its truth at 1000 and 4000 rows, covered on none of 200 logs, and a higher
  degree ran off in the other fold's tails. `nuisance_knots="auto"` adds a natural cubic spline
  in each covariate at `ceil(N^(1/3))` quantile knots: bias 0.18, 0.05 and 0.18 of the channel's
  error at 1000, 4000 and 16000 rows, coverage 0.955, 0.970 and 0.950. `nuisance_shift` reads
  how far a refit moves the channel, in its errors (53 to 61 there). The default is unchanged.
  `prescribe(nuisance_knots=)` passes it to the fit, and `RunProvenance.nuisance_knots` records it.
- **`fit_lift` tests its independent-noise premise.** With `serial="independent"` it reads the
  residuals' lag-1 correlation within each test (Breusch–Godfrey), keeps the p-value in
  `LiftFit.serial_p_value` and, below 0.05, logs a WARNING that names `serial="ar1"`: on 200
  worlds it fired on 5.5 % of independent noise and on 51 %, 93.5 % and 100 % at AR(0.3), (0.5),
  (0.8), where the check rejected the true channel 11 %, 17 % and 30 % of the time. Left at
  `None`, `serial` reads `"independent"` and warns (`FutureWarning`) that 0.20.0 reads `"ar1"`,
  which on independent noise rejected 6.0 % and covered 96.5 %.
- **`SolverStatus` `infeasible`**: barrier rounds whose penalty reached its ceiling with a step
  still short of the condition.
- **`BarrierConstraint(u_box=)`**, the box the audit after the solve reads `gamma_star` on.
- **A `lever_range` warning** when a prescription sets a lever outside the range the panel logged.
- **Misspecification tests as a CI gate** (`tests/misspecification/`, ADR 0115). Each public
  certificate is read on plants its model gets wrong: a persistent confounder, AR noise, dead time,
  nuisances outside the sieve, actions outside the logged support, a plant unlike the model. Each
  test asserts that the certificate holds at its level or says so: 34 pass. The tube under a
  persistent confounder is read over 16 logs against a floor sized by the spread between logs:
  0.9463 by step 13 (0.765 at step 15 before its noise was carried as a VAR(1), 0.944 before it
  carried its read's error), 0.9484 over 256 logs. Eight cases were
  strict xfails before this release's fixes, among them the channel's interval outside the sieve
  and the `"mis"` interval under a model error, each covered on 0 of 40 logs. The default `pytest`
  deselects the suite; a CI job of its own runs it, and so does `just misspecification`.
- **`SafetyCertificate.radius_model`** says which radius the audit read: `"relative"`, the default
  share of the fitted channel, which at every level stays within the estimate's own size of it, or
  `"absolute"`, a `ChannelSensitivity`'s bound on the channel's error. A fitted channel of 0.004
  for a plant's 1 reads `gamma_star = inf` under the share, and now says the radius is relative.
- **`fit_causal_residual` says when its default nuisances miss the log's.** Left at
  `nuisance_knots=None`, an identified, unweighted fit without an instrument solves its channel's
  moment once more on `"auto"`'s nuisances, at its own target, and warns (`FutureWarning`) where
  the channel moves by more than three of its errors, naming 0.20.0's default, `"auto"`. With a
  drift and a logging rule outside the polynomial it moved by 5.8 to 10.4 errors and warned on 40
  of 40 logs, whose intervals covered on none; on 120 logs of linear plants and 20 of the
  quickstart's it moved by 0.89 at most and warned on none; on one serial log of a linear plant it
  warned on 2 % of logs at 100 rows and on none at 200. The fit returned is unchanged. The shift it reads is a refit's: the same number under `euler`, within
  0.006 errors under `rk4` on linear plants, where one Newton step carries it to the refit's fixed
  point. It fits nothing more, and adds 10 to 30 % to a default fit and at most 7 % to `prescribe`;
  a refit added 115 to 180 % and about 50 %.
- **`prescribe(neighbours=)` checks for spillover, and `prescribe(clusters=)` fits on groups.**
  With zones whose incentive moves their cluster-mates' supply, the zone-by-zone channel read the
  incentive's own push, +0.414 off the effect a plan that moves every zone gets, and covered it on
  no seed of 40; the check rejects on all of them (0.025 without spillover), and the fit on the
  clusters lands +0.0035 off with coverage 1.00 (ADR 0113). `Prescription.interference`,
  `interference_check` and `InterferenceCheck` are experimental; `RunProvenance.clusters` and the
  certificate's `interference_p` go to JSON.
- **`marketplace.fit_equilibrium` estimates the congestion equilibrium from the logs**, and
  `pessimistic_equilibrium_allocation(equilibrium=)` plans through it. On 400 blocks it wins 89–100 %
  of the best plan's lift over no incentive on five markets, and a fit on incentives shuffled across
  the blocks wins none (ADR 0114).
- **`ChannelSensitivity`, an absolute radius for the barrier audit**: `certify_safety(sensitivity=)`
  and `BarrierConstraint(sensitivity=)` read the channel's sampling error plus the bias a hidden
  confounder within `[1/Γ, Γ]` on the levers' density can put into a least-squares Euler channel,
  at each step's predicted state. Over 200 confounded logs the default share certified a prefix the
  true plant left the set within on 26–28 % of logs; the absolute radius on none.
- **`plan_regret_bound(constraints=)`** prices a plan against the box and the linear rows it was
  solved under: a plan at the optimum under a binding budget read 0.0885, now 4e-13.
- **`DeploymentGate` warns of carryover when not in blocks** (`GateConfig.carryover_lags`, 5 by
  default; 0 turns it off). The logged actions are randomised, so a reward that reads a decision
  up to five back shows as a correlation with that decision's score; the gate logs
  `gate_carryover` once per zone, naming the lag and the block design, and moves no verdict. An
  action paying 0.4 now and costing 0.6 three decisions on, deployed on every path, was warned of
  on every path at a median of 150 decisions; on four nulls the check warned on 0.020 to 0.050 of
  200 paths.
- **`AllocationWeight.margin`, `margin_gradient` and `margin_sds` read how far `decision_weight`'s
  second order reaches.** *Experimental.* A channel held at an end of its box carries no weight;
  its `margin` is how far its return on a currency unit stands from the budget's price,
  `margin_gradient` how much of it a unit error in each parameter uses up, and
  `margin_sds(covariance)` the margin in standard deviations of what errors of that covariance use
  up. On three instances of concave channels, one held at a floor, where the margin stood 2.7
  standard deviations or more the plans' losses summed to their own `d' W d / 2` to 1.1%; at
  1.2–1.4 standard deviations 8–13% of the plans moved the channel off its end and the losses were
  1.15–1.20 times it, which the weight alone gave no way to see. On three exponential channels,
  400 plans each: 1.002 ± 0.003 at 3 standard deviations, 1.27 ± 0.08 at 1.3 and 1.84 ± 0.13 at
  0.3. `validation/allocation_decision_weight.mac` holds the margin and its gradient to their
  closed form (STEP 3).
- **`roi(tail=)` and `marginal_roi(tail=)` count the carryover past the series' end.** `True`
  extends the series by the kernel's length less one periods of no spend, a whole number by that
  many, `False` keeps the cut. Through a geometric kernel of retention 0.9 and length 30, the last
  of 52 periods' `marginal_roi` read 0.0003 cut and reads 0.0156 with its tail, 52 times more;
  over the last 12 periods 6–7 times, over the whole series 1.3–1.6 times. The default is
  unchanged (ADR 0109).
- **`allocate(schedule=True)` searches a spend for each period.** *Experimental.* On S-shaped
  curves one rate a period is not the best schedule: one Hill curve of slope 3, 1.2 over four
  periods, returns 0.105 flat and 0.633 spent in one period, which the schedule finds and closes
  on. Where every kernel is one period long the schedule is searched in boxes over the periods and
  channels, each channel's periods read in falling order so that their orders are not bounded
  apart (three channels over six periods: 13–17 boxes, closed, where unordered the search took 499
  without closing). Where a kernel is longer it is the best of local ascents, bounded by the
  curves' concave envelopes, reported with `limit="local"` and a warning when that bound does not
  close. `Allocation.schedule` holds it; `SearchLimit` gains `"local"` (ADR 0110).
- **`DecisionCertificate.tube_autoregression`**, the VAR(1) coefficient `Phi` that the tube
  carries the plan's one-step error by. `causal_plan(noise_persistence=)` takes an `(n, n)`
  coefficient beside a lag-1 correlation, and refuses one whose `noise - Phi noise Phi'` has a
  negative eigenvalue.
- **A `tube` warning where the channel's residual persists within units** (`noise_persistence_p`
  at most 0.05). An unlogged disturbance that persists is read in part as the state's drift, so
  the noise the tube reads is smaller than the plant's. Under an AR(0.9) disturbance of standard
  deviation 2, the tube held 0.918 at step 1. The report's persistence line says so too.
  `trustworthy_steps` does not change.
- **Each docstring that cites a proof or a derivation is tied to a test of its code.** The 126
  objects in `src/chc` that cite a file under `proofs/` or `validation/` each have property tests
  of the cited statement on the float code (`tests/test_formal_*.py`), and
  `tests/test_formal_links.py` fails on a citation without one. Of 22 expected failures, on 18
  statements the code did not satisfy, 15 are fixed below and 7 are docstrings narrowed to what
  their lemmas prove; none is left. The theory page lists them.
- **`CappedExplorationPolicy.last_round`**: the amount the last exploring round spends, below the
  cap where the optimum fills it partly.

### Changed

- **Undeclared text periods raise a `FutureWarning`**: they sort as text (`"10"` before `"2"`).
  `frequency="observed"` keeps that reading without it.
- **The tube's field error is the scale of the Euclidean norm over the states.** It was the root
  mean over the n states and m levers, √(n·m) smaller; the drift's part grows by √n. Tubes widen,
  and certified horizons can shorten where the model's error dominates the noise.
- **`IV2SLS.estimate`'s default `covariates` is `("x",)`**; it was `("x", "z")` and ignored them.
- **A held plan reports an augmented-Lagrangian stationarity**, where it reported `not_evaluated`;
  barrier rounds take a different number of descent steps (about 11× fewer on the receding-horizon
  oscillator, 2.5× more on the pendulum demo).
- **`pessimistic_equilibrium_allocation` without `equilibrium=` raises a `FutureWarning`**: it plans
  through the simulator's own equilibrium, which no log supplies; a future release will require
  `equilibrium=`.
- **`KoopmanModel` reads closure residuals over each feature's spread about its mean**, so some
  gains granted before are refused.
- **Documentation states what results rest on.** The README ties the headline to a confounder the
  predictive baseline leaves out, the LaLonde result to the Dehejia–Wahba subsample, and the
  BOPTEST run to a forecast MPC outside `prescribe`; the proofs are said to check algebra, and 26
  docstrings name what their proof proves. `multivariate_action_floor` is labelled local;
  `confounding_robust_lq_regret` a second-order term, not a bound; `allocate` on S-curves the best
  flat plan; `stackelberg_allocation` a local maximum; the marketplace's planner is handed the
  simulator's equilibrium. Premises are stated for local projections under a persistent treatment,
  the "mis" estimate, the experiment's CE action, the gate's steady contrast, the single-Gaussian
  `SupportModel`, fixed-degree nuisances, and `plan_regret_bound`'s unread rows.
- **`prescribe` labels its `gamma*` a relative margin**: its radius is a share of the fitted
  channel, not a level of confounding, and its `rk4` fit has no absolute sensitivity model.
- **`roi` and `marginal_roi` warn (`FutureWarning`) where an unset `tail` cuts the number**: on a
  `Channel` whose window spends in the kernel's last `length - 1` periods. A future release will
  count the tail by default; pass `tail=False` to keep the cut.
- **The research periphery moves into `chc.research`, outside the surface 0.20.0 freezes (ADR
  0117).** Sixteen modules move whole: `benchmark`, `causal_bench`, `deep_galerkin`, `epidemic`,
  `flagship`, `galerkin`, `koopman`, `lalonde`, `meanfield`, `mintime`, `mmm`, `sensitivity`,
  `spine`, `surrogate`, `symbolic` and `transport`. The research halves of three more move beside
  them: 103 certificates of `chc.regret`, three of `chc.games` and `spectral_residual_certificate`
  of `chc.residual`. `chc.regret` keeps the LQ solve, the certainty-equivalence gap, the exploration
  certificates and policy and the minimax-regret actions, and falls from 7,279 lines (6,949 in
  0.18.0, before this release's fixes) to 1,522, so `import chc`, which `chc.lqr` and `prescribe`
  need, no longer loads the 6,020 of `chc.research.regret`; it loads
  nothing from `chc.research`. Their API pages move under `api/research/`, in a research tier.
- **The top level's 166 deprecated names that moved are served from `chc.research`**, and their
  warning names the new path: `chc.van_trees_certificate leaves the top level in 1.0: import it
  from chc.research.regret`.

### Deprecated

- **The paths the research modules left warn, and go in 0.20.0.** `chc.mmm`, the other fifteen old
  module paths and the moved names of `chc.regret`, `chc.games` and `chc.residual` serve each name
  from `chc.research` with a `DeprecationWarning`: `chc.mmm.run_marketing_mix leaves chc.mmm in
  0.20.0: import it from chc.research.mmm`. Importing an old path does not warn, so `import chc`
  stays silent under warnings-as-errors; type checkers see the moved names there until 0.20.0.

### Fixed

- **`contractive_rollout_bound` reads its factor with nothing cancelled.** Where the Euler step
  annihilates the gap, `q = 0`, the expanded `1 - 2 c dt + L^2 dt^2` left a rounding error of 1e-16,
  whose root put 1.5e-8 into `q` and into the bound (1.600000024 for 1.6). It is now read as
  `(1 - c dt)^2 + (L - c)(L + c) dt^2`, the same square.
- **`prescribe(integrator="euler")` plans by the map it fits.** The fit read the log's one-step
  map, and the plan, its tube, the barrier's audit and the regret bound stepped the field by RK4:
  on a discrete-time plant the plan missed it by 0.27 at the first step of six, outside a tube of
  0.063 that certified all six. Every step of the plan, its audits and its rollouts is now
  `x + dt f(x, u)`, and the tube is carried by `I + dt A` (`validation/euler_tube.mac`). On a panel
  that keeps 0.1 of its state a period, which no field stepped by RK4 reproduces, the tube holds
  the plant 0.9499 to 0.9505 a step over 64 logs. `"rk4"` stays the default, and its fit's error
  names `"euler"` as the remedy for a discrete-time panel (ADR 0118). `fit_causal_residual`
  refuses an integrator other than the two, which it read as `"euler"`.
- **`prescribe`'s tube carries the error of the noise it reads off the log.** It took the log's
  `S`, `Phi` and mean noise for the plant's own. A tube read off one log is narrow on some logs
  and wide on others, and the plant's noise misses the mean the fitted drift absorbed. Under a
  persistent demand, AR(0.8), recorded and adjusted, over 256 logs of 2000 runs the plant stayed
  inside 0.9489 of the time at step 1 and 0.9464 at step 15. `S` and `Phi` are now read again with
  each group of units left out, and each step's noise is read at its studentised scale. The
  mean's error, clustered by unit, is carried as a constant offset
  (`validation/noise_read_tube.mac`). The tube now holds 0.9497 at step 1 and 0.9484 at its
  weakest step, with a standard error of 0.0008 over the logs. Of the 0.0016 left, 0.0009 is the
  VAR(1)'s reading of an error that is AR plus white. Logs of one unit are unchanged. The
  quickstart's supply radius widens 0.35 % at week 1 (ADR 0105).
- **A held barrier holds `h` at each step's next state.** At `dt = 1` a held plan's path left the
  set at 5 of 12 states and its own audit certified 3 steps; it now certifies 12. Plans whose path
  stayed in the set are unchanged to the last digit.
- **A held plan whose barrier rounds stop short of the condition is projected onto it.** Rounds that
  each run out of descent steps end where rounding leaves them, and one such end fell short of the
  condition by 5e-5 at a step: on the oldest supported JAX a plan at `dt = 1` under `alpha = 0.2`
  certified 1 step of 12, and on an oscillator under a velocity floor with 10 descent steps a plan
  certified 3 of 20 and read `infeasible`. Where the rounds end short of the audit's condition,
  the plan is now moved least, in the planner's variables, onto the held columns, the box and the
  rows; both certify every step, and the status reads `max_iterations`. Their task costs rise
  0.3 % and 0.003 %. Plans whose rounds end inside the condition are unchanged to the last digit
  (ADR 0112).
- **`minimax_action` returns where a candidate action is huge.** An identified interval whose
  midpoint is near zero (1.6e-189) made the equalising candidate overflow a float power, which
  raised `OverflowError`; its cost now reads `inf` and it loses to the other candidates.
- **`convection_diffusion_exact` holds for a reversed flow and a weak one, and `optimal_upwind`
  keeps double precision past its series crossover.** A flow with `s/eps` below −709 read `nan`
  everywhere; as `s/eps` went to 0 the solution lost digits (1e-4 relative at 1e-12) and read
  `nan` at `s = 0`, where it is now `x`. `optimal_upwind` lost up to 2.8e-10 relative just
  above `Pe = 1e-3`; its series now runs through `Pe^13` and takes over below `Pe = 0.2`.
- **`delay_design_loss` returns just above the stabilising floor.** Within about 2e-12 of the
  floor its root search raised `ValueError`, because the bracket stopped 1e-12 short of the root
  near π/2; it now reads the loss, 1 to rounding.
- **`multivariate_action_floor` refuses a curvature that is not positive definite.** With
  `M = B'QB + R` indefinite there is no optimal action and the trace bound does not hold, yet it
  returned a floor (−9.0 at `M = −1`); it now raises `ValueError`.
- **`exact_ratio_moment` holds away from a unit regressor scale.** It integrated on the raw
  scale, where quadrature on `[0, ∞)` missed the integrand's mass at `t ~ 1/d` and accepted the
  miss under an absolute tolerance of 1.5e-8: at `Ω = 10⁴·I₇` it read −3.3e-10 against 2e-5, and
  at unit scale it was good to about 1e-8. It now integrates in units of the largest eigenvalue to
  a relative 1e-12.
- **`capped_exploration_policy` solves its convex program exactly.** It searched whole blocks at
  the cap from one round up, and a 64-round sweep around a geometric bracket. The optimum fills
  its last round partly (3.07724 against 3.07792 at `T = 50`, cap 0.3), can explore not at all
  (0.741 against 4.717 at `T = 10`, cap 3; 2.093 against 2.540 at `T = 30`, cap 1), and the sweep
  missed the best block at long horizons (0.60 dearer at `T = 10⁶`, cap 0.002). The block length
  is now found by bisection, the last round's amount in closed form.
- **The capped exploration's stopping mass is found by bisection.** Iterating its map stopped on a
  two-cycle at a tight cap or after rounds with no authority, and read a mass of 0 against 0.167
  at `T = 41`, cap 0.01.
- **`conjugate_time_certificate`'s definite arm holds above its upper equilibrium.** It wrote the
  Riccati solution as a tanh only and read `nan` from a terminal weight of 3 on the defaults; it
  takes the coth branch there. A cost with no conjugate point now raises `ValueError` instead of
  returning `nan` everywhere.
- **`information_lower_bound_certificate` returns at `rr = b²`.** Its floor is exactly zero there,
  and the Hodges ratio raised `ZeroDivisionError`; the ratio and the rate fit, with nothing to
  measure, now read `nan`.
- **Four certificates take the edges of their inputs.** `fold_exactness_certificate` raised
  `IndexError` on one decay and now reads its shift gates at the middle decay, the same 0.3 at the
  defaults. `cluster_fold_leakage_certificate(n_seeds=1)` raised `ZeroDivisionError` and now
  raises `ValueError`. `delayed_network_certificate` on an odd cluster built a sandwich that is
  not the cross-fit residualiser's, its law derived for equal folds (`c_fold` 1.914 against
  1.939 at 5 units), and now raises `ValueError`. `space_time_fold_certificate` priced one axis
  below zero (−0.11 % at 4 restarts) when its free search stopped above the best time-constant
  fold, which is a free fold too; the defaults do not move.
- **Seven docstrings say what their derivations prove, with the numbers.** The H-inf robust gain
  rises above the certainty-equivalent one where `b² > rr` (0.6797 against 0.6667 at `γ = 2`),
  and the CE control can beat the calibrated minimum (8.486e-4 against 8.620e-4). The minimax
  kink rule and its worst constant effect read the endpoint nearest zero, `b_hi` on a negative
  interval. The delay loss series misses by 4.2e-3 above and 7.7e-4 below at `|ε| = 0.05`. The
  dual-weighted estimate is exact where the model's curvature is the Riccati root, 2.509 against
  an error of 0.13 off it by 0.05. The ensemble floor is quartic in the spread at `rr = b0²`. The
  high-probability band covers 0.911 at its 4000 default trials, the doubly robust slope reads
  3.20 at the default seed, and the Bayes action loses 0.079.
- **`confounding_robust_control` and `asymmetric_control_improvement` refuse an effect interval of
  both signs, and take a negative target.** Past `halfwidth = effect_estimate` the closed form is
  not the minimax: at `b_hat = 1`, `D = 1.5`, `beta = 3` it returned 4, worst-case loss 9 where
  `u = 0` holds it to 3, and at `beta = 2` the improvement read −1 where it is 1. Both now raise
  `ValueError`. A negative target took the positive one's form, which shifts the gain the wrong
  way (worst-case loss 0.789 against the minimax 0.319 at penalties 3 and 1); it is now the mirror
  image, the two penalties trading places. `worst_case_asymmetric_loss` read 0 for every negative
  control; it now reads the interval's ends for either sign. The benchmarks never reach either case
  and do not move.
- **`multichannel_control_certificate` reads its orders off the bias, not the sampling error.**
  Each `delta` drew its own data, and the mean error carried a sampling error (0.0185 at 20
  draws) above the full fit's bias up to `delta = 0.07`: the full slope read 2.13 at 20 draws, and
  1.90 ± 0.45 and 2.70 ± 0.37 over other draws at 20 and 60, where the population bias gives 3.795
  over the window. Every `delta` now reads the same draws, each less its own error at
  `delta = 0`: 3.761 at 20 draws and 3.746 at the default 60 (3.815 before), 3.79 ± 0.07 and
  3.77 ± 0.06 over other draws. The half slope reads 2.055 (2.016 before) and the regret fields
  move with it; the cluster arm does not.
- **`optimal_exploration_certificate` states the scope of its `B/v` law.** Its estimation arm's
  mean squared error is `sigma²/((n−2)v)` exactly, an inverse chi-square mean
  (`validation/optimal_exploration.mac`), so the arm costs `n/(n−2)` times `B/v`, 7 % more at
  `n = 30`, and its optimum lies `sqrt(n/(n−2))` = 1.035 times `vstar_theory` out, inside one step
  of the grid. For `n ≤ 2` the arm's mean is infinite and for `n ≤ 4` its variance. No number moves.
- **`randomisation_interval` returns the hull of the effects its test accepts.** Its ends were
  searched out from the first effect accepted near the estimate and stopped at the first
  rejection, so an accepted part past a gap was cut off: on seven blocks of three at `a = 0.6`
  one schedule accepts `[0.54, 3.02]` and `[3.22, 10.5]`, and the interval was `(3.22, 10.53)`,
  missing the true 1.96 that the test accepts. Over all 128 schedules for 300 draws of the shocks
  it missed 4.99 % of the readings at the true memory, 153 of them on accepted effects. Each end
  is now searched from outside in, over 128 angles a side out to 1024 standard errors: it misses
  2.07 %, none on an accepted effect. On the bench the true memory's coverage rises at 8 blocks
  (0.956 to 0.969, unbounded 28 % to 37 %), on the steady state at 60 periods (0.938 to 0.950,
  the range 0.993 to 1.000) and on the long memory (0.949 and 0.947 to 0.987 and 0.983), and the
  memoryless null no longer raises on the steady states. ADR 0025 is amended.
- **`fit_causal_residual(integrator="rk4")` holds each non-driver covariate's push in the drift
  over the step.** The channel absorbed a confounder's or a season's push: 0.618 against 0.800
  with an error 13× too small, and the MMM's incremental returns scattered with the season. They
  are now exact on a linear plant.
- **`prescribe` derives the adjustment set for the levers' effect on every modelled state.** A
  constrained state confounded with a lever was fitted at +0.877 against −0.40 and certified; it
  is now `not_identified`.
- **The barrier audit certifies a step only where the path is in the safe set at the step and the
  next**: a plan certified at all 12 steps ended at `h = -0.065`. `gamma_star` is read on the
  levers' box (a box `[0, 5]` where only a negative action helps reported ceilings, now nan), and
  a selected plan is audited on every lever's box. `certify_safety` refuses a model not affine in
  the action, and `causal_plan` a non-finite `x0`; the tube certifies no step past a non-finite
  predicted state.
- **Barrier rounds read no units.** A force in units 1e3 its own ran out of steps 14 % above the
  optimum, and a cost in units 1e-3 its own stopped as converged 2.3 % above it; every unit
  choice now gives one plan within 4e-6 of it.
- **`perturbation_cost_weights` and `ConfoundingRobustPenalty` add the step's curvature term**;
  the bound had been exceeded 1.03–1.28× on nonlinear plants. Linear plants are unchanged.
- **Panels**: one stray period that sets an inferred grid is refused, naming the row (950
  transitions had become 2); time-zone-aware dates held as objects are read as dates.
- **Fits**: with `clusters=None` a transition's states are summed before squaring; the rk4 Newton
  stop is relative to the parameters' units, so an exact `known` converges; `BackdoorOLS` and
  `IV2SLS` report HC3 errors, and `IV2SLS` conditions both stages on its covariates. Where a
  heavy-tailed treatment gives a few rows high leverage, HC1's 95 % interval missed 15.7 % of
  4000 logs of 100 rows and HC3's 8.1 % (2SLS: 12.6 % and 7.0 %).
- **`causal_pathway` adjusts each projection for every series' past** (an observed confounder
  flipped a source's sign on 20 of 20 worlds); `discover_lagged_parents` drops a parent the others
  explain and no longer ranks underflowed p-values by column order; `gcm_test`'s size at its
  fewest rows goes from 12–14 % to at most 6.8 % at 5 %.
- **Regret and certificates**: `van_trees_certificate` weighs the data by 1/σ² (its risk read
  1800× the bound at σ = 2); `highprob_regret_certificate`'s coverage reads the exact regret (0.916
  where the proxy read 0.996); the whole move's Γ holds at least to the flip when erf rounds to 1;
  mean-field residuals read the solution, not its equations, and `MeanFieldControl.regrets` takes
  a stronger oracle (planned regret 0.57 → 22.8).
- **Media mix**: `contribution`, `roi` and `marginal_roi` refuse non-finite or negative spend; an
  adstock kernel refuses an empty series; the myopic arm refuses a budget its levers cannot spend;
  `budget_for` meets a return target at its last crossing (22.83 → 43.04).
- **DLM**: filters log `dlm_windup` when blocks seen only through their sum leak the discount's
  inflation (forecast variance 10.9× the squared errors, unwarned); `monitor_evalues` returns one
  row per step; `constrained_sample` refuses fewer than 4 draws; `confidence_set` refuses fits of
  another design; NumPy integers count as integers.
- **Control and numerics**: `dlqr_feedback_controls` steps on the plant's clock (controls drifted
  by up to 2.9); `continuous_lqr` refuses an `r` that is not positive definite; `mpc_control`
  warns when replans run out of `inner_steps`; a descent infinite at every plan reports
  `no_progress`; `rise_time` returns `inf` when the level is never reached; the convection-diffusion
  Galerkin upwinds by the flow's sign; blaming latents in `adjustment_set` costs one check per
  latent, not ≈ e·k! graphs; the report prices a budget period the horizon cuts short at its share.
- **Benchmarks**: the pricing and inventory tasks add `predictive-all`, a regression on every
  logged column, which lands with `causal-CHC`; `run()` returns four results.
- **`pessimistic_equilibrium_allocation`'s tilt is never a bonus.** It was the pessimistic response
  less the raw estimate, so a zone whose estimate was negative earned `|m|` per unit of incentive
  (`+0.0054` on the default market's zone 8 in float64); the estimate is now projected onto the same
  non-negative prior first, and the tilt is `-min(max(m, 0), r·se)`.
- **`persistence_check` reads its p-value within the fit's clusters, as the fit reads its error.**
  It summed the pairs' products within units and read the units as independent: where units share
  a cluster's noise or a period's shock, a 5 % test rejected noise that does not persist in 12.5 %
  (5 clusters), 16.2 % (30) and 51.5 % (30 units × 20 periods, two ways) of 1000 panels; now
  4.9 %, 7.0 % and 3.8 %. A fit clustered by unit reads as before; `prescribe`'s
  `noise_persistence_p` reads the same way.
- **`dml_point_and_se` and `DoubleML` count the cross-fitted nuisances' error in the standard
  error.** The moment's sandwich weighed each row by its own residual alone, so a fold's shared
  prediction error went uncounted: the 95 % interval missed 13.0 % (200 rows, linear), 15.1 %
  (heteroskedastic) and 8.0 % (500 rows, nonlinear) of 1000 logs; each row is now weighed by the
  effect's derivative in its outcome, through the nuisances: 2.8 %, 5.2 % and 4.2 %. `DoubleML`
  on the heteroskedastic logs: 8.2 % → 6.8 %. The effect does not move.
- **`discover_lagged_parents` says its `alpha` is each test's level, not the graph's**: on three
  states and one control over three lags, 0.97 % of the null candidates entered at `alpha=0.01`,
  and 26–27 % of graphs held at least one false edge.
- **`refute_effect` reads each check against its own sampling error.** It passed a check that moved
  the effect by less than 10 % or 15 % of itself, whatever the log's size: a right model failed
  31.0 % of 1000 logs of 200 rows, 76.0 % at 50 rows. Each check now has its standard error
  (`*_std_error`), and `passes` asks all three within the `1 - alpha / 6` quantile of `t(N - k)`
  (`alpha=0.05`): 4.4 % and 4.9 %. The docstring says the checks read stability, not
  identification: an omitted confounder failed as often (5.4 %).
- **`channel_region` reads its noise within the fit's clusters.** It read each row's noise alone,
  so a shock every unit shares in a period added up beyond the region's `R`: the 0.95 region
  missed the channel on 6.9 % of 1000 logs of 30 units over 20 periods. A fit given `clusters` now
  takes `R^2` as the larger of the rows' and the clusters' summed scores (CR1, two ways the
  largest of three) in `V`'s norm: 0.0 %, the region 2.5 times wider (median).
- `validation/run_all.sh` fails on a printed "(FAIL)", "(INVALID)" or "(NOT CONCAVE)".
- **`run_multiseed`'s 95% interval holds 95% at the seed counts the benchmark uses.** On normal
  regrets, `MultiSeedResult.regret_lo` and `regret_hi`, a percentile bootstrap over the seeds that
  cannot reach past the few regrets it resamples, held the mean 0.75 of the time at three seeds,
  0.83 at five, 0.91 at twelve and 0.93 at twenty (2000 replicates each). The interval is now
  Student's t over the seeds, exact for normal regrets at any number of seeds (0.944 to 0.965
  measured from 2 to 20 seeds). A skewed law still falls short at few seeds: chi-square regrets
  with one degree of freedom read 0.83 at five seeds and 0.885 at twenty, up from 0.75 and 0.88.
  Every interval widens, about 1.6 times at five seeds and 1.2 times at twelve; the README's
  12-seed pricing row now reads `13734.15 [13732.48, 13735.81]`, from `[13732.55, 13735.31]`.
  Since 0.2.0.
- **`design_experiment`'s `regret_bound` holds its `level` at any number of draws.** It was the
  interpolated `np.quantile` of the Monte Carlo regrets, and a fresh draw from the prior stayed
  under it with probability 0.941 at 100 draws, 0.948 at 400 and 0.9499 at the default 10 000,
  against a `level` of 0.95 (measured 0.939 to 0.943 at 100 draws on three priors). It is now the
  order statistic of rank `ceil(level (draws + 1))`, measured 0.949 to 0.952 at 100 draws, and
  `inf` where `draws` is below `level / (1 - level)`. At the default draws the bound moves up by at
  most one order statistic. Since 0.8.0.
- **`design_experiment`'s `error` holds the regret it removes at 95%.** It was 1.96 standard errors of
  the Monte Carlo difference of the two regrets, which is skewed to the right (skew about 4) with
  a spread that rises with it, so the misses fell on one side: on three designs it held the
  expected difference 0.915 to 0.926 of the time at 100 draws, 0.933 to 0.934 at 200, 0.940 to
  0.946 at 400 and 0.942 to 0.947 at 1000 (8000 replicates, MC SE 0.003), and 0.947 to 0.950 at the
  default 10 000. It is now the larger side of Hall's (1992) skewness-corrected interval, which
  held 0.950 to 0.964 at 100 draws and 0.954 to 0.969 from 200 to 10 000. It is 1.6 times as wide
  at 100 draws, 1.3 at 200, 1.1 at 1000 and 1.03 at 10 000, so a design whose value cleared its
  error by less than that now reads `"abstain"` or `"deploy"`, not `"experiment"`. Since 0.8.0.
- **ADR 0095's coverage of one unit's windows at ten steps is 0.83 to 0.85, not 0.86 to 0.87.**
  Its 600 logs a cell read high by chance: the code reproduces them to the bit, and 2000 fresh logs
  a cell cover 0.830, 0.841 and 0.850 at 400, 800 and 1600 windows, as ADR 0083 measured. Its
  attribution to the spread, not the bias, stands. `Prescription.evaluate` now states what the
  unit bootstrap covers with no draw refused (0.925 and 0.902 on two plants, 60 units; 0.914 and
  0.880 at 30 units, where the spread its draws read is 0.83 to 0.87 of the estimate's) and what
  one unit's difference interval covers (0.74 to 0.88), both short through the estimate's right
  skew, which the spread it reads follows. A BCa interval over units, a log or square-root
  transform, Hall's correction and the logged policy's fitted influence term were each measured on
  the same panels, and none restored 0.95 on both plants at 60 and 30 units, so none ships. Docs
  only; no value moves. Since 0.18.0.
- **`read_switchback` states that its `se="model"` interval is asymptotic in the run's length.**
  It read as a plain 1 - alpha interval, and ADR 0098 blamed its shortfall on a short run whose
  noise persists. The shortfall is the short run alone: on the working model the local
  projection's 95% interval for `tau_3` covered 0.849, 0.878 and 0.910 over 40, 60 and 100 periods
  with i.i.d. noise (0.873 to 0.930 with AR noise), 0.929 over 200 and 0.940 over 400, and the
  block difference covered 0.885 over 8 blocks. The docstring now gives these and points short
  runs to `se="design"` or `randomisation_test`. Docs only; no value moves. Since 0.8.0.
- **One seed's `run_multiseed` interval is unknown, `(-inf, inf)`, not the point twice.** With a
  single seed, `MultiSeedResult.regret_lo` and `regret_hi` were both its regret: a width of zero
  labelled 95%, which held the mean with probability 0. One regret shows no spread, so the interval
  is now `(-inf, inf)`, and the leaderboard prints `[-inf, inf]`. From two seeds nothing moves.
  Since 0.2.0.
- **`off_policy_value`'s `overlap_ok` reads False where the weights' variance is infinite.** It read
  the ESS fraction alone, which falls to zero only slowly: at a target 1.5 times as spread as the
  logger, `E_b[w^2 | x]` is infinite at every state, and the flag read True on 98% of 1000 logs of
  500 and 5000 rows. A new `finite_variance` entry reads it off the two policies, exactly: every
  action's target variance below twice the logger's. `overlap_ok` now needs it, and reads False on
  every such log. It cannot see a variance made infinite by the states' own spread (`u ~ N(x, 1)`
  against `N(0, 1)`, `x ~ N(0, 1)`: still True on 89% to 94% of logs); a Hill estimate of the
  weights' tail index, which could, also flagged 67% to 100% of logs whose weights are lognormal
  with a finite variance, so it is not used. Since 0.2.0.
- **`read_switchback`'s local projection warns where its model interval covers less than 0.94.**
  The regression fits its intercept and `y_t` on the periods its sums read, which biases the
  estimate by `-(H - 1) tau_H / (T - H + 1)` to first order on one zone (Maxima,
  `validation/local_projection_bias.mac`; 200 000 runs read -0.0106, -0.0052 and -0.0021 of `tau_3`
  over 200, 400 and 1000 periods against -0.0101, -0.0050 and -0.0020) and reads its variance low.
  Neither has an exact correction, since on more zones the bias depends on the persistence. On one
  zone its 95% interval for `tau_3` covered 0.929 over 200 periods and 0.940 over 400; on 64 zones,
  where the bias weighs more against the pooled standard error, 0.926 over 300 and 0.944 over 600.
  With `se="model"` it now logs `switchback_short_run` on a run of fewer than 400 periods a zone or
  where the bias's first-order bound passes 0.3 standard errors, and points to `se="design"`. No
  value moves. Since 0.8.0.
- **`chc.experiment` says which of its numbers are measured.** Its module docstring said every
  number `design_experiment` reports is the Monte Carlo measurement; `pinned` and `weights` are the
  local model's, and `PinnedZone.regret`'s Gaussian-tail law read 14% under to 52% over the exact
  regret of one lever pinned at zero. The docstrings now say so. Docs only; no value moves. Since
  0.8.0.
- **`DeploymentGate`'s bound on wrong deploys counts a zone rolled back since.** e-BH bounds the
  expected share of wrong DEPLOY decisions among all made so far, a rolled-back zone's evidence
  frozen at its DEPLOY. The docstrings did not say which deploys count; the share among the zones
  still deployed is not what it bounds. They now say so. Docs only. Since 0.8.0.
- **`evaluate_plan(method="mis")`'s interval carries the model's error.** Its estimate is the
  plan's cost under the model, and the interval held only that: with one entry of `a` off by 0.1
  it covered the deployed value 0.645 of the time (400 logs of 4000 steps), with the noise doubled
  0.035. The interval is now `"dr"`'s on the same weights, which reads the model's first-order
  error off the logs, stretched to hold the estimate: 0.970 and 0.970, 0.963 on a model fitted to
  a 300-step pilot (0.680 before), and 0.950 with the model right, at 1.2 times the width (1.4
  for a deterministic plan). The estimate does not move (ADR 0108). Since 0.8.0.
- **`evaluate_plan(method="dr")` weighs toward the plan's law under the logs' own loop.** Its
  weights' numerator was the plan's stationary law under the model, so the weights and the
  Bellman residual both carried the model's error, and their product is not small where an error
  moves a slow loop's mean far: with the offset off by 0.05 the estimate was 0.0104 below the
  deployed value, further than `"mis"`'s 0.0080 above it, and the interval covered 0.475 and
  0.843 for a randomised and a deterministic plan (400 logs of 4000 steps), 0.013 and 0.520 over
  20 000 steps. The numerator is now the law under the plant fitted to the logs by least squares,
  and the error the product of that fit's and the model's: 0.963 and 0.978, and 0.940 to 0.963
  over ten models for the randomised plan, at the same width with the model right. `"mis"`'s
  estimate does not move; its interval, `"dr"`'s stretched, covers 0.943 to 0.978 over the ten
  (0.943 to 0.993 before). Both refuse a plan whose loop under the fitted plant has no stationary
  law (ADR 0108). Since 0.8.0.
- **`shadow_price_effect(design="bernoulli")` reads its standard error for independent coins.**
  The standard error holds fixed the treated share the assignment dealt; under independent coins
  the share moves too, and the effect, the slope `f'(p)`, moves with it by `-f''(p)` a unit of
  share. Post-stratified, on 80 rows of four types against three zones at `p = 1/2` whose types
  left little noise inside them, the effect spread 1.13 and 1.08 times its standard error and the
  95% interval held the mean in 91.5% and 91.8% of 1198 and 1149 assignments (MC SE 0.8%), where
  the docs stated 0.85–1.04. `design="bernoulli"` adds `curvature**2 * Var(share)`: 1.04 and
  1.01, held in 93.2% and 94.0%. The default, `design="fixed_share"`, is unchanged, and its docs
  now say what it holds fixed and state 0.85–1.13.
- **`minimax_allocate` no longer reports `closed` on a reading's best that its own search left
  short.** Each reading's best is the worth of `allocate`'s plan for it; where that search stopped
  at its cap the best was short, every regret against it read low, and the split's search could
  still close on them. Two readings at a budget of 1.6, one concave and one two Hill curves of
  slope 3, under a cap of two boxes: the second reading's search stopped at 0.705 of its best,
  0.804, and the split, reported `closed` with a worst regret of 0, regrets 0.090 against 0.804,
  where the least worst regret is 0.015. `stopped` is now `cap` and `limit` the reading's whenever
  a reading's own search stopped at its cap, and the call logs it.
- **`ExposureResponse.se` says it is HC0 and short in short logs.** On `SharedStateMarket(seed=0)`
  read by `calibrate_naive_causal`, `marginal ± 1.96 se` held the slope of three 40,000-block logs
  in 91.3% of the twelve zones' reads over 300 logs of 400 blocks, 79% in the worst zone; HC3
  raised that to 92.1%, and over 150 logs of 4,000 blocks it held in 94.2% and 95.0%. No number
  moves.
- **`budget_for` and `budget_for_geos` meet a return on spend at the most budget, proved.** Past
  the peak a grid of 16 budgets was read down from the caps, and a window where the goal is met
  inside one step was not seen: a concave channel and a Hill curve of slope 12 meet 0.6 a unit
  between about 36.8 and 37.7, and the goal was met at 22.83. The stretch is now halved, each upper
  half searched in boxes with its budget held in it, and its bound rules it out where no budget
  meets the goal: 37.68. Under totals too, where the gain need not rise with the budget.
- **`lipschitz_rollout_bound` no longer reads 0 where the field's rate is below the precision.**
  It formed `(1 + L dt)^H - 1` as written, so at `L dt` below the float precision the power
  rounded to 1 and the certified radius read 0, which certified every step: at `L = 1e-16`,
  `dt = 0.05` and `H = 100` it read 0 where the bound is 0.5, and at `L = 1e-14` it read 0.444.
  It is now `expm1(H log1p(L dt))`, within 1e-13 of exact rational arithmetic on the same inputs
  at every rate from 1e-20 to 3. `closed_loop_rollout_bound` and
  `confounding_robust_closed_loop_bound` read through it. Since 0.2.0.
- **The safe step of `time_varying_rollout_certificate` and
  `confounding_robust_closed_loop_certificate` is the last step that holds, not the first that
  does not.** `safe_until_step`, `nominal_safe_step` and `robust_safe_step` are each the largest
  step whose tightened constraint holds up to it, but they read the first step past the
  constraint, one step more than holds, and `horizon + 1` where every step held, a step the
  plan does not have. At their defaults `time_varying_rollout_certificate` now reads 20 of 20
  steps where it read 21, and `confounding_robust_closed_loop_certificate` at `gamma = 3` reads
  25 and 20 of 25 where it read 26 and 21. Since 0.2.0.
- **`AdaptiveExplorationCurve.lower_bound` is the proved bound, `2 sqrt(A K T / eta) - A m0 /
  eta`.** It read the leading term alone, which a schedule can beat: at the defaults one burst of
  exploration in the first round costs 5.965 over 500 rounds, where `lower_bound` read 7.454. It
  now reads 5.954, 0.857 to 22.07 over the default horizons where it read 2.357 to 23.57, and
  `adaptive_over_bound` 1.506 where it read 1.410. Since 0.2.0.
- **`cross_cluster_mixing_certificate`'s docstring names the critical value of its own default.**
  It read the slope's standard error against `t` with four degrees of freedom, 2.776, where the
  default four replicate blocks leave three: an interval at 2.776 covers 0.931, and the 5% value is
  3.182. Since 0.6.0.
- **`HigherOrderBarrierGap.ok` reads whether the tube contains the working set.** Its docstring
  says `ok` checks that where the second-order condition holds on the whole working set the tube
  contains that set, but it compared the two sets' sizes, which a tube as large as the working set
  and somewhere else passes. It now reads `certified_but_unreachable`, the share of the grid the
  theorem says is safe and the tube leaves out, against `tolerance`: on a 61-column grid whose
  working set is 41 columns, a tube moved by six columns left 6 of 61 of the grid out and read `ok`;
  it now does not. Since 0.4.0.
- **`negative_control_gamma` says it is a point estimate, and takes a `level` for the bound that
  refutes.** Its docstring called the `Gamma` it reads off a sample a lower bound on the confounding
  present that "assuming less than it is refuted by the data", but the sample's mean is never zero:
  on an unconfounded null it read above 1 on 1000 of 1000 samples at every size from 30 to 1600,
  and it held the population's `Gamma` on 38 % to 51 % of samples of a confounded one. Without
  `level` it returns the same number, now called a point estimate. `level=0.95`, new and opt-in,
  returns a one-sided lower confidence bound: the binding MSM endpoint widened by Student's `t` of
  its influence-function standard error. On 1000 samples a cell it read above 1 on 4.8 % to 6.2 %
  of an unconfounded null at sizes 100 to 1600 and held the population's `Gamma` on at least 94.6 %
  of confounded ones, normal or skewed; at `n = 30` under skewed noise, 8.5 % and 91.1 % at worst.
  Since 0.5.0.
- **`transportability_regret_certificate` carries a bound on the deployment's exact regret,
  `exact_wdro_bound`.** Its `wdro_bound`, `C Lip^2 eps^2`, was said to cover every shift `d <=
  eps`, but it is the regret's second-order term: the exact regret, `(u_src k - b_tgt xt)^2 / k`,
  reached 1.39 times it at `d = eps` on the defaults. `exact_wdro_bound` is the exact regret's
  largest value over every target effect within `Lip eps` of the source's, 0.002318 against
  `wdro_bound`'s 0.001667 there; `wdro_bound` keeps its value and is described as the
  approximation. Since 0.2.0.
- **A plan whose tube was read against no tolerance reads `no_tolerance`, not `certified`.**
  `causal_plan` and `RecedingHorizon` default `tolerance` to infinity, which holds every finite
  radius, so every plan with an error model read `certificate_status == "certified"` over its whole
  horizon, a pass no tube could fail. The default is unchanged, and such a plan now reads
  `no_tolerance` (a new `CertificateStatus`), keeps its `certified_horizon`, and records the
  `tolerance` it was read against. Where an error model gives the plan a tube and no `tolerance`
  was passed, a `FutureWarning` says that from 0.20.0 the default is 1.0, one unit of the state,
  the radius ADR 0091 asks of a caller who logs each state in units of the error accepted on it.
  `prescribe` with `tolerance=inf` reads `no_tolerance` too. Since 0.3.0.
- **`prescribe` leaves the tube unevaluated where it cannot read the noise's persistence.** On a
  noisy log in which no unit has two consecutive transitions, the lag-1 correlation is unknown, and
  the tube read it as 0, a tube holding white noise where the noise may persist, and reported
  `tube_persistence` 0. It is nan at its producer now, so the tube is not evaluated and a warning
  says why; a log with no noise still reads 0, which moves nothing. Since 0.17.0.
- **`PlannedCostBias.direction` reads `unknown` on a nan bias.** `nan > 0` and `nan < 0` are both
  false, so a nan bias read `unbiased`. Since 0.18.0.
- **The estimability line of a prescription's report counts its steps from 1.** It named
  `first_loaded_step`, an index from 0, as the step another path starts at: a third step read
  "from step 2". It now reads "predicts the plan's first 2 steps alike and another path from step
  3 on". The field keeps its value. Since 0.14.0.
- **The rollout bounds state their scope.** `lipschitz_rollout_bound`,
  `closed_loop_rollout_bound` and `confounding_robust_closed_loop_bound` bound explicit-Euler
  rollouts, not the RK4 rollouts every plan makes: `x' = x` against `x' = x + 0.1` at `dt = 1`
  reads `0.1, 0.3, 0.7` where the RK4 gaps are `0.1708, 0.6335, 1.8866`. Since 0.2.0.
- **Five certificate gates that could not fail now read what they check.**
  `delayed_network_certificate`'s `separable_spread` was the spread of one list copied across every
  `phi`, 0 whatever the law did; it is now the `phi`-spread of the gain read off the full Kronecker
  covariance at `delta = 0` (since 0.4.0). `barrier_confounding_certificate`'s `safety_slope` was
  fitted to `error * u_max`, the theory's answer, so it read 1 whatever the margin did; it is now
  fitted to the loss `robust_barrier_margin` reports, and a margin that lost its first order reads
  slope 2 and `ok` false (since 0.2.0). `constrained_ce_regret_certificate`'s
  `max_constrained_ratio` compared estimates on one side of the clip, so it read exactly 1; it now
  compares a truth below the clip with an estimate above it and reads 0.411 at the defaults
  (since 0.2.0). `space_time_fold_certificate` gated `exhaustive_ratio` from above only, which a
  search beating the closed form passes; it now asks for 1 within 1e-9 (since 0.5.0).
  `confounding_robust_control_certificate` asked for `u_robust < u_CE` and a strict gain whatever
  the penalties, so a loss where undershoot costs more, a symmetric loss or an interval with no
  width read `ok` false where the controller does what the theory says; it now checks the sign
  dichotomy, and CE exactly where the loss is symmetric (since 0.2.0).
- **`constrained_ce_regret_certificate`'s `pessimism_budget` is the regret it names.** It was the
  unconstrained quadratic, `r (u_star(b) - umax)^2`, which understates the clipped controller's
  regret on the cost it minimises: 0.005784 at the defaults, where the exact regret is 0.010594.
  Since 0.2.0.
- **`linearized_regret_certificate` reads from the deviation `x0 - x_star`.** It handed the
  regulator `x0` itself, as if its origin were 0: about `x_star = (1, 0)` from `x0 = (1.5, 0.2)`, with
  `Q = R = I`, it read 0.1034 where the gap about the operating point is 0.01669. Its docstring now
  states that `(x_star, u_star)` should be an equilibrium of both models and that the cost has no
  halves. Since 0.2.0.
- **`delay_margin` returns `inf` on a loop stable at every delay.** For a stable pole the gain does
  not outweigh, `pole < gain <= -pole`, it raised that the delay-free loop was unstable; no root of
  such a loop reaches the imaginary axis, so the margin is infinite. `delay_margin_certificate`, which
  sweeps across a finite margin, raises on such a loop and says why. Since 0.4.0.
- **Gates that hold by construction say so.** `conjugate_time_certificate`'s
  `regret_slope` is twice the sensitivity's slope by its formula, and the regret's realised order
  near the conjugate time, measured by forward integration, is 3 (slopes 3.29, 3.05, 3.01), where
  the docstring's fourth order is the coefficient's; `barrier_confounding_certificate`'s
  `regret_slope`, `clustered_lower_bound_certificate`'s `floor_positive` and `c0_estimate`, and three of the
  four gates of `confounding_robust_lq_regret_certificate` are algebraic identities. `panel_estimator_certificate`'s interval is a
  bootstrap over independent draws, not a cluster bootstrap; `ce_explicit_constant_certificate`'s empirical
  radius is a lower bound where the grid censors it. Documentation only.
- **`prescribe`'s tube carries the noise as a VAR(1), each direction at its own persistence.** It
  read one lag-1 correlation, pooled over the states with each counted alike. With the
  quickstart's demand an AR(0.8), that read 0.41 where the supply's error persists at 0.80 and the
  wait's at 0.02. The plant left the tube more often from week 2 on, 0.784 a week inside by
  week 15. Yule-Walker's `Phi = Gamma_1 S^-1` carries `C_{k+1} = (M_k C_k + S) Phi'`
  (`validation/var_noise_tube.mac`), and the tube holds 0.958–0.964 at every week. On a second
  plant (16 logs) the AR(0.8) case holds 0.944–0.950 a step, where it held 0.765–0.952. White
  noise moves within Monte Carlo error (ADR 0105).
- **`prescribe`'s tube reads the field's error where the plan goes, at its studentised quantile.**
  The field's part was one standard error added to the noise's 0.95 radius, a 68 % reading of a
  Student's error, and a root mean over the log's rows, where a plan heads away from them. On
  AR(1) logs of 30 transitions the plant stayed inside 0.904 of the time at step 8. The fit now
  keeps the covariances its errors are read from, `prescribe` reads them at each planned state,
  and the radius adds `t_nu(0.975) / z` of that error along the noise's widest direction
  (`validation/tube_level.mac`). Step 1 to step 8 now read 0.968–0.968 on 30 transitions,
  0.947–0.976 on 60 and 0.949–0.973 on 120 (ADR 0104).

## [0.18.0] — 2026-10-13

### Added

- **`CausalPlan.planned_cost_bias` states the planned cost's bias, with its sign, and the cost
  corrected for it.** *Experimental.* A plan made on an estimated channel reads its cost on the
  estimate; in expectation over the estimate's error it pays `tr(W S) - tr(J_ee S) / 2 - J_e .
  E[e]` more on the plant, `W` the decision weight and `S` the error's covariance. The first term
  is never negative, the second never positive where the cost is convex in the channel, so the
  sign is the plan's own: on one step it reads high for `q b^2 / r` between 0.438 and 4.562 and
  low outside. On a Monte Carlo of 4000 least-squares refits of a two-lever plant the bias read
  0.01274 where the gaps averaged 0.01290 +- 0.00027; the optimism alone read 0.01552.
  `chc.misspecification.planned_cost_bias(plan, fit)` reads `S` off the fit's influence, the
  drift's error included. Both refuse a plan whose active set moves with the error and a missing
  covariance (ADR 0088).
- **`chc.regret.minimax_regret_move` says how much of a move to make when confounding and the
  estimate's noise both leave its sign open.** *Experimental.* With the move's value in
  `[beta - k, beta + k]`, `k = (Gamma - 1)/(Gamma + 1) G`, and its estimate `N(beta, sigma^2)`, it
  returns Montiel Olea, Qiu and Stoye's minimax-regret rule (Review of Economic Studies 2026): the
  whole move on a positive estimate while `k <= sqrt(pi/2) sigma`, and past it the share
  `clip((estimate + rho) / (2 rho), 0, 1)`, whose worst regret is `k / 2` where the sign rule's
  is 1.051 at `k = 2 sigma` and 3.371 at `k = 5 sigma`. `full_move_gamma` is the largest `Gamma`
  at which the estimate still makes the whole move; noise moves it past the noiseless flip
  (ADR 0089).
- **The deployment gate runs in blocks on a plant with memory** (*experimental*, ADR 0090).
  Per-decision increments certify the myopic contrast: on the gate's own lab plant they deployed,
  on every path, a candidate +0.029 better myopically and 0.0096 worse in the long run.
  `GateConfig(block_length=L, burn_in=b)`, unset by default, randomises the policy per block of
  `L` periods, the candidate with probability `rho`; a `BlockBatch` carries each zone's blocks,
  and the gate reads the reward over each block's last `L - b` periods, weighted by the inverse of
  the block's logged probability, as one increment of the same e-processes and e-BH. The
  inference is design-based, so the dependence between one zone's blocks does not matter. With a
  burn-in at least the carryover order, a DEPLOY certifies the sustained contrast; under geometric
  memory at rate `a`, the read is biased by order `a^b`, and `delta` must cover it, as the
  docstring states. On the lab plant, in blocks of 50 with 40 burned, the gate deployed that
  candidate on 5 of 1000 paths of 20 000 periods. Under carryover of order 1, a candidate exactly
  as good sustained and +0.45 better myopically was deployed on 2 of 300 paths with one period of
  each block of 2 burned, and on 242 with none; across six zones the false-discovery rate was
  0.0037 at `alpha = 0.1`, with 93 % of the better zones deployed, and a futility stop added no
  wrong deploy. Verdicts take longer: a block is one increment, and its burned periods read
  nothing. Without `block_length` the gate runs as before.
- **`MissRateAlarm` watches a deployed model's conformal radius, and `OnlineRadius` adapts one
  per horizon** (*experimental*, ADR 0094). Nothing in the library watched for a run of steps
  outside a split-conformal interval. `MissRateAlarm(calibration, persistence=, alpha=, delta=)`
  whitens held-out one-step residuals at the noise's AR(1) persistence, takes split conformal's
  radius on the innovations, and bounds their miss rate by the upper `delta / 2` quantile of its
  exact `Beta(n + 1 - k, k)` law. `update` alarms when a mixture of likelihood ratios of the
  deployed miss rate against that bound reaches `2 / delta`, so on a plant the model still
  describes it ever alarms with probability at most `delta`. On a correct plant with AR(1) noise
  at 0.8, it alarmed on 0.016 of 1000 paths of 1000 steps at `delta = 0.1`, and on 0.209
  unwhitened. `OnlineRadius(initial, alpha=, bound=, step=, decay=0.6)` moves each horizon's
  radius after each scored prediction, so that on any sequence of scores in `[0, bound]` the miss
  rate of horizon `h` after `n` scores lies within `(bound + h step) / (eta_n n)` of `alpha`;
  every sequence of misses an adversary can force in 12 periods kept it.
- **A reading for a geo test whose design chose its treated unit** (*experimental*, ADR 0092).
  `chc.scm.blank_period_inference(outcomes, treated_unit, n_pre, n_blank)` fits the synthetic
  control on the periods before treatment less the last `n_blank`, which stay blank. Its p-value
  ranks the post periods' mean absolute gap among every choice of as many periods from the blank
  and post ones, enumerated exactly, as Abadie and Zhao's (arXiv 2108.02196 v5) does. Its
  per-period intervals are split conformal from the blank gaps, at the finite-sample rank.
  `synthetic_control_inference`'s placebo rejected a true null 27.8% of the time at 5% on such a
  design.
  - **Where the noise does not persist, it holds its level.** On factor panels of 19 donors with
    15 fitting, 5 blank and 5 post periods, white-noise factors and errors, and the treated unit
    the one fitted best, it rejected 4.4% at 5% (4000 panels; Abadie and Zhao's bound is 4.6-5%).
    The in-space placebo rejected 23.5% on 400 such panels.
  - **Errors that persist break it.** With AR(1) errors of coefficient 0.5, as in the bench's own
    panels, it rejected 8.7%; at 0.8, 21.4%. Persistent factors did not, 4.8%. A design that chose
    its unit on the blank periods too rejected 18.8%.
  - **13 tests**, among them the p-value over every arrangement of the blank and post periods,
    which takes each step of `1/|Π|` once, and each interval's coverage over every place its
    period could take among the blank ones. Fourteen mutations caught.
- **`KoopmanModel(form="bilinear")`, the lift's closure residuals, and a Koopman LQR gain that
  refuses a lift that does not close.** The linear lift `phi(x') ~ A phi(x) + B u` cannot carry
  the action-times-state term a control-affine plant puts on each nonlinear feature: on the plant
  `x' = A x + b u + c x1 u` its error is `c x1 u` at each transition, and on Gaussian data it
  leaves `sqrt(10/19) = 0.73` of a feature's root mean square unpredicted. The bilinear form adds
  `sum_j u_j H_j phi(x)`, and predicts that plant to round-off. `fit` now reports
  `closure_residuals`: each lifted feature's root mean square error on transitions held out of the
  fit, over its own, read across five contiguous blocks. `residuals(x, u, x_next)` returns each
  transition's error on transitions the caller held out. `koopman_lqr_gain` raises where a
  feature's residual exceeds `max_residual` (0.5 by default: the tests' cubic oscillator reads
  0.156 at its worst feature), and takes a bilinear model's gain at `x_target`, the state its
  channel `KoopmanModel.channel` is read at. The default `form="linear"` fits, predicts and
  returns its gain as before, bit for bit (ADR 0093).
- **`Prescription.evaluate`'s bootstrap over the units says how many draws its intervals read,
  and when they read too few.** `PlanEvaluation.bootstrap` counted the draws the certificate
  refused and nothing more, though the intervals read only the rest. A draw is refused where its
  units start wider or weigh heavier than the panel's, so near the certificate's edge the draws
  left are the narrow side of the spread: over 300 panels of 60 units, the half-width was at most
  3.4 % narrower than the same panel's with no draw refused while a tenth of the draws or fewer
  were, and 5 % to 13 % narrower past that; over 120 panels of 30 units the coverage fell from
  0.925 to 0.908 at a tenth refused and to 0.858 at two fifths. `UnitBootstrap` now holds `accepted`, `accepted_share`,
  `max_refused` and `reading`: `"complete"` with no draw refused, `"conditional"` on
  certification with at most `max_refused` of them, `"inconclusive"` past it, which is logged as
  a warning. `Prescription.evaluate(max_refused=0.05)` sets the share. Values and intervals do
  not move (ADR 0095).

- **`evaluate_plan` by `"pdis"` reports the bias of its normalised weights, and warns where it
  passes 0.05 of the interval's half-width.** Each step's weights are normalised to mean one,
  which makes the estimate a ratio, biased at order `1 / n`, and nothing said how much.
  `PlanEvaluation.normalisation_bias` is that order's bias under the model, read off the
  certificate's own recursion: it agrees with Maxima's integral over two steps to 3e-16 and with
  the bias of 20 000 simulated logs of independent episodes within their error. On one unit whose
  state and noise persist the estimate's bias was 2 to 9 times it: 0.03 to 0.12 of the
  half-width at horizons of 5 and 10 steps, 0.30 to 0.40 at 20, where the interval covered 0.63.
  The warning passed on 83 % to 94 % of those logs at 20 steps and on 0 % to 35 % at 5 and 10,
  and the logs it passed on were covered 0.40 to 0.74 of the time, the others 0.86 to 1.00. The
  bootstrap over the units and the reading of one unit warn against the interval they return. No
  value moves: the bias is reported, not subtracted (ADR 0095).

- **A plan reads its own first-order check: `CausalPlan.stationarity` and
  `CausalPlan.constraint_violation`, each beside its tolerance and a status (`within`, `beyond`,
  `not_finite`, `not_evaluated`).** The plan carried the solver's status alone. A descent stopped
  by its budget read `max_iterations` both 0.065 off the optimum and 1.2e-6 off it. The solver's
  own residual was in the caller's units: on one plan it read 5.8e-5 with the lever in
  thousandths, 5.7e-11 in thousands and 0.058 with the cost in millions. Both numbers are now read
  in the descent's scaled variables. They read the same in any units of the levers, the states,
  the rows and the cost: 8.3e-8 on that plan in every case. The stationarity is the KKT residual
  with the multipliers' signs, so an action held on a side that its gradient pulls it off reads
  as not stationary. The violation is the distance to the nearest box side or row bound that the
  plan is past. The stationarity's tolerance follows from the descent's stopping rule: 1.4e-6 in
  float64 and 9.8e-3 in float32. The violation's tolerance follows from the projection's
  rounding. A plan held under a barrier reads no stationarity. `prescribe`'s certificate, its
  report and `to_json()` carry all four numbers and both statuses; a number that is not finite is
  null, with `not_finite` beside it. `schema_version` stays 2: the fields are new (ADR 0097).

- **`read_switchback(..., se="design")` reads a local projection with its standard error over the
  lever's coins, the noise held fixed** (Liang and Recht, Biometrika 2025), for a lever drawn by a
  fair coin each period. The default standard error comes from a model of the outcome's errors,
  and on a short run whose noise persists, or on a noise that trends, its interval did not hold
  its level: on `x' = 0.8 x + 2 u + eps` with AR(0.8) shocks, it covered 0.903 of 1000 runs of
  `tau_3` over 60 periods and 0.881 over 40, and 0.919 of the channel on one trending noise path.
  The design's estimate is the local projection read by the design's moments, each zone from its
  first reading, unbiased for `tau_H` at every run length on any linear time-invariant plant
  whose noise the coins do not move; its variance is exact over the coins, and its plug-in covered
  0.969, 0.977 and 0.960 of the same runs. It uses neither the intercept nor `y_t`, so it is 3.8
  to 6.6 times wider on those shocks, and far wider on a trend: where the model's interval holds,
  it reads closer. It refuses another analysis, the steady state, a lever that is not i.i.d. or
  not a fair coin, and a run no longer than the `6 log T` lags its plug-in reads. The default is
  unchanged (ADR 0098).

- **`blank_period_inference(..., serial="ar1")` reads a designed test whose errors persist**
  (*experimental*, ADR 0092 amended). The default reading rejected a true null 8.7% of the time at
  5% with AR(1) factors and errors of coefficient 0.5 and 21.5% at 0.8. The new reading estimates
  the gaps' AR(1) coefficient from the donors alone, each fitted on the first half of the fitting
  periods, by Han, Phillips and Sul's panel fully aggregated estimator, and returns it as
  `ar_coefficient`. It ranks the gaps' innovations over the blank and post periods by a constant
  effect's score, over each choice of post innovations and which of them comes first. The default
  and the intervals do not change.
  - **It holds the level.** On the bench's panels, 19 donors, 15 fitting, 5 blank and 5 post
    periods, the unit chosen on the fitting periods, 4000 a case, it rejected 4.9%, 4.8% and 5.3%
    at coefficients 0, 0.5 and 0.8. With 10 blank periods it rejected 5.5% on 12000 panels.
  - **Its power is for a constant effect.** Effects of 1 and 2 at 0.5: 14.9% and 45.2%, against
    the default's 19.7% and 44.3% at its size of 8.7%. Without persistence, 27.5% and 76.8%
    against 13.5% and 48.5%.
  - **Not fixed:** the intervals still assume exchangeable gaps; at 0.8 the 80% intervals covered
    70.7%.
  - **8 tests (10 cases)**, among them the p-value over every arrangement of the innovations,
    which takes each step of `1/|Π|` once, and the coefficient against the estimator written out.
    Fifteen mutations caught.

- **The tube's levels, measured beside it: `HorizonConformal`, one conformal scale over the whole
  horizon, and `channel_region`, a region for the fitted channel.** *Experimental.* The tube holds
  each step at 0.95 and states no level for every step at once: on logging-policy windows of three
  plants it held all of them on 0.835, 0.929 and 0.774 of windows. `HorizonConformal.calibrate`
  scores each window by `max_k ||e_k|| / r_k` with `r_k` the tube's own radii, and its band
  `scale * r_k` holds every step at once at `1 - delta` on i.i.d. windows (Cleaveland et al., AAAI
  2024): 0.9488, 0.9506 and 0.9510 +- 0.0012 at 0.95 over 100 logs a plant. `horizon_errors` cuts the
  windows; on one series `mixing_penalty` and `gaussian_mixing` state `1 - delta - eta` (Oliveira et
  al., JMLR 2024) and refuse where `eta >= delta`. `chc.dynamics_id.channel_region(fit, level)` is
  the self-normalised ellipsoid of an Euler fit's channel (Abbasi-Yadkori et al., NeurIPS 2011),
  valid on closed-loop logs; at 0.9 it held the channel on all 300 logs and, under a hidden
  confounder, on none. Its `rate_error` reads the tube's rate error at a level, 4.6 to 6.5 times its
  one-standard-error scale, and `stability_level` gives a certainty-equivalent radius a
  probability. Both cover the logging policy's data, not the plan's actions, and move no number of
  the tube (ADR 0099).

### Changed

- **`koopman_lqr_gain` refuses a lift that does not close.** It returned the LQR gain of any fitted
  lift, however little of the plant the lift carried: on the plant `x' = A x + b u + c x1 u`, a
  linear lift leaves 0.73 of a feature's root mean square unpredicted, and its gain came back as if
  the lift were exact. It now raises `ValueError`, naming the feature, where a feature's held-out
  closure residual exceeds `max_residual` (0.5 by default) or could not be read, as on a fit of one
  transition. A caller whose lift does not close gets an error where it got a gain;
  `max_residual=np.inf` restores the old behaviour (ADR 0093). Since 0.2.0.
- **`UnitBootstrap` holds four more fields, `accepted`, `accepted_share`, `max_refused` and
  `reading`, with no defaults.** It held `units`, `resamples` and `refused`; code that builds one
  positionally or by keyword from those three now raises `TypeError` and must pass the four
  (ADR 0095). Since 0.12.0.

- **`prescribe`'s error tube is carried by the fitted field's slope at each planned action, at the
  exact 0.95 radius of the plant's noise, and with the drift's own error beside the channel's.**
  On a field affine in the state the tube grew at a bound on the norm of the field's slope over
  the levers' box: on the quickstart 1.065 a week, where the field's own step matrix grows it by
  1.027 at most. Its noise radius, `sqrt(chi2_n(0.95))` times the largest variance's root, held a
  two-state plant at 0.986, not 0.95, up to `sqrt(chi2_n / chi2_1)` (1.249 on two states) too
  wide. The two slacks hid a missing term: the tube's field error was the channel's alone, 0.016
  on the quickstart, where the drift's own error at the log's mean action is 0.039. So the
  quickstart's plan was trusted for 1 week where its plant stays within the tolerance for 3. Now,
  where the tube's rate is `global`, the tube is carried through RK4's step matrix of the field's
  slope at each planned action, the noise's radius is the exact 0.95 quantile of the gap's
  distance under that covariance (Imhof's inversion), and the field's error adds
  `CausalDynamicsFit.drift_error` to the channel's in quadrature. The quickstart's tube reads
  0.290, 0.401, 0.482 for weeks 1 to 3, where it read 0.359, 0.528, 0.670, and ends at 0.881, not
  2.372; it trusts 3 weeks, not 1. On 100 fresh quickstart logs the plant is inside the tube at
  0.953 to 0.959 at weeks 1 to 6, where it was at 0.986 to 0.9995; the plan is trusted for 3 weeks
  on 75 logs and 2 on 25, and on none past what its plant allows. Notebook 09's heater keeps its
  eight certified hours and ends its tube at 0.434 C, not 0.641. On 600 one-unit logs shaped like
  the BOPTEST case's, one state, the tube one step ahead is unchanged at 0.196 to 0.263 K, the
  mean trusted steps move from 1.56 to 2.54 by cell to 1.59 to 2.71, and the logs trusted past
  their own plant's horizon rise by one of 100 in one cell, 2 to 3, and by two in another, 0 to 2
  (ADR 0096 reads the three). The media-mix report's prescription is still trusted for no week, its
  tube 2.50, 2.96, 3.13 at weeks 1 to 3 against a tolerance of 1.0, where it read 3.88, 13.06,
  41.90. A field whose slope moves with the state keeps the norm bound, `local`, and with it the
  old radius past the first step: the pendulum demo's tube reads 0.052 one step ahead, not 0.063,
  and is trusted for 1 step, as before. `causal_plan`'s tube on a state matrix takes the exact
  radius too; its signature is unchanged. `DecisionCertificate.tube_mode` says which carriage
  ran, `exact` or `bound`, and under `exact` `tube_state_noise` gives each state's own 0.95 radius
  of the noise at each step, a report beside the one Euclidean tolerance, which is unchanged; both
  are in the report and in `to_json()`. The report's tube line names the mode (ADR 0096). Since
  0.5.0.

### Fixed

- **A descent that reports `converged` no longer stops beyond the stationarity its plan reads.**
  The descent stopped where no step bought `1e-14` of the cost at the guess; the plan's
  stationarity is a gradient, and its tolerance, 1.4e-6 in float64, reads a fall as a gradient at
  a curvature of one along it, with a factor of ten. Where the objective is far steeper than the
  descent's scale reads it, a step buys only `r^2 / (2c)`, and the fall alone stopped at a residual
  of `sqrt(2c 1e-14)`: a support-penalised plan read 8.1e-6 after 16 steps (`c` = 1.0e4), a plan
  with two support penalties on an oscillator 2.5e-6 after 37 (`c` = 396), and a harvest plan on a
  singular arc 3.8e-6 after 16,281 (`c` = 663), each `converged` and `beyond`. Where the search
  finds no such step, the descent now reads the plan's residual itself, in the variables at the
  guess that the reading uses, and while it is beyond the tolerance searches again with each
  trial's fall read off the gradients at its ends (Hager and Zhang's approximate Armijo
  condition), since the values' rounding hides the last falls past `c` of about 1100. Those plans
  now read 1.27e-6, 1.05e-6 and 1.412e-6 after 18, 42 and 20,369 steps, `within`; their task costs
  move in the eighth digit. Over 998 plans that 81 test modules solve, all 801 that report
  `converged` now read `within`. A plan whose descent stopped within its tolerance takes the same
  steps as before: the quickstart, the notebooks and the scripts the docs quote print the same
  numbers. The extra steps cost gradients: 51,435 in place of 16,282 on the harvest plan
  (ADR 0097). Since 0.15.0.

- **`prescribe`'s barrier audit, `gamma*` and the held solve read the same in any units of each
  lever.** The audit read the levers through one number, the largest action of any lever's box,
  and one ball in the levers' units: the action set, the identification radius's size and a
  planned action's norm each added squares in the units of different levers. On a log of one state
  and two levers in `[-2, 2]`, bounded to `[0.2, 1.1]` at `gamma = 1.5`, the barrier cleared three
  steps of three, and none with `u1` logged in units 1e3 times its own or `u2` in thousandths, so
  the trusted steps fell from two to none; on a log that set `u1` from the state, `gamma*` read 118
  where it reads 6.17. `certify_safety` now takes `u_max` as one number per lever, each lever's
  largest action, and reads the action set whose semi-axes those are: the radius on
  `(B_hat - B) D` sized by `||B_hat(x_0) D||_2`, `D` each number over the largest, and an action's
  norm `||D^+ u||`. `BarrierConstraint(u_max=...)` holds the same condition, its rounds stepping
  each lever in units of its largest action; held, that log's plan cleared no step in those units
  and now clears all three, at `gamma*` 6.509 in every units. One number, one lever, or levers
  whose largest actions are equal read as before, bit for bit: the quickstart, notebook 09 and the
  BOPTEST and pendulum case studies do not move. Where the levers' boxes differ in one unit, the
  set now lies inside the box, which the ball did not: with boxes 0.5 and 2 on that log, bounded
  to `[0.8, 1.1]`, `gamma*` reads 2.30 where it read 10.88, the ball's best action having pushed
  `u1` nearly four times past its box (ADR 0091). Since 0.5.0.
- **`prescribe`'s error tube prices each lever's channel error from the log's mean action, not
  from the lever's zero, so it reads the same wherever a lever's zero is.** The fit's drift absorbs
  the channel at the log's action, so the channel's error moves the field by an action's distance
  from there; on 120 logs of a plant whose `u1` was logged about 3, the fitted rate's error was
  least at `u1 = 3.19`. The tube priced the largest action from zero: with `u1`'s zero moved by
  100, its log and box with it, a tube that ends at 0.538 ended at 0.713 and certified one step of
  three where it certifies two. It now prices the largest distance the box allows from the log's
  mean action, and a lever held at its logged level adds no error. Tubes move wherever a log's mean
  action is not zero: notebook 09's ends at 0.641 where it ended at 0.784, its horizon unchanged;
  the quickstart's moves by 8e-5 of itself. On the BOPTEST-shaped logs the tube one step ahead
  narrows by 6 % to 9 %, the plant stays inside it at the first step on 96.1 % to 98.8 % of draws,
  where it did on 97.2 % to 99.4 %, and the certificate trusts 1 to 3 steps. The tube is still one
  norm over the states: `tolerance` now says how to give each state its own scale (ADR 0091).
  Since 0.5.0.
- **A saturation curve's `nonconvexity()` is never below 0.** It read the excess of the chord over
  the curve at its peak as the difference of the two; where the convex stretch is shorter than
  rounding resolves, the two agree to rounding and their difference can fall below 0:
  `BetaCDF(1.0, 1.000000000000001, 960.73802612457)` read -3.8e-43, where its nonconvexity is
  4.0e-31, below what the curve's values resolve. The excess is 0 at zero spend, so its largest
  value now never reads below that; every other curve reads as before. Since 0.12.0.

### Notes

- **Public statements that the 2024–26 literature refuted or dated are corrected.** Each changed
  sentence was checked against its source.
  - `docs/why.md` called Delphic offline RL the one method that penalises the uncertainty hidden
    confounding leaves. Robust fitted-Q iteration (Bruns-Smith and Zhou) and confounding-robust
    DQN (Li, Zhang and Bareinboim 2025) do too. Its DoWhy row now says that DoWhy has found a
    minimal valid set by Perković et al.'s generalised adjustment criterion since 0.13. Its note
    on causal Bayesian optimisation names the nearest code, cCBO, which is not on PyPI.
  - `negative_control_gamma` and the Γ page read a known-null outcome's `Γ` as a lower bound on
    the confounding present. That holds for the outcome of interest only when the control is
    U-comparable to it. A control confounded by more overstates its `Γ`, and one confounded by
    less understates it.
  - `confounding_robust_inflation` and the Γ page now say that for a continuous lever the CVaR
    form is the sharp bound at one dose level (Jesson et al. 2022; Frauen et al. 2023), not on a
    slope.
  - `chc.koopman` called its LQR exact: it is exact for the linear surrogate, not for the plant.
  - `chc.evaluation` called SCOPE-RL maintained, but it has had no release since 2023-07.
  - `chc.gate` now cites the journal version of Waudby-Smith et al.
  - ADRs 0011, 0012, 0014 and 0027 cite the prior art they lacked: the model-task Hessian and
    application-oriented input design; the 2026 switchback designs; Bright, Delarue and Lobel's
    Theorem 8; and Abadie and Zhao on optimised designs.
  - ADR 0050's bound before planning holds at any floors and caps (Udell and Boyd, Theorem 1).
- **At two folds the shifted Ky Fan bound is the bisection SDP, so a semidefinite solver would buy
  nothing there.** The maximised bound equals `(1'Q1 + SDP) / 2`, with `SDP` the basic relaxation
  `min tr(QX)` over `diag X = 1`, `X1 = 0`, `X` psd (Poljak and Rendl 1995). The algebra is STEP 5 of
  `validation/fold_shifted_bound.mac`. A test holds `optimal_fold_partition`'s `lower_bound` against
  an independent barrier-Newton dual of that SDP on 54 enumerable instances of 12 and 16 units. It
  falls short by at most 1.55e-6 of the bound, on a 16-unit grid at `x = 0.9`, and never exceeds
  the SDP. What a design leaves past it at two folds is the relaxation's own gap. No number moves.
- **The module overview's pendulum reads what 0.17.0 prints.** It said the certificate trusts the
  adjusted schedule for 9 steps of 40: from 0.17.0 the tube carries the plant's own noise, and it
  trusts 1. The schedule's final angle errors, which the float32 barrier-held solve moves, read
  0.006 and 0.607 rad, where the page said 0.004 and 0.608. The other numbers the pages, the README
  and the scripts quote, re-run on 0.17.0, are unchanged.

## [0.17.0] — 2026-10-13

### Added

- **`BarrierConstraint` and `certify_safety` take a tuple of barriers, each held and audited on
  its own.** `causal_plan(barrier=BarrierConstraint((h1, h2)))` holds each barrier's condition with
  a multiplier per step and barrier, and its audit certifies a step where every one holds. The
  audit's `barrier_values` are the least barrier's, `guaranteed_derivative` and `required` the pair
  of the barrier with the least room, and `step_gamma_star` the least of their ceilings. The
  rounds scale each condition to the largest barrier's before their one back-off and penalty read
  it, so a barrier in units a millionth of another's is held as in its own. One barrier plans and
  audits as before, bit for bit (ADR 0081).

### Changed

- **`prescribe`'s error tube now carries the plant's own noise, so `certified_horizon` and
  `trustworthy_steps` count the steps the plant itself stays inside `tolerance`.** The tube
  carried the channel's standard error alone: the drift of a plant with no noise, which no plant
  is. On 600 one-unit logs shaped like the BOPTEST case's, it read 0.051 K one step ahead, where
  the plant's error one step ahead reached 0.16 to 0.22 K at 95 %. The plant was inside it at the
  first step on 40 % of draws, and the certificate trusted 6 to 13 of 16 steps on nine logs in
  ten, where the plant's error stays within the tolerance of 0.5 K for 2 or 3. The tube now adds
  the radius that holds the plan's one-step error on the log at each step with probability 0.95.
  That error is read off the fit's defect with its lag-1 correlation within units, and carried
  through the field's rate. On the same logs the plant is inside the tube at the first step on
  97 % to 99 % of draws, and the certificate trusts 1 or 2 steps, 3 at most. The quickstart's
  plan is trusted for 1 week, not 15; its plant stays within the tolerance for 3. A media-mix
  report's prescription, whose season is adjusted for and not forecast, is trusted for no week,
  not 2: the season moves sales by about 1.24 a week that the fitted field leaves unexplained.
  The certificate reports the noise as `tube_noise` and `tube_persistence`, in the report and in
  `to_json()`.
  `causal_plan` and `RecedingHorizon` take it as `noise` and `noise_persistence`; both default
  to zero, which leaves every tube as it was. `CausalDynamicsFit.defect` keeps the defect row by
  row (ADR 0080). Since 0.5.0.
- **`optimal_fold_partition` certifies its design with the diagonally shifted Ky Fan bound.** The
  plain Ky Fan bound left a design loose by its own slack: on an 80-unit path at `x = 0.01` the
  spectral-plus-swap design's certified gap was 5.82 %, and on a 16-unit path, where enumeration
  finds the optimum, the bound still missed it by 4.40 %. `lower_bound` is now the bound of
  `Q - diag(u)` plus `sum(u)`, maximised over the shift `u` (Boppana's shift). Every unit sits in
  exactly one fold, so each shift gives a valid bound (`validation/fold_shifted_bound.mac`). The
  two gaps are now 1.31 % and 0.34 %, a star's is zero within 1e-8, and on a cycle or any other
  circulant the shift buys nothing, so those gaps are unchanged. `FoldDesign.kyfan_bound` keeps
  the plain bound; the new field comes after `lower_bound`, so positional construction changes.
  `FoldHeuristicCurve.shifted_gap`, `FoldExactnessCurve.shifted` and `shift_gain` report the
  shifted bound beside `kyfan_gap` and `kyfan`, which keep the plain one. The
  `fold_exactness_certificate` docstring no longer says min-bisection has no constant-factor
  approximation: none is known, and the best is O(log n). Since 0.4.0.

### Fixed

- **On S-shaped curves `allocate`'s price is what one more currency unit returns on the curves
  at the plan, the same in any units and on any dependency.** It was read on the envelopes of the
  box the search found the plan in, and the search cuts a channel at the plan's own rate, so both
  halves hold the plan, each priced otherwise; which half's worth came out an ulp higher decided
  the price. On three channels with carryover planned at 40, 95 and 15 a period, the price read
  4.88, or 4.29 with spend in thousandths on the lowest dependencies, where one more unit returns
  5.61 on the middle channel's curve. The price is now the steepest slope a period, on the curves,
  of a channel below its cap: where a channel runs inside its box, its slope; where none does, the
  return of one more unit, the lower end of the budget's prices, and 0 with every channel at its
  cap. Plans and bounds are unchanged. Since 0.13.0.

- **On S-shaped curves `allocate_geos` and `budget_for_geos` price a plan on the curves at the
  plan, its budget and its totals alike, the same in any units.** The prices were the box's the
  search found the plan in, read on its envelopes, and the search cuts a cell at the plan's own
  rate, so both halves hold the plan, each priced otherwise. One geo of three channels with
  carryover, planned at 40, 95 and 15 a period, was priced 4.88, or 4.29 with spend in
  thousandths, where `allocate` now says 5.61; two such geos under a cap on one geo's total
  priced the cap 0.054, and under a cap on a channel's total that cap 0.84, where a cell inside
  its box under them returns 1.60 and 1.57 a unit over the budget's price. The prices are now
  those that meet the conditions for the best plan on the curves, or miss them least, the totals'
  misses first, so a total the plan does not hold is priced 0; of the prices that tie, the
  budget's nearest 0 and then the totals' least. One geo with no totals is priced as `allocate`
  prices its channels. Plans and bounds are unchanged; concave curves are priced as before.
  Since 0.16.0.

- **On a panel of one unit, `Prescription.evaluate` read its windows as independent, under an
  interval too narrow for them, and from 1.0 was to refuse them.** One unit's windows follow each
  other through its state and its noise, so their influences on the estimate persist. On simulated
  units whose loop keeps 0.8 of the state a step and whose noise is AR(0.9), the 95 % interval
  covered the plan's value on 0.64 to 0.85 of 1000 logs, from 25 to 1600 windows. Each window's
  influence is now read across the windows' time zeros by `nu` cosines, `nu` the most whole ones
  at or below `0.4 E^(2/3)` of `E` windows, as `fit_causal_residual` reads one unit's periods, and
  each interval is Student's `t(nu)` on it: 0.82 to 0.95 on the same logs, and 0.87 to 0.99
  wherever the loop or the noise persists less. Where the windows are close to independent the
  interval is wider by the price of the `t`: 1.66 times at 25 windows of fresh noise, 1.11 at 800.
  The value is unchanged. `PlanEvaluation.degrees_of_freedom` holds `nu`, `versus_logger` is
  filled, read off the difference's influences the same way, and `bootstrap` stays `None`. The
  `DeprecationWarning` is gone, the planned refusal at 1.0 dropped, and the call logs
  `chc_event="one_unit"` at `INFO` with the windows and the cosines counted (ADR 0083). Since
  0.9.0; deprecated since 0.12.0.

- **`prescribe` holds and certifies each bound's own barrier condition, not the least margin's.**
  It held, and its certificate read, one barrier, the least of its bounds' margins, whose condition
  asks nothing of a bound until that bound is the nearest. On the pendulum demo's four logs the
  certificate read all 40 steps held, while the upper speed bound's own condition failed on 4 or 5
  of them. Steering `supply` from 0 towards 1 inside `[-0.1, 1.5]` on the tests' panel, the priced
  plan read 5 steps held and the held one 15, and `hi`'s own condition failed at the first step of
  both. That condition also jumps where two margins tie, so a descent that ends on a tie takes no
  step, and which margin is the least depends on the states' units: with `wait` in units 1e3 times
  its own, a held plan certified no step, where in its own units it certified all 15. Each bound
  is now a barrier of its own, held and audited at every step, so a state approaches no bound
  faster than the class-K gain times its distance to it. On three such problems, `wait` in units
  1e-3, 1 or 1e3 times its own now gives one plan, to ten digits of its cost, and one certificate.
  Certificates can read fewer steps, the priced plan above none, and held plans can cost more
  where the far bound binds: 6.5 % and 20 % on two bands of the tests' panel. On the pendulum the
  four logs' plans now cost 0.4360 to 0.4362, where two of them cost 0.4579. A held plan under one
  bound moves by rounding only, at most 1.1e-16 on the tests' panel. A step's `gamma_star` is the
  weakest bound's ceiling, as a tie's was (ADR 0081). Since 0.6.0.

- **A plan with a lever on the log's rule has a regret bound.** `plan_regret_bound` read the
  cost's curvature off the Hessian over every action, and a plan keeps a column for a lever on
  the log's rule of the state that nothing reads: its box has zero width, and the field and the
  price read the rule's level. That column's row of the Hessian is zero, so its least eigenvalue
  was 0 to rounding, -2.2e-16 on a log that set `u1 = -0.3 y`, and `prescribe` refused the bound:
  `regret_bound` `inf` and `regret_status` `refused` on every such plan, and on each step of a
  selection. The modulus is now the least eigenvalue of the Hessian's block on the actions the box
  lets move, never below the whole Hessian's: a box of zero width admits no move, so the bound
  needs no curvature along it. That plan's bound reads 3.6e-20, `diagnostic`, where its task cost
  is 0.040. A plan whose every box has width keeps its bound to the bit. Since 0.14.4, and since
  0.14.0 for a lever on a rule at no price.
- **`prescribe`'s error tube reads the same in any units the levers share.** The tube's rate error
  was the channel's standard error, per unit of a lever, times the largest action the box allows,
  but times at least 1: a floor in the levers' units. With both levers logged in thousandths of
  their units, their boxes and their prices with them, the tube ended at 2.2 where it ends at
  0.0044, and certified none of the three steps it certifies. The floor is gone. A box that admits
  no action but zero now leaves the tube unevaluated: the channel has nothing to move, and its
  error adds none. A plan whose largest action is 1 or more is unchanged, to the bit. Since 0.5.0.
- **`prescribe`'s error tube reads the same in any units of each lever.** The tube's rate error
  was the channel's standard error times the largest action of any lever's box. That error is a
  root mean over the channel's entries, each in the state's units per unit of its own lever, so
  both factors mixed the levers' units, and only units the levers share left their product alone.
  On a log of one state and two levers in `[-2, 2]`, whose tube ended at 0.538 and certified two
  steps of three, `u1` logged in units 1e3 times its own, its box and price with it, ended the
  tube at 3.89 and certified none; in thousandths, at 4.04. The fit now also reads the channel's
  error over each lever's column alone, off each covariance it reads that error off, and the tube
  prices each lever's at that lever's own largest action: the root mean over the channel's entries
  of each entry's error times its lever's largest action, the largest read taken. That tube reads
  the same in any units of each lever, to 2e-14 of itself on that log. Where the levers share
  units it can only narrow. On that log's three logging policies, with one lever's box a quarter
  of the other's or a lever held at its logged level, its rate error narrows by 10 % to 50 % and
  its end by 0.04 % to 0.34 %, and the certified horizon does not move. One lever's tube, as in
  the quickstart, notebooks 00 and 09 and the BOPTEST and pendulum case studies, is the same to
  the bit, and levers that share units and boxes keep theirs to rounding. `gamma*` and the
  barrier's certified steps still read the units of one lever alone (ADR 0087). Since 0.5.0.
- **A row's multiplier reads as zero or not the same in any units of the actions and of the
  cost.** `CausalPlan.shadow_prices` and `CausalPlan.decision_weight` read a multiplier as zero
  where the row's push on the free actions fell below 1e-3 of the larger of 1 and the gradient's
  norm there: a floor in the cost's units per unit of an action. On a log that kept `u2 = 2 u1`
  the three rows that keep it push 8.9e-3 to 1.7e-2; with the levers logged in thousands of their
  units, or the state in thousandths, they push 8.9e-6 to 1.7e-5, read as zero, and the decision
  weight counted three weakly active rows where it counts none. The share is now of the larger of
  the gradient's norm on the free actions and the gradient's at the descent's guess, zeros clipped
  to the box: the cost's slope before the plan moves, which stands in for a row's push where
  every row's is zero. Where both are below 1 a smaller push now reads as a price, and where the
  guess's is the larger and above 1 a larger push reads as zero. Since 0.7.0; the decision weight
  since 0.8.0.
- **`gamma*` and the barrier's certified steps read the same in any units of the state or of the
  levers.** The identification radius was `(gamma-1)/(gamma+1) * cvar_gap` with `cvar_gap = 1`, an
  operator-norm radius on the channel in the channel's own units: one unit of the state per unit
  of a lever, whatever those were. On a log of one state and two levers, the state bounded to
  `[0.8, 1.1]` and audited at `gamma = 1.5`, `prescribe` read `gamma*` 5.28 and one certified step
  of three; with the levers in thousands or the state in thousandths, 1.0014 and none; the other
  way round, every level and two. `cvar_gap` in `certify_safety`, `BarrierConstraint` and
  `run_spine` is now a share of the model's channel, its operator norm at the plan's first state,
  1 by default: the channel's own size, the calibration `chc.benchmark` already uses. That log
  now reads `gamma*` 10.88 and two steps in every set of units. Wherever the channel's norm is not
  1 the numbers move: the driver-supply demo's arms read `gamma*` 3.34 and 1.79, where they read
  7.48 and 1.17, and the naive arm's certified prefix is 7 steps of 25, not 5. A plant whose
  channel has norm 1 reads as before. An absolute radius `r` is the share `r` over the channel's
  norm (ADR 0085). Since 0.2.0; in `prescribe` since 0.5.0.
- **`plan_regret_bound` reads none of the levers' units.** Its modulus, read off the Hessian, was
  the least eigenvalue in the plain norm, the cheapest lever's curvature in whatever units the
  levers came in, and the bound charged every lever's moves at it. On a two-lever log whose
  prescription read a bound of 0.0266, `u1` in units 1e3 times its own, its box and price with it,
  read 0.0576, and in thousandths 0.0719. The bound stayed valid, but a change of units moved it
  by up to 2.7 times, and a bound at rounding by 3.4e7 times. Each lever's moves are now measured
  in its own scale, `(h / h_j)^(1/2)`, `h_j` the lever's mean curvature at the plan and `h` the
  stiffest moving lever's. The modulus is the least eigenvalue of the scaled Hessian, and along
  lever `j` a move's curvature is the modulus over its scale squared
  (`validation/constrained_plan_regret.mac` STEP 8). That log's bound reads 0.0214 in any units.
  On 300 random plants with two or three levers it was a median 1.50 times the exact regret, where
  the plain bound was 2.18, and above it on every plant. On 32 of the 300 it is looser than the
  plain bound, by up to 3.0 times, where the levers' curvatures are close and the levers coupled,
  and so are four of the eight finite step bounds of the lever selection's three benchmark plants,
  by up to 2.2 times. A plan with one moving lever, or levers of equal curvature, keeps its bound
  to the bit. A supplied `modulus` is still the plain norm's. `gradient_norm` is now the scaled
  gradient's, so `unconstrained_bound` is `gradient_norm^2 / (2 modulus)` in the same norm
  (ADR 0086). Since 0.6.0.
- **`misspecification_cost` refuses a fit whose channel is not identified by saying so.** A log
  fitted with no adjustment set and no instrument leaves the channel unidentified, and the fit
  keeps no influence whatever `influence=` asked; the gate refused it as a fit made without
  `influence=True`, the flag the caller had passed. It now names the unidentified channel. Since
  0.9.0.

## [0.16.0] — 2026-10-11

### Added

- **`budget_for`, `minimax_allocate`, `allocate_geos` and `budget_for_geos` take their search's
  tolerance and cap: `rtol`, `atol` and `max_boxes`**, as `allocate` takes them, with the same
  defaults, floor and refusals. `GeoAllocation` and `MinimaxAllocation` now record how the search
  ended, as `Allocation` does: `stopped`, `boxes`, `gap`, `relative_gap`, `tolerance`, `floored`,
  `limit`, `compile_seconds` and `search_seconds`. `MinimaxAllocation` also records the iterations
  of each program HiGHS left unsolved (`unsolved`). A search that its cap stops logs
  `chc_event="allocation_cap"` with its gap; `minimax_allocate`'s record gives the split's worst
  regret and the bound under it (ADR 0076).
- **`allocate_geos` and `budget_for_geos` plan channels bought once for every geo:
  `national={column: National(shares, lower, upper)}`.** Such a channel's spend a period is one
  rate within its own box, and each geo's cell spends its share of it, on its own curve, carryover
  and history. Before, every cell was its own rate, so a channel such as national TV was planned
  geo by geo, at ratios no national buy makes. On the tests' three geos the per-geo plan bought
  channel 1 at 43.9, 22.7 and 10.0. That total spread at population shares of 0.2, 0.5 and 0.3
  gains 24,418.2, and the plan with channel 1 national gains 24,504.5. The national rate counts
  whole in the budget and in its channel's total, and in each geo's total by the geo's share. Its
  price is the budget's plus its channel's plus each geo's weighted by the geo's share. On S-shaped
  cells it is searched in boxes, its bound the sum of its cells' envelopes. Its column of `lower`
  and `upper` holds `nan`; a channel both national and given a box of its own there is refused, as
  are shares that are not positive, one a geo and summing to 1 to rounding. With no national
  channel every plan is unchanged, bit for bit (ADR 0079).

### Changed

- **`panel_estimator_certificate` draws 300 panels a cell by default, not 120.** Its table and
  its claims were measured at 300. At 120, under float64 at its default seed, the two-cluster
  ratio read 0.484 against the functional's 0.469, so the conservatism the docstring reports
  failed and the gate read `ok=False`; at 300 it reads as the table does. A call at the defaults
  takes about 2.5 times as long.
- **Dates off a uniform grid, read with no `frequency`, are refused.** 0.15.0 read them in the
  order logged under a `FutureWarning`, so a period no unit logged was not seen: in a monthly log
  with July missing for every unit, June and August read as consecutive. `Panel.from_frame` now
  raises `PanelError`, naming `frequency`: declare the calendar, `"D"`, `"W"`, `"M"`, `"Q"` or
  `"Y"`, or `frequency="observed"` for 0.15.0's reading. Numbers, and dates on a uniform grid,
  weekly ones among them, are read as before (ADR 0058).
- **The penalised descent reads a problem the same in any units of its levers and of its cost.**
  `pessimistic_solve` and `pessimistic_control` started each line search at 0.2 action units per
  unit of gradient and counted a step that lowered the penalised cost by `1e-9` in its own units, as
  the planner did until 0.15.0. On `test_plan`'s one-lever problem under a support penalty, the
  lever in units 1e3 times its own ran out of the 10 000 steps 5.8e-2 of the box from the plan, in
  units 1e6 times its own took no step, and two levers in units 1e-3 and 1e3 reported `converged`
  half the box away. The descent is now the planner's, in its scaled variables, with its line search
  and its stopping rule, and it reads the penalties' curvature as it goes: each action's scale
  starts at the planner's, over the penalised cost, and after each accepted step is raised to the
  secant of the penalised cost's curvature along that action. A search that fails in that scale is
  tried again in the planner's, and the descent stops only where that fails too. The confounding
  radius needs it: its norm, smoothed over a millionth of the plan's size, puts curvature up to
  4.5e6 times the cost's at the actions the plan holds at zero, where no scale read at the guess
  sees it. Each of those problems now converges to one plan in every one of those units, to 1.2e-7
  of the box or nearer; under the radius, where the old descent ran out of its steps in the
  problem's own units, each converges in 85 to 97 steps, to 2.6e-7 of the box. On the planner's 27
  test problems under a support penalty and under the radius, the descent takes fewer steps on 47 of
  the 54 solves, ends lower on 49, and runs out of its steps on 2 where it did on 19: 52 665 steps
  in all, against 218 089. `lr0` and `tol` take the planner's meaning: `lr0` is the first step in
  the scaled variables, 1 by default, and `tol` is relative, `1e-14` by default. A fall `eps` in the
  penalised cost's own units is `tol = eps / |F|`, with `F` the penalised cost of the guess clipped
  to the box. The barrier rounds inside `causal_plan` keep their units: a barrier that is the least
  of several margins, as `prescribe` holds a two-sided bound, has a condition that jumps where two
  margins tie, and scaled rounds ended on such a tie on each of four logs of the pendulum demo, two
  of which then held the barrier for 2 and 0 of its 40 steps (ADR 0073). Since 0.2.0.
- **`lbfgs_box_control` reads a problem the same in any units of its levers and of its cost.** It
  handed L-BFGS-B the cost and its gradient in the caller's units, so its stopping rules, a
  projected gradient under `1e-5` and a fall under `2.2e-9` of the larger of the cost and 1, read
  the units. On `test_plan`'s one-lever problem it took no step with the lever in units 1e-6 or 1e6
  times its own, or the cost 1e-6 times, 0.27 of the box from the plan, and stopped 6.0e-3 of the
  box from it with the lever 1e3 times or the cost 1e-3 times. It now minimises the cost over its
  value at the guess clipped to the box, in the planner's scaled variables, and reads the answer
  back as the planner does: 8 iterations in every one of those units, to plans 8.9e-17 of the box
  apart, 9.3e-6 of the box from the planner's, where in the lever's own units it ended 3.1e-6 from
  it. On `nlp_solver_certificate`'s instances it ends 4.4e-9 to 2.0e-7 above the planner at its
  cap, where it ended 9.2e-10 to 4.1e-8 above, and the certificate's least stationarity ratio is
  147, where it was 618 (ADR 0073). Since 0.4.0.

### Removed

- **`SearchStatus` drops `unsearched`, and the warning `chc_event="allocation_unsearched"` is
  gone.** They marked a plan made on the envelopes from zero spend, which no planner returns now. A
  gap left open is a search's that its cap stopped: `stopped="cap"`, logged as `allocation_cap`.

### Fixed

- **`ModelUncertaintyTask` reads its regrets against the best plan found.** Its plant acts through
  `u - 0.15 u^3` in a box of ±8, so past `|u| = 2.58` the effect reverses, and on the box's edge
  it is -68.8. The oracle was the planner's descent from zero, which stops at the forward effect's
  peak, at 15.520831; a plan that pushes through the reversed effect, its first four actions 8,
  6.63, -8 and -6.81, costs 3.773697. The oracle is now the cheapest of seven descents on the true
  plant, from zero and from each side of the box held for the first one, two or three steps, each
  descended, polished by L-BFGS-B and descended again; it reaches 3.773697, searched once per task
  and shared by its seeds. Under float64 the calibrated plan's regret is 12.403, where it read
  0.655, and greedy's 1360.23, where it read 1348.48. No plan found by 152 other starts or a
  dynamic programme over the state costs less, and relaxing the problem to the plant's effects
  bounds every plan below by 3.76084, so the oracle is within 0.0129 of the best plan there is.
  The other six tasks' oracles are already the best plans found, to their solvers' tolerance, and
  keep their costs to the bit; each task's docstring now says what its oracle is and how far from
  the best it is known to be (ADR 0077). Since 0.1.0.
- **On a panel of one unit, `prescribe` read the channel's error as if each transition were
  independent.** A panel of several units sums the channel's scores within each unit (ADR 0053);
  one unit has no second to sum within, so its error was the rows' own. Each score is the lever's
  residual times the noise, so where the noise persists and the lever does too, as in ADR 0064's
  plant, the scores persist and that error reads too little: on one unit of 200 transitions with
  noise AR(0.9) and a lever AR(0.7), a 95 % interval read off it covered the channel on 0.703 of
  1000 logs, and on 0.651 at 1000 transitions. `fit_causal_residual` now takes `periods`, each
  transition's period on a log of one unit, and reads the channel's covariance across them by
  `nu` cosines of the periods, the equal-weighted cosine estimate with `nu` the most whole cosines
  at or below `0.4 N^(2/3)` (Lazarus, Lewis, Stock and Watson 2018); a test read off it is sized
  against `t(nu)`, and on the same logs its 95 % intervals covered 0.925 and 0.941. Where the
  noise is drawn afresh, the interval is wider by the price of the cosines' `t`: on average 35 %
  at 50 transitions, 11 % at 200 and 2.5 % at 1000. `prescribe` passes the periods on a panel of
  one unit: `DecisionCertificate.error_cosines` counts the cosines, the report says the error was
  read across the unit's periods, and `to_json()` writes `error_cosines`, `null` where the error
  is not read so. `omitted_confounder_bound` reads a fit given periods by the same cosines
  against `t(nu)`, and `misspecification_cost` reads the difference's covariance by them and
  refuses two fits read over different periods; its test takes that covariance as known, and on
  one unit at 5 % it rejected 1.5 % to 5.6 % of 1000 logs read by 5 to 40 cosines. On a panel of
  two groups or more every number is as it was, to the bit (ADR 0075). Since 0.5.0.
- **`persistence_check` read no test on one unit.** Its p-value was `nan` wherever the pairs were
  one unit's, since its spread came from the units' sums, and `prescribe`'s report said "not
  tested on one unit". One unit's pairs are now read across their periods as the fit's error is:
  their products' total over the root of their projections on `nu` cosines of the pairs' periods,
  squared and summed, against `t(nu)`. On one unit of 200 transitions under ADR 0064's plant, a
  5 % test rejected 6.75 % of 400 logs whose noise was drawn afresh, 92 % where it was AR(0.3) and
  all 400 where it was AR(0.7). The p-value is `nan` below two pairs, and the report then says
  the pairs leave no spread to read (ADR 0075). Since 0.15.0.
- **On a panel whose units all fall in one declared cluster, `prescribe` read the channel's error
  as if each transition were independent.** A declared cluster sums the scores within each cluster
  (ADR 0053); one cluster leaves no second to sum within, so the error was the rows' own, and
  `fit_causal_residual` refused `clusters` that name one cluster. The units of one cluster share
  its shocks: a shock every unit takes in a period moves that period's scores together across the
  units, and where the shock persists and the levers do too, the period's sums persist across the
  periods. On ten units of one cluster over 200 periods that half share a lever AR(0.7) and share
  a shock AR(0.9), a 95 % interval read off the rows covered the channel on 0.442 of 1000 logs.
  `fit_causal_residual(periods=...)` now takes a period that several transitions share: it sums
  each period's scores before the cosines read across the periods, Driscoll and Kraay's (1998)
  reading, and counts `nu` over the periods. On the same logs its interval covered 0.909, and over
  24 settings of three and ten units, 50 and 200 periods, 0.909 to 0.962. `prescribe` passes the
  periods where every transition falls in one group and they start in two periods at least:
  `error_clustered_by` names the cluster, `error_clusters` reads 1 and `error_cosines` counts the
  cosines, in the certificate, the report and `to_json()`. `omitted_confounder_bound` and
  `misspecification_cost` read such a fit's influence by the same sums. Periods that name one
  period are refused, and `clusters` that name one cluster still are, the refusal now pointing to
  `periods`. On every panel of two groups or more every number is as it was, to the bit
  (ADR 0075). Since 0.5.0.
- **`persistence_check` read the units of one declared cluster as independent.** In `prescribe`, a
  panel whose units all fall in one cluster had its pairs' products summed within each unit and
  read by CR1 against `t(G - 1)`, though the units share the cluster's shocks. Where they share a
  shock drawn afresh, so that the noise does not persist, a 5 % test rejected 10.75 % of 400 logs
  of three units over 200 periods, and 28.5 % of ten units. A fit given periods now has its
  pairs' products summed within each period and read across the periods by cosines against
  `t(nu)`, as its error is: on the same logs 5.75 % and 6.0 %, and where the shock is AR(0.3),
  69 % and 88 %. Pairs that all fall in one period leave no spread to read, and the p-value is
  `nan` (ADR 0075). Since 0.15.0.
- **A penalised plan, and the barrier's rounds, could step off a point the rows and the box pin.**
  Since 0.15.0 the planner ends its line search with no step where a trial moves the plan only
  across the sides and rows held at both its ends, to the projection's tolerance;
  `pessimistic_solve`, `pessimistic_control` and the barrier rounds inside `causal_plan` kept the
  old line search. `pessimistic_solve` with the cost 1e6 times its own took a step 1.2e-12 off a
  plan so pinned and reported `converged`, and under a barrier no plan clears, the rounds walked the
  plan 1.9e-9 to 3.1e-5 off it as their penalty grew. They now end their line searches the same way,
  and both plans stay on the point (ADR 0073). Since 0.6.0.
- **`ConfoundingRobustTask`'s robust row reads the regret of the optimal plan.** Its solve ran out
  of its 10 000 steps with the stationarity residual at 0.19 and reported a regret of 3.937, 0.662
  of greedy's; after 100 000 steps it read 3.823. Newton's method on the exact Hessian reaches the
  problem's KKT point, its residual 2.3e-16, at a regret of 3.470575, 0.583 of greedy's. The
  penalised descent now converges there in 1 268 steps, 5.4e-11 above the optimum's penalised cost,
  at a regret of 3.470570 (the penalised descent's units, under Changed; ADR 0073). Since 0.2.0.
- **Under the confounding radius, a float32 plan stopped short of the float64 one.** On the
  units tests' one-lever problem under `ConfoundingRobustPenalty(radius=0.3)` at `lam_unc=0.2`,
  float32 converged 3.7e-5 of the box from the float64 plan, and 8.5e-5 with two levers, where under
  the support penalty the two are 2.5e-8 apart. The smoothed norm put its kink's curvature at the
  plan's rounding, and the penalty was summed in float32 while the cost read the same actions in
  float64, so its rounding outweighed every fall near the plan. The penalised descent now leaves the
  radius' norm out of the gradient and takes it, unsmoothed and with the box, by its proximal map at
  each step, a forward-backward step whose line search asks a third of the fall the gradient and the
  norm predict together, and reads the norm in the cost's precision. One lever converges after 45
  steps in either dtype, 1.4e-7 of the box apart, and two after 50 and 46, 2.7e-6 apart, where
  float64 itself stops 1.9e-6 from where `tol = 0` goes. A plan holds the actions it does not use at
  exactly zero. In every units of the units tests the plan under the radius converges after 45 steps,
  to 3.6e-15 of the box, where it took 85 to 97 steps to 2.6e-7; `ConfoundingRobustTask`'s robust
  solve after 1 141 steps where it took 1 268, at a regret of 3.470573. Plans without the radius, or
  at a weight or radius of zero, are unchanged bit for bit. Under linear rows, and in a barrier's
  rounds, the descent still differentiates the smoothed norm (ADR 0078). Since 0.2.0.
- **Under the confounding radius, a zero guess could take no step where zero is not stationary.**
  At `u_t = 0` the smoothed norm reads no slope, so the descent stepped along the task's gradient
  alone and every trial paid the norm's slope. On `test_plan`'s boxed oscillator in the box ±0.2,
  under the radius 0.3 at a weight of 3.1, `pessimistic_solve` reported `no_progress` at the zero
  plan, where three actions' gradient outweighs the norm's weight; with a second lever, the same.
  Taken by its proximal map, the norm moves them: the descent converges after 3 steps, and after 8
  with two levers. `pessimistic_solve`'s residual under the radius is now the proximal one,
  `||u - prox(u - grad f)||`, zero exactly where the unsmoothed problem is stationary: at that zero
  plan it read 0.69, the smoothed gradient's, where the unsmoothed problem's is 0.115 (ADR 0078).
  A plan's shadow prices read the same objective: at a step held at zero, the least-norm element
  of the norm's subdifferential. Since 0.2.0.
- **A plan on a plant whose effect saturates no longer runs past the collapse on its first step.**
  Since 0.15.0 the planner's line search starts at the Newton step along each action alone, read
  where the plant acts at the guess, and it took any trial that lowered the cost by more than `tol`.
  `SupportShiftTask`'s plant acts through `u exp(-(u / 0.8)^2)`. From the zero guess the first
  step, halved twice, set actions up to 6.2, where the plant is spent, and still lowered the cost,
  by 0.4 % of the fall its gradient predicted. The oracle then settled with five actions near -2.2
  at a true cost of 21.104508 (21.087929 in float32), where 0.14.4 reached 20.645 with every action
  inside the sweet spot. So the task read its regrets against a plan 0.459 worse: 1.784 for the
  pessimistic plan and 6.901 for greedy, where they are 2.243 and 7.360. A trial now counts only
  where it buys a third of the fall its gradient predicts for the move, Armijo's rule along the
  projection arc. Where no halving does, the search takes the longest trial that lowers the cost by
  more than `tol`, as before, so the stopping rule is unchanged. The oracle reaches 20.645063 after
  69 steps, where it took 510. The planner, the penalised descent and the barrier rounds share the
  rule. On the planner's 27 test problems it takes 61 030 steps where it took 71 892, fewer on 22
  and more on one (149 against 147), every cost within a relative 1e-11 of where it ended before.
  The penalised descent pays in steps: its 54 solves take 52 665 where they took 41 736, three of
  them most of the rise. `ModelUncertaintyTask`'s oracle on its cubic-drag plant converges after 50
  steps at 15.520831, 0.14.4's plan, at the effect's peak; it ran out of its 10 000 steps at
  14.675420, lower, with actions out to 6.2, past where the effect turns over. Its regrets read
  0.655 for the calibrated plan and 1348.48 for greedy, where they read 1.501 and 1349.32. Neither
  oracle was that task's best plan: one with an action on the box's edge costs 4.797 (ADR 0059),
  and the task now reads its regrets against the best plan found, at 3.773697 (above, ADR 0077).
  Since 0.15.0.
- **`allocate_geos` searches S-shaped curves for the best plan, as `allocate` does.** It planned
  them on their concave envelopes from zero spend, whose plan is not the best. Two Hill curves of
  slope 3 at scales 1 and 1.01 in one geo, with a budget of 1.6, were planned 1.27/0.33 for 0.7048,
  where all of it on the first returns 0.8038. With a second geo of two more Hill cells, at budgets
  of 1.6 and 3.2, the plans returned 0.7048 and 1.5523, where the best plans return 0.8069 and
  1.6334. With each geo's total fixed at 1.6, the plan returned 1.4369 where the best returns
  1.6107. With carryover over three periods the grid returned 1.8328 and 4.0565 where the best
  plans return 2.2896 and 4.6326. The cells' rates are now searched in boxes, each bounded by the
  cutting planes on the cells' envelopes over it, the totals among the program's rows. Each case
  above now returns the best plan to `1e-9` of its bound: the plan `allocate` makes of the cells,
  or of each geo's cells under its total. In a box, Newton's method on the totals' prices stops at
  its first step that does not shrink their miss. With a line search it circled the jump that an
  envelope's chord makes in a cell's rate: one search of 19 boxes read a slope 2,093,555 times,
  where the guarded steps read it 687 times for the same plan. Concave curves plan as before (ADR
  0076). Since 0.10.0.
- **A goal on S-shaped curves is met at the budget where `allocate`'s plan meets it.**
  `budget_for` and `budget_for_geos` met a goal along the plans on the envelopes from zero spend,
  and those plans are not `allocate`'s. On the same two Hill curves a gain of 0.7 took a budget of
  1.5834, where `allocate`'s plan gains 0.7988, and 0.75 took 1.7137 for 0.8342. A floor of 1 on a
  Hill, short of its tangency, held it at its floor for a marginal return of 0.55, where its own
  slope there is 0.75. Each budget's plan is now the planner's search there. A return target is met
  by Brent's method on the budget: 0.7 at (7/3)^(1/3), 1.3264, and 0.75 at 3^(1/3), 1.4422, all
  on the first channel. Each budget the method tries is one search of the planner, 37 for 0.7 and
  7 for 0.75, where the envelopes' plans took none. A marginal target is the best plan with the budget free and each unit
  charged the target, searched in boxes; the Hill goes to 1.2353, where its slope meets 0.55. With
  carryover over three periods, a Hill beside a saturating channel at 0.45 a unit was planned at a
  budget of 4.960, netting 0.1449 over 0.45 a unit, where 5.470 nets 0.1600; it is now 5.470. A
  return on spend is met by Brent's method past that plan's budget. On the two-geo grid of the
  bullet above, a gain of 1.2 took 2.3175 and 2.4 took 4.7787, where `allocate`'s plan of the four
  cells gains 1.2104 and 2.4612; they now take 2.3009 and 4.6717. Concave curves are met as before
  (ADR 0076). Since 0.10.0.
- **`minimax_allocate` reads each regret on the curves, against `allocate`'s best, and searches
  the split in boxes.** It read each reading's best as the bound of its plan on the envelopes from
  zero spend, and its regrets on those envelopes. Two Hill curves at scales 1 and 1.01, read once
  each way round with a budget of 1.6, were split evenly. The worst regret was 0.0024 on the
  envelopes and 0.1332 on the curves, where all on either channel leaves 0.00475. A Hill reading
  beside a saturating one, with a budget of 90, put 87.6 on the Hill: a worst regret of 12.42 on
  the curves, where 6.65 is the least. Each reading's best is now the return of `allocate`'s
  plan. The split with the least worst regret is `cvar_allocate`'s worst share at one reading of
  n, searched in boxes from every reading's own plan; the two cases return 0.00475 and 6.65.
  One reading, and two mirrored linear readings, plan as before to the bit. Over the tests' four
  concave readings with carryover, now on `cvar_allocate`'s program, the worst regret falls by
  1.3e-9 of 213.2, within the search's gap (ADR 0076). Since 0.10.0.
- **The BOPTEST case study gave its error tubes as if the channel's error still read as it did
  then.** It put the adjusted certificate's tube one step ahead at 0.29 K, and at 0.31 K in the
  rerun, read under 0.5.1 and 0.8.0, when the error was the root mean of the variances of the
  channel's coefficients. One of them is the channel's value at 0 C, which a log in Celsius reaches
  only by extrapolation. 0.13.0 read the error at the log's states and left the page as it was, and
  one unit's error is now read across its periods by cosines (above, ADR 0075). The runs' logs were
  not kept, and the runs were not repeated. On 600 logs simulated with the case's logging policy,
  size and units, the first run's library read the tube at 0.25 K on average and this one at
  0.051 K, 0.11 to 0.43 of it on nine logs in ten, which puts the run's 0.29 K at 0.033 to 0.125 K,
  under the plant's one-step error of 0.1305 K rms; its certificate trusted 6 to 13 steps on nine
  logs in ten, where the first run's library trusted 1 to 5. Under the rerun's call the ratio is
  0.10 to 0.42. The cosines alone widened the tube 1.0 times where the noise was drawn afresh and
  1.8 times where it was AR(0.99) a half-hour. The page now says so beside the runs' figures, and
  `scripts/bench_boptest_tube.py` makes the logs and reads them under the library on the path.
  Since 0.13.0.

## [0.15.1] — 2026-10-11

### Fixed

- **`prescribe` reads which levers a log never moved the same in any units of the state.** The fit
  finds the channel's directions the log never moved with each coefficient scaled to its column of
  the channel's design, and keeps them in raw coefficient units, where the units of the state and of
  the levers set those columns' sizes apart and the directions lean together; `prescribe` read their
  span there. With the state logged at 1e-12 and at 1e12 of its units, and the target, the start,
  the tolerance and the levers' prices with it, the channel of a lever the log set from the state
  lay 2.5e-5 and 6.3e-6 off that span, past the square root of the precision: the log read as having
  set a combination such as `1 u1 - 1.3e-18 u2` from the state, and gave no plan where it plans
  `held_to_log`. At 1e-15, 1e-12, 1e-9, 1e9 and 1e12 a lever set from a confounder was refused for
  such a combination, not for the lever. With one lever logged at 1e9 of its units, a log that kept
  `u2 = 2 u1` read `u2` as never moved and held it at its mean, and the plan moved by 0.69; at 1e-9
  and 1e-12 it read `u1` so, and the plan moved by 7.5e-3; and a log that set `u1` from the state
  gave no plan. With the levers read right, the drift's response to a move no transition tells
  apart, a least squares on the raw drift design, left 1.6e-3 of the push with the state at 1e-12 of
  its units, and all of it at 1e-13, where the plan read `not_estimable` from its first step. The
  fit now keeps each coefficient's scale beside the directions, `prescribe` reads their span in it,
  and the response is least squares in each column's own units (ADR 0054, ADR 0057). Those logs read
  the same from 1e-15 to 1e15 of the state's units, the schedules to 5.0e-16, and, with the
  relations the log kept read as the next entry says, from 1e-12 to 1e12 of a lever's units. At unit
  scale the tests' estimability logs plan as before, to the bit. Since 0.13.0; the drift's response
  since 0.14.0.
- **`prescribe` reads the relations a log kept among its levers the same in any units of a lever.**
  The spans of what the log kept, at one level, as a rule of the state and as one of the covariates,
  were orthonormalised over the levers' raw values, where a relation's weights spread over as many
  orders as the levers' units and QR keeps the small ones only to the precision of the large. With
  `u1` logged at 1e12 of its units, its box and its price with it, a log that kept `u2 = 2 u1` read
  the weight on `u1` as -1.99996e-12 where -2e-12 and the level as 4.4e-7 where 0: the plan held a
  row the log never kept, and read `not_estimable` from its first step. A log that set `u1` from the
  state read as having set it from a confounder, and gave no plan. At 1e9 the weight of
  `u2 = 2 u1 + 0.4` on `u1` read to 2.8e-8 of itself, and the plan moved by 5.5e-9 of `u1`'s units.
  Each span is now orthonormal over the levers each scaled to its norm on the log, and a relation's
  weights are read back on the levers as logged (ADR 0054). From 1e-12 to 1e12 of a lever's units
  those logs read the same relations, to 2.2e-16 in the levers' own units, and the same schedules,
  to 6.1e-16. At unit scale a log that kept a relation plans as before to 3.3e-16, and the rest to
  the bit. Since 0.14.0.
- **`misspecification_cost` counts what it cannot see the same in any units of the state and of
  the levers.** `unseen` weighed the log's unmoved directions by the regret's curvature in raw
  parameter units, where those units set the parameters' sizes as many orders apart, and the floor
  follows the largest. On a log whose second lever was always twice the first, a plan that weighs
  two unmoved directions read none with both states, or either one, logged at 1e6 or 1e12 of their
  units, or the first lever at 1e6, and one with either state at 1e-6. Each parameter is now read
  at its scale on the log, the norm of its column of the fit's design over its state's (ADR 0024):
  the two directions sit 5.7e5 and 1.5e7 times above the floor from 1e-12 to 1e12 of the states'
  units and from 1e-3 to 1e6 of a lever's. A fit made by `fit_causal_residual` keeps those scales
  beside `unmoved`; one kept from an earlier release, or made by hand, carries none and is refused
  with a `ValueError` that says to refit it. Since 0.9.0.
- **`misspecification_cost`'s p-value reads the same in any units of the state and of the levers.**
  It took the square root of the fits' difference's covariance `S` in raw parameter units, where
  the units set its eigenvalues orders apart and the small ones are the largest's rounding, and the
  regret's curvature, large where `S` is small, made that rounding weights of the chi-square
  mixture. With both states logged at 1e-12 of their units the weights summed to 31.7 against
  `tr(W S) = 3.3e-5`, and a gate that read `p = 0.983` at unit scale read 0.5; with the first state
  at 1e-6 it read 0.998. The weights are now read with each parameter at its scale on the log
  (ADR 0024), and the p-value is the same to 1.6e-12 from 1e-12 to 1e12 of the states' units and
  from 1e-3 to 1e6 of a lever's. Since 0.9.0.
- **An entry point that takes a caller's data reads it as a panel reads a column.** The functions
  that take logs, samples, series, outcomes, histories, stored decisions, forecasts or a target's
  levels as arrays, or as a mapping or a frame of them, cast them with NumPy's or JAX's cast, which
  reads far more than numbers. Of 207 such arguments of 85 entry points, 144 read one of these
  without an error: the text `"0.5"` as 0.5 in 87, a date as its count of days in 71, a duration as
  its count of seconds in 79, a complex number as its real part or into the fit in 118, a `Decimal`
  of `1E+400` as an infinity in 25, and the values under a masked array's mask in 129.
  `callaway_santanna` estimated from outcomes of text, and `DecisionLog.from_records` read a stored
  propensity of `"0.7"` as 0.7. The others refused most of them with a message that named no
  argument, JAX's `TypeError` among them, or failed deep in the fit, as `estimate_control_effect`
  did with `ldexp not supported`. Each entry point now reads a caller's arrays by the rule a
  panel's columns are read by as they enter, and refuses one that is not numbers with `ValueError`
  naming the argument, the value and where it lies; `Target`, `Driver` and `prescribe`'s `x0` raise
  `DecisionError`. A JAX array, or a list or a tuple that holds one, is read by its dtype alone, as
  `jnp.asarray` gives it, so a traced entry point keeps tracing. Numbers are handed on as the
  caller gave them and read as before, bit for bit, and a masked array that masks no cell is read
  as its data, where JAX refused it. A model's parameters, a box's bounds, an operator's
  coefficients and labels are read as before (ADR 0072). Since 0.2.0, each entry point since it
  was added.
- **An estimator no longer fails on a column it does not read.** `BackdoorOLS`, `IV2SLS`,
  `DoubleML` and `RLearner` cast every column of the frame with JAX's cast, so a label column of
  text or of dates that no argument named failed the estimate with JAX's `TypeError`. They now read
  only the treatment, the outcome and the covariates they name, as the g-methods do;
  `EconMLDoubleML` and `DoWhyEstimator` read theirs before importing the package. Since 0.3.0.
- **The logger check reads a lever's parent of booleans.** `prescribe`'s logger check read a
  column only where its dtype was a NumPy number, so it took a boolean column, which the panel holds
  and reads as 0 and 1, for one it cannot read: with a holiday flag among an incentive's parents
  the check was not run and `logger_check` was `None`, and a boolean column beside the plan was
  left out of the test. It now reads a boolean column, and an object column of numbers, as the
  panel reads them, and the flag checks as its 0.0s and 1.0s do, bit for bit. Since 0.9.0.
- **`lalonde_ate` reads a float32 caller's data in float64.** It standardised the covariates and
  scaled the outcome in the caller's dtype, and NumPy sums a matrix's columns row by row, so in
  float32 the means were rounded more with every row: at a million rows a covariate of 10,000 give
  or take 1 reached the estimator up to 1.7 times its spread off, and at ten million one of 14,000
  give or take 9,500 up to 4.4% of its spread. The treatment, the outcome and each covariate are
  now read as float64, as a panel's columns are, and refused, naming them, where they are not
  numbers; float32 data reads as its float64 widening, bit for bit. Since 0.2.0.
- **`chc.did` refuses a group that is no whole number, or is missing.** `callaway_santanna`,
  `callaway_santanna_inference`, `twoway_fixed_effects_att` and `de_chaisemartin` cast `group` to
  int64, which truncates: a unit's group of 2.5 was read as 2, 3.5 as 3 and -0.5 as 0, a
  first-period adopter; a nan, an infinity or 1e300 as -2**63, with NumPy's `RuntimeWarning`
  alone, where `callaway_santanna_inference` refused it as a first-treated period outside the
  panel; a `Fraction` of 7/2 as 3; and a uint64 of 2**64 - 1 as -1, never treated. An `int` of
  2**70 failed with `OverflowError`, naming nothing. Each now refuses such a group with
  `ValueError`, naming `group`, the value and its row, and a group of whole numbers held as floats,
  `Decimal`s or `Fraction`s reads as its integers, bit for bit. Since 0.2.0.
- **A list that holds a masked value is refused as missing.** An entry point read a list as
  `np.asarray` reads one, which takes the masked constant among its values as nan, and a masked
  array's cells as what lies under them. `DecisionLog.from_records` reads each field of the records
  as such a list: a stored decision whose propensity was masked was refused as `propensity is not
  finite`, one whose action or dither was masked failed on NumPy's inhomogeneous shape, and an
  action or a dither with one cell masked was read as the value under the mask, without a word. A
  list or a tuple whose item masks a cell, at any depth, is now refused as a masked array is,
  naming the argument, the first such row and how many; one that masks nothing reads as before.
  Since 0.8.0, and for another entry point since it was added.
- **The marketplace's calibrations take NumPy logs, and lists.** `calibrate_predictive`,
  `calibrate_naive_causal` and `calibrate_shared_state` took each zone's columns by a traced index
  under `jax.vmap`, which a NumPy array cannot take, so logs of NumPy arrays failed with JAX's
  `TracerArrayConversionError`, and logs of lists failed too. The incentive, the completions and
  the covariates are now read as JAX arrays first, and such logs calibrate as the same logs in JAX
  arrays do, bit for bit. Since 0.2.0.

## [0.15.0] — 2026-10-07

### Added

- **`Prescription.policy()` runs the decision step by step in the states it reaches.** It returns a
  `chc.decision.PrescribedPolicy`, whose `actions_at(step, state)` gives each lever's level: the
  schedule's for a lever the plan moves, the log's rule of the state for one the log set from it,
  the logged level for one the log never moved. Until now the schedule carried a ruled lever's rule
  only along the predicted path, and nothing gave the rule to set it by in another state. Along the
  path the policy reads the schedule to the bit: the schedule's ruled columns are read through it, a
  step at a time, so in single precision their last bits move (-0.30000025 to -0.30000028 on a
  test's log). `to_json` writes it as strict JSON, a ruled lever's column `null`, and `from_json`
  reads it back to the bit, in the precision it was written in, and refuses a record that does not
  run. *Experimental* (ADR 0070).
- **`allocate` and `cvar_allocate` take their search's tolerance and cap: `rtol`, `atol` and
  `max_boxes`.** The branch and bound on S-shaped curves stopped at a share `1e-9` of its scale or
  after 500 boxes, both fixed in the module. It now stops where every bound is within the larger of
  `atol` and `rtol` of the scale of the best plan's worth, or where the next cut would plan past
  `max_boxes` boxes; the scale is the first box's bound for `allocate` and the reference's largest
  return for `cvar_allocate`, as before. The defaults, `1e-9`, `0` and `500`, plan as before, to
  the bit, on every plan the tests make. No cut plans past the cap: a cut plans two boxes, and a
  search the cap stopped planned 501 of them. The tolerance is never under 64 epsilons of the dtype
  the curves are read in, of the scale. In float32 the share `1e-9` is under the gap's rounding:
  on random cases 4 of 40 searches of `allocate` and 2 of 21 of `cvar_allocate` ran to a cap of
  150 boxes on gaps of 0.011 to 2.5 epsilons, which float64 closed in 3 to 11 boxes; at the floor
  they close in as many boxes as float64 takes. A tolerance that is negative or not finite, or a
  cap that is not a whole number of at least 1, is refused with a `ValueError` that names it.
  `Allocation` and `CvarAllocation` add the gap, `bound - worth` and as a share of the scale; the
  tolerance the search used, and whether the floor raised it (`floored`); the limit that stopped a
  search with its gap open (`limit`, a `SearchLimit`: `max_boxes`, `rounds` or `unsolved`); and
  the seconds JAX spent compiling during the call and the rest (`compile_seconds`,
  `search_seconds`), recorded, not promised. `CvarAllocation` also adds the iterations of each
  linear program HiGHS left unsolved (`unsolved`) and how many readings the split was chosen over
  (`readings`) (ADR 0065).
- **`Prescription.run` records what the run used.** A `RunProvenance`: `x64` as `prescribe` ran;
  the platform and the kind of the device the fit ran on; the dtype of the transitions the fit ran
  on and of the actions the solve returned, why the solve stopped and after how many steps; the
  fit's seed, integrator, folds, degrees and ridge; the planner's budget of steps, the tube's
  tolerance, whether the constraints were held, and `max_levers`; and the installed versions of
  causal-hybrid-control, jax, jaxlib, numpy and scipy, read from their metadata.
  `Prescription.provenance` is the panel's, made when the panel was built, and a run need not
  match it: a panel built in float64 and planned on with `x64` off fitted on float32 transitions
  while its record read `x64` True. On the tests' world of 40 units that moved the schedule by up
  to 0.017 in a box of width 4, and the solve stopped after 266 steps, where it took 485 in
  float64. Each field is read where the run used it: the device off the transitions the fit ran
  on, not `jax.default_backend()`, and the stop off the plan the planner returned. `prescribe` now
  passes the fit's ridge and the planner's budget of steps by name, at their defaults, so no number
  moves. The report prints the run under the panel's line, and `to_json` writes it as `run`, an
  infinite tolerance as null. The schema version stays 2: a key was added, and none changed its
  meaning (ADR 0063).
- **`Prescription.start` records where the plan starts.** A `StartState`: `source` is `given` for
  a caller's `x0`, or `panel` for the default, the mean over units of each unit's last logged
  state. For the panel's, `units` counts the units in that mean, `periods` lists the periods their
  last states were logged at, and `spread` holds each state's standard deviation over them, 0 with
  one unit. A mean over units that sit far apart is a start no unit is at, and nothing said which
  start a plan was made from. The report states it under the decision's heading, and `to_json`
  writes it as `start`, a period as a JSON number or text, a date in ISO 8601. The schema version
  stays 2: a field was added, and none changed its meaning.
- **`Panel.from_frame` takes the calendar its periods are read on, as `frequency`.** For dates,
  `"D"`, `"W"`, `"M"`, `"Q"` or `"Y"`: a row's period is the day, week, month, quarter or year
  its stamp falls in, by numpy's calendar units, so one monthly calendar stamped as months, as
  days or as nanoseconds gives the same transitions. For numbers, a positive step: a period is a
  whole number of steps from the first, counted exactly for whole numbers. `"observed"` reads the
  periods in the order logged. Declared monthly, a month no unit logged parts the months on either
  side of it, where month ends were ranked and June to August read as one step; a year's end, and
  a February stamped on the 29th, are one step like any other. A unit with two rows in one declared
  period, and a number off the declared step, are refused, naming the rows. The rows of one period
  share one label, the earliest stamp logged in it. `Provenance` records the frequency, its JSON
  writes it, and the data hash takes it in where one is declared; an undeclared panel hashes as
  before.
- **`fit_causal_residual` clusters two ways.** `clusters` takes two labels a transition, shape
  `(N, 2)`, a unit and a period say. The channel's error is then the largest of three reads
  (MacKinnon, Nielsen and Webb 2024): the units' summed scores squared, plus the periods', less
  those of the cells both count (Cameron, Gelbach and Miller 2011), at CR1's factor for the smaller
  dimension's count; and each dimension's sums alone, at its own. Where the two ways' sums read a
  direction below nothing, that part is taken away, measured against the three sums added, so no
  error moves with the coefficients' units or the state's zero: clipped in the coefficients' own
  basis instead, moving the state's zero moved an error from 0.008164 to 0.009408. On 3 units over
  4 periods the two ways' sums read nothing of a channel affine in the state, and the error reads
  the larger way alone. `omitted_confounder_bound` and `misspecification_cost` read a two-way fit's
  influence the same way, the cost off the covariance whose noise reads largest. A dimension that
  names one cluster is refused.
- **`persistence_check` reads whether a fit's noise persists within units**, *experimental*.
  `fit_causal_residual` takes a transition's noise to be independent of the past, given the state,
  the levers and the adjustment set. Where the noise persists within a unit and a lever persists
  too, the state is a common effect of the past lever and the past noise, and the channel is biased
  by an amount its error does not cover: on panels of 200 units over 100 periods whose lever is
  AR(0.7), noise AR(0.7) read the channel 1.6 % low and AR(0.9) 3.6 % low, 1.1 and 2.1 times the
  estimate's spread across panels. The check reads the lag-1 autocorrelation of the channel moment's
  residual within units, each state in its own units, and tests it against none, the units' sums at
  CR1 against `t(G - 1)`: at 5 to 200 units over 40 periods, a 5 % test rejected 3.5 % to 4.75 % of
  panels whose noise is fresh, and 63 % at 5 units and 99 % from 10 of those whose noise is AR(0.3).
  `prescribe` reads it: `DecisionCertificate.noise_persistence` and `noise_persistence_p` hold the
  correlation and the p-value, the report states them and at 5 % names noise that persists, and
  `to_json` writes both. The schema version stays 2: keys were added, and none changed its meaning.
  Adjusting for the state, the levers and the adjustment set a period earlier removed the bias;
  adjusting for the state's lag alone made it 1.4 to 3.2 times as large (ADR 0064).

### Changed

- **`Prescription.reach()` reads `None` for a lever whose own effect the log does not identify.**
  A lever the log set from the state, or moved only together with other levers, has an entry of
  the channel that leans on a direction the log never moved, where the fit holds the channel by a
  convention. `reach()` read that convention as the lever's reach, and `explain()` ranked on it: on
  a log whose second lever was always twice the first, 2.05 and 1.02, a split of their joint effect
  that any other split fits as well; on a log that set a lever from the state, 0.2456 for it. Such
  a lever now reads `None`, `explain()` names it apart from the ranking, and the values are
  `float | None`. Whether a reach is the lever's own reads the same in any units of the actions.
  `run_marketing_mix`'s myopic arm refuses a channel whose own return the log does not identify,
  and `reach()` on a prescription `prescribe` did not build refuses where its fit left a direction
  unmoved (ADR 0069).
- **The planner reads a problem the same in any units of its levers and of its cost.**
  `projected_gradient_solve` and `projected_gradient_control` started each line search at 0.2
  action units per unit of gradient, and counted a step that lowered the cost by `1e-9` in its own
  units, so one problem was planned differently in other units. On `test_plan`'s one-lever problem,
  whose plan costs 2.9023, the lever in units 1e3 times its own ran out of the 10 000 steps at
  4.4227, and in units 1e6 times its own took no step; the cost 1e6 times smaller took no step; two
  levers in units 1e-3 and 1e3 reported `converged` with the second lever moved by 3.2e-11. The
  descent now runs in variables scaled action by action, by the cost's Gauss-Newton curvature along
  each action alone over the cost at the guess clipped to the box. The box and the linear rows are
  carried into those variables and projected on there. Each of those problems now converges to one
  plan in every one of those units, to 4.1e-8 of the box or nearer, the one-lever problem in 41
  steps where it took 615. On 27 problems that mirror the planner's tests the descent takes fewer
  steps on 25 and ends at a lower cost on 21: 4 726 steps against 5 574 on the two-lever test,
  5.4e-11 above the least cost reached against 4.7e-7. A learned residual that moves its plant hard
  takes 29 927 steps against 12 355, and a harvest whose cost is one square of the final state
  18 081 against 4 885, both above the default cap; a KAN residual stops at another stationary
  point, 1.3e-5 higher. `SupportShiftTask`'s plant, whose effect collapses beyond its sweet spot,
  is read as linear at the zero guess, so the first step sets actions up to 6.2: its oracle settles
  with four actions near -2.2, where the plant no longer answers them, at a true cost of 21.088
  against 20.645, so the task measures every regret against a plan 0.443 worse. `lr0` is now the
  first step in the scaled variables, 1 being the Newton step along each action alone, and no
  value of it reproduces the old step. `tol` is now relative: a
  step counts where it lowers the cost by more than `tol` times the cost at the guess clipped to the
  box, `1e-14` by default, and from a guess that costs nothing any decrease counts. To keep a fall
  `eps` in the cost's own units, pass `tol = eps / |J|`, with `J` that cost. A cost mostly out of a
  plan's reach, as a target no plan comes near, stops further from its optimum in what a plan can
  change, and may want a smaller `tol`. `mpc_control`'s 40 inner steps now come within 0.001 % of
  the closed-loop cost of the loop run to convergence on a damped oscillator, on the known plant
  and with an MLP residual, where they were 1.9 % and 1.2 % above it. `nlp_solver_certificate`
  defaults to `pg_steps=50`, not 150, short of where its well-conditioned instance now stops on
  its own rule, 181 steps. `pessimistic_solve`, `pessimistic_control`, the barrier rounds inside
  `causal_plan` and `lbfgs_box_control` keep their units, and where a barrier binds `causal_plan`
  starts its rounds from the descent in the caller's units, as before (ADR 0059). Since 0.2.0.
- **Augmented synthetic control's ridge is a share of the donors' variance, 0.1 by default.**
  `augmented_synthetic_control`'s `ridge` was in the outcomes' squared units, 1.0 by default, so
  it outweighed donors logged in small units: at 1e-3 of the outcomes' units the effect read
  2.266, plain synthetic control's, where it reads 1.966 against a truth of 2.0, and at 1e3 of
  them 1.946. It is now a share of the donors' variance before treatment, pooled over the periods,
  so it shrinks the same in any units and from any origin; a ridge of `lam` in the outcomes'
  squared units is the share `lam` over that variance. No one share suits every panel. On 200
  panels of 30 donors and 25 periods before treatment, the effect's root mean squared error at a
  tenth is 0.0526 where the factors are white noise, 0.110 where they are random walks and 0.142
  with those indexed to their first period, at most 1.133 times the best fixed share's. The old
  default erred less on these panels, 0.0497, 0.107 and 0.113, by a coincidence of units: their
  noise is 0.1 in them. Every estimate whose pre-period the synthetic control leaves unbalanced
  moves; on the tests' panels, with the free intercept below, by up to 2.1 % of the largest
  effect.
- **`prescribe` reads the channel's error by period as well as by unit.** A shock every unit shares
  in a period, met by levers the units move together, makes the transitions of one period move
  together across units, and a sum within units leaves that out: on panels with such a shock the
  error read 0.29 to 0.58 of the estimate's spread, and a 5 % test of the channel rejected 28 % to
  58 % of the time. The error is now the largest of the groups' and the periods' sums together and
  of each alone: 0.82 to 1.03 of the spread on those panels, rejecting 6.0 % to 8.2 % from 20
  periods, and 0.96 to 1.09 where there is no such shock, against 0.94 to 1.05 by unit. Where the
  transitions all start in one period it sums within groups alone, and where they name one group it
  takes them as independent, as before. `DecisionCertificate.error_periods` counts the periods, and
  is None where the error is not two-way; the report says "within each of N periods, and within
  both, whichever reads largest (two-way CR1)", and `to_json` writes `error_periods`. The schema
  version stays 2: a key was added, and none changed its meaning. The quickstart's channel error
  reads 0.008159, against 0.007851 by region alone, and nothing else in its report moves. The
  pendulum demo's adjusted schedule is trusted for 9 steps, where it was 10: its steps alone read
  more than its episodes, whose scores partly offset one another, and the largest of three does not
  credit that (ADR 0061).
- **`omitted_confounder_bound` reads its confidence bounds against a `t` with `G - 1` degrees of
  freedom**: `G` the fit's clusters, two-way the smaller dimension's count, or its rows where it has
  none. A clustered spread is read from `G` sums, and against the normal's quantile a 5 % test of
  the channel rejected 9.75 % and 14.75 % of panels at 5 units (ADR 0053); against `t(4)`'s, 3.25 %
  and 5.75 %. The bounds widen by 30 % at 5 clusters, 11 % at 10 and 2.4 % at 40, and by 0.23 % at
  400 rows without clusters; `robustness_value_ci` moves with them (ADR 0062).
- **An identified fit keeps its channel moment's residual**, `CausalDynamicsFit.moment_residual`,
  with or without `influence=True`, since `persistence_check` reads it: `N` by `n` floats. A fit
  whose channel is not identified keeps none, as before.

### Deprecated

- **Dates off a uniform grid, read with no `frequency`, warn.** Months, quarters and years stamped
  as dates lie on no uniform grid, so their periods are read in the order logged, and a period no
  unit logged is not seen. `Panel.from_frame` now emits a `FutureWarning` that names `frequency`.
  From 0.16 such dates are refused unless a frequency is declared, `"observed"` among them.
  Numbers, and dates on a uniform grid, weekly ones among them, are read as before.

### Fixed

- **An LQR gain reads the same in any units of the actions.** `dlqr`, `continuous_lqr` and
  `koopman_lqr_gain` handed `B` and `R` to SciPy's Riccati solvers as given, and those read the two
  apart, so one problem in other units of a lever read another gain, with no error. With the
  levers in a billionth of their units, `dlqr`'s gain was off by 3e-5 of its size,
  `continuous_lqr`'s by 2e-5 and the Koopman gain by 4e-4; at 1e-12 both solvers refused the
  problem as having eigenvalues too close to the boundary. Each action is now rescaled by the
  power of two that brings its diagonal entry of `R` within a factor of 2 of 1, and the gain is
  mapped back. The rescaling is exact, so a problem in other units of the levers, or of the cost,
  reads the same gain to 2e-14, and in powers of two to the bit. A gain moves by rounding where an
  entry of `R`'s diagonal lies outside 1/2 to 2, and is unchanged elsewhere. Since 0.2.0.
- **The planners' bounds are read from HiGHS's duals and rounded outward, so none passes the best
  plan.** The bounds of `minimax_allocate`, `cvar_allocate`, `allocate_geos` and
  `budget_for_geos` were HiGHS's objective on their last cutting-plane program, which is not a
  bound. HiGHS leaves out of the program it solves every entry of at most 1e-9, and
  `minimax_allocate` and `cvar_allocate` wrote a slope as a return a currency unit over the
  largest return, which fell that low at a budget of 1e9. On two linear readings returning 2 and
  1 a unit on two channels, and 1 and 2, at a budget of 1e10, `minimax_allocate` returned the
  split all on the first channel with its worst regret, half the best return, as its bound, where
  the even split's is a quarter. On readings returning 2 and 1, and 1 and 1.5, `cvar_allocate` at
  the level 1 against all on the second channel returned that reference with a bound of 0, where
  all on the first gains a quarter of the budget. And where HiGHS solves the whole program, its
  objective is its basis's value worked in floating point: on a search over 400 readings it stood
  above that value's exact figure in 47 of 87 programs, by up to 1e-7 of the program's units, and
  above the program's least in 10. Each bound is now read from HiGHS's duals on the program as
  written (Neumaier and Shcherbina 2004), its free and one-sided columns within the box their
  planes imply. It is worked exactly, rounded down, and scaled into currency rounded outward, so it
  holds whatever the duals are, and an entry HiGHS left out only loosens it. `minimax_allocate` and
  `cvar_allocate` now write their programs in powers of two of the budget a period and of the
  largest return, which scale each number exactly, so a slope is about the return a period's budget
  brings over the largest, whatever the currency: at budgets of 1e9, 1e10, 1e12 and 1e15 the two
  above close on their first program, on the even split and on all on the first channel, their
  bounds exactly a quarter of the best return and a quarter of the budget. `cvar_allocate` also
  reads the bound from its duals rescaled reading by reading, whose masses HiGHS missed by up to
  3e-7 on the 400 readings. On the tests at a fixed seed no search's status moved, one search cut 25
  boxes for 23 to the same split, each worst regret or cvar that moved did so by at most 0.016 of
  its search's gap, and each program's bound stayed within 2.2e-11 of HiGHS's objective, relative to
  its size past 1 (ADR 0060). Since 0.10.0; `cvar_allocate`'s since 0.11.0.
- **A plan under linear rows could break them and report `converged`.** The projection onto the
  box and the rows ends in an active-set polish that moves one constraint a step, and it gave up
  after 16 steps. A trial far outside the box, as a first step from a guess far from its plan
  takes, needs about two steps for each action the projection moves across the box, so the
  projection ran out its sweeps over the rows and the line search took the point: on the oracle
  test's budget of 35.5 over 100 steps, with the lever in units 1e-3 times its own or the cost 1e6
  times, the plan spent 68 and reported `converged`. The polish now takes up to two steps for each
  action and one for each row, and never fewer than 16, and that plan spends 35.5 as the oracle
  does, in every one of those units. `pessimistic_solve` and `pessimistic_control` project through
  the same polish. Since 0.6.0.
- **A plan the rows and the box pin to one point could step off it.** The projection onto the box
  and the rows holds each to its tolerance, which pins a point where a row meets a side of the box
  at a narrow angle only to the tolerance over the angle's sine. The line search took a trial that
  came back that far off the point as a step wherever the fall it bought beat `tol`. With the cost
  1e5 times its own units or more, `prescribe` with `max_levers=1`, on a log that kept `u2 = 3 u1`,
  planned a lever 1.1e-12 of its unit off zero, 2.3e-10 with the cost 1e9 times, where the relation
  and the other lever's box hold it, and read the plan as `not_estimable`. A trial that moves the
  plan only across the sides and rows held at both its ends, to the projection's tolerance, now
  ends the line search with no step, and that plan is zero and `held_to_log` with the cost from
  1e-3 to 1e9 times its own and the levers from 1e-6 to 1e6. `pessimistic_solve` and
  `pessimistic_control` keep the old line search. Since 0.6.0.
- **The fit's ridge reads the same in any units.** `fit_causal_residual` added `ridge` as a
  constant to the Gram matrices of the channel's moment, the drift regression and the
  instrument's first stage, each built from the caller's raw columns, so a column logged in small
  units was outweighed by it and its coefficient set near zero, with no error. On the tests' log,
  with the actions in millionths of their units the channel read 0.0008 and -0.0004 where it reads
  0.805 and -0.398; with the state in millionths the drift's slope read -0.0020 where -0.475; with
  a driver in millionths its gain read 0.0013 where 1.198; and an instrument in millionths moved
  the channel by up to 0.36. `solve_channel_moment` on residuals in millionths read 0.0016 where
  0.80. Each ridge term is now scaled by its column's variance where the design has a bias, which
  goes free, and by its mean square where it has none, the moment's by the raw actions' columns
  (ADR 0057). The drift's ridge penalised its bias and scaled each slope's term by the state's
  size, so a state far from zero shrank the slopes: ten thousand spreads away by 0.036. The bias
  goes free now, and a design with one is solved on its centred columns, so the slopes there move
  by 4.5e-13, the rounding of the state's own values. Two floors were in the caller's units too: the
  nuisances took a column whose spread was under 1e-12 for a constant, so a confounder logged at
  1e-13 of its units was not adjusted for and the channel moved by 1.27; and where the moment has
  no data, a least squares on the raw drift design dropped the state's columns at 1e-12 of its
  units, moving the channel by 50. A column is constant now where its spread is at most 64 eps of
  its size, the rule every fix below shares, and beside a bias it takes a coefficient of exactly 0
  with no variance; that least squares reads each column in its own units. The fit reads the same
  from 1e-15 to 1e15 of each column's units, and in float32 to 2e-4 with the state, the actions
  and a confounder in millionths and in millions, 300 of their units from zero. There `rk4`'s
  fixed point, solved in the caller's units, pivoted on a drift row's rounding: the channel moved
  by 4.4e-4, and with the columns at their own origin its error read 30 times its own. Its Newton
  steps are now solved in each parameter's own units. Every fit moves at unit scale. On the tests'
  logs the coefficients move by at most 1.7e-5 of the largest, their standard errors by 1.3e-5 of
  the largest and a plan's `uncertainty_tube` by 2.7e-5, each on a panel of one unit, and a plan's
  actions by 4.8e-9; with the state's zero moved, by 6.3e-5, 6.3e-5, 6.3e-5 and 1.5e-6. Where the
  ridge outweighs what the log moved, it sets the fit, which moves with the ridge's scale: on a log
  whose actions differ from what the covariates determine by a dither of a millionth, that scale,
  the actions' mean square, is 0.88, and the channel and its error move by 14 %, the drift by 25 %
  and its error by 21 %. Since 0.3.0; the drivers' since 0.7.0, `rk4`'s since 0.5.0.
- **Double ML, the R-learner and the network effects read the same in any units of their
  columns.** Their nuisances put one ridge, 1.0 by default, on the Gram of the raw covariates'
  monomials, the intercept's column included, so a covariate logged in small units lost its
  adjustment, and a column far from zero left part of its level in the residuals. With the
  covariates in thousandths of their units, `estimate_effect_dml` and `dml_point_and_se` read
  -0.176 where they read 1.003, and in millionths -0.201, the unadjusted regression's; `DoubleML`
  read -0.201 where it reads 1.004; the R-learner 2.10 where it reads 0.996; and
  `estimate_network_effects` a direct effect of 0.479 and a spillover of 0.284 where they read
  1.001 and 0.603, with standard errors eight times as wide. A treatment 1e3 spreads from zero
  moved `DoubleML` to 0.107 and the direct effect to 0.674, and an outcome there widened
  `DoubleML`'s standard error 8.3 times; with an effect modifier about 1e3 the R-learner read the
  effect's slope in it as 0.13 where 0.80. The covariates are now standardised before the basis,
  a covariate whose spread is rounding reads 0, the intercept goes free and every other term's
  ridge is scaled by its column's variance; in the R-loss, which has no intercept, by its mean
  square. At unit scale the effects move by at most 3.5e-4 of themselves (the LaLonde double-ML
  estimate, 1.03066 to 1.03102 thousand dollars), the R-learner's by 7.7e-6, and the network
  effects by 2.5e-3, their cluster-robust errors by up to 13 % on a six-cluster panel, where the
  old ridge was 2 % to 14 % of the confounders' Gram diagonal. `panel_estimator_certificate`'s
  two-cluster ratio moves from 0.324 to 0.357 at 300 draws. Since 0.2.0.
- **Least squares reads each column in its own units, in float32 too.** `lstsq` with
  `rcond=None` cuts singular values below `eps * max(N, p)` of the largest, 2.4e-4 of it in float32
  at 2000 rows, so a column logged in units far from the others' fell under the cut. With the
  action in millionths, in float32, `estimate_control_effect` and `BackdoorOLS` read 0 where they
  read 1.0015, with a standard error ten times their own, and in millions 0.035;
  `sensitivity_analysis`'s robustness value read 7e-13 where 0.990, and its E-value 1.000001
  where 7.51; with the instrument in millionths `estimate_effect_iv` and `IV2SLS` read -0.0036
  where 1.020; the GNN's final stage read a direct effect of 0 where 0.482; and
  `local_projection_irf`, `delay_estimate` and `causal_pathway` read 0 in millionths and -0.069
  in millions, where 1.0024. Each column is now multiplied by the power of two nearest the
  reciprocal of its root mean square before the solve, and the coefficients and their errors by
  the same powers after, which moves no bit. The E-value took the action's spread from its raw
  squares, which in float32 read 0 at 1e-20 of its units, and the E-value 1 where 7.51, and
  overflowed at 1e20; it added 1e-12 in the outcome's units to the outcome's spread, so in
  billionths it read 6.666 where 6.673. `refute_effect` added 1e-9 in the outcome's units to each
  tolerance, so in billionths a refutation whose subset estimate was 36 % off passed. The spreads
  are now taken relative to each column's largest entry, and the floors are gone. At unit scale
  these results move by at most 1.4e-13 of themselves, the E-value by 1.0e-12. Since 0.2.0;
  `delay_estimate`'s since 0.4.0.
- **The g-formula, the Koopman fit, the zones' slopes and the implied Gamma read the same in any
  units.** Each added a ridge as a constant to the Gram of its raw columns, the intercept's
  included where it had one, so it outweighed a column logged in small units and shrank one far
  from zero. With the treatments in millionths of their units `sequential_g_formula` read 0.0001
  where it reads 3.305, and with the confounders there 3.427; `naive_pooled_effect` read 0.094 per
  original unit where 2.500; and a confounder a thousand spreads from zero, in millionths, moved
  the g-formula to 3.834. With the action in millionths `KoopmanModel`'s `B` read 0.00004 per
  original unit where 0.0497, and its LQR gain was 0.99 off. With the incentive in millionths,
  every zone of `calibrate_predictive`, `calibrate_naive_causal` and `calibrate_shared_state` read
  a response of zero; with the demand there the de-confounded responses were 0.69 and 0.38 off;
  and an incentive a thousand spreads from zero moved the first zone's response to 0.658 where
  0.823. With the strong covariate in millionths, `benchmark_gamma`'s implied Gamma read 1.0009
  where 10.12, and the weak covariate was reported the strongest. `ConfoundingRobustPenalty`
  smoothed its norm over 1e-6 in the actions' units, so with the actions in millionths, and the
  radius scaled to match, it read 2.031 where 1.065. Each ridge is now scaled by its column's
  variance beside a free intercept, and by its mean square in the Koopman fit, which has none;
  the slopes are solved about the columns' means; a column whose spread is rounding is zeroed, so
  its coefficient is exactly 0; and the penalty's smoothing length is a millionth of the actions'
  root mean square. At unit scale the g-formula's effect moves by at most 1.0e-5 of itself, a
  zone's response by 4.9e-5 of the largest and its standard error by 7.5e-5, the Koopman fit by
  2.3e-9 and an implied Gamma by 7.5e-9; `ConfoundingRobustTask`'s robust regret, solved under
  the smoothed penalty, moves by up to 3 %, from 3.82 to 3.94 on its default task. Since 0.2.0;
  `benchmark_gamma`'s since 0.5.0.
- **The logged policy, the support, augmented synthetic control, the plan's curvature and the
  DLM's prior read the same in any units.** `fit_behavior_policy` added 1e-8 in the actions'
  units to their fitted spread, which at 1e-6 of those units read 0.5183 where 0.5083, moving an
  IPS value from -0.2518 to -0.2499, and at 1e-9 of them 21 times its size. Its least squares, in
  float32, cut a state logged at 1e-6 of the other columns' units to a weight of 0, and an IPS
  value of a target restated in those units read -1.487 where -0.252; a state 1e3 spreads from
  zero was lost the same way. `SupportModel` added `1e-3 * I` in the caller's units to the
  covariance, so a point 4 standard deviations off along a coordinate logged at 1e-3 of its units
  scored 0.016 where it scores 16.0, and a plan off the logged support read as on it.
  `augmented_synthetic_control`'s outcome model had no intercept, so every outcome raised by 10
  moved its estimate from 1.966 to 1.988. `CausalPlan.decision_weight`'s curvature test floored
  the smallest eigenvalue at `1e3 eps` of at least 1 in the cost's units, so with the cost at
  1e-12 of its units a strict minimum was refused; and `Prior` read a covariance's asymmetry
  against 1e-12 itself where its largest entry was below 1, so at 1e-12 of its units an
  asymmetric covariance passed. The policy's states are now centred twice and solved in their own
  units, and its spread floored at 1e-8 of the actions' own; the support counts each deviation in
  its coordinate's spread about the log's mean and refuses a coordinate the log moved by rounding
  alone; the outcome model has a free intercept; and both tolerances are relative. At unit scale
  the support's precision moves by up to 44 % on a log whose spread, 0.05, made the old ridge
  40 % of its variance, and by 9.3 % on one whose actions' spread, 0.1, made it 10 %; elsewhere
  by at most 1.2 %. A plan the support penalises moves by up to 10 % of its largest action. The
  logged policy moves by at most 5.6e-6 and `off_policy_value`'s outputs by 1.3e-7. Since 0.2.0;
  the curvature test's since 0.8.0, `Prior`'s since 0.9.0.
- **`gcm_test` and `lalonde_ate` tell a column that never moved by its rounding.** `gcm_test`
  dropped a conditioning column from its basis only where its spread was exactly 0, so a column
  logged at one value, such as 0.1, kept its mean's rounding, which, divided by its own spread,
  entered the basis at unit size: at degree 2 the regression counted 6 terms where it has 3, and
  a log of 10 or 11 rows was refused as too short for them. `lalonde_ate` divided each covariate
  by its spread plus 1e-9 in the covariate's units, so earnings with a spread of 5,000 dollars,
  logged in units of 1e13 dollars, reached the estimator at a third of their spread, and a
  covariate at one level at 3.5e-6 in every row rather than 0. Both now take a column whose spread
  is at most 64 eps of its size for a constant and standardise the rest in their own units. At
  unit scale `lalonde_ate` moves by at most 6e-14 of itself and `gcm_test`'s statistic by 2.4e-12,
  and its p-values by the sign draws whose signs all agree, which reproduce the statistic up to
  its rounding: one draw of 500 with 12 clusters, three of 2000 with 11. Since 0.9.0 for
  `gcm_test`, 0.2.0 for `lalonde_ate`.
- **The logger check no longer warns of a lever the log never moved.** `gcm_test` tested a column
  that held one value: its residual was the regression's rounding of that value, nearly equal to
  its own lag's, so the two read a correlation of -0.97, every period's sum took one sign, and the
  statistic sat at its ceiling, the root of the periods' count. On a log whose policy held one
  lever and drew the other at random, `prescribe`'s report said the levers read more than the
  record says, at p = 0.002, naming the held lever against its own lag. A tested column whose
  spread is at most 64 eps of its size now has nothing to test: its pairs read nan and stay out of
  the maximum, and that log's check passes at p = 0.521. `partial_corr_test` read two columns held
  at 3e9 as correlated 0.997 at p 0, and at 0.5 as 4e-16 at p 1, by an absolute floor in its
  denominator; a column held at one value now reads 0 at p 1. Since 0.9.0 for `gcm_test`, 0.2.0
  for `partial_corr_test`.
- **`prescribe` gives no schedule, rather than raising `TypeError`, where the log moved no
  lever.** Where every lever was held at one level or set from the state alone, no combination
  of the others was left for the plan to keep, and the search for one indexed the levers with an
  empty float array. It now gives no schedule, as where the log moves no lever apart from what
  the state and the covariates predict: "no schedule: the log never moves a lever". Since
  0.14.0.
- **`prescribe` warns about single precision where the run is in it, not where the panel was built
  in it.** The `precision` warning read the panel's `x64`, set when the panel was built, which
  moves no number of the fit: the panel holds NumPy's columns, and the fit reads them in the run's
  precision. A panel built in float64 and planned on in float32 fitted on float32 transitions with
  no warning, and a panel built in float32 and planned on in float64 was warned about. The warning
  now reads the run's flag, the one `Prescription.run.x64` records. Since 0.5.0.
- **`gcm_test` on one cluster reads every pair as undetectable, and `prescribe` no longer passes a
  logger check it could not run.** One cluster's sum flips only to itself, so no dependence
  rejects, and the least correlation the test detects is infinite. The spread of that one sum about
  its own mean is nothing, and infinity times nothing read nan, with a `RuntimeWarning`; every
  pair's `detectable` is now `inf`. On a panel whose testable rows all fall in one period, the
  report said `passed (p = 1 over 1 periods); a pass can miss any dependence`; it now says there
  is nothing to test, as it does where the state determines every column. Since 0.9.0.
- **A missing date is refused, as a nan is.** `Panel.from_frame` took a `NaT` in the time column,
  and the panel's periods then failed to sort, a `TypeError` that compared a date or a number with
  `None`. It now raises `PanelError` naming the column, the unit and the time, as for a nan, in any
  column of dates or durations. Since 0.5.0.
- **A given start that is not one finite value per state is refused, and an integer one is read
  as floats.** `prescribe` passed `x0` to the plan unchecked. A start of the wrong length or shape
  failed inside jax with a `TypeError` or a `ValueError`. A nan or an infinite one planned no
  move, its tube read certified and its `gamma*` nan; since 0.14.2 it was refused as a drift or a
  channel that is not a number. An integer one, such as `x0=[0, 0]`, failed inside the fit's
  linearisation, which differentiates only floats. The first two now raise a `DecisionError` that
  names the shape or the values, and an integer start plans as its floats do. Since 0.5.0.

## [0.14.4] — 2026-10-07

### Fixed

- **A lever that follows the log's rule is priced at the level it takes.** `prescribe` has a lever
  the log set from the state alone follow that rule in the plan's field, but priced it at its
  column of the plan, which nothing else reads and which sits at the lever's mean logged level.
  The reported `task_cost` was not the cost of the schedule the plan runs, and the other levers
  did not answer the lever's price: on a log whose `u1` was set to `-0.3 y`, at a unit cost of
  1000 the plan reported 1.255 for a schedule that costs 115.46, where a plan that brings `y` down
  with the free lever costs 114.15. `CausalPlan.decision_weight` moved the channel by the same
  column, and weighed an error in that lever's channel 84 times too light, its cross term with the
  other lever's of the wrong sign. The field, the cost and the decision weight now read one action.
  Plans with a ruled lever move: at a unit cost of 0.01 the same log's plan reports 0.040345 where
  it reported 0.039144, with the lever held over each step as the next entry says. Plans without
  one are unchanged. Since 0.14.0.
- **A lever that follows the log's rule is held over each step, as the log held it.** The log set
  such a lever at the start of a period and held it over the period, and the fit reads a step so,
  but the plan's field read the rule at every point RK4 reads inside a step, so the lever's level
  moved with the state within the step. The predicted path was not the path of the schedule the
  plan reports, each level held over its step: on a log whose `u1` was set to `0.1 y^2`, the plan
  predicted `y = 0.86552` after three steps where its schedule runs to 0.86652, and, with the price
  read as the entry above says, a task cost of 0.014422 for a schedule that costs 0.014204. A step
  now sets the lever at the state it starts from and holds it, and the plan's path and cost are its
  schedule's: to the bit in double precision, to rounding in single. The estimability test reads
  such a step at the state it starts from and the level it holds: with `u1`'s box ending at a level
  the rule crosses inside the second step, `first_loaded_step` reads 2 where it read 1, since the
  second step starts inside the box and holds the log's own level. Plans with a ruled lever move;
  plans without one are unchanged. Since 0.14.0.
- **An action its box fixes is not counted as a bound met with no pull.**
  `CausalPlan.decision_weight` counts in `weakly_active` the bounds the plan meets with a zero
  multiplier, where the regret is piecewise quadratic. It counted an action whose box has zero
  width wherever nothing pulled it, though no change of the channel moves such an action off its
  box, so the regret has no other branch there. A plan `prescribe` makes with a lever on the log's
  rule, whose column the plan fixes and nothing reads, counted that column at each step: 3 on a
  3-step plan that meets no bound with a zero multiplier. Since 0.8.0.
- **An instrument identifies the channel only where its moment has rank.** `fit_causal_residual`
  read a fit identified whenever an instrument was named, and nothing checked that the instrument
  moved the actions; where it did not, the moment's ridge and its noise set the channel. On a log
  of 200 rows an instrument of zeros read a channel of exactly 0.0 with an error of 0.0, where the
  log's own is 0.8. On the confounded reference plant, 2000 rows, it read `[0.81, -0.06]` with an
  error of 6.0, where the truth is `[1.0, 0.5]`; a column of noise less its projection on the
  state and the action read an error of 321; and two instruments that move one of two levers read
  the other at -1.51, where it is -0.4. The fit now reads how far the instrument moves each
  direction of the channel the log moves: the canonical correlations between the first stage's
  push on the actions and the actions, each less what the covariates' features predict, without
  the ridge, the same in any units. Where one is zero, at most 64 eps, or the log moves no
  direction, the fit reads as one with no adjustment and no instrument: `identified=False`,
  `method="observational"`, the observational channel kept to compare, and no error, beside
  `adjust_for` as well. `CausalDynamicsFit` gains `instrument_relevance` and `instrument_rank`,
  both experimental. A relevant instrument fits as before, bit for bit. A weak one keeps its rank,
  and its relevance grades it: columns of noise drawn apart from the action read 0.002 to 0.035
  where the plant's instrument reads 0.39 to 0.48. At `nuisance_degree=0` the first stage is a
  constant, which no instrument enters, so no instrument has rank there (ADR 0067). Since 0.3.0.
- **Two-stage least squares refuses an instrument that does not move the action beyond the
  state.** `estimate_effect_iv`, and `IV2SLS` through it, checked no relevance. Where the
  instrument moved the action nowhere beyond what the state and a constant explain, the second
  stage's design was collinear, and least squares returned its minimum-norm coefficient. On 40,000
  rows of `ConfoundedLinearSystem(gamma=1.0)`, where the truth is 1.0, an instrument of zeros, a
  constant one and noise less its projection on the state and the action each read -0.0032; the
  state's affine copy, where the action moves with the state, read 0.63, though it correlates with
  the action at 0.39, and 2.61 with the log in single precision and 0.15 with the state alone in
  it; and a log whose state sets the action read 0.88. Each now raises `ValueError`. The check
  reads the product of the instrument and the action, each beyond the state, against what 64 eps
  of each one's own size could make of it, the same in any units and at any level, at the
  coarsest precision the columns come in. An instrument that moves the action estimates as
  before, bit for bit, and `IV2SLS` reports its relevance, the partial correlation of the
  treatment and the instrument given the state, as `diagnostics["instrument_relevance"]`,
  experimental: a column of noise drawn apart from the action keeps the rank and reads 0.263, its
  relevance 0.0087 where the log's own instrument's is 0.53. The check reads the data, so
  `estimate_effect_iv` no longer traces under `jax.jit`. `solve_channel_moment`, which solves the
  moment for the caller's own instrument, still checks no rank, and its docstring now says so
  (ADR 0071). Since 0.2.0.
- **A panel refuses an object value that can change in place, so that its data cannot change
  under its hash.** `Panel.from_frame` copied an object column, but the copy held the caller's
  objects: a write to a dict the caller still held, or to one read back through
  `panel[name][row]`, changed the panel, and `data_sha256` no longer named its data. An object
  column now holds values of `str`, `bytes`, `bool`, `int`, `float`, `complex`, `Decimal`,
  `Fraction`, `UUID`, `date`, `time`, `datetime` or `timedelta`, of a subclass of one (a pandas
  `Timestamp` is a `datetime`), or NumPy's scalars of these, each hashed as before. Any other
  value is refused with `PanelError` naming the column, the value, the unit and the time: a dict,
  a list, a set, a bytearray, an array, an object of the caller's own class, a tuple, a pandas
  `Period`, and `None` or pandas' `NA` in every row. A list as a unit, which failed the index
  check with `TypeError`, is refused the same way. Migration: convert such a column first, a
  `Period` with `.dt.to_timestamp()` (ADR 0068). Since 0.5.0.
- **A nan or an infinity in an object or a complex column is refused, as in a float column.**
  `Panel.from_frame` checked only the columns of a floating dtype, so an object column of floats
  passed nan and the infinities on to its readers: `Panel.wide` returned them, and `prescribe` read
  them among its states, where its logger check failed with a `ValueError` that named no row. A
  `Decimal`'s nan, signalling nan and infinities, NumPy's `float32` and `complex64` among objects,
  and a complex column passed the same way. Each now raises `PanelError` naming the column, the
  unit and the time, as a float column's nan does, and before the index check, where a `Decimal`'s
  signalling nan as a unit or a period failed with `TypeError`. Since 0.5.0.
- **A panel's column is read as numbers only where it holds real numbers.** `Panel.wide`,
  `prescribe` and `Prescription.evaluate` read each column they take as numbers with NumPy's cast
  to float64, which reads far more than numbers: the text `"1.5"` as 1.5 and `"nan"` as nan,
  pandas 3's `str` dtype and polars' text among it; a date as its count of days since 1970 and
  NaT as -9.2e18; a duration as its count of seconds; a complex number as its real part, with a
  warning at most. `prescribe` made a plan from a lever logged as text, the plan the numbers it
  spells give, and from one logged as dates, read as days since 1970. A finite `Decimal` of
  `1E+400` and a `longdouble` of 1e400 read as infinities, and an `int` or a `Fraction` of 400
  digits raised a bare `OverflowError`. A panel still holds such a column, as it holds a label;
  reading one as numbers now raises `PanelError` naming the column, the value, its unit and its
  time. A column is read as numbers where its dtype is boolean, integer or floating, or its values
  are `bool`, `int`, `float`, `Decimal` or `Fraction`, NumPy's among them, each finite in float64
  where it is finite in its own type; such columns read as before, bit for bit, pandas' nullable
  numbers with no value missing among them. Migration: convert such a column to numbers first,
  text with `pd.to_numeric` or polars' `.cast(pl.Float64)` (ADR 0072). Since 0.5.0.
- **The g-methods read only the columns they name, each only where it holds real numbers.**
  `sequential_g_formula` and `naive_pooled_effect` cast every column of the frame to float64: a
  treatment of text read as the numbers it spells, of dates as their count of days, a `Decimal` of
  `1E+400` as an infinity that made the effect nan, and a label column of text that no argument
  named failed the call with `could not convert string to float`. A column they read is now
  refused as a panel's is, with `ValueError` naming the column, the value and the row, and a
  column they do not name is not read. Numbers read as before, bit for bit, and a nan, a nullable
  column's missing value among them, still makes the effect nan. Since 0.3.0.
- **A masked array's masked cell is refused, not read as what lies under the mask.**
  `as_columns` passed a NumPy masked array on, or converted it with `np.asarray`, and either way
  the mask was dropped: a panel held the values under it, `sequential_g_formula` read a treatment
  masked over 999 as 999, and the estimators failed in JAX with a message that named no column. A
  masked cell is a missing value, which no reader of named columns takes, so `as_columns` now
  refuses it with `ValueError` naming the column, the row and how many cells are masked; a masked
  array that masks no cell is read as its data. Since 0.3.0.
- **Richards' curve is 0 at zero spend in a vector of spends too, and keeps its digits near it.**
  `Richards` took its value at zero spend off the curve and divided by one less that value, so near
  zero spend the subtraction cancelled: at a steepness of 1.5 and an asymmetry of 4, the curve at
  1e-12 of its scale erred by 1.1e-4 of itself. Where that floor nears 1, at a gentle steepness and
  a large asymmetry, the division carried the floor's rounding up by 1 / (1 - floor) as well: at a
  steepness of 0.001 and an asymmetry of 177, whose floor is 0.971, a vector of spends read 3.8e-15
  at zero spend, where one spend alone read 0, and the curve at 1e-12 of its scale read 20 times its
  value; at a steepness of 1e-6 and an asymmetry of 1e6, whose floor is 1 - 1.4e-5, it read 0 up to
  1e-6 of its scale and erred by 8e-4 of itself at 1e-3. The rise from zero spend is now written so
  that it is exactly 0 there and does not cancel near it: within 7e-16 of Maxima's values from 1e-12
  of the scale to 8 times it, at six pairs of the parameters, in a vector and alone. Away from zero
  spend the curve moves by up to 3e-13 of itself, each of the six largest moves toward Maxima's
  value. Since 0.10.0.

## [0.14.3] — 2026-10-07

### Fixed

- **A column named in two roles is refused, rather than read in both.** The estimators read the
  state, the action and the next state as `x`, `u` and `x_next`, and every other column by the
  caller's name, from one mapping, and nothing checked that a name stood for one role.
  `estimate_control_effect` with the action among its covariates read 0.5005 where the truth is
  1.0, the action's coefficient split between its two copies, and with the outcome among them 0;
  `sensitivity_analysis` did the same, and with a covariate named twice, or the state again, its
  design was singular: the standard error and the robustness value read nan, and the interval's
  E-value 1. `estimate_effect_iv` with the action as its instrument returned the confounded
  least-squares value. `fit_causal_residual` adjusted for the action returned the confounded
  channel, -0.209 where the truth is 1.0; a driver named twice was fitted as two, its gain split
  between them (0.599 each, where one read 1.198); and an instrument among the drivers was
  partialled out with them. `local_projection_irf`, `structured_irf` and `delay_estimate` with the
  treatment among the covariates read half the response. The adapters in `chc.estimators` took
  the treatment or the outcome among the covariates, or the treatment as the outcome: with the
  treatment among them `BackdoorOLS` read 0.4999 with a nan standard error, `DoubleML` 4.04 and
  `RLearner` 0.0005, where the truth is 1.0, and a covariate named twice left `BackdoorOLS`'s
  standard error about 190 times too small. `IV2SLS` read `x` as the state whatever the treatment's
  name. `sequential_g_formula` with a treatment among the confounders of its own step or an
  earlier one held it at its logged value where it set it: 2.40 and 2.00 where the truth is 3.3.
  `naive_pooled_effect` split a treatment's coefficient with its copy. `estimate_network_effects`
  with the treatment as the exposure read nan for both effects, and a covariate named `cid` was
  the cluster as well; `estimate_network_effects_gnn` took the treatment or the exposure among
  its features. `lalonde_ate` let a covariate named `treat` or `re78` replace the treatment or the
  outcome. Each now raises `ValueError` naming the column and both roles. The overlaps that are
  meant are kept: the IRF's outcome among its own controls, which is its default, and
  `causal_pathway`'s self-edge; the state among the double-ML covariates; a driver that is also a
  covariate; an earlier treatment among a later step's confounders. `refute_effect` adds its
  random common cause under a name the data does not hold, where it replaced a column named
  `_rcc`. Since 0.2.0; the drivers' since 0.7.0, `delay_estimate`'s since 0.4.0.
- **`prescribe` refuses a column it would read in two roles.** It wrote the covariates and the
  drivers into the mapping that holds the levers, the states and the states a period on as `u`, `x`
  and `x_next`, and the start as `x0`. A confounder named `u` replaced the levers' column: the
  channel read 2.28 where its other names read 0.84, and the decision was refused as a lever the log
  never moved; named `x`, `x_next` or `x0` it failed inside the fit. A driver named `x`, `u` or
  `x_next` was read as the states, the levers or the outcome. A lever named twice was planned as two
  levers on one column, each with its own action and cost; as the target or under a constraint, the
  decision failed inside the fit; and an asserted adjustment set that named a lever was refused as a
  lever the log never moved. Each is now a `DecisionError` that names the column. The start is read
  from the panel apart from the fit's columns, so a covariate named `x0` plans as under any other
  name, bit for bit. Since 0.5.0; the drivers' since 0.7.0.
- **Two labels with one name, and one column as a panel's unit and time, are refused.**
  `as_columns` reads a label as text, so `0` and `"0"`, or a label a pandas frame repeats, named
  one column, and the second replaced the first. `Panel.from_frame` with one column as the unit and
  the time made each row a unit with one period of its own, or failed as a duplicated
  `(unit, time)` pair. Both now raise. Since 0.3.0 and 0.5.0.

## [0.14.2] — 2026-10-07

### Fixed

- **A lever, a target or a constraint that is not a number is refused, and so is a nan among the
  barrier's inputs.** `Lever` compared `lo > hi`, which a nan passes, and the box reached the solve,
  which clipped every action to nan. `Lever.unit_cost`, `Target.value` and `Target.weight` were
  never checked: a nan made the task cost nan, the solve stopped where it started, and the plan
  that never moved read certified, its `gamma*` at every level. `Constraint` compared its bounds
  only when both were given, so a lone nan bound went unchecked. Each now raises `DecisionError`;
  an infinite bound is still a free side. The solvers' box check refuses a nan bound as it refuses
  an empty box. `certify_safety` refused an actuation budget `<= 0` but not a nan one;
  `identification_radius_threshold` passed a nan `u_max`, `drift`, `channel` or `alpha_h` and
  returned nan, which there means that no radius can save the step; and `barrier_gamma_star` read
  a nan `grad_norm` as nan and an infinite one as exact identification. Each now refuses them.
  Since 0.2.0 for the barrier, 0.5.0 for `prescribe`'s inputs.
- **A reachable tube or a barrier gap that is not a number is refused, rather than read `ok`.**
  `backward_reachable_tube` checked only its CFL number, which a nan passes: a nan `radius`,
  `u_max`, `horizon` or grid bound, or a drift, barrier or `b_matrix` that is not finite on the
  grid, solved a tube of nan, and an infinite `u_max` failed with an `OverflowError`.
  `barrier_reachability_gap` read that tube as no reachable point, and its condition, failing at
  every point, as an invalid certificate: with a nan or an infinite radius it returned `ok=True`.
  A nan `alpha` did the same, and an infinite `tolerance` read `ok` whatever the tube. Each is now
  refused with `ValueError`: `u_max` and `radius` must be nonnegative and finite, `horizon`
  positive and finite, each axis's bounds finite and increasing, the gains finite, and `tolerance`
  a fraction in `[0, 1]`; `higher_order_barrier_gap` likewise. Since 0.2.0; the higher-order
  gap's since 0.4.0.
- **A minimax action, a van Trees floor or a ratio moment whose input is not a number is refused.**
  `minimax_action` compared `b_hi < b_lo`, which a nan passes, and took the worse of its two
  branches with `max`, which drops a nan: with a nan `b_hi` it answered for the interval
  `[b_lo, b_lo]`, a finite action that is wrong, and `minimax_lq_policy` returned those gains
  beside a nan certainty-equivalence arm. A nan `target`, `effort` or `curvature` gave a nan
  action, and the regret criterion failed inside `brentq`. The interval's ends and `target` must
  now be finite, `effort` positive and finite, and `curvature` nonnegative and finite; an infinite
  end, which the cost criterion answered with `u = 0` only because `max` dropped the nan of
  `inf * 0`, is refused too. `minimax_lq_policy` checks `state_gain`, `state_cost` and
  `terminal_cost` likewise. `multivariate_van_trees_certificate` returned some fields nan beside
  others that looked normal for a nan or an infinite `prior_width` or `sigma`, or a negative `rr`,
  and raised `LinAlgError` for a nan `information_loss` or `rr`: `prior_width`, `sigma` and `rr`
  must now be positive and finite, and `information_loss` at least 1 and finite.
  `multivariate_action_floor` returned a nan floor for a nan in any input, since `eigh` returns
  finite eigenvalues for a nan matrix and the definiteness check passed; `exact_ratio_moment` and
  `exact_matrix_ratio_moment` returned nan for a nan numerator and raised `LinAlgError` for a nan
  denominator or covariance. Each now raises `ValueError` naming the input.
  `matrix_ratio_certificate` convicted every grid at a nan `tolerance` and none at an infinite one;
  it must now be positive and finite. Since 0.4.0 for the ratio moments, 0.5.0 for the minimax
  controller and the ratio certificate, 0.6.0 for the multivariate floor.
- **A delay, a transport problem, a clock or a convexity floor that is not a number is refused.**
  `DelayedDynamics`, `optimal_delay_gain`, `delay_ball` and `delay_ball_certificate` compared
  `tau <= 0`, which a nan passes: the rollouts and gains came out nan, and an infinite delay froze
  the delay line. `delay_margin` compared `gain <= abs(pole)`, and returned nan for a nan gain or
  pole and `0.0` for an infinite gain. `delay_design_loss` handed a nan ratio to `brentq`, and
  `robust_delay_design` took an infinite end: on `[inf, inf]` it designed `K = 0` for an interval
  it called stabilised, and on `[1, inf]` it failed inside `brentq`. A delay must now be positive
  and finite, a gain finite and above `|pole|`, and an interval's ends finite. `sinkhorn` checked
  neither `eps` nor its inputs: at `eps = -0.5` it returned the coupling that maximises the cost,
  its marginals met to 3e-16, a nan or infinite `eps`, cost or mass returned a plan of nan, and a
  nan `tol` warned on every call. `eps` and `tol` must now be positive and finite, the cost and
  the masses finite, and the masses nonnegative. `shadow_price_effect` and `shadow_price_interval`
  let infinite masses through, since `inf - inf` is nan and passed the test of equal totals, and
  `shadow_price_effect` handed a nan `eps` to LAPACK, which failed with `LinAlgError`; both are now
  refused. `RecedingHorizon.step` read a JAX nan `t` as step 0 of the budget's period, failed
  inside `round` on a Python nan, and planned an unbudgeted window from either; a `t` that is not
  finite is refused. `PortHamiltonianResidual(energy="icnn")` and `convex_energy_certificate`
  compared `convexity <= 0`, so a nan floor built an energy whose invariant radius is nan; the
  floor must now be positive and finite. Since 0.2.0 for `sinkhorn`, 0.4.0 for the delay
  functions, 0.6.0 for the convexity floor, 0.7.0 for the clock and 0.8.0 for the shadow prices.
- **A filter update past the float range is refused, and five other places that returned a nan
  or a wrong value are fixed.** `forward_filter` and `forward_filter_geos` checked each step's
  one-step scale but not the update after it. With a learned scale, an observation of 1e160 made
  the scale and the covariance infinite: the next step refused it one step late, and at the last
  step nothing did, so `forecast`'s scales came out nan. With a known scale, an error past the
  float range moved only the mean, which no check reads, and every later step filtered from it. An
  update that is not finite now raises `FloatingPointError` at its own step.
  `gohberg_semencul_generators` passed a nan entry through its degeneracy check and returned nan
  generators; it now refuses one. `twoway_fixed_effects_att` and `de_chaisemartin` did not read
  the panel through the check `callaway_santanna` uses, so one nan outcome made the effect nan;
  they now refuse it, and a panel whose shapes do not match. `Totals` kept the caller's arrays,
  so a nan written into them after the check reached the plan; it now holds read-only copies.
  `robust_barrier_margin` with an infinite `u_max` read `0 * inf` where the clip binds, and
  returned nan; the margin there is now the drift, whatever the authority. `msm_worst_case_mean`
  read a `Gamma` below 1, whose weight box `[1/Gamma, Gamma]` is empty, as the sample mean, and
  `confounding_robust_radius` as the nominal radius; both now refuse it, as
  `confounding_robust_inflation` does. Since 0.2.0; the filter's since 0.9.0, the geo filter's
  and `Totals`' since 0.10.0.
- **A rollout bound refuses an input that is not a number, and reads `inf` past the float
  range.** `lipschitz_rollout_bound`, `contractive_rollout_bound` and `closed_loop_rollout_bound`
  checked none of their inputs. A nan read a nan radius; a negative budget, step or horizon a
  negative one, which certifies every step; a negative rate read as 0 in the Gronwall bound and
  as its square in the contractive one; a fractional horizon a radius between two; and a
  negative control or policy constant lowered the closed loop's rate below the state's own. They
  now refuse them, as `time_varying_rollout_bound` does, and so an infinite contraction rate.
  `(1 + L dt)**H` and `L**2` took Python's float power, which raises `OverflowError` past the
  float range: at `L dt = 0.1` a horizon of 10 000 steps raised, and so did a contractive bound
  at `L = 1e155`. The bound there is now `inf`. Every input that did not raise reads as before,
  bit for bit, over 386 000 inputs. Since 0.2.0.
- **A plan whose task cost leaves the float range is not weighed.**
  `CausalPlan.decision_weight` read the cost's derivatives at the plan into `eigvalsh` unchecked.
  Where the model's rollout overflows, as at `a = 60` over 30 steps of a scalar plant, LAPACK
  failed with `LinAlgError: Eigenvalues did not converge`, and numpy reads a nan matrix's
  eigenvalues as finite. Derivatives that are not finite are now refused with a `ValueError`
  that says so, in `misspecification_cost` too, which weighs through it. Since 0.8.0.

## [0.14.1] — 2026-10-06

### Fixed

- **A sensitivity level or a CVaR gap that is not a finite number is refused.**
  `confounding_robust_inflation` refused a `Gamma` below 1 but passed a nan, and read an infinite
  one as `inf/inf`: either way the half-width was nan. `prescribe(gamma=inf)` then certified no
  barrier step where `gamma*` read `inf`, a plan that keeps its barrier at every level, and under
  `hold_constraints` the solve ran out its 10 000 steps against a nan barrier.
  `msm_worst_case_mean` read a nan `Gamma` as a nan tail length and divided by an empty tail at an
  infinite one. `certify_safety` and `barrier_gamma_star` passed a nan `cvar_gap`, and
  `BarrierConstraint` an infinite `gamma` or `cvar_gap`. Each now refuses them, and
  `negative_control_gamma` an infinite `gamma_max`. `prescribe` refuses a `gamma` below 1 or not
  finite with `DecisionError` before it fits; it read one only where a constraint was given. A
  finite `Gamma` reads as before, and a plan that keeps its barrier at every level still reads
  `gamma* = inf`. Since 0.2.0.
- **`Prescription.to_json()` writes strict JSON: a number that is not finite is `null`, and
  `schema_version` is 2.** It promised plain JSON-safe values, but carried `gamma_star` as `inf`
  where every level keeps the barrier, as a constraint the plan keeps with room to spare does, and
  as nan where some step's barrier no action keeps; and a refused regret bound, the certificate's
  or a selection step's, as `inf`. `json.dumps` wrote them as `Infinity` and `NaN`, which JSON
  does not have, and `json.dumps(..., allow_nan=False)` raised: on `prescribe` with
  `Constraint("wait", hi=0.5)` over a log whose wait stays near 0, the whole record did. Such a
  number is now `null`, and the status beside it says which it was: `regret_status` `refused`; the
  new `gamma_star_status`, `finite`, `every_level` or `no_level`
  (`DecisionCertificate.gamma_star_status`); and each selection step's new `regret_status`
  (`SelectionStep.regret_status`), which the step's log record carries too. The Python objects
  keep `inf` and nan. Migration: a reader that took `Infinity` or `NaN` from Python's parser reads
  `null` and the status beside it (ADR 0055). Since 0.5.0; the regret bounds' since 0.6.0.
- **A panel's hash names its data, and the data cannot change under it.** `Panel.from_frame`
  hashed an object column by its bytes, which are pointers: two panels of the same strings, as a
  unit column read from pandas holds, hashed apart, and no other run could rebuild the hash. It
  also held views of the caller's arrays, so a write to one changed the panel under its recorded
  hash. An object column is now hashed by its values, each value's type and text with its length.
  One whose values are not of one type, a missing value among strings say, is refused with
  `PanelError` naming the unit and the time, as a nan in a float column is; so is one whose
  values' text is their address in memory. The panel holds a read-only copy of each column, in a
  mapping that takes no new column, and it still pickles. A panel with no object column hashes as
  before; one with an object column hashes otherwise, under `schema_version` 2 (ADR 0056). Since
  0.5.0.
- **An RK4 error tube whose step weight overflows reads `inf`, rather than raising.**
  `time_varying_rollout_bound` and `certified_horizon` took RK4's weight on a step's field error,
  `phi(L dt)`, with Python's float power, which raises `OverflowError` past the float range. Past
  `L dt = 5.6e102` both raised: `certified_horizon([1e103], [0.1], 1.0, inf)` did, where a radius
  that overflows to `inf` is within no tolerance, as its docstring states, and the answer is 0
  steps. The weight now takes numpy's scalar power, the same `pow`, which reads `inf` there; below
  the overflow every weight is as before, bit for bit, over 2 million rates. Since 0.13.0.

## [0.14.0] — 2026-10-06

### Changed

- **The channel's standard error sums within clusters, and `prescribe` clusters by unit.**
  `fit_causal_residual(clusters=...)` takes each transition's cluster. The channel's covariance
  then sums each cluster's scores over its transitions and states before squaring them, with CR1's
  factor `G / (G - 1) (N - 1) / (N - k)`, under both integrators; `omitted_confounder_bound` and
  `misspecification_cost` sum the fit's influence the same way (`CausalDynamicsFit.clusters`), and
  `misspecification_cost` refuses two fits whose clusters differ. The estimate does not move.
  `prescribe` passes the panel's declared cluster, or its unit where it declares none: a unit's
  transitions share whatever persistent noise the model leaves out. A panel whose transitions fall
  in one group keeps the row-by-row error. `DecisionCertificate.error_clustered_by` and
  `error_clusters` name the grouping, and the report and `to_json()` carry them. Until now
  `Panel.cluster`, declared for cluster-robust inference since 0.5.0, was read by nothing, and a log
  of 100 transitions each repeated 16 times read a quarter of its error; clustered by the row each
  copy repeats, it reads the log's own. On panels of 5 to 80 units whose noise persists within
  each unit, a 5 % test of a zero channel rejected 12.5 % to 35.5 % of the time row by row and
  3.75 % to 14.75 % clustered by unit: still above 5 % with few units, and up to 40 where half
  the noise is the unit's own. `prescribe`'s channel error, the tube's budget and the certified
  horizon move on every panel of more than one unit (ADR 0053).
- **A patch release may fix a broken contract.** Until now a patch changed no number, so a result
  that broke a promise the docs make waited for a minor. A patch may now fix it, and the changelog
  then gives the counterexample and what to change on upgrading. A patch still adds no feature and
  changes no signature, and new models and deliberate changes of a default still wait for a minor
  (`docs/api/index.md`).

### Removed

- **`PlanRegretBound.ok`, deprecated in 0.13.0.** It said only that the modulus was not negative,
  so a sampled modulus read as a certificate. Read `bound.status == "certified"` where a
  certificate is meant: on a modulus the caller supplies, or one read off an objective the model's
  structure makes quadratic. `bound.status != "refused"` is what `ok` returned, and `"diagnostic"`
  marks a sampled modulus. The property had warned for one minor, as promised.

### Fixed

- **A number that is not finite no longer certifies a step or a regret bound.** A step counted as
  certified unless its radius was above the tolerance, and a comparison with nan is false, so a
  nan radius or a nan tolerance passed: `causal_plan(lipschitz=inf, model_error=0.1,
  tolerance=0.12)` read the tube `[0, nan, nan, nan]` and certified 3 steps of 3, and
  `certified_horizon` did the same on a nan budget, on a negative one, whose radii were negative,
  and on a nan tolerance. `plan_regret_bound(modulus=nan)` read `certified` with the bound `inf`,
  and `modulus=inf` `certified` with the bound nan. A step now counts only where its radius is a
  finite number within the tolerance, so an overflow ends the prefix too.
  `time_varying_rollout_bound`, `certified_horizon`, `linear_rollout_bound` and `causal_plan`
  refuse a rate that is infinite, a budget that is negative, infinite or nan, a `dt` that is not a
  finite positive step, and a tolerance that is negative or nan; `inf` stays the tolerance that
  keeps every finite radius. `causal_plan` refused a negative budget, but read a nan one as none
  and said nothing. `plan_regret_bound` refuses a supplied modulus that is infinite or nan, and
  reads `refused`, with the bound `inf`, where a measured modulus or the bound itself is not a
  finite number. `prescribe` refuses such a `dt` or `tolerance` with `DecisionError` before it
  fits, and leaves the tube `not_evaluated` where its rate or budget comes out other than a finite
  number, with a warning (`chc_event="tube"`). The tube's test dates from 0.2.0, the regret
  bound's from 0.6.0.
- **A nan no longer passes for a number where a comparison decides.** A test written
  `if x > limit: raise` passes a nan, since every comparison with nan is false, and `max()` drops
  one. An audit of the other comparisons that certify, filter or select found these:
  - `robust_safety_filter` passed the nominal action unfiltered where its channel, radius, drift
    or `alpha_h` was nan: 5.0, where a radius of 0.99 allows 0.5025. `robust_safe_action` granted
    full authority on a nan radius. They, `robust_barrier_margin` and `admissible_action_interval`
    refuse a nan argument.
  - `benchmark_gamma` read every implied Gamma as 1 on one nan covariate, and an assumed Gamma of
    2 as infinitely many times the strongest. `negative_control_gamma` returned `gamma_max`, 1e6,
    on a nan outcome or a nan `tol`, where the sample measures 1.37. Both refuse data that are not
    finite, and the second a `tol` that is not positive or a `gamma_max` below 1.
  - On a nan outcome `callaway_santanna` read a cell nan, where diff-diff drops the unit-period,
    and `callaway_santanna_inference`'s cross-check read the two as agreeing. Both refuse a panel
    whose outcomes are not finite, and the cross-check fails on a nan.
  - `delay_ball_certificate` read a worst loss error of 0 where every decay rate was nan, as at a
    horizon of 200 under float32. The error now reads nan, and the certificate fails.
  - `discover_lagged_parents` made a nan's column a parent of every component. It refuses data
    that are not finite, and a nan p-value ends the selection.
  - `CongestedMeanFieldGame.solve` returned a path 99.9 % nan at a congestion of 5e4, where the
    shooting's miss was nan. It raises.
  - A solve that ended on nan actions reported a `constraint_violation` of 0. It reads nan.
  - `DoubleML`'s t-statistic read inf where its standard error was nan. It reads nan.
  - `capped_exploration_policy` read a nan cap or budget as no exploration, and priced its taper
    at nan. It refuses them.
  - `read_switchback` returned a nan estimate and standard error where the outcome's covariance
    overflowed, and `randomisation_interval` was still stepping after two minutes. Both raise.
  - `ZoneBatch` took a logged propensity small enough to overflow an importance weight. On a
    reward of 0 the zone's improvement e-value then read nan from then on, and e-BH, which sorts a
    nan first, let a zone with a log e-value of 3.1 deploy beside it, where beside a zone with none
    it does not. `ZoneBatch` refuses such a batch.

  On upgrading, a call that passed a nan, an outcome that is not finite or a panel with a missing
  outcome raises `ValueError`: impute or drop those rows first. The oldest of these, the filter,
  the DiD estimator, `discover_lagged_parents` and `DoubleML`'s statistic, date from 0.2.0.
- **A dependence reads the same in any units.** `partial_corr_test` added an absolute 1e-12 to its
  denominator and squared the raw residuals, so it read the data's units. One dependence that reads
  rho 0.31 and p 2e-8 read p 0.87 with its data in 1e-8 of their units, p 1 at 1e80, and nan at
  1e200, and `discover_lagged_parents`, which screens with it, lost every edge of a series logged in
  such units. `gcm_test` read nan at 1e-150 and p 1 at 1e80. Both now read each column in the power
  of two nearest its spread, an exact rescaling: a column whose spread rounds to 1 reads bit for bit
  as before, and one dependence reads one p-value, to 1e-12, from 1e-200 to 1e200. The first test
  dates from 0.2.0, the second from 0.9.0.
- **A plan keeps to what the log did along the directions it never moved.** `prescribe` held a
  lever whose whole channel the log never moved at its mean logged level, and planned every other
  lever over its box. Where no single lever is unmoved, as with `u2 = 2 u1` in every row, the plan
  moved the levers apart, to `u1 = 2` and `u2 = 0.10`, along a direction the channel's moment never
  saw, and certified 3 steps: two channels the log cannot tell apart, `[0.8, 0.1]` and
  `[0.2, 0.4]`, run different paths under it. Where the logger set the lever from the state,
  `u1 = -0.3 y`, the mean, 0.0074, is a level the log never ran, whose push the log does not fix.
  Now a lever the log kept at one level is held there, as before; one it set from the state alone
  follows the log's least-squares rule of the state inside the plan's field, clipped to its box,
  and the schedule's column carries the rule read along the predicted path
  (`InterventionSchedule.rules` names it); one it set from a column outside the state gives no
  plan, the reason naming the column. Among the other levers, a combination the log kept at one
  level is held there by an equality row at every step, and one it set from anything else gives no
  plan. The plan is then checked exactly: the fits the log cannot tell apart differ along
  directions in which the field is linear, so where none of them moves the field at a point RK4
  reads in a step, each runs the plan's path, not only to first order. `DecisionCertificate` gains
  `estimability` (`estimable`, `held_to_log`, `not_estimable`), `identification_rank` and
  `unmoved_directions` a state, `relations` (`LeverRelation`), `rule_levers`, and
  `first_loaded_step`, where `trustworthy_steps` ends; the report, `to_json()` and warnings
  (`chc_event="rule"`, `"relation"`, `"estimability"`) carry them. A lever that follows a rule takes
  no `cap_per_step` and no budget, `evaluate` refuses its plan, and `max_levers` refuses a
  combination kept away from zero, each with `DecisionError`. A log that moves every direction
  gives the plan it gave, bit for bit. The joint case dates from 0.5.0, the mean hold from 0.13.0
  (ADR 0054).
- **Where the channel's moment has no data, the fit keeps to the log, in any units.** Along the
  directions `CausalDynamicsFit.unmoved` names, `fit_causal_residual`'s ridge set the channel by the
  ratio of two roundings, which grows as the square of the actions' units, and, solved beside the
  rest, moved those too. On a log whose state sets the lever, `u1 = -0.3 y`, logged in units 1000
  and 1e6 times its own, the fit's rates missed the log's by 14.7 and 8.7e4 against the noise's
  1.47, and the `rk4` fixed point did not converge; on one with `u = -0.3 x0` and an affine
  channel, a slope of 0.2 in `x0` added to the log moved the fit by 2e-11. Now the moment is solved
  on the directions it has data on alone, split from the rest once each coefficient is scaled to
  the raw actions' size. Along a combination of the rest whose push on the log the drift
  regression takes up exactly, no rate of the log tells the fits apart, and the channel is zero;
  along the others the log's rates rule out all but one value within the class, and the channel
  takes it, by least squares beside the drift's features. That value is what the log did, not an
  effect: on a log whose policy the covariates determine whole, the channel reads 2.47 where the
  truth is 0.8, where the ridge read 0.0004, and `unmoved` names the direction either way. On a log
  whose second action was always twice the first, a plan free to move the two apart lost 0.0014
  against the truth, where it lost 0.55. From 1 to 1e6 times the actions' units, the channel times
  the units now agrees to 2e-8. Below, the moment's ridge, absolute in the actions' units, still
  shrinks a channel the log moved: by 0.2 % at a thousandth. A fit with no unmoved direction is
  unchanged, bit for bit; every fit with one moves, and so does every plan made on it. Since 0.3.0
  (ADR 0054).
- **`BetaCDF` at `b = 1` turns at its corner however close `a` is to 1.** Its inflection, the mode
  `(a - 1)/(a + b - 2)`, cancelled in `a + b - 2` near `a = b = 1`. At `b = 1`, where the curve is
  `z^a` up to its scale and its tangency is that corner, `a = 1 + 6.1e-13` read the inflection
  3.6e-4 of a scale past the corner, and the tangency with it: the envelope's chord ran below the
  curve there, and its slope, 0.99964, was neither of the curve's. `a = 1 + 2^-52` divided by zero,
  and `a = 1 + 2e-9` read the inflection 1.1e-7 short. The mode is now
  `(a - 1)/((a - 1) + (b - 1))`, whose differences are exact near 1. The fuzzer found it. Elsewhere
  a beta CDF's inflection moves by rounding, at most 6.5e-14 of itself over 200 000 random
  parameters, and every other family is unchanged. Since 0.10.0.

## [0.13.0] — 2026-10-06

### Added

- **`Allocation.stopped` and `Allocation.boxes` say how a plan's search ended, and a plan left with
  a gap logs it.** `stopped` is a `SearchStatus`: `closed` where the bound came within the share
  `1e-9` of the plan's worth, `cap` where 500 boxes left the gap open, and `unsearched` for a plan
  on the envelopes from zero spend whose gap no search tried to close; `boxes` counts the boxes
  searched, 1 on concave curves. `allocate` stopped at its cap logs one warning with its gap
  (`chc_event="allocation_cap"`). `budget_for`, `minimax_allocate`, `allocate_geos` and
  `budget_for_geos` plan S-shaped curves on their envelopes from zero spend, unsearched, and each
  call that leaves a gap logs one warning with its size (`chc_event="allocation_unsearched"`):
  for `minimax_allocate` it is the larger of each reading's own plan's gap and the envelopes'
  excess at the split, which bounds how far a regret read on the envelopes may be from the one on
  the curves. Until now the cap and the envelopes left the gap in `Allocation.bound` alone, where
  nothing read it.
- **`linear_rollout_bound`, and `causal_plan(lipschitz=A)` for a field affine in the state.** Given
  the field's state matrix `A` of shape `(n, n)` in place of a number, the plan's tube is carried
  by RK4's own propagators, `e_k = sum_{j<k} eps_j g_{k-1-j}` with
  `g_m = dt sum_i ||R(dt A)^m c_i(dt A)||_2`, `R` being RK4's stability polynomial and `c_1..c_4`
  the weights its four stages put on the field's errors (`validation/rk4_rollout.mac`). A
  contracting `A` shrinks the tube where a norm of it could only widen it; on a scalar `A = L >= 0`
  it is the RK4 tube of the rate `L`.
- **`DecisionCertificate.tube_rate` says where `prescribe`'s tube holds.** `global` on a field
  affine in the state, whose slope in the state is the same everywhere and is bounded over the
  levers' whole box, so the tube bounds the rollout from any state; `local` where the slope was read
  at the plan's start alone, as on known physics bent in the state; `None` where no tube was
  evaluated. The report and `to_json()` carry it.
- **Three notebooks for a first read.** `00_start_here` runs the whole loop on one everyday
  problem: the trap in the logs, the effect, the plan and how far to trust it.
  `08_splitting_a_budget` splits an advertising budget across three channels, and shows why the
  best split equalises the next euro's return and when the TV channel switches on.
  `09_heating_a_room` plans a thermostat's night from logs the weather confounds: ignoring the
  weather, the fit reads heating as cooling the room and its plan overheats it at midnight and
  leaves it 2.5 degrees cold at breakfast; adjusted, the plan stays in the comfort band; with the
  weather never logged, `prescribe` makes no plan.
- **A "What's inside" page** (`docs/modules.md`): every public module, grouped by what it is for,
  with what was measured. The README's module table, tier table and roadmap moved there.
- **`just notebooks`** runs every notebook again in place, JAX's flags unset.

### Changed

- **`allocate` plans S-shaped curves to the best split, by branch and bound.** It planned them on
  their concave envelopes from zero spend, whose plan can fall well short on the curves: two Hill
  curves of slope 3 at scales 1 and 1.01 and a budget of 1.6 were planned 1.27/0.33 for 0.705,
  where all of it on the first returns 512/637, 0.804; a Hill and a logistic channel with carryover
  and history returned 8.04 where 9.32 was there. The rates are now searched in boxes (Udell and
  Boyd 2016): a box's bound is the bisection's plan on each period's envelope over the adstock the
  box allows, the chord from its floor to where it touches the curve or to its cap, and the plan,
  read on the curves, is a candidate; the box of the largest bound is cut first, at the rate of the
  channel whose envelope stands furthest above its curve. The plan is the best to a share `1e-9`
  of `Allocation.bound`, or as near as 500 boxes come. Each of the examples above closes in 5 to 7
  boxes, and 30 Hill channels in 6 to 8. A box's envelopes also stop overvaluing a cap short of a
  tangency: two Hill(3) channels capped at 1 were bounded by 0.815 where the best split returns
  0.660, and now by 0.660. The touch from a start below the inflection is bisected for every
  period at once, Maxima's root to `1e-14` (`validation/envelope_on_interval.mac`). Concave curves
  are planned as before, by the same code. `budget_for`, `minimax_allocate` and `allocate_geos`
  plan S-shaped curves on the envelopes from zero spend as before, so on them `budget_for`'s plan
  is no longer what `allocate` returns at its budget (ADR 0051).
- **`cvar_allocate` searches S-shaped curves to the best split, by branch and bound.** It cut its
  planes on each curve's envelope over the whole box, so its bound stayed open by as much as the
  envelopes stand above the curves, and a split better than every one the envelopes proposed was
  never tried: two Hill curves of slope 3 at scales 1 and 1.01, a budget of 1.6 and the reference
  all on the first, the reference is the best split and the bound stayed above it. The rates are
  now searched in boxes, as `allocate` searches them: in a box the planes are cut on the envelopes
  over the box, and the box of the largest bound is cut first, on the channel whose envelope stands
  furthest above its curve, each reading weighed as the worst share weighs it. The split is the
  best to the share `1e-9` of the bound, or as near as 500 boxes come; the example closes on the
  reference in 7 boxes. `CvarAllocation.stopped` and `CvarAllocation.boxes` say how the search
  ended, and a search stopped by its cap logs one warning with its gap
  (`chc_event="allocation_cap"`). Each channel's readings are read and bounded by one compiled
  program for each structure of worth among them, not one a reading. On concave curves one box is
  searched and the split is the same to the tolerance, though not to the bit (ADR 0052).

### Fixed

- **`cvar_allocate` no longer cycles inside HiGHS at the level 1, and no planner's cutting-plane
  program can run without end.** `cvar_allocate`'s program weighed each reading's excess by
  `1 / (level * readings)`. HiGHS folds a program's costs into its scaling when the least nonzero
  one is under 0.1, and at 400 readings that weight stretched the scaling's factors to 2^15: the
  solution then missed the tolerance `1e-10` once unscaled, by up to 1.6e-9, and HiGHS solved the
  unscaled program again with its costs unperturbed, which at the level 1, where every excess's
  reduced cost is zero, cycled. One program ran past eleven million iterations without ending, in
  HiGHS 1.12.0, which SciPy 1.18 ships, and in 1.15.1; a 6-channel search over 400 readings left
  87 of its 1042 programs unsolved and stopped at its cap with no finite bound. The program is now
  written times `max(level * readings, 1)`, so its least cost is 1: where the worst share holds a
  reading or more, each excess weighs 1 and `eta` `-level * readings`. HiGHS solves all 87 in at
  most 1389 iterations, and the search closes after 413 boxes. Each cutting-plane program of
  `minimax_allocate`, `allocate_geos` and `cvar_allocate` also runs under a limit of ten
  iterations a row and a column, more than ten times the most any took over the tests and on 400
  readings. One stopped there ends its rounds, and the programs before it stand:
  `minimax_allocate`'s floor, the bound of `cvar_allocate`'s box, `allocate_geos`' bound and
  prices; `allocate_geos` refuses a first program stopped so, with nothing to keep. The weight has
  been so since 0.11.0; the stall was found on the search above, which solves many more programs,
  and on concave curves at the level 1, up to 400 readings, no program stalled.
- **`plan_regret_bound` certifies only on a curvature that holds over the box**, a defect since
  0.6.0. It took the least Hessian eigenvalue at the plan and a few random points of the box as the
  objective's modulus over the whole box, and reported the bound as certified: a pocket of negative
  curvature between the samples, a feasible action costing 0.00845 beside a plan costing 1, read a
  bound of 0. `PlanRegretBound.status` now says what the bound is: `certified` on a modulus the
  caller supplies or one read off an objective the model's structure makes quadratic (a field
  affine in the state and the action together), `diagnostic` on a modulus sampled at the plan and
  random points of the box, and `refused`, with the bound `inf`, where the modulus is negative.
  `PlanRegretBound.ok`, which said only that the modulus was not negative, is deprecated: it reads
  `status != "refused"` with a `DeprecationWarning` until 0.14. `DecisionCertificate.regret_status`,
  the JSON and the report carry the status; `prescribe`'s fitted channel reads the state, so its
  bound is a diagnostic. The docstrings said the objective is quadratic for a plant affine in the
  action; it needs a plant affine in the state too.
- **`cvar_allocate` reads its gains on the curves**, a defect since 0.11.0. On S-shaped curves it
  read both a split's return and the reference's on the curves' envelopes from zero spend, so a
  split could report a gain in the worst share and lose to the reference on the curves: two Hill
  curves of slope 3 at scales 1 and 1.01, a budget of 1.6 and the reference all on the first, the
  split 1.27/0.33 reported a CVaR of 0.041 and returned 0.705 against the reference's 0.804. Each
  gain is now a split's return on the curves less the reference's on them, and the split returned
  is the best of those tried read that way, the reference among them at 0, so it never does worse
  in the worst share than keeping the reference. Only the bound is read on the envelopes, now over
  the box. On concave curves the split is the same, bit for bit.
- **`SplitConformal` reads the `k`-th smallest score, and refuses too few to certify**, a defect
  since 0.2.0. With `k = ceil((n + 1)(1 - alpha))` past the `n` scores it read the largest, which
  covers `n / (n + 1)` of exchangeable data: five scores at `alpha = 0.05` covered 0.833, not 0.95.
  Below `n` it interpolated between two scores where the guarantee names one. It now reads the
  `k`-th smallest, `k` in exact arithmetic on `alpha` as written, and refuses fewer than
  `(1 - alpha) / alpha` transitions, naming how many it needs. An `alpha` outside `(0, 1)`, an
  `eps` that is not positive and a residual that is not an `EnsembleResidual` are refused too.
- **`sequential_g_formula` refuses `folds` outside 2 to the rows**, a defect since 0.2.0. One fold
  trained its regressions on no rows and the effect read 0; no folds left every row unwritten and
  the effect read whatever the empty array held. Cross-fitting predicts each row from a fit on the
  other folds, so it needs at least two and at most one a row; anything else, a float or a bool
  among them, raises.
- **`prescribe` no longer plans a lever the log never moved**, a defect since 0.5.0. A lever the
  logging policy set from the states and the covariates alone leaves nothing of itself once they
  are adjusted for, and the fit's channel for it is the ridge's: a lever logged as `0.9 z - 0.3 y`,
  whose true channel is 0.8, was fitted near 0 with a standard error of 0.003, and the plan on it
  was certified over every step. `prescribe` now reads `CausalDynamicsFit.unmoved`: a lever whose
  whole channel the log never moved is held at its mean logged level, clipped to its box, and
  greedy selection never offers it; `DecisionCertificate.unmoved_levers`, the JSON, the report and
  a warning (`chc_event="unmoved"`) name it. With every lever unmoved there is no plan, and the
  identification is `not_identified`, the reason naming them. `unmoved` itself missed directions
  on a log of fewer transitions than channel coefficients, a defect since 0.9.0: its thin SVD read
  one direction a transition, so three transitions under a nuisance that spans them named 3 of the
  9 unmoved directions. Each is named now.
- **`cvar_allocate` plans a budget however small**, a defect since 0.11.0. It moves a split onto
  the budget's line, every rate shifted by one amount and clipped to its box, and found the amount
  with scipy's `brentq` to four ulps of the rate. Below a rate of about `1e-157` brentq's
  interpolating step, a product of two numbers of the rate's size, underflows to zero: it then
  stepped by its tolerance, halving its bracket about every third step, and ran out of its hundred
  iterations. A budget of `1e-160` raised `Failed to converge`, as did 922 of 1000 random
  projections at rates from `1e-300` to `1e-150`. Below about `1e-293` the tolerance itself rounds
  to zero, and scipy refused a budget of `7.59e-310` with `xtol too small`. The amount is now read
  in closed form, off the piece of the clipped sum where it reaches the rate, the sum being linear
  between the amounts that take a rate to its floor or its cap. On 20000 random projections at
  every scale, subnormal rates among them, the split stands within 2 ulps of the largest number
  given of the exact projection, worked in rationals. At rates near 1 a split moves by at most 2.5
  ulps of that number. `minimax_allocate` moves its splits by the same projection.
- **A plan's error tube bounds the RK4 rollouts it is read beside, and its radii are never
  negative**, a defect since 0.2.0. `causal_plan`'s tube followed explicit Euler's recursion,
  `e_{k+1} = (1 + L dt) e_k + dt eps`, while every plan is an RK4 rollout: `x' = x` against
  `x' = x + 0.1` at `dt = 1` part by 0.1708, 0.6335 and 1.8866 over three steps, where the tube
  read 0.1, 0.3 and 0.7, so a tolerance of 0.12 certified a step the gap had already passed. The
  tube is now RK4's, `e_{k+1} = e_k + dt (L e_k + eps) phi(L dt)` with
  `phi(z) = 1 + z/2 + z^2/6 + z^3/24`, from bounding RK4's four stages in turn, and those three gaps
  are its radii exactly (`validation/rk4_rollout.mac`; Rocq `rk4_rollout_error_bound` in
  `proofs/lipschitz_rollout.v`). `time_varying_rollout_bound` and `certified_horizon` follow it,
  and take `integrator="euler"` for the old recursion, a bound on explicit-Euler rollouts. Since
  0.5.0 `prescribe` fed the tube the logarithmic norm of the field's slope at the start and at no
  action: a one-sided rate, negative on a contracting field, which turned the radii negative once
  `1 + L dt < -1` and certified every step, and read at one action where the plan moves the levers
  over their box. Its rate is now the norm of the slope at the box's centre plus, for each lever,
  half its width times the norm of what a unit of it adds to the slope, which bounds the slope over
  the box, and `DecisionCertificate.tube_rate` says whether it holds at every state. `causal_plan`
  refuses a `lipschitz` that is negative or `nan`. On the incentive panel of the tests the certified
  horizon stays at 15 of 15 steps. The pendulum case study's adjusted schedule is trusted for 8 of
  its 40 steps, where it was for 18: its tube compounds at the norm of the slope, 15.0 per second,
  a `local` rate, where it compounded at the log-norm, 7.0. The media-budget case study's adjusted
  prescription is trusted for 2 of its 12 weeks, where it was for all 12: its fitted field is
  affine in the state, so its rate is `global`, the slope's norm over the box, 1.25 a week at
  `dt = 1`, and a norm cannot see that the field contracts, its slope's eigenvalues running from
  -0.25 to -0.73.
- **Cross-fitting folds and `refute_effect` draw from streams of their own**, a defect since 0.2.0
  that JAX 0.5.0 exposed. Under its partitionable threefry, the default since that release,
  `split(key(s), n)[i]` is `fold_in(key(s), i)` for every `n`, so a stream drawn from `key(seed)`
  shares its children with data a caller drew from `key(seed)`. The folds of
  `estimate_effect_dml`, `dml_point_and_se`, `DoubleML`, `fit_causal_residual` and the network
  estimators were drawn so: in float32, up to 1625 rows, they put the rows in the order of the
  column drawn from the key's second child, and on `ConfoundedLinearSystem` logs of 1000 rows
  drawn on the estimator's own seed the error of `estimate_effect_dml` grew from 0.0055 to 0.096
  (root mean square over 60 seeds). The random common cause of `refute_effect` was drawn from the
  key the sampler drew `z` from, so it was `z`, and the refutation could not fail. Each stream now
  folds a tag of its own, at least `2**31`, into `key(seed)`. Every cross-fitted estimate on a
  given seed moves, as its folds are drawn again; on data not drawn from JAX keys, by the
  estimate's fold-to-fold scatter alone. The LaLonde row of `scripts/run_benchmark.py`, double ML
  on degree-3 nuisances, reads 1031 against the experiment's 1794, where it read 1472: over fold
  seeds 0 to 19 it ran from 1020 to 1472 on the old folds and runs from 1023 to 1367 on the new,
  the old seed 0 being the highest. The media-budget case study's plan buys 4.2 % more lift than
  an equal split, where it bought 4.5 %.
- **`optimal_npi` descends past 400 steps by default**, a defect since 0.2.0. Its `steps`
  defaulted to 400, where the other projected-gradient solvers have defaulted to 10_000 since
  0.4.0. On the epidemic of the case study, 400 steps stopped the descent at a cost of 29.67, with
  the schedule's largest day-to-day move between days 20 and 60 at 0.148. The default is now
  10_000. In float32 the stopping rule ends the descent first, after 2,887 steps, at 29.09 and
  0.063; in float64 all 10_000 steps run, to 29.03 and 0.015. Its docstring said the schedule
  keeps infections under the cap: the cap is a penalty, and the peak ends at 0.1005 against 0.1
  in float32, 0.1004 in float64.
- **A certificate's radius no longer moves with the zero of the state's scale**, a defect since
  0.3.0. `CausalDynamicsFit.channel_error` was the root mean of the channel coefficients'
  variances. On a channel that reads the state, one coefficient is the channel's value at the
  zero state, which a log in kelvin, or one whose supply sits 100 units up, reaches only by
  extrapolation: the incentive panel of the tests read 0.0125 and certified 15 steps, and the
  same panel with supply 100 and the wait 50 up read 0.946 and certified 2. The error is now the
  standard error of the channel's value at the log's states, `sqrt(mean tr(Sigma M))` with `M`
  the mean square of the channel's features over them, the same on both scales, and the same as
  before on a channel that does not read the state. `drift_error` follows it, so the two compare.
  Over fresh logs the spread of the channel at the log's states came to 1.00 and 1.02 of the
  robust error, unweighted and under the decision weight. The quickstart's radius reads 0.0078
  where 0.12.1 read 0.0123, its 15 certified steps unchanged; the pendulum case study's adjusted
  schedule is trusted for 9 of its 40 steps, where the RK4 tube above alone gave 8, and the
  media-budget case study's for 2 of its 12 weeks, unchanged.
- **`Prescription.reach()` reads the channel at the state the plan starts from**, a defect since
  0.5.0. It read the channel's constant term, its value at the zero state, so the reach moved with
  the state's zero: 3.35 on the incentive panel of the tests, 9.16 with supply 100 up. The
  media-budget case study's confounded arm inflates the channels 2.5 to 15.4 times, where it read
  2.4 to 8.0; its myopic arm, which ranks the channels by their reach, spends and earns as before.
  A `Prescription` built by hand with neither a start nor a plan raises.
- **`prescribe` no longer joins the periods on either side of one no unit logged**, a defect since
  0.5.0. Its transitions, the logger check and the evaluation windows took each period's rank
  among those logged, so hours 22, 23, 46 and 47 were four periods in a row, and a home logged
  then alone gave a transition across the day that beside a home logged every hour it did not.
  Periods that are numbers or dates now sit on the grid of their smallest spacing where every
  period falls on it, at any date resolution; others, calendar months among them, are ranked as
  before.
- **The robust-control benchmarks read the naive slope as least squares does**, a defect since
  0.2.0. `confounding_robust_control_benchmark`, `confounding_robust_tracking_benchmark` and
  `confounding_regret_floor_certificate` divided a covariance over `n - 1` by a variance over `n`,
  which made the slope `n / (n - 1)` too large, 1.0025 at the benchmarks' 400 periods. The
  certainty-equivalent controller's cost without confounding reads 0.022 where it read 0.026;
  the static sweep's worst cases read 1.226 and 0.348 where they read 1.233 and 0.345, the
  premium 27 % of the downside where it read 26 %, the savings at 0.8 still 96 %; the closed
  loop's worst cases read 18.84 and 4.84 where they read 18.97 and 4.92, its savings still 82 %.
- **Each accelerator extra names the first jax that has its build**, and the `trees` extra the
  first catboost that loads. pip and uv install an extra a package does not provide as nothing,
  with a warning, so a resolution that held jax back below 0.7 installed `chc[cuda13]` on the
  CPU. `cuda13` and `cuda13-local` now need jax 0.7, `rocm7-local` 0.9.2 and `oneapi` 0.11. The
  `trees` extra said catboost 1.2, whose releases up to 1.2.5 fail at import beside numpy 2 and
  whose 1.2.6 and 1.2.7 declare numpy below 2; it now says 1.2.8.
- **`leaderboard_multiseed` keeps a space before each interval.** A five-digit regret's interval
  filled its column and ran into the regret, `13734.15[13732.55, 13735.31]`.
- **A prescription with no plan reports its solver as not run**, a defect since 0.5.0. The report
  of a `not_identified` prescription read `solver: None after 0 accepted steps`; it now reads
  `solver: not run`. The JSON still carries `solver_status: null`.
- **`GradientBoostedDynamics(backend="catboost")` writes nothing into the working directory**, a
  defect since 0.2.0. CatBoost writes its training log to `catboost_info/` in the working directory
  unless told not to, so each fit left that directory wherever the caller ran it. The regressor is
  built with `allow_writing_files=False`, which `params` can still override.

### Notes

- **Each certificate's claim now carries its scope.** `docs/concepts/certificates.md` opens with a
  table of what each certificate bounds, on what, under which premises, and where it is proved or
  measured, and the README, the site and `CITATION.cff` link it instead of restating the claims.
  Claims that said more than their proofs are corrected: the barrier audit checks the model's path
  pointwise, a filter; `Γ*` is a ceiling for the problem along the plan's path, not for the plan;
  the tube is a bound under a per-step error bound and a scale under `prescribe`; Rocq checks the
  algebraic cores, each file's header saying what it takes as given; the evaluation certificate is
  for a linear-Gaussian plant; split conformal needs exchangeable data and `(1 - alpha)/alpha`
  calibration scores. The README said the BOPTEST forecast-MPC won on every KPI: it won on four of
  five, its peak demand 2.0 % above the baseline's, and both `prescribe` comparisons on that plant
  are void, the second with an adjusted loop that ran away once. The comparison table gains rows
  for PyMC-Marketing, Robyn and Orbit and was read again on 2026-10-06. `chc.mmm` is filed as the
  media-budget case study's plant.
- **The README is shorter and leaves the detail to the site**, 212 lines where it had 395. Its
  links are absolute, so they resolve on PyPI too, and a test checks that each link into the
  repository names a file on `main`.
- **Every notebook was run again and read against what it prints.** What the text said and the
  run did not: in notebook 1 the predictive controller does not diverge, it pushes the state the
  wrong way to the actuator's limit, near -20 against a target of +2 (`scripts/flagship_demo.py`
  said the same); notebook 2's multi-step training is shown on noisy measurements, which is where
  it helps; notebook 3's robustness value is shown passing a confounded estimate, since it measures
  how much confounding an estimate can absorb, not whether it is confounded; notebook 4's schedule
  is solved to the default number of steps, and its peak is read as a penalty's, just above the
  cap. The scoreboard says what its `violations` column counts in each task: on inventory the
  stockout rate, 20 % by design at the newsvendor optimum. The robust-control notebook adds the case where the bias runs the other way and the
  hedge costs more than certainty equivalence at every level, and what `Gamma` buys. The cruise
  notebook estimates the effect three ways, not four, and its naive estimate's robustness value is
  0.395, not near zero. The LaLonde notebook gives the experiment its own 95 % interval, +479 to
  +3,109 a year, inside which both adjusted estimates fall, and shows Double ML moving from +1,388
  to +1,520 over ten fold seeds.
- **Each notebook pins JAX to the CPU**, so its committed outputs do not depend on the machine that
  made them: run beside an NVIDIA GPU with a CPU-only jaxlib, a notebook's first output carried
  JAX's "Falling back to cpu" warning. Tests check that each notebook's outputs come from one run,
  top to bottom, with no error and no such warning, and the docs build stops when a notebook's
  `.py` and `.ipynb` differ.

## [0.12.1] — 2026-10-05

### Added

- **Fuzz targets for the adjustment criterion and the saturation curves (`fuzz/`).** atheris,
  coverage-guided over libFuzzer, decodes each input into a graph of up to seven nodes with its
  latents, treatments and outcome, or into a curve family and its parameters, and holds
  `chc.graph` to brute force over the skeleton's simple paths and `chc.response` to the promises
  of its docstrings. `fuzz.yml` runs each target for five minutes on every change and half an
  hour a week, and `just fuzz` runs one locally. atheris is hash-pinned in
  `fuzz/requirements.txt` and kept out of the lock: nothing that installs the library needs it.
  It found the adjustment, Richards, Burr XII and beta defects below, and chasing its reports
  found the other two.

### Fixed

- **`is_valid_adjustment_set` refused a set holding a descendant of the treatment that no causal
  path passes through.** `cn(X, Y)`, the nodes on proper causal paths, held the treatments
  themselves, so `forb` held every descendant of a treatment: for `x → w` and `x → m → y`, the
  valid set `{w}` was refused. A proper causal path meets the treatments only where it starts
  (Perković et al. 2018), and `cn` now stops at them. The error only ever refused. With one
  treatment `adjustment_set` returns what it did. With several, one upstream of another, its
  canonical set can now hold a node between them, valid as the old one was: `x1 → d → x2 → y`
  gives `(d,)` for `()`. Over 20 000 random graphs of seven nodes no status changed, and 190 of
  the 9 932 sets for two treatments did.

- **`Richards` read its floor as 0, and its slope at zero spend as `nan`, once `s + log ν` passed
  709.8.** `ν e^s` overflowed a double before its logarithm was taken. At `s = 709` and
  `ν = 1000` the floor is 0.489 and the curve at half its scale 0.4067, read as 0.697; at
  `s = 1000`, `nonconvexity()` raised on the `nan`. The logarithm is now taken first, as a
  softplus, and the curve there is Maxima's to the last digit (`validation/response_curves.mac`,
  STEP 8).

- **`BurrXII` read itself as its ceiling, and its slope as `nan`, once `z^c` passed a double.** At
  `c = 850` that is from 2.30 scales, where a tail of 0.001 has the curve at 0.51; at 4 scales it
  is 0.692, read as 1, and `tangency()` raised on the `nan`. `log(1 + z^c)` is now
  `c log z + log(1 + z^-c)` above one scale, as `Hill` splits its power, and the curve, its slope
  and its tangency are Maxima's (`validation/response_curves.mac`, STEP 9).

- **`nonconvexity()` was 0 for the beta and Kumaraswamy CDFs at `b = 1`.** There they are `z^a`,
  convex up to the end of their support, where the chord meets the ceiling at a corner. The search
  for the excess's peak read the slope at that corner from the ceiling's side, 0, and took the
  curve for concave: at `a = 3` the excess is `2/(3 sqrt(3))`, 0.385, and the bound a plan made on
  envelopes leans on said nothing was lost. The slope is now read inside the support
  (`validation/envelope_nonconvexity.mac`, STEP 7). Just past `b = 1`, by less than a double
  resolves, the curve turns at that corner too, and `tangency()` stopped up to 1e-15 short of it,
  where the chord cuts the curve; it now returns the corner, and says it touches there.

- **The beta CDF's slope at zero spend was `nan` once `1/B(a, b)` passed a double,** as it does at
  `a = b = 1000` (`e^1388.5`): the density there met `z^(a - 1) = 0` with an infinite normaliser.
  Above `a = 2` the density and its slope are 0 at zero whatever the normaliser, and it is no
  longer taken there (`validation/response_curves.mac`, STEP 10).

- **`Weibull`'s slope was `nan` once `k z^(k - 1)` passed a double,** where the curve is its
  ceiling and its slope 0: from 2.10 scales at `k = 947`. Past `z^k = 746`, where `e^(-z^k)`
  underflows, the curve is now its ceiling outright; no finite output moves.

- **Every curve written as `-expm1(-u)` read its slope wrongly in its tail.** jax differentiates
  `expm1` as `expm1(x) + 1`, which cancels as `expm1(x)` nears -1: off by 1.7e-4 at `x = -30`, 6 %
  at -35, and 0 from `-54 ln 2 = -37.43`, where `expm1` rounds to -1. At the tests' points the
  slopes of `Exponential`, `Weibull`, `ChapmanRichards` and `BurrXII` read 0, `Tanh`'s half its
  own, `Gompertz`'s 0.7 % and the `Kumaraswamy`'s 1.8e-4 short, and the Kumaraswamy's tangency at
  `a = 1000` moved with it. A custom JVP now takes `exp(x)` as it stands; jax does so itself only
  under `AccuracyMode.HIGHEST`, which also lets the compiler change the value. Both jax 0.10.2 and
  0.11.2 differentiate it so.

- **`tangency()` could stop where the chord's slope lies outside the curve's on both sides.**
  brentq stops within four ulps at the least, eight just below 1, and a `Kumaraswamy` at
  `a = 1000`, `b = 1.3162271367087017`, whose tangency lies 1.4e-13 short of its corner, turns its
  slope by 2.6e-4 an ulp there. The root is now bracketed again around brentq's answer and bisected
  down to adjacent doubles; `validation/response_curves.mac` STEP 11 gives that root,
  0.99999999999986329319, and the slope at the double before it to 40 digits.

- **`evaluate_plan` narrowed the interval that a negative smoothing correction should widen.** It
  subtracts the model's `tau^2 beta_hat` from a smoothed plan's weighted estimate and counts the
  correction's error in the interval. `beta` is `tr(R + B'PB)`, never negative for a positive
  semidefinite cost, but a cost that is not, such as a reward written as a cost, can have
  smoothing lower it, and the negative correction then narrowed the interval, and `model_share`
  read 0: on a scalar loop the cost `-x^2` read the mirror of `x^2`'s value with a half-width of
  0.021 against 0.033. The interval and `model_share` now take the correction's size, in
  `evaluate_plan` and in the units' bootstrap behind `Prescription.evaluate`.

- **`scripts/spine_demo.py` said the adjusted plan's supply floor holds up to its `Gamma*`.**
  `Gamma*` is the level up to which every step along the plan's path has an admissible action that
  meets the barrier condition: a ceiling for the problem along the path, not for the plan. The
  plan's own actions are certified for 6 of its 25 steps, and on the true plant it crosses the
  floor at step 16, while the naive plan, at a `Gamma*` of 1.17, never does. The script now prints
  both and the step; the README's spine row and the certificates page say the same.

## [0.12.0] — 2026-10-04

### Added

- **`Saturation.nonconvexity()`: the most a curve's concave envelope rises above it.** A number of
  the shape alone, 0 for a curve concave from zero: Hill's is 0.0674, 0.1547 and 0.2920 at slopes
  2, 3 and 5, roots of `4r³ + 12r² + 14r − 1`, `3r² + 6r − 1` (so `2/√3 − 1`) and
  `125r⁴ + 375r³ + 375r² − 35r − 32`, and rises to 1, a step's, as the slope grows; Kumaraswamy's
  at `b = 2` is Hill's at slope `2a − 1`. Where a curve turns concave it falls as the square of the
  shape's excess over 1: a curve that starts `αu − βu²` in `u = z^(1+ε)` has
  `(α²/β) a(1 − a) ε²`, with `a = −W(−2/e²)/2` the root of `a = e^(2a−2)` below 1, so Hill's is
  `0.1619 ε²`; Gompertz, which starts with a slope, has `ε³/(12(e − 1))` at `b = 1 + ε`. A plan
  on envelopes loses at most a channel's coefficient times it where it leaves the channel inside
  its chord. Derived in `validation/envelope_nonconvexity.mac` and checked at 80 digits by its
  PARI/GP counterpart; the anchors for thirteen families are Maxima's.

### Deprecated

- **`Prescription.evaluate` on windows of one unit; from 1.0 it raises `DecisionError` (ADR
  0049).** The bootstrap over units below has none to resample there, and `chc.decision` is
  stable, so the refusal waits for 1.0. Until then such windows are read as before, as
  independent, under the interval that treats them so, too narrow for them, with
  `PlanEvaluation.bootstrap` and `versus_logger` `None`. Each such call warns once with a
  `DeprecationWarning` and logs the same at `WARNING` (`chc_event="one_unit"`). Evaluate on a
  panel of several units instead. The test holds the reading of one zone's 1200 windows to the
  code before the change, to `1e-9`. Twenty mutations of the warning, its message, its log and its
  path caught.

### Fixed

- **`allocate` and `budget_for` left every equal S-shaped channel inside its chord.** Rates that
  jump at one price on the envelopes were mixed proportionally, so equal curves moved together:
  two Hill curves of slope 3 at a budget of 1.6 scales were split 0.8/0.8 for a worth of 0.677,
  both below their envelopes, a gap of 0.169 past the 0.155 one channel can cost; three at 2.4
  returned 1.016 where 1.267 was there. Such rates are now filled one at a time, which leaves at
  most one channel inside its chord: 1.26/0.34 for 0.705, and 1.264 for the three. With kernels
  of length one, floors at zero and caps past the tangencies, `bound - worth` is then at most the
  largest `periods * coefficient * nonconvexity` (Shapley and Folkman's lemma for one constraint).
  `allocate_geos` and `minimax_allocate` return a linear program's vertex and were not affected
  (1.26/0.34 on the same ties). `cvar_allocate` keeps its reference split wherever no split beats
  it on the envelopes, as it promises, so a reference inside the chords stays there: 0.8/0.8.

- **`Weibull` and `ChapmanRichards` put the tangency of a shape below `1 + 1e-4` at half its
  spend, and of most below `1 + 1e-8` at `nan`.** It is the positive root of `e^u − 1 = k u`, and
  it was read as the gap between Lambert W's two real branches, which both round to −1 there. The
  envelope's chord ended at the wrong point, or with `nan` was left out, and `nonconvexity()`
  raised; either way the envelope was off by no more than the curve's nonconvexity, 3.2e-9 of its
  ceiling at `1 + 1e-4`. The root is now found where `(e^u − 1 − u)/u`, summed term by term below
  1, meets `k − 1`, and from `k = 1 + 1e-15` to `1e4` it is within one ulp of PARI/GP's at 80
  digits.

- **`Prescription.evaluate` reads a panel as the target trial it emulates (ADR 0049).** Three
  parts of that trial were wrong (Hernán and Robins, *Causal Inference: What If*, chapter 22).
  - **Time zero.** Each unit's windows were cut back from its own latest period, so a unit that
    left the panel because of what happened to it had its windows chosen by their outcomes. They
    now start at the panel's periods `H`, `2H`, ... before its last, the same for every unit, and
    a unit gives each window it was observed throughout: `time_zero="calendar"`, the default;
    `"unit"` keeps the old windows. On a market where a zone leaves three periods after its supply
    first strays, over twelve panels of 4000 zones at `model_error=0`, the interval on the old
    windows missed the plan's value on them every time, by 4.6 to 8.1 of its standard errors, and
    the calendar's covered the plan's value on its own windows, and the plan's difference from the
    logger's, every time.
  - **The interval.** A unit's windows share its state, and the delta method over windows took
    them as independent. The intervals now come from `n_resamples=200` draws of the units with
    replacement, from `seed`, the whole evaluation run again on each: the linearisation, the
    logger's fit, the smoothing, the certificate and both values. `PlanEvaluation.bootstrap` counts
    the draws the certificate refused, which are left out and logged as a warning. Over 40
    replicates of 60 units of ten consecutive windows, the windows' own interval covered 28 and the
    bootstrap 37. Windows of one unit alone are read as before, deprecated (above).
  - **The comparator.** `PlanEvaluation.versus_logger` holds the logged policy's value on the same
    windows, the plan's value less it, and that difference's interval, read off the difference
    within each draw. The policy in place can cost less than the plan.
  - The tests hold the bootstrap to the cluster-robust sandwich where the nuisances are held fixed,
    and to `evaluate_plan` on each drawn panel, replayed from the seed. All 35 mutations tried
    fail a test. An evaluation runs the analysis `n_resamples + 1` times; the smoothing's grid is
    read in one recursion batched over its levels, and the linearisation is compiled, once a model.

- **The logger check's warning blamed another column when the levers read the state through more
  than a quadratic (ADR 0028).** `gcm_test` regresses both sides on the state's monomials up to
  degree 2. Where the logger's mean is outside that class, each pair's sum drifts from zero by the
  product of the two regressions' misfits, and the drift grows with the rows: over 1000 null panels
  a case, a lever clipped to a box was flagged on 4.8% of panels of 400 units by 12 periods and on
  7.0% of 4000, and one switched at a threshold of the state on 47.6% and 100%, though both read the
  state alone. The warning said the levers read a column besides the state, and the report that
  they read more than the record says. Both now add that they may read it through more than a
  quadratic; `evaluate` fits an affine logger, so that premise fails too. Where the logger's mean
  is linear, the size holds at 4000 by 12: 5.7%, and 5.6% under a shared shock
  (`scripts/bench_logger_check.py size`, its fifteen earlier rows reproduced exactly). A test holds
  the drift to the class: ten threshold panels of 1000 units by 12 periods, all flagged at degree 2,
  none at degree 9. ADR 0028's table of what the check protects was measured again under the
  bootstrap over units: its rejections and refusals reproduced, and where the logger kept half its
  last incentive the interval at `model_error = 0` covers 96.2% of panels, not 91.2%, the estimate
  1.13 standard errors high.

- **`doubly_robust_control_certificate` never read `seed`, and its slope read the noise.** Its
  draws were fixed whatever `seed` said. Each seed's estimate less the true effect was averaged
  into the bias, and at the smallest error, 0.05, that average's spread over seeds, `4.0e-4`, was
  the bias's own size, `4.2e-4`: read at ten other seeds, the slope of the regret where both
  nuisances err ran from 2.4 to 7.9, below the test's floor of 2.7 at four. Each estimate is now
  read against the same estimator's on the same draws with both nuisances correct, which is
  unbiased, and `seed` selects the draws: the spread falls to `3.9e-5`, and over twenty seeds the
  slope reads 3.32, standard deviation 0.07, against its exact value on the grid, 3.335 by
  quadrature. The bias is `dmu de E[(1/2 - e)/e_hat]`, so the propensity error moves the weight as
  well and the slope reaches 4 only as the errors vanish. The default's numbers change.

- **The geo bench's importance sampler drew the world's own normals (ADR 0047).**
  - `scripts/bench_geo_dlm.py` passed each world's seed to `fit_geo_spread`. The sampler's 64
    draws were the world's first 256 standard normals, and in the lognormal arms 12 of each
    channel's 64 were its geos' standardised log-effects.
  - The sampler now draws from a stream of its own, and the four arms were rerun on the same 100
    worlds. The plug-in fits, the pooling gate and the spread's coverage are the same to the bit.
  - The intervals mixed over the spread's draws cover 0.882–0.891 of 0.90, where they covered
    0.882–0.892. Paired by world, each arm moved inside its difference's 95 % half-width.
  - `chc.dlm` is unchanged.

### Notes

- **The marketplace study moves to 0.13.0.** The roadmap had it as 0.12.0. A prescription's
  evaluation as the target trial it emulates (ADR 0049) and the fixes above ship first. Nothing in
  the study changes; ADRs 0017 and 0019 carry the new number.

## [0.11.0] — 2026-10-03

### Added

- **A split for the worst share of the readings, `chc.allocation.cvar_allocate`**
  (*experimental*, ADR 0048). A fit's draws are readings of the channels, many and alike, and over
  them the worst case is one draw. `cvar_allocate(readings, budget, periods, *, level, against,
  lower, upper, history=None)` returns a `CvarAllocation`: the split whose mean gain over the
  reference split `against`, the plan in place, in the worst `level` share of the readings is the
  most, the gain's conditional value at risk (Rockafellar and Uryasev 2000), with each reading's
  gain and a bound above the share's mean. The reference gains nothing under any reading, so the
  split never does worse in that share than keeping it, and at `level = 1` it is the mean return's
  split. Kelley's cutting planes close on it as `minimax_allocate`'s do, one excess a reading in
  the linear program. The tests hold it to closed forms on two linear readings, in any unit; on
  three channels with carryover under thirty readings, to every split of a 241-by-241 grid at three
  levels; to `allocate` where the readings are one; and, over random readings, levels and
  references, to a share's mean never below 0. Fourteen mutations caught. On thirty readings of
  three families each forty percent apart, the mean's split gains 38.4 on average and loses under
  16 of them; at each level tried from 0.1 to 0.8 the split is the reference.

### Changed

- **The licence is Apache-2.0**, with a `NOTICE` file; releases up to 0.10.0 stay under MIT. It
  permits what MIT permits and adds a patent licence from each contributor, which ends for anyone
  who sues claiming the work infringes a patent. A redistributor keeps the `NOTICE` and marks the
  files they changed, and a contribution comes under the same licence unless its author says
  otherwise.

### Fixed

- **`chc.response.Envelope` no longer compiles a program for each curve.**
  - *The defect:* the tangency was a static field, so the envelopes of two draws of one S-shaped
    curve had different tree structures. Every jitted function they entered then compiled once per
    draw and channel, `chc.allocation`'s value-and-slope among them.
  - *Its size:* planned over 400 draws of a posterior of three Hill channels, `cvar_allocate`
    compiled 1 542 programs. Each stayed in memory for the rest of the process, about 0.45 MiB
    apiece.
  - *The fix:* the tangency is now an array leaf. Envelopes share one structure, and a second
    posterior's draws compile nothing; two tests hold both.
  - *Behaviour change:* `Envelope.touch` is a 0-d array where it was a float.

### Notes

- **The marketplace study moves to 0.12.0.** The roadmap had it as 0.11.0. A planner for a
  posterior's draws, and the fix that keeps it from compiling a program per draw, ship first.
  Nothing in the study changes; ADRs 0017 and 0019 carry the new number.

## [0.10.0] — 2026-10-03

### Added

- **Response curves, `chc.response`** (*experimental*, ADR 0029): how a channel's return rises
  with its spend, for the plant, for curves taken as known from another package, and for the
  planner.
  - **One contract.** Each family is a standard shape of spend over its scale `K`, in currency, with
    every other parameter dimensionless, so a change of currency moves `K` alone. A `Saturation` is
    zero at zero spend, increasing, and rises to 1; the channel's coefficient carries the size.
  - **Seventeen bounded families.** Concave from zero: `MichaelisMenten`, `Exponential`, `Tanh`,
    `Arctan`, `Algebraic`, `HalfNormal`. S-shaped over part of their range: `Hill`, `Weibull`,
    `Logistic`, `Gompertz`, `Richards`, `ChapmanRichards`, `GammaCDF`, `LogNormalCDF`, `BurrXII`,
    `BetaCDF`, `Kumaraswamy`. Beside them `Logarithmic` and `Power`, unbounded baselines, and
    `Ricker`, the inverted U of ad fatigue.
  - **Where each bends.** `inflection()` and `tangency()` are in spend, 0 for a curve concave from
    zero. The tangency, where the tangent from the origin touches the curve, is a closed form for
    `Hill`, `Weibull` and `ChapmanRichards` and a root past the inflection otherwise
    (`validation/response_curves.mac`; the tests hold the roots to Maxima's to `1e-13`).
    `Envelope(curve)` is the concave envelope: on an S-curve `h'(0) = 0`, so zero spend is a
    stationary point a planner started there can stop at, and the envelope has no such point.
  - **A floor is not a shape**: Janoschek is `Weibull`, and ADBUDG and Morgan–Mercer–Flodin are
    `Hill`, each with a floor at the plant's base. PyMC-Marketing's `LogisticSaturation` is `Tanh`
    with `K = 2 / lam`.
  - **Every family's slope at zero spend is its own.** JAX's gamma and beta CDFs give `nan` there
    at shape 1; both have a slope of their own in spend. `BetaCDF` has none in its shapes, since
    JAX's `betainc` has none, and asking for one raises. Where a slope at zero is infinite, below
    shape 1 and the curvature below shape 2, it is read a machine epsilon of the scale off zero,
    so a zero weight on it is nothing, not `nan`: a planner reads the curve through one in every
    period a kernel without carryover leaves unreached, and a fit of the scale at every period of
    zero spend. Every slope finite at zero spend, the curvature at shape 1 included, is exact.
  - **`causal_plan` no longer starts alone at zero on an S-curve.** Given no warm start, on a model
    holding a curve that starts convex it plans the same problem on `relax(model)` first and starts
    from that plan, as a `RecedingHorizon`'s cold start does. `CausalPlan.relaxed_cost`
    (*experimental*) is the relaxed problem's task cost: where a larger response never costs more
    and that problem is convex, as a budget over curves of spend is, `task_cost - relaxed_cost`
    bounds the plan's distance from the best. On a one-step budget split between an S-curve and a
    Michaelis-Menten channel, the plan from zero spend now reaches the best split on each of eleven
    S-shaped families; a descent from zeros stopped at the greedy corner on the Hill, and reported
    convergence. A model with no such curve plans as before.
- **Carryover and the return per unit, in `chc.response`** (*experimental*, ADR 0030).
  - **Three kernels**: `GeometricAdstock`, `DelayedAdstock`, whose carryover peaks after the spend,
    and `WeibullAdstock`, the survival of each lag under a Weibull CDF. Each has a length of its
    own, so logging another period moves no earlier adstock, and `normalized` has no default; both
    are keyword-only. `Channel(kernel, curve, coefficient)` is a channel's return, adstock first.
  - **One definition of return, read four ways**, in the outcome's units unless `revenue_per_kpi`
    turns a KPI into revenue: `contribution`, the channel's return in a window's periods; and per
    currency unit, `roi`, the incremental return on a window's spend, carryover included;
    `marginal_roi`, its derivative along the window's spend; and `steady_state_marginal_roi`, the
    slope of a period's return once the adstock of a constant spend has settled.
  - **PyMC-Marketing, mapped.** `scripts/pymc_marketing_reference.py` runs PyMC-Marketing 1.2.0's
    kernels and saturation functions beside these in a throwaway environment: every one agrees to
    `2.2e-16` of its largest value but `hill_function`, to `2.3e-9`, because PyTensor makes the
    Python floats it is called with float32 constants. Its CDF Weibull kernel with `l_max` carries
    `l_max + 1` weights: `WeibullAdstock` of that length.
- **A spend budget for `prescribe`** (ADR 0031). `budgets=` takes `PeriodBudget`s: at most
  `amount` in each `period` steps from the plan's first, a step spending `weights @ u`, held as the
  rows `RecedingHorizon` holds at its first step. A period the horizon cuts short gets its share, so
  a budget for the whole horizon has `period=horizon`. `Prescription.budget_prices()` is what a
  unit more would lower the planned cost by, period by period, read from
  `CausalPlan.shadow_prices`; `report()` states it, or that a plan held under the constraints'
  barrier has none. `to_json` carries the budgets under `"budgets"`, as it carries the drivers,
  since the schedule depends on them, and `schema_version` stays 1; the prices stay out, as ID2's
  gate does, until the schema's one change at 1.0. A budget for another number of levers, one whose
  periods start anywhere but the plan's first step, or one below what the levers' boxes spend at
  the least raises `DecisionError` before anything is fitted: a prescription is made offline,
  where `RecedingHorizon`, which must act, spends the floor and warns. On `chc.mmm`'s plant with
  60% of the unbudgeted plan's spend, the budget binds and its price matches the planned cost's
  central difference in the amount within the test's `1e-3`. `tests/test_plan_oracles.py` holds a
  budget's price to a closed form within `1e-6`: goodwill with linear revenue, Sethi's (1977)
  setting (`validation/planner_oracles.mac`, STEP 5), where the price is what the step the budget
  leaves inside the box is worth, and a budget of whole steps is degenerate between the steps on
  either side. Without a budget nothing moves.
- **The discount DLM's monitor, measured** (`scripts/bench_dlm_monitor.py`). `monitor_evalues`
  read by `DriftAlarm` at an average run length of 1000, on a local level the filter tracks
  exactly, so the null holds by construction: over 300 series it alarmed by step 100 on 0.027
  (0.012-0.052), under its bound of 0.1, where West and Harrison's monitor at `tau = 0.135`
  alarmed on 0.997, within a median of 13 steps. The price is the window a change leaves: at
  `delta = 0.9` the filter absorbs a shift of two one-step deviations within a few steps, and
  `DriftAlarm` caught 74% of them within 1000 steps, where the textbook monitor caught every one
  at once; a shift of three it caught in all but one, with a median delay of 3. A known variance
  set too low reads as a change, 57% by step 100 with every deviation 1.25 times what it allowed
  for; learned, 4.3%. `chc.dlm`'s docstring states both. `tests/test_dlm.py` holds the e-values'
  mean at 1 on the model's own forecasts, where a one-step scale 10% too large moves it eight
  standard errors, and takes West and Harrison's feed-back intervention at the step an alarm on
  a break sounds.
- **An omitted-confounder bound for a fitted channel** (*experimental*, ADR 0032).
  `chc.dynamics_id.omitted_confounder_bound` bounds how far a confounder the adjustment set left
  out could move a linear functional of `fit_causal_residual`'s channel, one lever's effect or the
  value of moving spend between two, by the partial-R² bound of Chernozhukov, Cinelli, Newey,
  Sharma and Syrgkanis (2022), with confidence bounds and the shares at which each reaches a null.
  A fit made with `influence=True` keeps what it reads, the channel's Riesz representer with the
  nuisances held and the moment's residual (`CausalDynamicsFit.representer`, `.moment_residual`),
  under `rk4` through the fixed point. The bound is attained on a linear Gaussian plant with one
  latent, for any functional of any number of levers (`validation/omitted_confounder_bound.mac`),
  and the tests hold its side on the true channel under Euler and under `rk4` at `A dt = -0.7`,
  where the Euler reading of the same log misses by more than 0.2. Over 500 drawn worlds its
  confidence bounds covered the true reallocation in 0.940 (Clopper-Pearson 0.915-0.959) at a
  nominal 0.95, at half the shares in 0.216 (`scripts/bench_omitted_confounder.py`). DoubleML
  0.11.4, fed the same cross-fitted predictions, gives the same bounds to 2e-10
  (`scripts/doubleml_bound_reference.py`).
- **Where a reallocation flips** (`docs/concepts/gamma.md`). In variance shares a move of spend
  flips at `omitted_confounder_bound`'s robustness value on it. In `Γ`, for the analyst's CVaR gap,
  it flips where `barrier_gamma_star` puts a certificate's ceiling, with the value's distance from
  zero as the radius. Past the flip `minimax_action` holds under its cost criterion and still moves,
  hedged, under `criterion="regret"`. `tests/test_reallocation_flip.py` holds the three on a fitted
  two-lever channel, the `Γ` flip against a grid of `Γ`.
- **Lift tests read as structure, `chc.lift`** (*experimental*, ADR 0033). `fit_lift(tests,
  channel)` fits a `chc.response.Channel` to geo tests' gaps period by period, Heusch's (2026a)
  differencing equation, by least squares over every test's readout with one noise variance, and
  gives each parameter a profile-likelihood interval with an `F` cutoff (Bates and Watts 1988). A
  `LiftTest` is a treated and a control `GeoArm`, each its spend over the readout and the periods
  before it, its outcome, and its share of the market, which both are divided by. The coefficient
  is projected out, since the gap is linear in it, and the retention, scales and shapes are fitted
  in logs, so the two ridges a lift fit meets, a line and a step, are lines the solver follows; an
  interval that runs to a bound says so, and `LiftFit.tested_adstock` is the adstock the readouts
  covered, where the curve is identified. The tests hold the retention's interval to an
  independent NumPy profile within `1e-4`. On causaldyn-bench's Track M v2, Heusch's (2026b)
  generator written from his paper, with his four go-dark tests of paid shopping and noise of a
  percent of mean weekly sales in each group, as his, the retention's 95% interval covered the
  truth in 0.954 of 500 histories (Clopper-Pearson 0.932-0.971), the scale's in 0.976 and the
  coefficient's in 0.978, the scale's mostly open upward: his tests bend the curve little. At
  three times the noise the retention still covers, 0.958, but 15% of its intervals close, against
  81% at his; at ten times it covers 0.878, and 4 of the 500 fits raise rather than converge. On
  Meta at his noise it covers 0.918 (0.890-0.941), under the nominal, which the `F` cutoff
  promises exactly only for a model linear in its parameters.
- **An observational channel checked against lift tests, `chc.lift.check_observational`**
  (*experimental*, ADR 0039). Where spend follows the business an observational fit reads the
  business's decisions as the channel's effect, and the geo tests are what can say so.
  `check_observational(fit, observed)` reads a channel fitted to logged spend against the tests
  `fit` read, which `LiftFit.tests` now carries: an `F` test of the channel as a point of the fit's
  model, its least squares over the fit's per parameter over the fit's noise variance, and the
  factor of the lift it predicts that the tests read, `g·d / g·g`, with a `t` interval.
  `ObservationalCheck.least_gamma(cvar_gap)` turns the factor into the least marginal-sensitivity
  `Γ` whose identified set, `1 ± (Γ-1)/(Γ+1)·cvar_gap` in units of the predicted lift, reaches the
  tests: a floor under the confounding, as De Bartolomeis et al. (2024) bound `Γ` from a trial. The
  tests hold the statistic and the factor to NumPy, the fit's own channel to a factor of 1 and `k`
  times it to `1/k` with the closed-form excess, a channel of the right size and the wrong
  carryover to a rejection, and `least_gamma` to a grid of `Γ`; twelve mutations caught. On
  causaldyn-bench's Track M v2, pre-registered, over 500 of Heusch's histories on paid shopping,
  the `F` rejected the truth in 0.054 (Clopper-Pearson 0.036-0.078), the factor's interval
  covered 1 in 0.938 and the observational channel's noise-free factor in 0.939, and the `F`
  rejected the observational channel in 0.998; the tests read a median factor of 0.505 of its
  lift, a median least `Γ` of 2.75 at a gap of 1.
- **A budget allocated over channels, `chc.allocation`** (*experimental*, ADR 0034).
  `allocate(channels, budget, periods, *, lower, upper, history=None)` spends a budget over
  `periods` periods at one rate a period for each `chc.response.Channel`, each within its box, for
  the most return. The history's adstock runs into the plan and the plan's runs on for each
  kernel's length after it. Exact where every curve is concave, by bisection on the budget's price,
  with a linear channel's jump spent to the budget exactly; an S-shaped curve is planned on its
  envelope, and `Allocation.bound - Allocation.worth` bounds the plan's shortfall. The box has no
  default. The tests hold the plan against SciPy's SLSQP, random plans, the worth's own slopes, a
  closed form and a grid; causaldyn-bench's Track M v2 holds it against an oracle written without
  it.
- **A goal in place of a budget, `chc.allocation.budget_for`** (*experimental*, ADR 0037).
  `budget_for(channels, goal, periods, *, lower, upper, history=None)` finds the budget that meets
  `goal` and returns `allocate`'s plan for it: `ReturnTarget(amount)`, the least budget whose plan
  gains `amount`; `MarginalReturnTarget(per_unit)`, the budget at which one more currency unit
  returns `per_unit`; `ReturnOnSpendTarget(per_unit)`, a target return on ad spend, the most budget
  whose plan gains `per_unit` a unit it spends. The gain is `Allocation.gain`, the worth less
  `Allocation.idle`, what the channels return with nothing spent in the plan, so the history's
  carryover is not counted as the plan's return; `Allocation` also carries its `budget`. The plans
  for every budget lie on one path, and each goal is a point on it, found by `allocate`'s bisection
  on the price. A return on spend is sought past the budget where the price is the target, since a
  floor that holds spend on a poor channel can make the average rise before it, and the first
  budget that meets it is then not the most. Exact where every curve is concave; on an S-curve the
  path is the envelope's plans. The tests hold each goal to the closed forms of
  `validation/goal_seek.mac`, one Michaelis–Menten or exponential channel and a floor's two
  crossings at `325 ± 25√13`, and on channels with carryover to the gain the channels return. Nine
  mutations caught.
- **A split for several readings of the channels, `chc.allocation.minimax_allocate`**
  (*experimental*, ADR 0038). Tests that never bent a curve fit several families alike, and the
  families part where the plan goes. `minimax_allocate(readings, budget, periods, *, lower, upper,
  history=None)` takes each reading of every channel and returns the split whose worst regret over
  them is least, the regret under a reading being its best return at the budget over the split's.
  Where the curves are concave the worst regret is convex in the split, and Kelley's cutting planes
  close on it: the linear program over every reading's tangents bounds it from below, and the best
  split tried bounds it from above, so `MinimaxAllocation.worst - MinimaxAllocation.bound` is the
  certificate. An S-shaped curve is hedged on its envelope. The planes are read in units of the
  largest best return: a fit run to the edge of its family reads a slope in currency past `1e15`,
  the largest entry HiGHS accepts, and it refused the program. The tests hold it to a closed form,
  two mirrored linear readings hedged by the even split, in any unit, and on three channels with
  carryover to every split of a 241-by-241 grid; five mutations caught. On causaldyn-bench's
  Track M v2, pre-registered over 100 seeds under six curve families, it did not beat planning on
  the family AIC picks: worst over the families, 0.389 per euro [0.308, 0.469] against 0.370
  [0.292, 0.448], the difference +0.019 [-0.009, +0.055].
- **What a wrong channel costs the allocation, `chc.allocation.decision_weight`** (*experimental*,
  ADR 0040). `decision_weight(channels, budget, periods, *, lower, upper, history=None)` returns an
  `AllocationWeight`: the Hessian `W` of the loss of `allocate`'s plan made on channels whose
  parameters, each channel's kernel, curve and coefficient, are off by `d`, `d' W d / 2` to second
  order. `AllocationWeight.expected_regret(covariance)` is `tr(W S) / 2`, what a test that leaves
  the parameters with covariance `S` leaves the plan. The rates inside their boxes answer an error
  at one price, so `W = D' diag(h) D`, `D` each rate's response less the share that keeps the
  budget spent, `h` the worths' curvatures; a channel at an end of its box carries no weight, and an
  S-shaped curve is refused. `validation/allocation_decision_weight.mac` holds `W` to the realised
  loss's Hessian for two exponential and two Michaelis-Menten channels; on three channels with
  carryover the plan re-made on moved channels meets it to `1e-4`, and with every parameter off by
  a tenth the quadratic is within a tenth of the loss. Fourteen mutations caught. On
  causaldyn-bench's Track M v2, pre-registered over 500 geo panels, choosing where a geo test runs
  by the regret `W` expects it to leave cut the plan's regret to 0.0050 per euro [0.0037, 0.0062],
  against 0.0143 for Abadie and Zhao's representative set and 0.0241 for a random set.
- **One budget over geos and channels, `chc.allocation.allocate_geos`** (*experimental*, ADR 0043).
  `allocate_geos(cells, budget, periods, *, lower, upper, geo_totals=None, channel_totals=None,
  history=None)` plans every geo's channels at once, each cell with its own curve, carryover and
  history, the budget spent exactly and what each geo and each channel spends over the plan held
  within `Totals(least, most)`. It returns a `GeoAllocation`: the spend, the worth, a bound on it,
  and a price for the budget and for each total, what a unit more room in it returns, so a cell
  inside its box returns the budget's price plus its geo's and its channel's. Kelley's cutting
  planes on the cells' envelopes (HiGHS) certify the plan to a share `1e-9` of the bound; Newton's
  method on the binding totals' prices then makes it exact where the free cells are strictly
  concave, a total released where its price comes out on the wrong side and bound where the plan
  breaks it. A Newton step that does not bring the totals closer is replaced by the least of the
  dual, convex in the prices, along it. One geo is `allocate`'s plan to `1e-12`, and fixed geo
  budgets each geo's own; on three geos of three channels with carryover SciPy's SLSQP finds
  nothing better and every interior cell's slope meets its three prices; on two of two no plan of a
  400-step lattice returns more; a cap or floor a millionth from binding is planned exactly, and so
  is a budget `1e-9` to `1e-3` below the most a cap allows, where without the line search the
  cutting planes' plan came back. A plan made in two steps, the budget split over the geos by their
  average return first, leaves more than a percent of the joint plan's gain.
- **A goal over geos and channels, `chc.allocation.budget_for_geos`** (*experimental*, ADR 0044).
  `budget_for_geos(cells, goal, periods, *, lower, upper, geo_totals=None, channel_totals=None,
  history=None)` returns `allocate_geos`'s plan at the budget that meets one of `budget_for`'s
  goals, read on the same gain: a return target, a marginal return target or a target return on
  spend. The budgets run between the least and the most a plan within the boxes and the totals
  spends. On concave curves the best plan's gain is concave in the budget, its slope the budget's
  price, so a return target is met by Newton's method from the least budget and a return on spend
  from the most, in at most ten plans; a marginal target is one plan, its budget left free and each
  unit it spends charged the target. Under totals the gain can fall past some budget: a return
  target is refused only above the most any plan gains, and a negative marginal target is a budget
  past that peak. On S-shaped curves Brent's method runs on the true gain. One geo meets each goal
  at `budget_for`'s budget, spend and gain to `1e-12`; on three geos of three channels with
  carryover under a cap and a floor, a return target is met at the least budget and a return on
  spend at the most, a billionth less or more missing each; where two caps make the gain fall,
  each goal is met to its closed form. Of 48 mutations of the two functions 41 fail a test; the
  other seven change how fast a plan is reached or act at rounding, Newton's method started without
  the duals' binding totals among them (ADR 0043, ADR 0044).
- **A geo world drawn from a stated hierarchy, `chc.geo_world`** (*experimental*, ADR 0045).
  `GeoMediaMix(channels, geos=20, weeks=104, ...).draw(seed)` returns a `GeoMediaWorld`: each geo's
  KPI made by its own media, so a model of geos can be scored on the effects it recovers and a plan
  over geos on what it returns. A `MediaChannel` states a channel nationally: its saturation curve
  per head, the median over the geos of its effect, the KPI per head a week at the curve's ceiling,
  the log-SD of the geos' effects about it, its carryover, the log's mean spend per head and
  whether it is bought nationally. A geo's lift is its population times the curve per head of its
  spend per head through a normalised geometric adstock, times its effect, so geos of any size
  share a curve; populations and bases per head are log-normal about the mix's, national media is
  allotted by population, and the log's spend rises with the season by a policy, the confounding.
  Spillover into a geo's two neighbours on a ring and a national random walk in each channel's
  lift are options. Every variate is drawn whatever the parameters, so two mixes that differ in one
  compare paired. `GeoMediaWorld.cells(week)` returns each geo's channels as `chc.response`
  cells for `allocate_geos`, lifting what the world's media lift to `1e-12`; `lift(spend)` reads
  what any spend lifts, spillover included. The tests hold the geos' spreads to the stated ones
  within five standard errors over 4000 geos, and all 25 mutations of the module tried fail one.
- **A discount DLM over geos, `chc.dlm.forward_filter_geos`** (*experimental*, ADR 0046).
  `GeoDLM(national, regional, geos, prior, ...)` stacks blocks every geo reads and blocks each geo
  has its own copy of; a national and a regional regression block read each geo's columns from the
  first, so a geo's coefficient is the national one plus its deviation, the regional prior the
  spread of the geos and the regional discount how long it is remembered. `stacked_prior` builds
  the prior with every geo's alike. `forward_filter_geos(model, y, x)` filters a KPI a geo with one
  variance scale, each geo's share of it given (`relative_variance`): the evolution and discounts are
  `chc.dlm`'s for the stacked model, and the update West and Harrison's for a vector, the one made a
  geo at a time (`validation/geo_dlm.mac`), its score the observed geos' multivariate `t`. One geo
  is `forward_filter`'s to `1e-12`; with nothing discounted, four geos with a season and missing
  observations are the conjugate regression on every observation at once to `1e-10`. The filter is
  dense; the multiplicative form keeps the posterior precision an arrowhead, so a filter linear in
  the number of geos exists for it, not built. `smooth` and `backward_sample` take its fit and run
  back over the stacked state: over three geos with missing observations the smoother is the joint
  Gaussian posterior of every state to `1e-8`, the variance known or learned, and the draws have
  its moments. No forecast over geos yet. All 22 mutations of the filter and 8 of the smoothing
  and sampling path tried fail a test.
- **The geos' spread by the marginal likelihood, `chc.dlm.fit_geo_spread`** (*experimental*,
  ADR 0047). `fit_geo_spread(model, y, x, pooled, draws, seed, *, level=0.9)` chooses the prior
  variance of named regional coordinates, the same in every geo, by the filter's log-likelihood,
  which is the exact marginal likelihood (type-II maximum likelihood), with each spread's
  likelihood-ratio interval. It draws the spread from its posterior under a prior flat on each
  standard deviation, by importance sampling in the range's logistic coordinates, so that every
  draw is in the range, and `GeoSpread.mixture` mixes a quantity's posterior over the draws. Where
  one spread is weakly identified the mixture agrees with quadrature of its posterior within three
  Monte Carlo standard errors, with the best inside the range, near its floor and at its ceiling.
  `validation/geo_spread.mac` derives Fisher's identity for the slope, the alternative to central
  differences when nothing is discounted. 18 of 19 mutations tried fail a test; the 19th draws
  from the range's other end, the same sampler mirrored. `scripts/bench_geo_dlm.py` pre-registers
  the recovery and coverage of geos' effects and of their spread on `chc.geo_world`'s worlds. On
  its scored run, 100 worlds in each of four arms, the gate is met in every arm:
  - pooling puts each geo's error 9–11 % below the geo's alone at a noise of 30, and 33 % below it
    at 100;
  - the intervals mixed over the draws cover 0.88–0.89 of the effects;
  - the spread's intervals cover 0.83–0.92 of the hierarchies' variances, averaged over channels.
    In the log-normal hierarchy, search's and social's, the most kurtotic, cover only 0.74–0.78.
- **A futility stop for the gate's experiment** (*experimental*, ADR 0035).
  `GateConfig(alpha_futility=...)`, unset by default, runs a fourth e-process per zone, against
  "the candidate beats the baseline by `delta + min_effect`": the harm e-process at that margin,
  negated. When it reaches `1 / alpha_futility`, an experiment returns to shadow and the zone does
  not switch to EXPERIMENT again until its channel drifts. Each stop is wrong with probability at
  most `alpha_futility`; DEPLOY's false-discovery rate is untouched, since the switch is decided on
  the past and the improvement evidence keeps accruing in shadow. On the lab's closed loop at
  `alpha_futility = 0.1`, 400 paired replications (`scripts/bench_gate.py --futility 0.1`), the
  heavy-tailed null's experiment shrinks from 14 276–14 304 decisions to 1 816–1 937, a candidate
  at exactly `delta` saves 11–13 % of its own, and the FDR, the power and every deploy are those
  without the stop. Back in shadow, the heavy-tailed null was held for harm in 5 of 800 runs,
  against 1, within `alpha_harm`. A candidate exactly `delta + min_effect` better, read after each
  of 2000 decisions, was stopped on 1 of 100 paths.
- **Accelerator extras** (ADR 0036). `pip install "causal-hybrid-control[cuda13]"` installs chc
  with JAX's CUDA 13 build; `cpu`, `cuda12`, `cuda13-local`, `cuda12-local`, `rocm7-local`, `tpu`
  and `oneapi` name the others. Each is JAX's own extra of the same name, which pins `jaxlib` and
  the plugin to jax's version, and `oneapi` needs Python 3.12, since the jax the lock resolves on
  3.11 has no oneAPI build. The installation page installs through them; JAX's extra beside chc
  works as before. pip and uv install an extra that does not exist with a warning alone, so
  `tests/test_accelerator_extras.py` fails when one here names an extra the installed jax does not
  provide. Three mutations caught.
- **Python 3.15, and the free-threaded 3.14t and 3.15t** (ADR 0036). `requires-python` loses its
  cap below 3.15. CI's test matrix gains the three, its lint matrix 3.15. On 3.15 the `did` extra
  installs nothing, since diff-diff declares Python below 3.15, and `callaway_santanna_inference`
  says so when it raises; the `trees` extra's CatBoost has no wheel there. The free-threaded legs
  go without polars and diff-diff, which publish no free-threaded wheels, and the tests that need
  either skip.
- **`chc.dlm.decompose`**: the fitted mean split into its parts, draw by draw, from
  `backward_sample`'s draws. A polynomial or seasonal block is one part (the level, the seasonal
  effect) and a regression block one part per column, so each channel has its own; a draw's parts
  add up to its `F_t' θ_t` to rounding. A part's interval, a window's total or a return per unit
  of a column is then a quantile over the draws, taken after the sum, so it carries the
  dependence across steps that per-step intervals lose. `tests/test_dlm.py` holds each part's
  mean and variance to the smoother's exact ones; five mutations caught.
- **`chc.dlm.confidence_set`**: the fits a likelihood-ratio test at a level does not reject, those
  within `chi2_k(level) / 2` of the best log-likelihood, for an interval reported as the union of
  each member's (projection), which carries the discounts' uncertainty as well as the states'
  (ADR 0041). Pre-registered in `scripts/bench_dlm.py` and scored on 500 series: a channel's
  13-week contribution covered at least 0.88 of the time, met in both worlds. On the random walk
  the union covered 0.938 and 0.944 where the likelihood's pick covered 0.782 and 0.770, and the
  likelihood-weighted mixture 0.830 and 0.826. On series of the discount model itself it covered
  0.940 and 0.946 against the pick's 0.852 and 0.848, at 1.21 times the width at the true
  discounts. The rows ADR 0022 reports reproduced exactly.
- **`chc.dlm.constrained_sample`**: draws of the states and the variance with some columns'
  coefficients held to a sign at every step: the posterior truncated to the signs, not a clipped
  one (ADR 0042). A channel's negative pull then moves into the level, and `decompose` over the
  draws still adds up. Gibbs over three blocks:
  - the constrained values, with the other states integrated out, by one exact Hamiltonian
    trajectory a sweep (Pakman and Paninski 2014), reflected at the signs' walls;
  - the other states by forward filtering and backward sampling given them;
  - the variance from its inverse gamma given the constrained values, the other states integrated
    out as well: given every state, each evolution innovation pins it to the path.

  Steps a discount of 1 or an idle held regressor ties together are one value. Rank-normalised
  split R-hat and bulk ESS come with the draws (Vehtari et al. 2021); `ConstrainedDraws.mixed` says
  whether they can be read, and a run whose draws cannot is logged as a warning.
  `tests/test_dlm.py` holds the draws to oracles that share no code with the sampler:
  - the smoother where a sign does not bind, and there the variance's lag-1 autocorrelation,
    `k / (n_T + k - 2)` for `k` values;
  - the truncated normal for a static coefficient;
  - adaptive quadrature over three steps, with and without a tie;
  - rejection from the batch posterior for two channels;
  - and a channel whose effect is −0.5, held positive, whose level lands near a fit without the
    channel.

  Twenty-one mutations each fail a test. Single-site updates, planned first, did not mix on a
  drifting coefficient.

### Changed

- **Every Γ names its model.** CHC's `Γ` is the marginal sensitivity model's (Tan 2006), and
  Rosenbaum's, the one matched-design analyses report, is another model's. `Prescription.report()`
  prints `gamma* ... (marginal sensitivity model)`, `BarrierConstraint`'s refusal of `gamma < 1`
  says whose level it is, and so do the demos that print a `Γ`. The report also states the `gamma`
  the barrier's certified steps were counted at, which it left out, so the steps read as if no
  confounding had been priced; `DecisionCertificate.gamma`, the JSON's `certificate.gamma` and the
  certificate's log record carry it, `None` where no bound was audited. `docs/concepts/gamma.md` gives the
  bracket, Rosenbaum(Γ) ⊆ MSM(Γ) ⊆ Rosenbaum(Γ²) (Zhao, Small and Bhattacharya 2019), so a study
  insensitive to Rosenbaum's `Γ = 5` covers the MSM only up to `√5`; Rosenbaum and Silber's
  amplification; and the benchmark's two limits: it measures the treatment side alone, and nothing
  formal ties an unobserved confounder to an observed covariate. `tests/test_gamma_benchmark.py`
  holds the bracket on a binary confounder: fed the confounder, `benchmark_gamma` reports its MSM
  `Γ`, not Rosenbaum's, which lies between that and its square, and the `Γ` a known-null outcome
  needs rises from 1 with the confounder's pull on the outcome to that MSM `Γ` when the outcome is
  the confounder.
- **`just test` runs on the machine's accelerator.** It installs into `.venv` the extra the NVIDIA
  driver and GPU call for -- `cuda13` from driver 580 on a GPU of compute capability 7.5 or newer,
  `cuda12` from driver 525 -- and the suite runs on the GPU. `just sync` builds `.venv` the same
  way; `just test-cpu`, which `just check` runs, pins the CPU CI tests on. The `cuda` dependency
  group, `.venv-cuda` and `just test-gpu` are gone. `tests/conftest.py` turns JAX's preallocation
  off, so the workers share the card, and computes float32 products in float32 rather than
  TensorFloat-32.
- **`ty` checks each interpreter at its own version.** `[tool.ty.environment] python-version` was
  3.11, which had ty read the development environment's NumPy 2.5 stubs, written for 3.12 and
  later, on a branch never written for them: from ty 0.0.67 it rejected `.min()` on a float64
  array, eight times. It is now 3.14, `.python-version`'s, and CI's lint legs and
  `just types-matrix` pass their own; the 3.11 leg holds the floor.
- **Dependencies relocked at their latest**: jax 0.11.2 (0.10.2 on 3.11), NumPy 2.5.3 (2.4.6),
  SciPy 1.18.1 (1.17.1), ruff 0.16.9, ty 0.0.84.

### Notes

- **What the media-mix plans are worth against the tools, on Track M v2.** causaldyn-bench draws
  worlds from Heusch's (2026b) generator, which CHC did not write, has each arm read the same geo
  lift tests and plan a quarter's budget within a box, and scores each plan's regret per euro of
  the budget against the best plan in the box, carryover included. Every comparison was
  pre-registered before its scored run, paired over the same worlds, with a 95% Student-t
  interval; the arms' fits use each tool's own defaults and optimiser.
  - Against PyMC-Marketing, on 200 drawn worlds: a tie, CHC's regret less PyMC-Marketing's
    +0.0020 [-0.0110, +0.0150]. The gate set before the run, CHC's regret below it, is not met, so
    media mix is this release's example, not its theme. On 100 reference worlds PyMC-Marketing's
    regret is the lower, by 0.0163 [0.0032, 0.0295].
  - Against Meridian 2.1.0 (a national model with the tests as its ROI prior, planned by its
    `BudgetOptimizer`): CHC's regret is lower by 0.0697 [0.0540, 0.0855] on the 200 drawn worlds,
    on 153 of them, and by 0.0591 [0.0452, 0.0730] on the reference worlds. Meridian's plans stay
    near the status quo: 24 of its 600 channel-plans on a bound of the box, the best plan's 347.
  - Against Robyn 3.12.1 (the tests as its calibration, its own model selection, planned by
    `robyn_allocator`), on the first 100 drawn worlds: lower by 0.1815 [0.1343, 0.2287]. Robyn's
    own regret is above the status quo's there, by 0.0458 [0.0115, 0.0801].
  - Against the status quo, on the drawn worlds, lower by 0.1594 [0.1367, 0.1821]. Against the
    same channels planned with nothing carried over, lower by 0.0253 [0.0086, 0.0420]; on the
    reference worlds, whose best plan is a corner, that plan's regret is the lower, by 0.0247
    [0.0118, 0.0376].
  - CHC's reading of the tests left the scale interval open above on 554 of 600 channels, the
    tests not having read where the curve bends, so its plan reads the family's shape past the
    spend the tests moved.
- **Every module this release adds ships experimental, and `dlm` stays so.** The tier table has
  them wait on an external media-mix generator, and there the comparison with PyMC-Marketing was
  a tie.

## [0.9.0] — 2026-09-30

### Added

- **A check on what the logger read** (*experimental*, ADR 0028). `prescribe` asks the panel it
  fits, and `Prescription.evaluate` the panel it evaluates, whether the levers read anything but
  the states and their recorded parents: a column the graph says no lever causes, a driver, or the
  past. `Prescription.logger_check` and `PlanEvaluation.logger_check` hold the answer, a
  `LoggerCheck`, and `Prescription.report()` prints it. A rejection is logged as a warning
  (`chc_event="logger_check"`) and changes nothing else.
  - **`chc.independence.gcm_test`** is the test: Shah and Peters' generalised covariance measure
    over every pair at once, with in-sample regressions on the monomials of the conditioning set,
    sums within each period, and sign changes over the periods. A column the conditioning set
    determines is left out.
  - **Why the periods, not the units.** When the logger read the state and fresh noise, each
    period's sum is a martingale difference, however the state is autocorrelated, and noise the
    units share stays inside it. Over 1000 panels a case, it rejected 4.3-6.9% at 5% on one run
    of 4000 steps, on one or five geos over 104-260 weeks, and on 30-300 units over 10-20 periods,
    shared shocks included. Clusters by unit rejected 26.6% on five geos, and 51.0-88.2% with a
    shared shock; cross-fitting by unit 16.4% there, by time 13.8% on one geo; the GCM over rows
    19.6-85.2% with a shared shock (500 panels a case, `scripts/bench_logger_check.py`).
  - **What a pass means.** `detectable` is the partial correlation each pair would be caught at
    eight times in ten. The statistic normalises itself, so it is read through Student's t on the
    periods' sums: over 10-40 clusters it was caught 77-82% of the time there, where a normal
    reading gave a value caught 63-74% of the time.
  - **What a flag means: a premise failing, not a measured cost.** On the lifecycle test's market,
    400 panels a case, a logger that chased demand was flagged on every panel while the estimate's
    mean error stayed within 0.71 of its standard error and the interval still covered. One that
    kept half its last incentive was flagged too, and the interval at `model_error=0` covered
    91.2%.
  - **What a flag buys against a wrong graph** (causaldyn-bench's Track Q, nine worlds of 200
    panels). Its size there was 0.046 over 1600 panels planned on the true graph. Read as a stop,
    it removed silent failures beyond chance on one error of eight: a persistent input the graph
    omits, which the lever's own past carries. It does not see the same input drawn afresh, since it
    tests only the columns the graph names, a mediator the graph makes a parent of the lever, or a
    collider with a latent parent; and where it flags a harmless error it refuses sound plans.

- **`chc.dlm`: a discount dynamic linear model** (*experimental*, ADR 0022). West and Harrison's
  model, with blocks for a level or trend (`Polynomial`), Fourier seasonality over a period that
  need not be an integer (`Seasonal`) and random-walk coefficients on regressors (`Regression`),
  each with its own discount. `forward_filter` learns the observational variance (Normal–Gamma,
  with a variance discount), returns the one-step Student `t` forecasts and their log-likelihood,
  takes missing steps as `NaN`, and applies and logs a feed-back intervention at a named step.
  `smooth` and `backward_sample` give the retrospective states; `forecast` the `k`-step ones;
  `monitor_evalues` e-values of the one-step errors for `chc.gate.DriftAlarm`. NumPy in float64.
  - **Component discounts combine additively by default**, as West and Harrison's do: each block's
    own covariance is inflated and the covariance between blocks is left alone.
    `form="multiplicative"` inflates by `D P D`, which with equal discounts is the single discount.
  - **The smoother states each covariance in the units `E[V_t | D_T]`**, not the `S_t` the filter
    had at `t`: `n_T S_T / (n_T − 2)` with a fixed variance, one quadrature a step with a moving
    one. Its moments are those of `backward_sample`'s draws exactly, including the lag-one
    covariances a period's total needs.
  - **`forecast` holds the first step's evolution variance by default**; `"compounding"` applies
    the discount at every step, 3.854 times the state variance 52 steps ahead at `delta = 0.95`.
    Under the multiplicative form it refuses to hold a `W = D P D − P` that is not a variance.
  - **An idle regressor winds up.** Its coefficient's variance grows by `1 / delta` a step while
    the regressor is zero, 14.4 times over 52 weeks at 0.95, and a long run is logged
    (`chc_event="dlm_windup"`). `Regression(hold_when_idle=True)` discounts only the steps whose
    regressor is non-zero.
  - **Checked** against PyBATS 0.0.5 (the filter to 2.7e-16; `hold_when_idle` to 1.7e-16 once
    PyBATS's reading of the previous step's regressor is matched) and statsmodels' fixed-`W` level
    at steady state (2.8e-7), each in a throwaway environment; `validation/discount_dlm.mac`; and
    35 tests, among them the smoother against a batch Gaussian posterior built independently.
  - **What the bench found** (`scripts/bench_dlm.py`, 500 series per world, 90% intervals): the
    one-step forecasts cover 0.897 of data drawn from the model and 0.902 on random-walk
    coefficients. A channel's contribution over the last 13 weeks, with the discounts picked by
    one-step likelihood, covered 0.782 and 0.770: the likelihood picked the coefficients' discount
    at 0.95 or above in 450 of the 500 series, and fixed at 0.85 or 0.9 it covers 0.884–0.898.
    Averaging over the grid by likelihood covers 0.83. A period's return reported from the
    likelihood's pick alone is too narrow.

- **`fit_causal_residual(channel_degree=...)`: a channel whose feature degree is not the drift's
  (D29).** `None`, the default, keeps one basis for both, and the default fit is the same to the
  bit. `0` fits the constant channel §18/§19 cover beside a drift of any degree: `n m`
  coefficients where the affine channel has `n m (n + 1)`, and as many fewer tangents in the `rk4`
  fixed point. `ControlAffineResidual` carries it; `control_channel` and `closed_loop_jacobian`
  read it.
  - **Why.** An affine channel is as accurate as a constant one only where the log is centred. On
    eight logs of `ZoneMarketSystem`, against one RK4 period's response
    (`scripts/bench_channel_degree.py`), the constant channel was 3.6% (linear matching) and 4.6%
    (harmonic) off in relative RMS wherever it was read. The affine one was as close at the logs'
    mean state, 16% off at the do-nothing point, and 159% and 123% at `x = 0`, where
    `Prescription.reach` reads the channel's constant term.
  - **The default does not move.** `dynamics_id` is in the stable tier, and what a constant channel
    does to the tube, the regret bound and the marketing-mix case study has not been measured.

- **An installation page.** Every build JAX offers, installed beside chc: CPU, CUDA 13 and 12 from
  wheels or from a local toolkit, TPU, ROCm, Intel, conda-forge and nightlies, with how to check
  the device. And what changes for chc on an accelerator: float32 products in TensorFloat-32 on
  Ampere and later unless asked otherwise, a key's normal draws equal across devices only to
  rounding, the NumPy modules staying on the CPU, and JAX's preallocation of 75% of the card.

- **`AffineSchedule`: a plan evaluated from logs may change with the step (ADR 0023).**
  `AffineSchedule(gains, offsets, covariance)` is `u_t | x_t ~ N(gains[t] x_t + offsets[t],
  covariance)` for the `H` steps of `gains (H, m, n)`, and `AffineSchedule.open_loop(actions,
  states)` builds a prescription's kind, every gain zero. `certify_evaluation` and `evaluate_plan`
  take one for `"pdis"`, over the episodes' horizon, which is the schedule's by default.
  `"mis"`, `"dr"` and `"fqe"` refuse one by name: each evaluates a stationary loop's average cost,
  and a schedule ends.
  - **The weight's moment is carried forward.** The recursion carries the unnormalised law of the
    state along the starred loop, so one pass serves every horizon when the loop changes with the
    step; the backward one needed a loop that does not. A policy is evaluated as the schedule that
    holds it, and its certificate is unchanged: CE1 still escapes at `h = 6`, CE3's moment is
    still 8.134660321708, and the two-state loop still certifies `H* = 7, 15, 23, 31`. On 80
    random schedules the moment matches the whole-trajectory integral to a relative 1e-9.
  - **A target per state.** `"pdis"` scores each step against its own row of an `(H + 1, n)`
    `x_target` (ADR 0006); no step reads the last. The stationary methods still refuse one.
  - **Checked** by a ramped feedback schedule and an open-loop one against a moving target: over 60
    replicates of 3000 episodes each, the interval covers at least 0.85 of the time and the mean
    error is within three standard errors of zero; the smoothing correction is exactly
    `tau^2 sum_t tr(R + B' P_{t+1} B)` over the schedule's own gains.
  - **Not built:** a finite-horizon FQE, which would evaluate a schedule where every weight is
    refused.

- **`Prescription.evaluate(panel)`: a prescription is evaluated from a later panel before it is
  deployed (ADR 0023).** It hands `evaluate_plan`, by `"pdis"`: the windows of `H + 1` consecutive
  periods of each unit, cut back from its latest period; the plan's actions as an open-loop
  `AffineSchedule`; the plan's cost; and the plan's model over one step, linearised at the
  windows' mean state and action, with the covariance of its one-step residuals as the noise.
  - **It refuses** a plan whose levers were logged on a column outside its state, since importance
    weights need the logger's propensity given that column and no policy of the state is that, and
    a plan made against driver forecasts, whose plant changes with the step. What the levers were
    logged on is their parents in the graph, or the covariates an asserted adjustment names, not
    the adjustment set: the set also holds a covariate that only moves the target, and the logger
    never read that one.
  - **Checked** from the top level alone (`tests/test_lifecycle_loop.py`): on a linear-Gaussian
    market with a randomised incentive, a three-step plan made from one panel is certified from a
    later one, and its interval covers the plan's value on the true market in the test's draw; the
    value is `evaluate_plan`'s on the same windows to a relative 1e-9. A linear model's
    linearisation is its own RK4 step to 1e-14, and a nonlinear one's Jacobian matches finite
    differences at the windows' mean. Nine mutations of the bridge, all caught.
  - **Scope.** Windows cut from one unit follow each other, so they depend on one another through
    the state, which the interval does not see. The deployment gate is not connected: it takes
    decisions whose rewards do not depend on earlier ones, and a plan over a horizon on a plant with
    memory breaks that.

- **`chc.misspecification`: whether a plan pays for its model class being wrong** (*experimental*,
  ADR 0024). `misspecification_cost(plan, reference, alternative)` reads two fits of one class on
  one log, such as an unweighted fit and one weighted by the state, and prices their difference `d`
  in the plan's regret: `(d' W d − tr(W S)) / 2`, with a standard error. `W` is the regret's
  curvature in every fitted parameter at the plan, and `S` the difference's covariance, summed
  from the two fits' rows. When the class holds the truth, `d = 0`, and `p_value` is the chance of
  the quadratic reading at least as large, by Imhof's inversion of its chi-square mixture.
  `unseen` counts the directions the plan weighs that the log's actions never moved.
  - **The drift is priced with the channel.** The drift is fitted on what the channel leaves of
    the rate, so two fits whose channels differ have drifts that differ too.
    `CausalPlan.decision_weight` prices the channel alone: on logs whose actions averaged −1, 0
    and +1 it read 0.14, 0.44 and 2.8 of the regret between the two fits' plans. The quadratic in
    every parameter read 0.49, 0.54 and 0.49, and 0.74–0.78 and 0.89–0.91 at three tenths and a
    tenth of the difference (`scripts/bench_misspecification.py`).
  - **Calibrated over whole logs** (200 logs of 4000 rows). With the class holding the truth, the
    test rejected 1.0%, 6.0% and 11.5% at 1, 5 and 10%. With it missing, the cost fell within
    1.96 standard errors of its value on 400 000 rows in 0.915 of the logs. At 5% it caught 13%,
    30%, 78% and 97% of logs whose channel moved with the state at slopes 0.005, 0.01, 0.02 and
    0.03.
  - **On the zone plant** (0.9.0's verification). Where the class held, it rejected 0.5%, 3.25% and
    7.5% of 400 logs at 1, 5 and 10%. An incentive that recruits less the more drivers are idle
    moves the channel with the state. As that saturation went from 0.1 to 0.8, the power at 5% rose
    from 5% to 32%, and the regret between the two fits' plans tripled. Trips bent to the harmonic
    law left that regret, and the test's rate, where they were. Planning on the unweighted fit lost
    0.38–0.51 against the truth at every setting: the error both fits share, which the gate does
    not price.
  - **What it cannot see.** On a log whose second action was always twice the first, it read
    `p = 0.33` while the plan lost 0.55 against the truth, and `unseen` reported two directions
    the plan weighs that the log never moved. Held to the log's ratio, the plan had none and lost
    `5e-6`.
  - **Not in `prescribe`'s JSON**, whose schema changes once, at 1.0. It refuses fits that carry
    drivers, and whatever `decision_weight` refuses.

- **`fit_causal_residual(influence=True)`, and `CausalDynamicsFit.influence` and `.unmoved`.**
  `influence`, `(N, n, p)`, is each transition's share of the error in every fitted parameter when
  the whole log is drawn again: the channel's through the moment's residual, the drift's through
  the channel and through its own regression's residual. It is off by default, and the fit is the
  same either way. Under Euler its channel block gives `channel_error` to 1e-9. Under `rk4` it also
  carries the drift's residual into the channel, which `channel_error` leaves out.
  `unmoved`, `(p, r)`, is on every fit: the directions of the channel that the log's actions,
  less what the covariates' features predict of them, never moved, each with the drift
  regression's response to it.
  - **Why every fit carries it.** A log whose actions the covariates determine, as a deployed
    plan's own may be, has no data on the channel, and the ridge sets it. On such a log, in
    float64, the fit was identified and read the channel as `0.0009 ± 0.0013` against a true 0.8.
    `unmoved` is what says the log cannot tell.

- **`randomisation_test` and `randomisation_interval`: a switchback read off its own
  randomisation** (*experimental*, ADR 0025). `read_switchback`'s intervals are asymptotic in the
  run's length. `randomisation_test` tests the sharp null that the lever moves no reading by
  drawing the design's schedule again: every schedule of a block design up to 2^14 of them,
  otherwise `draws`. Its statistic is the reading's `estimate / se`. It is exact at any number of
  blocks and whatever the plant's memory, given that the data were read: the schedules the reading
  refuses are not part of the reference. `randomisation_interval` inverts it under the working
  model's joint null of persistence and channel, over a range of persistence the caller gives,
  since a null that names the effect alone is not sharp under carryover. Both join the top level,
  and so does `MarkovDesign`, which they take.
  - **Where Wald fails** (`scripts/bench_switchback_randomisation.py`, on the working model). At
    `a = 0.8` the block difference's Wald interval rejected a true zero in 17.2%, 11.9% and 7.2%
    of the runs over 6, 8 and 12 blocks; the test rejected 3.6%, 5.2% and 4.6%. Where Wald covered
    0.886 to 0.919 (8 blocks, a steady state over 60 periods, a memory of 0.95), the interval
    over a range holding the truth covered at least 0.986, and at the true memory 0.938 to 0.956.
    The price is width: at few blocks and a long memory the exact interval is mostly unbounded.
  - **The memory is part of the null.** Without it, the plug-in's interval covered 0.53 of
    `tau_3` and none of the steady states.
  - **Against pyfixest's `ritest`** on an i.i.d. lever: the statistic agreed with its HC1 t to
    4e-15, and the p-values within the permutations' noise.
  - **Scope.** The interval needs a first-order state per zone, and imputes each zone from its own
    lever; the test's null of no effect anywhere needs neither.
- **Inference for a staggered design, through diff-diff** (*experimental*, ADR 0026). The `did`
  extra is `diff-diff>=3.12,<4` (MIT), and the `dev` group holds it, so CI runs its tests.
  `chc.did.callaway_santanna_inference` takes `callaway_santanna`'s arguments and returns an
  `EventStudyInference`: the library's own estimates, with diff-diff's multiplier bootstrap around
  them, which draws whole units. It gives standard errors and a uniform band over the event study,
  and the overall ATT's standard error and interval. `EventStudyInference.robust_interval(m)` is
  Rambachan and Roth's smoothness restriction for the event study's average effect after
  treatment, from diff-diff's HonestDiD.
  - **diff-diff must reproduce the estimates.** Its cells, event study and overall ATT are checked
    against `callaway_santanna`'s to `1e-9` of the largest effect before its bootstrap is read, so
    a release that changed an estimand stops the call instead of moving the intervals.
  - **HonestDiD reads the analytic fit's covariance.** diff-diff's bootstrapped event study carries
    none, and HonestDiD then takes its effects as independent: in an exploration, `Delta^SD(0)`'s
    interval covered 0.68.
  - **What the bench found** (`scripts/bench_did_inference.py`: ten periods, three cohorts and
    never-treated units, AR(1) errors, 1000 panels a case, at 5%). The overall ATT's interval
    rejected a true null 5.7-6.6% of the time from 100 units, and 6.9-7.8% at 30. The band held
    from 300 units only, rejecting 6.4-7.2%; at 100 it rejected 7.9-8.7%, at 30 21-24%.
    `robust_interval(0)` covered 0.95 at 300 units, 0.92 at 100 and 0.78-0.79 at 30.
  - **Against R's did 2.5.1 and HonestDiD 0.2.8**, in a scratch library, on one panel of 300
    units: the cells, the event study and the overall ATT agreed to 6e-15, the analytic standard
    errors to 4e-15, and the smoothness interval to 1e-3. The relative-magnitudes restriction is
    not exposed: diff-diff 3.12 disables the paper's hybrid, and its interval was 0.55-0.72 of R's
    width on that panel.
  - **16 tests**, among them `robust_interval` against R's on a panel drawn from numpy's frozen
    `RandomState` stream.
- **Inference for a synthetic control** (*experimental*, ADR 0027). No extra.
  `chc.scm.synthetic_control_inference` takes `synthetic_control`'s arguments and returns a
  `SyntheticControlInference`: the estimate, Abadie, Diamond and Hainmueller's in-space placebo
  p-value, and the hull of the constant effects Chernozhukov, Wüthrich and Zhu's conformal test
  does not reject.
  - **The placebo is built as ADH built it**: every unit's synthetic control from all the others,
    so the test is exact when the treated unit was drawn at random. diff-diff, which carries both
    tests, leaves the treated unit out of every placebo's donor pool. On the same panels that
    construction rejected 0.5-1.5 points more under no effect, and the panels where only one of
    the two rejected ran 10 to 4 and 18 to 3 its way.
  - **Both tests are owned, over the exact weights.** diff-diff is the tests' oracle: the
    conformal p-value equals its `conformal_test`'s at 25 effects, and the interval ends where its
    test starts to reject. Its Frank-Wolfe needed 200 000 steps to converge where the weights here
    are exact.
  - **What the bench found** (`scripts/bench_scm_inference.py`: 20 periods before treatment and
    5 after, 1000 panels a case). With the treated unit drawn at random, the placebo rejected a
    true null 3.8-4.7% of the time at 5% with 19 donors, and 9.2-9.6% at 10%. The interval covered
    the effect 97.2-98.4% of the time at `alpha = 0.05` and 93.1-94.0% at 0.10, above the test's own
    levels on 25 periods, 4% and 8%. With the treated unit chosen as the one its donors fit best,
    the placebo rejected 27.8% at 5% and the interval covered 81.7% at 0.10: neither test holds for
    a design that picks its test market.
  - **11 tests**, among them the ranks' exactness with each unit treated in turn, which diff-diff's
    construction fails on the same panel. Nine mutations caught.

### Changed

- **The suite runs over worker processes, and on the GPU from an opt-in group.** `pytest-xdist`
  joins the `dev` group. `just test` runs the tests over four worker processes on the CPU, each
  file in one worker; `just test 0` runs them in one process, as CI does. A `cuda` dependency
  group holds JAX's CUDA 13 wheels, Linux only: the package does not depend on it and CI never
  installs it. `just test-gpu` runs the suite on the GPU from its own environment, `.venv-cuda`,
  since in `.venv` the plugin would load its CUDA libraries into every CPU process. How much time
  the workers save has not been measured on a quiet machine.

### Fixed

- **A replanning loop that holds a bound compiles once.** With `hold_constraints=True`, `prescribe`
  built each bound's margin as a closure, and the barrier made of them was a static field of the
  model the held solve compiles. The compile key therefore changed at every call, even with the
  same bounds, and every call compiled the barrier's check and the penalised descent again: two
  programs and about 4.5 MB a call, which the process kept. A week of half-hour calls on the
  BOPTEST building grew a process by about 1.5 GB. A margin is now a module whose bound is an
  array, so a bound that moves between calls is a value, not a program.
  - On a surrogate of that building, from the 12th call to the 144th, the loop compiled nothing
    and its resident memory rose 14 MB. Before, it compiled 264 programs and grew 600 MB.
  - All 144 schedules came out the same, bit for bit, in float64: 2304 actions, 305 of them
    inside the box.
  - A test counts the programs compiled by two calls after a first, and fails on the closures.
- **`synthetic_control` and `augmented_synthetic_control` reach the synthetic control's optimum.**
  Their donor weights came from 5000 steps of projected gradient, which stopped short of it. Over
  50 panels of each design, the pre-period error ended up to 8% above its minimum and the weights
  up to 0.21 from the optimum's. The overall effect moved by up to 0.022 on the tests' 30 donors
  and 25 periods, and by up to 0.13 with 80 donors and 30 periods. The weights now come from one
  non-negative least squares, exact to rounding: the synthetic control is the point of the donors'
  hull nearest the treated unit, and Lawson and Hanson's active set finds it in finitely many
  steps, at most `steps`. They no longer depend on the outcomes' units or origin. Where several
  weightings fit the pre-period equally well, the one returned can differ from before.

### Notes

- **What 0.8.0's robust `channel_error` costs, now timed on a quiet machine.** 0.8.0 shipped it
  untimed.
  - Under Euler, a fit takes 3.5–3.7 times as long once compiled: 0.046 s against 0.170 s on a
    4000-row log with degree-4 nuisances, and 0.056 s against 0.198 s at 16 000 rows. A process's
    first fit, compile included, takes 1.6 times as long (2.4 s against 3.8 s).
  - Under `rk4` the fixed point dominates, and a compiled fit did not move. A first fit got 12–14%
    faster, because the homoskedastic error it dropped compiled a path of its own.
  - The fit's changes since then (the constant channel beside an affine drift, and `unmoved` on
    every fit) add 7–9% under Euler and at most 2% under `rk4`.
  - How it was timed: the three versions alternated over six rounds, one process each, in float64
    on the CPU of one laptop.

## [0.8.0] — 2026-09-29

### Added

- **`chc.evaluation`: what deploying a plan would cost, from logs of another policy, certified
  before any cost is read.** `evaluate_plan(logs, plan, method, plant=..., cost=...)` estimates
  the plan's value with an interval. Four methods:
  - `"pdis"`: per-decision importance sampling over episodes;
  - `"mis"`: marginalised importance sampling on the stationary laws;
  - `"dr"`: MIS with the model's relative value as a control variate;
  - `"fqe"`: fitted Q evaluation with quadratic features.

  First, `certify_evaluation` reads the model and the two policies, never a cost, and gives the
  exact second moment of the weights the method needs, the effective samples it predicts, and the
  margin of each condition that keeps it finite. When the certificate refuses, `evaluate_plan`
  raises `InfeasibleEvaluation` naming the condition. Scope: every number is exact for a
  linear-Gaussian loop, `LinearGaussianPlant`, and an affine plan, `AffinePolicy`, and no more.
  - **The certificate** is the lab's, corrected by an independent verifier, whose loops are now
    tests:
    - The trajectory moment runs an exact recursion from the episodes' own initial law. A loop
      that passes the closed-form small-gain test and the one-step gate is infinite from `h = 6`
      when it starts from the logger's stationary law. The recursion matches an independent
      whole-trajectory integral to 1e-9 on 80 random loops.
    - The stationary condition `2 Sigma_b^z - Sigma_pi^z > 0` is split into a state and an action
      margin. The one-step gate is neither necessary nor sufficient for it, and the tests hold a
      loop for each direction.
  - **The value reported is the deployed plan's.** A deterministic plan has no density, so the
    weights evaluate it smoothed, and smoothing costs exactly `tau^2 tr(R + B' P B)` a step. The
    model's value of that is subtracted, and also carried in the interval, times `model_error`
    (default 1), because its error is first order in the model's. Every estimate reports the share
    of the weighted value the model removed. `tau` minimises the predicted mean squared error of
    the reported value among those the certificate passes, one rule for every weighted method.
  - **The loop `off_policy_value` misjudges.** It reads 2.92 for a deployed cost of 5.76, and its
    overlap flag says nothing is wrong. Here `"mis"` and `"dr"` refuse it by the state margin,
    `2 R_x - P_x = -1.34`. `"fqe"`, with a restricted chi-square of 3.30, returns an interval that
    covers 5.76 and not 2.92.
  - **Coverage**, 500 replicates on a two-sided market loop, with the model fitted to each
    replicate's logs (nominal 0.95, Monte Carlo SE 0.010). With the model's correction trusted:
    `"mis"` 0.940, `"dr"` 0.942, `"fqe"` 0.942 and `"pdis"` 0.968. At the default
    `model_error = 1`: `"mis"` 0.970, `"dr"` 0.972 and `"pdis"` 1.000. The default over-covers
    here because this model is right, and it counts the whole correction as unverified. The loop
    is CHC's own.
  - **The stationary interval's degrees of freedom are read off the batches the weights used.**
    It is Student's `t` over 40 batch means with Satterthwaite's `(sum_k s_k)^2 / sum_k s_k^2`,
    `s_k` each batch's sum of squares, and every stationary estimate reports it as
    `degrees_of_freedom`. On `MountainCarContinuous-v0` linearised at its valley floor, with a
    lightly damped logger and a plan whose states are ten times narrower than the logs', the
    weight sits in a few of the logger's passes through the floor, and the median degrees of
    freedom are 6 to 8. There a fixed `t_39` covered 0.916 (`"dr"`) and 0.890 (`"mis"`) of 500
    replicates, with the model fitted; Satterthwaite's covers 0.954 and 0.930. `"mis"` is still at
    the edge of two points (`scripts/bench_evaluation.py valley`).
  - `off_policy_value` is unchanged: it is the one-step estimator, and its docstring now points
    here. The design record is `docs/adr/0009-evaluating-a-plan.md`, and the coverage campaign is
    `scripts/bench_evaluation.py`.

- **`chc.gate`: a deployment gate that can be read at any time.**
  `DeploymentGate(plans, config).update(batches)` runs a candidate policy in shadow of the
  baseline, per zone, and after every batch returns `"deploy"`, `"shadow"`, `"experiment"`,
  `"hold"` or `"rollback"`. `mode(zone)` says how to log the zone's next batch.
  - **The guarantee holds at every read**, including one chosen by looking at the data. The
    expected share of wrong DEPLOY decisions across zones is at most `alpha`, and each HOLD for
    harm or ROLLBACK is wrong with probability at most `alpha_harm`. Each verdict is an e-process
    over the logged propensities, a mixture over constant bets. Across zones, e-BH runs over
    e-values that freeze when their zone stops gathering. A drift alarm, e-Shiryaev–Roberts over
    e-values the caller supplies, holds a zone and restarts its evidence, or rolls it back.
  - **Its conditions are in the docstring:** propensities logged at decision time, no spillover
    between zones, no carryover, and rewards in `[0, 1]`. Read after every decision, a z-test
    deploys a candidate that sits exactly at the margin on 28 of 100 paths. The gate deploys it on
    none.
  - **It takes propensities, not weights**: the candidate's, the baseline's, and the one logged
    when the action was drawn. It computes the weights itself, so none can arrive clipped the
    wrong way. It refuses a batch whose logged propensities are not those of the policy the zone's
    mode asked for.
  - **`DecisionLog` is what each decision records**, versioned: the action as applied, the
    propensity computed when it was drawn, a flag for a clipped action, and the Gaussian dither as
    drawn, which on a clipped decision is the draw rather than what the clip left of it.
    `DecisionLog.from_records` reads stored rows back, JSON lines or a table's, and refuses a record
    with no version, with another, or without a field, rather than filling one in.
    `ZoneBatch.from_log` takes the logged propensities from it, and `dither_draws` refuses a clipped
    decision. The stored form survives JSON bit for bit. The design record, with what a new version
    would require of stored logs, is `docs/adr/0015-what-a-logged-decision-records.md`.
  - **EXPERIMENT** is chosen when shadow cannot reach a verdict at `min_effect` within the horizon,
    and the mixture `(1 - rho) baseline + rho candidate`, which bounds both weights, would gather
    evidence faster. The speeds come from a two-point growth bound that is exact and minimax.
  - **The lab's eight-zone closed loop is reproduced verdict for verdict** over 400 replications
    (`scripts/bench_gate.py`). At `alpha = 0.10`, the FDR is 0.0075 when every zone is null and
    0.0055 when half are. Power is 1.000, and no deployment was rolled back. The design record is
    `docs/adr/0010-a-deployment-gate.md`.

- **`chc.gate`: a channel-drift monitor read off the logged dither** (*experimental*).
  `channel_drift_evalues(log, residual, dither_scale=, radius=, residual_scale=)` returns, per
  decision, e-values for "every entry of the one-step channel lies within `radius` of the model's".
  `DriftAlarm(arl)` turns them into an alarm, and `ZoneBatch(drift=...)` into the gate's HOLD or
  ROLLBACK.
  - **Each column is an exact e-value, whatever the model gets wrong in the drift, the noise law or
    the policy.** With `xi` the logged dither over its scale and `r` the residual moved to the
    radius's edge, `E[exp(theta r xi - theta^2 r^2 / 2) | c] = 1 / |1 - theta k|`. It is derived in
    `validation/dither_drift_evalue.mac`, its algebra is proved in
    `proofs/dither_drift_evalue.v`, and every column's mean is checked by Monte Carlo.
  - **Measured on the lab's plant** (`scripts/bench_drift.py`, 300 paths), whose model has the
    drift wrong and whose noise is Laplace. On an unchanged channel the alarm's run length is at
    least 3.23 times its target at `10^3` and 5.60 times at `10^4`, and 3.46 and 5.40 times with
    the drift model off by a further 0.15. Without the identification radius it falls to 0.96 and
    0.36. A channel at 1.4 instead of 1.07 is caught in 259 and 456 decisions on average. That is
    1.56 and 1.37 times an oracle that knows which entry moved, which way and at what rate.
  - **A plan whose actions clip is watched as it is.** A clipped decision is read with its draw,
    and the residual at the action as applied. Its e-value's mean is then
    `1 - (Phi(u2) - Phi(u1)) (1 - 1/s)`, `s = 1 - theta k`: at most 1 inside the radius, exactly 1
    on its edge whatever the clip, and at least 1 past it. The bound holds for any action applied as
    a nondecreasing function of its own draw, such as a saturating actuator. On the lab's plant
    boxed so that a quarter of the decisions clip, the alarm ran at least 2.84 and 4.61 times its
    target, and caught the move in 1.69 and 1.64 times the unboxed delay. Setting the clipped
    decisions' e-values to 0, also valid, caught it on none of 300 paths within 3000 decisions.
    `DecisionLog.dither` is now the draw, before any clip; version 1 has not been released. The
    design record is `docs/adr/0021-watching-a-plan-whose-actions-clip.md`.
  - **Refused:** a log with no dither, a dither whose draws a chi-square test at `1e-9` rejects at
    the stated scale, and a negative radius. `radius` has no default: at 0 the alarm came after
    0.36 of its target.
  - `DeploymentGate` now runs its drift alarm through `DriftAlarm`, and its verdicts are unchanged.
    The design record is `docs/adr/0018-a-channel-drift-monitor.md`.

- **`CausalPlan.decision_weight()`: what an error in the one-step channel costs a plan**
  (*experimental*). If the plant's one-step map is the model's plus `E u`, the plan loses
  `vec(E)' W vec(E) / 2` to the plan that knew `E`, up to a cubic term. `W = J_Eu M^-1 J_uE` over
  the directions the plan may move: the actions off the box, along the binding rows.
  `DecisionWeight.regret(E)` reads it. The entries are the ones `channel_drift_evalues` watches, in
  its order, so a radius or a detected move can be priced in the plan's own cost. Until now `W`
  existed only for `chc.experiment`'s one-shot decision.
  - **Checked three ways.** `validation/plan_decision_weight.mac` derives `W` through the RK4 step,
    on one and two steps and with an action on its bound, against the regret's exact second
    derivative. `proofs/plan_decision_weight.v` proves the envelope identity, and that pinning an
    action or binding a row can only lower `W` (9 lemmas). On a two-state, two-lever plan with a
    binding box and budget, the regret re-solved by SLSQP meets `W`'s prediction with a gap that
    shrinks linearly in `E`, the cubic term's.
  - **It says how far it reaches.** On the validation file's scalar plan the quadratic is within
    10% of the regret only for errors up to 8% of the channel. `weakly_active` counts the bounds
    and rows met with a zero multiplier, where the regret is piecewise and `W` its lower branch, and
    `residual` the stationarity miss of an unfinished solve.
  - **Refused:** a plan held under a barrier, whose condition moves with the channel; one solved
    with pessimism penalties, whose regret has a first-order term; one built by hand; and one whose
    Hessian along its free directions is not positive definite.

- **`channel_move`: how far a deployed plan's channel has moved, read off the logged dither, and
  what that costs the plan** (*experimental*). `channel_move(log, residual, dither_scale=,
  forgetting=1.0)` returns a `ChannelMove`: the plant's one-step channel less the model's, its
  covariance and its effective size. `ChannelMove.price(weight)` reads the move through
  `CausalPlan.decision_weight()` as a `MovePrice` with two parts. The first is what keeping the
  plan loses, estimated without bias, with a standard error. The second is what a plan re-solved on
  the estimate loses on average. Until now the drift monitor could say that the channel had moved,
  and nothing could say by how much.
  - **The estimate is unbiased whatever the model gets wrong in the drift, the noise law or the
    policy.** Each decision's residual times its standardised dither reads the move, and everything
    else adds to the spread, not the mean. The weights forget older decisions at a constant rate,
    so an estimate re-read as decisions arrive follows a channel that moves. The covariance is
    scaled to be exactly unbiased at any weights. The usual `kish / (kish - 1)` read 13% low at
    eight decisions forgotten at 0.7.
  - **Measured on the drift monitor's plant** (`scripts/bench_channel_move.py`, 2000 paths). The
    estimate lay within 0.75 standard errors of a move of 0.07, and its spread was 0.99-1.03 of its
    standard error. Its 95% intervals covered 0.943-0.955 of the paths, and 0.951-0.960 of them
    after the channel moved partway through the log.
  - **Two expectations, not a decision rule.** Re-planning when a log's keep price beat its re-plan
    price lost to the better of always keeping and always re-planning at 30, 100 and 400 decisions
    on a budgeted plan. The logs whose estimate reads a large move are the ones it errs most on.
    Shrinking the estimate, or choosing on half the log, did no better. So no rule ships. Re-read
    the move on the decisions logged after the choice, such as those after a `DriftAlarm`, and the
    re-plan price is the re-solved plan's.
  - **Checked:**
    - `validation/dither_channel_move.mac` derives the identities, the forgetting's worth, the
      prices, their variance and the covariance's scale;
    - `proofs/dither_channel_move.v` proves their algebra (7 lemmas);
    - 24 tests;
    - 24 mutations of the estimator and the prices, all caught.

    The dither check is now one helper shared with `channel_drift_evalues`, and its messages and
    verdicts are unchanged. The design record is `docs/adr/0019-re-reading-a-moved-channel.md`.

- **`chc.experiment`: which experiment a decision needs, how large, and whether to run one.**
  `design_experiment(decision, prior, experiment, budget)` returns an `ExperimentDesign` with:
  - whole units per zone and what they spend;
  - the regret of acting now and after the experiment;
  - the value net of spend, with its Monte Carlo error;
  - a regret bound at `level`;
  - a verdict of `"deploy"`, `"experiment"` or `"abstain"`.

  Scope: a one-shot `ZoneDecision` over `K` zones, linear in each zone's channel, with a quadratic
  cost and a box on the levers. The channels enter as a Gaussian `ChannelPrior`, and the
  experiment as a `ZoneExperiment` of unit costs, noise and probe sizes.
  - **Units go where a wrong estimate costs the decision, not where power is lowest.** The
    decision weight `W = J_bu M⁻¹ J_ub` is the Hessian of the regret in the channel; it is
    averaged over the prior's sigma points. The allocation water-fills the diagonal of `W` at the
    price of information, minimises `uses · regret + spend` under the budget, then rounds down
    without overspending.
  - **A lever pinned at its bound is priced by its Gaussian tail**, so a zone the optimiser never
    moves can still be worth testing. Each design says how far each pinned lever is from
    activation.
  - **Monte Carlo reports; the local model only allocates.** Every regret is measured by drawing
    channels from the prior, simulating the experiment, updating, and re-solving. `model_gap` is
    the local model's distance from that, logged over 25% (`chc_event="design_gap"`). It reaches
    0.52 on a prior half as wide as the channel, while the realised regret stays at 0.96–1.01 of
    the reported.
  - **Measured** by `scripts/bench_experiment.py`, which realises each experiment unit by unit by
    least squares, a path to the posterior independent of the design's own:
    - on the lab's market at one budget, decision-weighted units leave `1.18e-3` of regret, against
      `1.84e-3` for classical Neyman, `1.53e-3` for equal units and `1.61e-3` for equal spend;
    - at the design's own spend on a prior 10% wide, `0.0905 ± 0.0028`, against `0.110–0.120` for
      the same three rules;
    - the realised regret, now and after, is 0.96–1.03 of the predicted on three scenarios;
    - a deploy verdict's bound held on 0.938 and 0.954 of worlds drawn from the prior (nominal
      0.95, inside both Clopper–Pearson intervals), and on 0.952 and 0.989 at a fixed truth.
  - **Not built:**
    - the joint design for correlated channels, a matrix geometric mean the lab measured 6% better;
    - a dynamic decision;
    - the comparison on a marketplace flagship, which waits for a zones-by-time marketplace model.

    The design record is `docs/adr/0011-designing-an-experiment.md`.

- **`chc.switchback`: which switchback to run on a plant with memory, and how to read it, for a
  named effect.** A zone's state remembers what the lever did, so its periods are not independent
  units. `design_switchback(estimands, prior, periods, zones)` plans for the effects a controller
  needs: the channel `b` (`CHANNEL`), the effect `tau_H` of holding the lever on for `H` periods
  (`Horizon(H)`), or the steady state (`STEADY_STATE`). Each effect is reported at the least
  favourable persistence in the prior's interval, with its standard error, minimum detectable
  effect and loss against its own best design. `read_switchback(lever, outcome, estimand,
  analysis)` reads the effect off the data with a standard error from the data. Scope: a
  first-order state per zone, `0 < a < 1`. The plug-in's reading warns when the data reject a
  first-order state, and the plan's variances take the zones as independent.
  - **The design is aligned to the effect.** The plug-in `b_hat S_H(a_hat)` loses nothing to the
    unknown persistence when the design's `A1 = S_H'/S_H`. At two periods that is a Markov design
    flipping with probability `a/(1 + 2a)`. Several effects meet at their minimax, and a floor on
    the number of switches stops the steady state asking never to switch. Under measurement noise
    every effect is read by IV. Without a trusted state model, only model-free readings are
    planned.
  - **The reading.**
    - A heteroskedasticity-robust covariance, with the lags that noise and overlapping sums create.
    - Fieller's interval for the steady state.
    - A block difference in means centred on the midpoint of the earlier on and off blocks. It is
      unbiased at any number of blocks; at eight, the realised-means form reads 27% low. Each
      zone's difference is its own and the zones are weighted alike, and the standard error sums
      the zones' scores block by block, so it keeps what spillover puts between them.
    - A test of the plug-in's first-order state: whether `y_(t-1)` and `u_(t-1)` add to its
      regression. It warns (`switchback_second_state`) when the data reject the state at 1%, and
      warned on 0.8–1.3% of runs on the working model. A lever that alternates every period
      hides a stock it drives from the test, since the stock then alternates with it.
  - **Measured** at `a = 0.8`, over 2000 periods a zone:
    - the lab's reference planner is reproduced to its printed digits;
    - the simulated spread is 0.988–1.040 of the planned standard error, and a test at the planned
      MDE rejects 0.782–0.824 of the time against a planned power of 0.80;
    - the data's intervals covered 0.937–0.959 of 0.95;
    - for `tau_5`, the aligned design's variance is 1.77 times smaller than an i.i.d. design's,
      against 1.69 predicted.
  - **Warnings, not refusals,** for what is outside the model: a second state or a longer carryover,
    drift, spillover and shocks common to zones, a short run near the unit root, few switches. Near
    the unit root (`a = 0.95`, 200 periods), Fieller's interval covered 0.930 where the delta method
    covered 0.877.
  - **Measured on a plant the working model does not describe,** the zone market of `chc.zones`,
    by `scripts/bench_switchback.py`. CHC wrote that plant, so the numbers are by construction. The
    incentive acts through a stock as well, so the state is not first order; half of what a zone
    recruits comes from its neighbours.
    - On the trusted plans the plug-in reads 3% to 14% off. Its intervals cover 0.018–0.79, and the
      first-order test warns on 99.9–100% of runs.
    - The model-free readings are within 0.34% and cover 0.944–0.953.
    - Their plans' variances are the working model's. A test at the planned MDE rejects 0.80 for
      the channel, 0.77 for `tau_2`'s local projection and 0.74 for `tau_5`'s, and 0.43–0.46 for
      the steady state's block difference, whose spread is 1.6–1.7 times the plan's under the
      spillover.
    - The 0.9.0 gate, power within three points of nominal, holds there for the channel, and at
      its edge for `tau_2`.
  - **`restate_mde`: an internal pilot restates the MDE the run can detect.** It reads an effect
    off the first periods of its arm with the plan's own analysis, and carries the standard error
    to the whole arm:
    - a regression's by its rows;
    - the block difference's by its variance over the run's blocks against its variance over the
      pilot's, because the blocks before a zone has shown both settings are lost.

    The multiplier is the noncentral t's, so the run's power at the restated MDE, averaged over the
    pilot, is the plan's. The test at the end and its level are unchanged, and the run is not
    resized. `SwitchbackPlan` now keeps the `alpha` and `power` its MDEs are for. `restate_mde`
    refuses a block pilot with fewer than ten blocks a zone, and one in which a zone showed a single
    setting throughout.
    - **Measured on the market above,** 4000 runs under each matching:
      - The steady state's power was 0.42–0.46 at the planned MDE and 0.79–0.84 at the restated
        one, against the truth.
      - About the reading's own mean, which leaves the reading's bias out, it was 0.75, 0.79 and
        0.80 from ten, fifteen and twenty of the forty blocks. The ten-block shortfall comes from
        the spillover between zones, which the block factor treats as if the centring inflated it.
      - From a tenth of the arm, the channel and `tau_2` held 0.80–0.81, and `tau_5` 0.78–0.79.
    - Checked by `validation/switchback_pilot.mac`. The design record is
      `docs/adr/0020-an-internal-pilot-for-a-switchback.md`.
  - **Not built:**
    - a plan whose variances see a second state or spillover (the internal pilot reads them off
      the run instead);
    - resizing the run from the pilot;
    - a bias-corrected `a_hat`.

    The design record is `docs/adr/0012-a-switchback-for-a-named-effect.md`.

- **`fit_causal_residual(..., weights=...)`: a weight on each transition's channel moment, so a
  channel class that cannot fit every state is fitted where the decision needs it.** `weights` is
  a function of the states alone: it is called with `x` and nothing else, and returns one
  non-negative weight per transition. The nuisances and the drift stay unweighted.
  `solve_channel_moment` takes the same weight per row, and the fit reports `weighted` and Kish's
  `effective_sample_size`.
  - **A weight on the state keeps the moment orthogonal; one that reads the action does not.** On
    exact nuisances perturbed along the covariates, the channel's error goes as the square of the
    perturbation under a state weight and linearly under `exp(u/2)` (slopes 2.19 and
    0.87). A callable that never sees the action makes that structural.
  - **Under a class that misses the truth, the weight chooses the estimand**: the linear fit to the
    true channel under `w s^2` times the log's law of states, `s^2(x)` the variance the adjustment
    set leaves in the action. For a one-shot decision at states drawn from `Q`, with regret
    curvature `kappa` in the channel, `w = kappa (dQ/dP) / s^2` makes the fit the best of its class
    for that decision. On a quadratic channel fitted by a line, four weights landed on their four
    closed-form lines. The decision weight's regret was 1.00 of the class's floor, and the
    unweighted fit's 9.7 times it; with nuisances outside the polynomial sieve, 1.00 and
    7.9 times. Over 100 logs of 4000 rows, the excess over the floor came to 1.16 of
    the prediction from the weight's variance, `tr(G V) / 2n`.
  - **A weighted fit's standard error is robust and carries the nuisances.** Each row's squared
    residual goes through the fit's own linear map, the cross-fitted nuisances included, since a
    weight that loads a few rows loads the nuisances' error at them too. On a log whose noise grew
    as `exp(x)`, over redraws of the noise:
    - weighed by `exp(-x)`, a sandwich on the moment alone came to 0.67 of the spread, and this to
      1.04 (1.02 under `rk4`);
    - weighed by `exp(x)`, this came to 0.93 and 0.85, where an error pooling the noise over the
      rows came to 0.16.

    Over fresh logs of a missed class the decision weight's error came to 0.96 of its spread.
    The unweighted fit's homoskedastic error is unchanged; on those logs it came to 0.40 of its
    spread.
  - **When the class contains the truth,** every weight reads the same channel and only the
    variance moves. The inverse noise, `exp(x/2)` here, is efficient in the limit, at 0.873 of the
    unweighted fit's error. It scattered the channel 0.87 times as far at 64 000 rows, and 1.15
    times as far at 4000, because it loads the tail where the nuisances extrapolate.
  - **Not built.** A weight the library estimates, whether `dQ/dP`, `s^2` or the inverse noise:
    under a missed class its error moves the channel at first order. A weight for a dynamic plan,
    where a weight on the state left 36–178 times the best fit's regret. `prescribe` is unchanged.
    The design record is `docs/adr/0013-a-weight-on-the-channel-moment.md`.

- **`shadow_price_effect`: the global effect of an experiment on a matching market, read off the
  rows' rents in the experiment's own matching.** A treatment given to some of the rows moves the
  prices every row faces, so the treated-minus-control difference an A/B test reads is not what
  treating every row would do. `shadow_price_effect(cost, supply, demand, treated, *, eps)` solves
  the experiment's market with `sinkhorn` and returns a `ShadowPriceEffect`:
  - `effect`, the treated-minus-control difference of the rows' rents, which is the slope of
    welfare in the treated share;
  - its `standard_error` over the assignment;
  - `naive`, the difference an A/B test reads;
  - `second_order_bias`, what `effect` misses the global effect by to second order, with the
    `curvature` that prices it.

  The rows are the randomised units. The other side is randomised by passing the transposed
  market, and rows outside the experiment, such as an idle pool of supply, are priced but not
  counted (`randomised`). `strata`, one label per row fixed before the assignment, post-stratify
  it.
  - **Measured.** The effect equals a five-point difference of welfare in the share, from a solver
    written apart, to 2e-12 relative. It misses the global effect at second order, and at third
    at `p = 1/2`; the naive difference misses at first. Averaged over the Gauss–Legendre pair
    `p = 1/2 -+ 1/(2 sqrt 3)`, it misses at fifth order. Over 400 assignments at shares 0.2 and 0.5
    on six markets, its spread was 0.90–1.06 of its standard error, and 0.39–0.89 of the naive
    difference's.
  - **The curvature is read less the assignment's noise.** The plug-in `eps g' C^+ g` read the
    true `-f''(p)` 1.3–12 times too large on those markets. Less that noise it read 0.71–1.09 of
    it. From one experiment it is noisy, 0.8–5.8 times its value, and at `p = 0.2` the bias it
    prices was 0.4–7% of the standard error. Design at `p = 1/2`, where that term vanishes.
  - **What it does not price** is the part of the bias that shrinks with the number of rows. It
    was under 0.3% of the standard error on five of the markets, and 2–3% on 80 units against 80
    others where demand is short, where at `p = 1/2` it is most of the bias.
  - **Near the LP limit the second-order law fails,** and the bias saturates at first order.
    `nu_hat`, how far the treatment moves the prices across the shares in units of `eps`, is the
    alarm. Above 1, or on a solve whose marginal residual is over `tol`, `second_order_bias` is
    `None`, with the reason, and a warning is logged. Over twenty markets swept towards the limit,
    the law held to 10% in nine cases of ten below 0.5 and to 33% below 1. The assignment's noise
    raises `nu_hat`, so with few rows in an arm it withholds the claim far from the limit too: in
    4–100% of the experiments on 80 units against 80 others.
  - **Post-stratified** by `strata`, one label per row fixed before the assignment, such as the
    rows' types. Each stratum's difference is weighted by its mass, so the mix of each stratum the
    coins dealt either arm no longer moves the effect. On the same markets its spread was 0.52–0.78
    of the plain effect's, and 0.85–1.04 of its standard error. A stratum with fewer than two rows
    in an arm is refused, not merged: merging it into another after the assignment moved the
    effect by 8–24% of the global effect at `p = 0.2`, and falling back to the plain difference by
    5–10%.
  - **`shadow_price_interval`** is the same reading at `eps = 0`, where the exact LP's duals are
    not unique: the range of the effect over the optimal dual face, `[f'(p+), f'(p-)]`, from two
    LPs.
  - **Not built:** the two-sided estimator `f_RS`, whose RMSE was 0.85–1.04 of the
    post-stratified effect's, and which needs both sides randomised and has no standard error; the
    global effect on a secondary metric such as matches; and a design helper. The design record
    is `docs/adr/0014-the-global-effect-of-a-marketplace-experiment.md`.

- **`chc.zones`: the marketplace plant the loop runs on, zones over time, control-affine by
  construction.** Per zone: idle supply, open requests and an incentive stock; an incentive and a
  price as levers, moves from the do-nothing point on `[0, 1]`. An incentive recruits at once
  through `(I - P) diag(recruit)` and late through the stock, and a share `spill` of its recruits
  come from the neighbouring zones on a ring, so the city keeps `1 - spill` of them. A price turns
  away `demand * elasticity`. `ZoneMarketSystem` is parameterised by the do-nothing point: each
  zone's idle supply and open requests, from which the supply level and the demand are derived so
  that it is the steady state (`validation/zone_market.mac`). Experimental, as the plant of the
  marketplace study 0.11.0 pre-registers.
  - **Matching** is harmonic, `mu s q / (s + q)`, or its tangent at the do-nothing point, which
    passes through zero; the two share the steady state.
  - **The logged operator chased the shock.** `sample` moves both levers with each zone's own
    demand shock, which also takes supply off the road, and logs it. Over six logs a fit that
    ignores the shock read the price at −0.71 to 0.21 of one period's response (a price rise
    raising demand in 18 of 24 zones) and the incentive at 0.18–0.39 of it over the city; adjusted
    for the shock, at 0.78–1.16 and 0.90–1.08 zone by zone. `graph()` derives that adjustment.
  - **Bridges.** `zone_decision` is the settled trips as a `ZoneDecision` over the incentives, and
    `linear_gaussian` one RK4 period at the do-nothing point as a `LinearGaussianPlant`. Both are
    exact under linear matching. Under harmonic matching `zone_decision` is first order: 3.5% of the
    move it predicts at an incentive of 0.025, 12.8% at 0.1. `stock_dynamics` hands the stock rows
    to a fit as `known=`.
  - **Scope.** Every number from it is by construction. The logged actions share the period's
    noise through the shock, which an evaluation that weights actions by `u | x` alone assumes
    they do not. Interference runs through supply only. The design record is
    `docs/adr/0017-the-marketplace-plant.md`.

### Changed

- **`channel_error` is robust for every fit, as it already was for a weighted one (D28).** The
  unweighted fit reported the homoskedastic 2SLS sandwich, which pools the noise over the rows. It
  now reports each row's squared structural residual carried through the fit's own linear map, the
  cross-fitted nuisances included, and under `rk4` through the fixed point too. The unweighted fit
  and one weighted by ones report the same error, to the bit.
  - **Why.** On logs whose noise moves with the state, the homoskedastic error read 0.80 of the
    channel's spread under a class that contains the truth, and 0.40 under one that misses it (800
    logs of 4000 rows). The robust error's root mean square reads 0.96 and 1.04 of it. On a
    confounded plant it came to 1.08 of the channel's error against the truth on the adjustment
    path and 1.05 on the IV path (200 logs of 2000 rows), where the homoskedastic one ran
    optimistic. Under `rk4` it carries the RK4 map's gain on the estimate: 1.70 against 1.73
    measured over 200 noise draws.
  - **What it costs.** One log's robust error scatters, by 24% and 40% of its value on those 800
    logs, where the homoskedastic one moved by 2–3%: read it as a scale. Its mean falls 4–6% short
    of the spread at 4000 rows for that reason; at 16 000 rows neither shortfall is distinguishable
    from zero. The `jacrev` through the cross-fit it needs has not been timed on a quiet machine
    yet.
  - **What moves.** `prescribe`'s identification radius and its tube read it. On the marketing-mix
    case study over four seeds the channel's error went from 0.029 / 0.034 / 0.035 / 0.031 to
    0.028 / 0.035 / 0.036 / 0.032. The lift, the confounded arm's share, `drift_error` and the
    certificate (12 of 12 steps; the confounded arm none) did not move, and no test's number did.
    The BOPTEST case study's tube, 0.29 K one step ahead, was read under the homoskedastic error.

- **`chc.experiment` and `chc.switchback` are filed experimental, and so are the `weights`
  argument and `shadow_price_effect` / `shadow_price_interval`.** Each is verified on plants CHC
  wrote, and was built ahead of the release that verifies it on one it did not: experiments and
  decision-weighted identification are 0.9.0's, the marketplace 0.11.0's. Until then each may
  change or be withdrawn in any release. The README, the API pages, the navigation, the lifecycle
  page and the three entries' docstrings say so. No release carried them, so no published promise
  moves.

- **CI audits the proofs' assumptions, and runs the SMT, PARI/GP and Octave cross-checks.** The
  proofs job compiled every proof without printing what each rests on; it now fails on an axiom
  outside Stdlib's classical reals or an admitted step, by the audit `just assumptions` runs, from
  one script. A new job runs the SMT files, whose z3 verdicts must match the ones each file states,
  and the PARI/GP and Octave files, which must complete; `just crosschecks` runs the same locally.
  The FriCAS, R and Python files in `validation/` are still run by hand.

### Deprecated

- **421 names leave the top level in 1.0; import each from its module (D17).** `chc` now holds the
  lifecycle: every name `docs/lifecycle.md` files, the classes a call to one of them takes, the
  errors they raise, and `__version__`, 63 entries in `__all__`. Every other name 0.7.0 bound there
  still imports from `chc`, with a `DeprecationWarning` at the importing line that names the module:
  `chc.rollout leaves the top level in 1.0: import it from chc.integrate`. Module paths do not move,
  so the migration is a find-and-replace from the warning's text, and `import chc` still imports
  the modules it did, so `chc.integrate.rollout` keeps working. The record is
  `docs/adr/0016-the-top-level-is-the-lifecycle.md`.
  - **What changes without a warning.** `from chc import *` binds the 63 names, not 459, and
    `dir(chc)` no longer lists the others. Type checkers still see all 484, so a checked caller is warned at
    run time rather than broken at check time.
  - **What was never there.** The result types added since 0.7.0 (`PlanEvaluation`, `Verdict`,
    `ExperimentDesign`, `SwitchbackPlan` and their kin) and `fit_logger` live at their module paths
    only.
  - **What else moved.** The library's tests, scripts and notebooks, the README and the bench
    import from module paths, and pytest turns the warning into an error in both repositories, so
    neither can start depending on the top level again.

### Removed

- **`runtime/`, the Rust harness that measured a compiled control loop.** Its verdict, recorded
  under 0.4.0, was 1.38x over the compiled library: not enough to carry a second runtime. It was
  never in the wheel, and its last state is at the `v0.7.0` tag. With it goes `paste`, which
  RUSTSEC-2024-0436 lists as unmaintained, and which reached the repository only through its
  `nalgebra`.

### Fixed

- **What `degree = 1` fits, as documented.** `ControlAffineResidual` and `fit_causal_residual`
  said `degree = 1` fits a constant channel. The drift and the channel share one basis, so it fits
  a channel affine in the state, `B(x) = C_0 + sum_l C_l x_l`, as it always has; only `degree = 0`
  makes the channel constant, and the drift with it. Nothing computed changes. What it means for
  a caller: a fitted channel is read at a state, and `C_0` alone is the channel at `x = 0`. A plant
  with `n` states and `m` levers fits `n m (n + 1)` channel coefficients rather than `n m`.

## [0.7.0] — 2026-09-28

### Added

- **`sinkhorn` says how far its plan is from its marginals.** `SinkhornResult` gains
  `marginal_residual`, the L1 miss of both marginals over the total mass, and a residual over the
  new `tol` (default `1e-4`) is logged as a warning (`chc_event="sinkhorn"`). The solve runs a fixed
  number of iterations so that it stays a differentiable `lax.scan`, and at small `eps` the residual
  can sit on a plateau for thousands of them: `MarketplaceMatching.synthetic_city(seed=3)` at its
  own `eps = 0.02` is still 2.2e-3 of the mass away after its default 2000 iterations and 1.7e-15
  after 16000, and its dual potentials -- the surge prices -- came back with nothing said. The
  duality gap never showed this: it carries the entropic term and stays positive at convergence.
  Nothing numeric changed; `SinkhornResult` has one more field, so code that constructs one
  positionally needs it.

- **`prescribe` accepts a bound on its target column.** A `Constraint` that names the target
  bounds the steered state's own coordinate and adds no state; it gets the barrier, `gamma*` and
  `hold_constraints` like any other constrained column. Before, it raised `DecisionError`. This is
  how a comfort band around a set point is stated, the first of the three things the BOPTEST case
  study found the façade could not state. A target outside its own bound asks for "as close as the
  bound permits". On the test panel, steering supply to 1 under a cap of 0.5, the priced plan
  crosses the cap at step 4 and its audit certifies no step; the held one peaks at 0.397 and
  certifies all 15, at a task cost of 4.654 against 1.991. It stops short of 0.5 because
  the barrier condition's class-K gain, 1, lets the margin close only geometrically. A column
  constrained twice is still refused, now by a message that names it. The design record is
  `docs/adr/0005-bound-on-the-steered-state.md`.

- **A target that moves inside the horizon: `Target.value` may be a schedule, and
  `QuadraticCost.x_target` one row per state.** `value[k]` is the level for the state after
  `k + 1` actions, so a schedule has `horizon` entries; the cost's `(H + 1, n)` rows reach every
  consumer of its stage costs (`total_cost`, the discrete adjoint, `costate_norms`,
  `perturbation_cost_weights`, `total_cost_diffrax`, `lift_cost`), and `running` and `terminal`
  take the row as an optional `target`. A fixed target computes what it did, to the bit. This is
  the third thing the BOPTEST case study found the façade could not state: its harness steered for
  the highest comfort bound in the next eight hours, which pre-heated up to one horizon early. On
  the test panel, holding supply at 0 for seven steps and at 0.8 after, the schedule's own plan
  costs 0.557 against the schedule, where passing 0 costs 2.561 and passing 0.8 costs 1.532; it is
  already at 0.314 when the level moves. `mpc_control` and `RecedingHorizon` refuse a per-state
  target, since they re-plan with one cost and the window would not move with the loop. The
  design record is `docs/adr/0006-a-target-per-step.md`.

- **Exogenous drivers: a push the plan cannot move but can see coming.** The second of the three
  things the BOPTEST case study found the façade could not state, and with it all three are
  stated. `chc.dynamics.DrivenDynamics` adds `G w(t)` to any dynamics, with `w` moving linearly
  between forecast levels at `k * dt`. `fit_causal_residual(..., drivers=...)` fits the gain
  jointly with the drift. It reads each driver at both ends of a transition (`name`,
  `f"{name}_next"`) and puts both ends into the channel's nuisance covariates.
  `prescribe(..., drivers=[Driver(name, forecast)])` plans against a forecast of `horizon + 1`
  levels. On zones heated against the weather (`tests/test_drivers.py`):
  - without the driver the fitted decay came back between -0.18 and -0.005 against a true -0.5;
    with it the gain, the decay and the channel land within 0.012, 0.014 and 0.010 of the truth
    over eight seeds;
  - the schedule `prescribe` makes with the forecast costs 1.0001-1.0036x the oracle's on the true
    plant, and the one made without it 1.69-1.98x;
  - on the true plant the plan agrees with a hand-written QP to 0.001, and the same forecast read
    one step late misses it by 0.27.

  The forecast moves the drift and never the channel, so `gamma*` is priced with it in place.
  Neither the forecast's error nor the gain's standard error enters the tube. A forecast outside
  the logged range is logged as extrapolation (`chc_event="driver_range"`). The design record is
  `docs/adr/0007-exogenous-drivers.md`.

- **A budget per period on a receding horizon: `chc.mpc.PeriodBudget`.** A budget row in
  `constraints` caps each window, so a loop that re-plans every step spends it again at every
  step: on the ledger lab's plant, 2.0 and 8.3 times a day's budget.
  `RecedingHorizon(budget=PeriodBudget(weights, amount, period))` caps what each period spends,
  and `step(x, t, spent)` reads what the period has spent so far, as measured: the ledger is the
  caller's, since an applied action need not be the planned one. Each period the window touches
  gets one row over its steps in the window: what is left of the current period, or a later
  period's `amount`, pro rata to the share of that period's remaining steps the window holds.
  Every period spends its budget to 3e-15. Against the plan made for the whole run at once:
  - on the lab's plant over three days, a window of one day loses 0.40-0.83% of the budget's
    value, and a window of a sixth of a day 4.6-8.2%;
  - on the marketing-mix plant over six four-week periods, a window of two periods loses
    0.24-0.67% and a window of one period 0.45-1.25%. Its slowest adstock outlasts a period, and
    how far past a period's end to look is the plant's to say;
  - planned on the adjusted arm's fit, which loses 0.6% with no budget, a window of one period
    loses 5.7-8.7% over three periods.

  Where the box forces a spend above a row, the plan spends the least the box allows and a
  warning names the overrun (`chc_event="budget_overrun"`). An unbudgeted loop computes what it
  did. `scripts/bench_period_budget.py` reprints the numbers; the design record is
  `docs/adr/0008-a-budget-per-period.md`.

- **`minimax_action` minimises the worst regret on request.** `criterion="regret"` minimises the
  worst of `D(b) (u - u*(b))^2`, what the action pays over the one that knew `b`; the default,
  `"cost"`, is unchanged. The two answers differ: on the five intervals of its test, the
  minimax-cost action carries 4.1-6.2 times the minimax regret. The worst regret sits at an
  endpoint unless it turns inside the interval, and a root test decides which. With no turn the
  answer is the endpoint equaliser; with one it is found by golden section, and `binding` reads
  the new `"interior"`. The endpoints alone would be wrong there: on `b in [1, 10]` with unit
  weights, the endpoint equaliser's own regret exceeds the worst case it claims by more than 20%.
  A brute-force search agrees on 120 random intervals across both regimes. `MinimaxCriterion` is
  exported.

- **`CausalPlan.shadow_prices()`: what each constraint row is worth to the plan.** Each row of
  `constraints` gets its KKT multiplier at the returned actions: how much the optimum falls per
  unit the row is relaxed, an upper bound raised or a lower bound lowered. It is read off the
  problem the plan was solved for, which `causal_plan` and `RecedingHorizon.step` now keep on the
  plan. The gradient is that of the objective the solve minimised: the task cost, plus the support
  and uncertainty penalties of a pessimistic solve. The box's multipliers absorb every action at a
  bound. `RowPrice.status` says how far a price can be read:
  - `exact`: the binding rows are independent on the actions the box leaves free;
  - `weakly_active`: the row is at its bound with a multiplier of zero;
  - `degenerate`: the binding rows are dependent there, so the multiplier is a set, and two linear
    programs give its range in place of a price;
  - `inactive`.

  `ShadowPrices` carries the stationarity `residual` and `dual_feasible`, to read before the
  prices: three steps of the lab's solve leave a residual 4900 times the converged one. On the
  ledger lab's plant, a day's budget of half what the day spends unbudgeted is priced at
  1.7536641, where Octave's `qp` gives 1.7536659 and the cost's slope is 1.7536660. A budget that
  meets every cap is `degenerate` on `[0, 0.511]`, and the cost's left slope there is 0.511. A
  pessimistic plan is priced on its penalised objective, to 4e-8 of its slope; priced without its
  confounding penalty, the same budget would read 0.2 too high at the same residual. On random
  separable problems under a box, with upper, lower and equality rows, each of the test's 69
  exact prices matches a central difference of the optimum to 4.9e-7. A plan held under a barrier
  is refused, since the barrier's multipliers would enter every row's price. These are the stated
  rows' multipliers, not those of ADR 0003's barrier rounds. `PriceStatus`, `RowPrice` and
  `ShadowPrices` are exported.

- **The docs file the library by the decision it serves.** A new page, "The decision lifecycle",
  takes a decision from logs through six stages: identify, plan, evaluate, experiment, deploy and
  adapt. For each stage it names what is built and where it is documented, and what is not built
  yet:
  - an off-policy evaluation of a whole plan on a plant with memory;
  - an experiment that answers `NotIdentifiedError`;
  - a gate that holds a plan in shadow until the evidence says to deploy it;
  - a monitor that notices the effect has moved.

  Nothing moved, and every page keeps its URL.

### Changed

- **`chc.offpolicy` says what it estimates.** `off_policy_value` weights one step at a time, so
  IPS and SNIPS estimate the candidate's value on the logger's own states,
  `E_{x ~ d_b} E_{u ~ pi}[r]` -- the contextual-bandit value. For a feedback plan on a plant with
  memory that is not the value of deploying it: on a loop where the candidate spreads the state
  past twice the logger's variance, SNIPS converges to -2.92 against a deployed value of -5.76,
  and `overlap_ok` is True, because the stationary state-action ratio a deployed plan needs is not
  the one-step one. The module docstring had promised that it "refuses deployment"; nothing in it
  refuses, and the docs now say so, as does `concepts/pessimism.md`. `max_weight` is documented
  as the share of the largest weight in the total, which is what it always returned, and
  `fit_behavior_policy` says what its single `sigma` costs on heteroscedastic logs. A test pins
  the one-step estimand on that loop. The code is unchanged; the dynamic evaluator is planned
  separately.
- **The positioning table is checked against the tools as they stand, and says what it concedes.**
  EconML was listed as static-only. Its DML estimators return a matrix θ(X), and `DynamicDML`
  estimates sequential effects within the logged horizon: `scripts/econml_reference.py` runs
  EconML 0.17.0 on both, recovering a 2×2 `B(x)` to 0.068 and a linear plant's impulse response to
  0.013. DCBO's licence is ambiguous (MIT in `LICENSE`, GPL-3.0-or-later in its README and
  `setup.py`), not GPL-3.0. Meridian holds each channel's flighting fixed, so it produces no
  schedule. Each row now names the version read on 2026-09-28. The README and `why.md` concede
  four things: `DynamicDML` within the logged horizon, Nerlove–Arrow (1962) for the adstock
  schedule, SCOPE-RL for sequential off-policy evaluation, and CasADi, acados and do-mpc as
  solvers. `chc.estimators` said EconML fails to install beside pandas 3; 0.17 installs, and stays
  out for what it brings with it. Test and proof counts written by hand are gone from the prose:
  `just counts` prints them.
- **Five pages that said more, or less, than the code does.** `chc.mmm` gave "the solver constrains a
  box and not a half-space" as the reason for no total budget; `causal_plan` has taken one since
  0.6.0, and the reason is that `prescribe` has no budget argument. The quickstart listed
  `mpc_control` and `RecedingHorizon` among what `prescribe` wraps; it wraps `fit_causal_residual`
  and `causal_plan`. `theory.md` now says that CI runs only the Maxima derivations, and that the
  PARI/GP, Octave, FriCAS, R, Python and SMT files are run by hand. `why.md` no longer says
  `prescribe` cannot choose its levers: `max_levers` chooses one set for the whole horizon, not one
  per step. The BOPTEST case study names drivers (ADR 0007) as the third of its three statements.
- **`Target.value` and `Driver.forecast` are typed `ArrayLike`.** They were `float |
  Sequence[float]` and `Sequence[float]`, so a numpy schedule or forecast, which both always
  accepted, type-checked only by coincidence. Nothing is converted. A `Target` or a `Driver` that
  holds an array still cannot be compared with `==` or hashed.

### Removed

- **`MatrixRatioAccuracy.ok`, deprecated in 0.6.0 (D13).** Read `cert.status == "not_convicted"`
  where you read `cert.ok`, and `cert.status == "convicted"` where you read `not cert.ok`; the
  values are the ones `ok` returned. The property had warned for one minor, as promised.

### Fixed

- **`mpc_control` stepped its plant at `t = 0`, and every window's plan started its clock at 0.**
  Step `k` now applies its action at `t = k * dt`, and the plan solved there reads the model from
  `t = k * dt` on; `RecedingHorizon.step` takes the loop's clock as `t` (default `0.0`, which is
  what every step used before). An autonomous plant -- every dynamics the library ships -- computes
  what it did, to the bit. A plant with a time-varying term was stepped with its forcing frozen at
  `t = 0` and planned for a window that never moved: on `x' = u + p(t)`, a push arriving at
  `t = 1`, the loop now leans into it from `t = 0.7`, where it did nothing before, and a window
  started at `t = j * dt` is the tail of the plan started at 0 to 1e-4, where the unclocked window
  missed it by 2.7. This is the clock the drivers work needs. ADR 0006 had also said that rollouts
  pass `t = 0` to every step; they step `k * dt`, and the record is corrected.

- **The discrete adjoint read every step at `t = 0`.** `control_gradient_adjoint`,
  `costate_norms` and `perturbation_cost_weights` took each step's Jacobians at time zero, while
  `rollout`, and so `total_cost`, steps the clock to `k * dt`. On a plant that moves in time the
  descent in `causal_plan` and `projected_gradient_control` followed the gradient of a different
  map: on a forced scalar plant the adjoint was off autodiff by 0.14 where the largest entry is
  0.80. Every dynamics the library ships ignores `t`, so none of its numbers move; a plant of the
  caller's own that reads `t` gets the gradient of its own objective now. Each of the four sites
  is pinned by a test that fails when it is put back at `t = 0`.

- **The `rk4` fit stopped short of the fixed point that defines it, and its standard errors were
  not that fixed point's.** Present since `integrator="rk4"` shipped in 0.5.0:
  - **The fixed point.** The fit was iterated -- add what an RK4 step leaves of `x_next` to the
    target, refit -- and a state stopped once a pass cut its defect's RMS by less than 1%. That is
    not where the fixed point is. A bias `b` under a noise floor `f` moves the RMS by only
    `b^2/(2 f^2)`, and a pass contracts the drift only by `1 - (1 + z + z^2/2 + z^3/6)`, 0.51 at
    `z = -0.7` and 0.77 at `-1.2`. On a log at `|A| dt = 0.05` whose action moves the state little,
    the first pass was refused on eight seeds of eight, and `"rk4"` returned the Euler fit to the
    digit: a channel of 0.780 against a true 0.800. Run on until the RMS stopped falling at all, it
    still stopped 0.9 standard errors of the channel and 1.4 of the decay short at
    `theta * dt = 0.7`, `N = 1000` (120 seeds), and 0.09 of the decay short at 1.25 on a log solved
    exactly. The fit is now the solution of `theta = G y(theta)` -- the estimator `G` handed the
    rate `theta` reads off the log, its own fitted rate plus what its RK4 step leaves over -- found
    by Newton's method from the Euler fit in three to six steps from `|A| dt = 0.05` to 1.2. Over
    400 seeds at 0.7 no coefficient is off by more than 0.05 standard errors.
  - **A log with no fixed point.** RK4's growth factor bottoms out at 0.2704, at `z = -1.596`, so
    a log that falls by more than that in one step -- an exact linear mode past `|A| dt = 1.308` --
    has no field that RK4 steps onto it. The fit returned whatever the iteration held: a decay of
    -1.57 at `|A| dt = 1.5`, with the defect at five times the noise. It now raises `ValueError`.
  - **The standard errors.** They were read off the corrected target, which carries the noise once
    more per pass: at `theta * dt = 0.7`, `channel_error` was 0.0032 against a spread of 0.00053
    over ten seeds. They are now the fixed point's own, `K^-1 G S G^T K^-T`: the noise `S` the
    Euler sandwich reads, carried through the fit `G` and through the RK4 map's gain on the
    estimate, `K = I - G dy/dtheta`, the matrix Newton steps with. Over 200 noise draws on one log
    the channel scattered 1.03x what `channel_error` says; on 100 draws on the marketing-mix rows,
    whose sales row leaves out a seasonal push, 0.96x. The channel reads its noise after the
    adjustment set has taken out what it explains, as the Euler sandwich does: the whole defect
    carries that push, and read off it the error would be 12x the spread. `drift_error` stays
    conditional on the channel and keeps the push, as under Euler, so on those rows it is 3.4x the
    drift's scatter over noise draws. On a log the model class fits, the RK4 map couples the drift
    to the channel it is conditional on, and the drift scattered 1.26x it at `theta * dt = 0.7`
    over 400 seeds (1.02x under Euler): a scale, as documented, now with its numbers.

  Every `rk4` fit moves, and `prescribe` fits with `rk4` by default. The marketing-mix case study
  over four seeds:
  - the prescribed schedule's lift over an equal split moved from 4.4 / 4.3 / 7.4 / 8.0% to
    4.5 / 3.2 / 7.7 / 7.9%;
  - the confounded arm keeps 0.87 / 0.78 / 0.81 / 0.78 of the adjusted arm's lift;
  - `channel_error` goes from 0.061 to 0.029 and `drift_error` from 0.109 to 0.097. They feed the
    tube and the identification radius, and the certificate stays at 12 of 12 steps on every seed;
  - the README row now reads +4.5%, channels inflated 2.3-8.1x, 15% under-invested and 87% of the
    lift. It had quoted +4.3%, which was already stale.

  Two claims did not survive. `tests/test_mmm.py` asserted that the adjusted arm recovers the true
  social:search return ratio, 0.4 +- 0.1. The sales row there carries a saturating carryover and a
  seasonal push the model class leaves out, so the ratio moves with how far the fit gets: 0.43 read
  as Euler, 0.33 after the one pass the old rule allowed, 0.20 at the fixed point. Over four seeds
  it spans 0.20-0.58. The test now asserts what holds on every seed: the confounded arm reads it at
  least 0.2 higher. The same file put the 0.025 left on one known adstock row down to the model
  class. It was the noise: with the noise taken out, the fixed point sits at zero on every known
  row to 1e-6, and over noise draws that coefficient scatters by 0.041.

  A third claim was in the benchmark, whose CI the refusal turned red. Track M's
  carryover-dominant plant decayed its fastest channel at `theta * dt = 1.5`, and seed 0's log
  reads that channel's weekly decay at 0.2668 +- 0.0033, below any RK4 step. The plant moves to
  1.0; at 1.2 seed 5 has no fixed point either, stalling in that channel's dependence on its own
  adstock. The whole-horizon plan's win there goes from 6 of 6 seeds to 8 of 8, by 1.20-3.79
  (+9.5%). On the shipped plant the tie stays a tie: 46.43 against 46.11 over eight seeds, sign
  3/5 (was 46.56 against 46.88, 5/3), and the myopic rule now beats the equal split at 7 of 8. The
  numbers in `chc.mmm`'s scope note are re-measured.

## [0.6.0] — 2026-09-27

### Added

- **A BOPTEST case study for `prescribe`, closed loop on a live building emulator
  (`docs/case-studies/boptest.md`).** Pre-registered in `causaldyn-bench` (L8.1): a heat pump
  planned from a weather-compensated log, the call with the graph against the same call with
  nothing adjusted, energy read at the built-in baseline's comfort. The gate reads REFUTED, the
  naive call cheaper in all four replicates both arms could be read in, but both validity checks
  failed, so the verdict does not stand; the naive loop also ran away in eight weeks, where its
  fitted channel changed sign. The page lists what the façade could not state there: a bound on
  the steered state, a weather term in the drift, a target that varies within the horizon.

- **A pendulum case study for `prescribe`: Pendulum-v1 held at an angle, planned from a log whose
  torque was confounded (`scripts/pendulum_demo.py`).** The control audience's counterpart of
  `chc.mmm`. While logging, an operator cancelled half the wind torque it measured, so the logged
  torque moves with a disturbance that enters `omega'` exactly where the torque does: the
  confounding sits on the control channel. Gravity goes in as `known=`, the actuator is what the log
  has to identify, and every schedule is run on the *true* pendulum:

  ```
  | reading | identification | adjusted for | torque channel | trusted steps | final angle error | rms angle error | peak omega |
  |---|---|---|---|---|---|---|---|
  | adjusted | identified | wind | +3.002 | 4 | +0.003 | 0.141 | 0.460 |
  | asserted | asserted | nothing | -1.064 | 0 | +0.610 | 0.667 | 0.869 |
  | latent | not_identified | - | - | 0 | no schedule | - | - |
  | none | - | - | - | - | +0.300 | 0.300 | 0.000 |
  ```

  The task is to raise the pendulum 0.30 rad from hanging and hold it for 40 steps of 0.05 s,
  inside Pendulum-v1's torque box of 2, with `|omega| <= 1.0` held in the solve as the barrier.
  Adjusted for the wind, the channel is `+3.002` against `3.000`. Asserting an empty set returns
  `-1.064`, where the omitted-variable formula for white wind,
  `b (k(k-1) s_w^2 + s_e^2) / (k^2 s_w^2 + s_e^2)`, predicts `-1.052`: an operator who cancels half
  the wind teaches the log that torque pushes backwards, and the plan ends `2.0x` as far from the
  target as never acting. Declared latent, the wind leaves no schedule.

  Four trusted steps of forty is what the certificate can say here, and the script's docstring says
  why: the tube compounds at the hanging pendulum's logarithmic norm, `(15 - 1)/2` per second, and
  `channel_error` averages every channel coefficient's standard error, the constant term included
  -- the channel at upright, where the log never goes. The audit, not the certificate, shows the
  rest of the schedule holding.

  A script with a test that drives the file itself (`tests/test_pendulum_demo.py`) rather than a
  module, because nothing imports the plant. Its numbers are float32, the default, and the header
  says so; in float32 a warning adds that the fits match float64 to the digits printed while the
  barrier-held solves do not, so peak omega and the asserted schedule's errors move.

- **Which levers to use: `prescribe(max_levers=k)` (L1).** `prescribe` planned with every lever it
  was handed, so a pilot allowed to move two things had to guess which two. `max_levers=k` chooses
  at most `k` by greedy forward selection with the plan as its inner loop: from no lever, each step
  plans once per lever not yet chosen, with that lever added -- a cold `causal_plan` with the levers
  outside the set pinned to `[0, 0]`, the plan `prescribe` makes for that set alone -- and keeps the
  cheapest, or under `hold_constraints` the one whose audit clears the longest prefix. An unselected
  lever is held at zero, where the fitted channel credits it with no effect and its `unit_cost`
  charges nothing, so under `max_levers` every lever's box must contain zero; a box that excludes
  it, or `max_levers < 1`, raises `DecisionError`. `Prescription.selection` is a frozen
  `LeverSelection` -- the idle cost and one `SelectionStep(lever, task_cost, regret_bound)` per
  step -- carried by `to_json` under `"selection"` and tabulated by `report()`; `schema_version`
  stays `1`, since a field was added and none changed meaning. A step's regret bound is `plan_regret_bound` priced against every
  lever's box, so it bounds what the levers left out could still buy, and with it greedy's miss
  against the best set of its size. Each step leaves one `selection` log record with every
  candidate's cost. Without `max_levers` nothing moves: four prescriptions hash identically before
  and after, and a test holds the `None` path to its one cold solve.

  Greedy is not exhaustive. Against exhaustive search it found the best set in 5 of 6 cells on three
  named plants, missing on one built for it to miss, and in all 84 on 28 random four-lever plants on
  which some lever lowers the cost. The group-L1 stage first proposed for this was measured and not
  shipped: as a screen before greedy it repaired no miss and broke a hit on each set of plants, and
  as the selector itself it repaired the built miss and broke 2 hits on the named plants and 15 on
  the random ones. Greedy followed by single swaps repaired the miss and broke nothing, and is the
  first thing to add if misses show up in use. The decision, the tables, the rejected alternatives
  and the mutation check of the tests are in `docs/adr/0004-greedy-lever-selection.md`, reproducible
  with `scripts/bench_max_levers.py`.

- **The matrix statements behind the scalar Rocq proofs, proved with MathComp
  (`proofs/mathcomp/`).** Stdlib has no matrices, so the robust barrier margin, the multivariate
  van Trees floor, the certainty-equivalence constant and the dimension limits of the KAN,
  circulant, Riccati and delay results were machine-checked only as scalar or 2×2 shadows, with the
  matrix forms resting on Maxima and numerical sweeps. Six files now prove them over abstract
  fields at any dimension: the operator- and Frobenius-ball reduction of the robust barrier margin
  to the channel ball, and discrete-time forward invariance for an affine barrier under the Euler
  step; the regret identity and trace floor of multivariate van Trees; completing the square, the
  exact regret-to-go and the explicit constant of the certainty-equivalence bound for any `n`, `m`,
  with the positive-semidefinite side of the discrete Riccati recursion; `n`-input KAN floors,
  `N`-mode circulant bounds and the multivariate delay half-line. All 191 lemmas are closed under
  the global context, and `just assumptions-mathcomp`, a separate CI job, fails otherwise.
  Continuous-time forward invariance (Nagumo 1942, Brezis 1970), the Riccati escape time and the
  transcendental delay boundary stay cited or scalar.

- **A documentation site, every result on it printed while it builds.** `just docs` runs
  `docs/build.sh`, the same script CI and the Pages deploy run: it executes the eight notebooks and
  the scripts the pages quote, then `mkdocs build --strict`, so no page carries a number of its own.
  The API reference is one page per public module, filed under the README's stability tiers, and
  `tests/test_docs_api_pages.py` fails when a module has no page, a page renders a module that does
  not exist, or a page's tier disagrees with the README. mkdocs-material and mkdocstrings live in a
  `docs` dependency group, so neither the runtime nor `dev` grows. `release.yml` deploys the site
  to GitHub Pages as its last job; `docs.yml` redeploys by dispatch. The site loads no math
  renderer, for the reason it loads no Google Fonts: either would send a reader's browser to a
  third party. The three TeX spans the tutorials carried are written as inline code with Unicode
  instead, and `tests/test_notebook_prose.py` fails on a TeX span in any notebook's prose.

- **Every GitHub Release carries a CycloneDX SBOM.** `release.yml` exports
  `causal-hybrid-control-<version>.cdx.json` from `uv.lock` with the runtime dependencies only,
  checks that it names the version being released, and attaches it next to the wheel and the sdist.
  Release tags are cut signed (`git tag -s`), as 0.5.0 and 0.5.1 already were.

- **`residual_blindness_sweep`, and `solve_mfg_dgm(optimizer="lbfgs")`: Result 55's blind residual
  as a distribution, and the half of it that is proved (P4).** Result 55 measured one seed, one width
  and one optimiser, and read the raw residual's negative rank correlation with the error as
  structural. The two additions separate what is proved from what was measured.

  `proofs/mean_field_dwr.v` proves the first half: an approximator whose reduced state stays within
  `B` keeps its reduced residual below `(1 + |A| + |qc|)B` at every horizon, while its error exceeds
  any prescribed level close enough to the obstruction (`bounded_residual`,
  `error_exceeds_amplitude_gap`, `bounded_approximator_is_blind`, on Stdlib's classical reals and
  nothing else). `validation/bounded_approximator_blind.smt2` states the negations of both bounds;
  z3 and cvc5 return `unsat`. So the residual cannot rank the error near `T*`. That it ranks it
  backwards is not implied.

  `residual_blindness_sweep(horizons, *, width, optimizer, steps, seed)` returns a `BlindnessSweep`:
  one solve per horizon on the anti-monotone instance in one fixed box, scored by the raw residual,
  the residual conditioned by `1/|den(T)|` and `dual_weighted_error_estimate`, each ranked against the
  true error. `solve_mfg_dgm` takes `optimizer: MeanFieldOptimizer = "adam"`; `"lbfgs"` runs `steps`
  L-BFGS iterations with a zoom line search on one fixed collocation draw. Over seeds 0-4, widths 32,
  64 and 128 and both optimisers (`just paper-4` in `causaldyn-bench`), the raw residual ranks the
  error backwards in 15 of 15 Adam configurations and forwards in 13 of 15 L-BFGS ones, so the sign
  is the optimiser's. Scalar conditioning is positive in 30 of 30 and perfect in none. The
  dual-weighted estimate ranks perfectly in 28 of 30 and at `0.976` in the other two; its worst
  relative discrepancy from the error is `0.12` under Adam and `0.80` under L-BFGS. The default
  optimiser is unchanged, so no existing numeric behaviour changed.

- **The capped-exploration optimum for a whole objective class, and the exploration floor attained
  by an estimator rather than a schedule (P3).** Two gaps paper P3 would have been refereed on.

  `proofs/greedy_fill.v` proves, at every horizon, that the greedy fill -- each round at its cap
  until the total is spent -- costs no more than any feasible schedule of the same total, for
  **every** estimation term that is a sum of non-increasing functions of the information delivered
  before each round, and strictly less when it delivers strictly more before a strictly decreasing
  term. Results 56 and 66 had proved the exchange of two rounds for the one term `K/(I0 + c S)` and
  left the `T`-round step to Maxima and the certificate, on the grounds that Stdlib has no
  schedules. It needs none: every feasible prefix sum is at most `min(M, C_t)`, the greedy fill
  attains that at every `t` at once, and nothing else is used -- no convexity, and not the form of
  the term. A budget constrains only the total, so it changes which total is optimal and never the
  shape. 16 lemmas on Stdlib's classical reals and nothing else; an exhaustive check over 458,899
  schedules on a grid at `T = 3`, with random non-convex step functions, found nothing cheaper.

  `validation/minimax_exploration.mac` STEPs 10-11. `minimax_exploration_certificate` shows that a
  front-loaded *schedule* attains `c_causal sqrt(T)` of the reduced objective, which charges every
  round the van Trees floor. STEP 10 shows a *policy* does: explore-then-commit with a
  constant-magnitude probe `s_t sqrt(M/n)`, fair signs, and least squares has regret
  `n K d^2 + A M + (T - n) K/(c M)` exactly when `u*` is affine, hence `c_causal sqrt(T - n) +
  n K d^2` at the optimal budget -- the committed rounds costing exactly what the probe did. STEP 11:
  the same budget as Gaussian dither is not the same design, because least squares sees the probe's
  realised energy and `E[1/chi2_n] = 1/(n - 2)`: a factor `(n - 1)/(n - 2)`, and for `n <= 2` an
  infinite regret. On the certificate's own non-affine plant (Table 6 of `causaldyn-bench`'s
  `just paper-3`) the constant probe reaches `0.9929 +- 0.0030` of the floor at `T = 1e7`, while one
  round of dither loses the rate: its regret grows with slope `0.752`, not `1/2`, because the bounded
  `u*` clips an estimate whose variance is infinite.

  No numeric behaviour changed.

- **`cross_cluster_mixing_certificate`: the cluster rate does not need independent clusters (A3').**
  `multichannel_control_certificate` and `clustered_lower_bound_certificate` both draw independent
  clusters, so everything downstream of them rested on partial interference with independent groups
  (Hudgens & Halloran 2008) -- the assumption a marketplace violates first, since adjacent cities share
  drivers, weather and campaigns. A3' weakens it to `psi`-dependence in the sense of Kojevnikov, Marmer
  & Song (2021): cluster scores may correlate across clusters provided the coefficient `theta_s` decays
  fast enough for their Condition ND. This certificate measures both halves of the resulting claim,
  because "the rate survived" alone is unfalsifiable -- it is also what an arm with no dependence at
  all reports.

  Each arm draws **two independent** unit-variance AR(1)-across-cluster fields, one entering the
  spillover regressor and one the outcome error. With two, the per-unit cross moment is zero while the
  score picks up `Cov(s_g, s_h) ~ rho^(2|g-h|)`. At `240` seeds x `5` independent replicate blocks over
  `G` in `80..1280`, the fitted slope of RMSE against `G` reads `-0.5013 +- 0.0072`, `-0.5210 +- 0.0099`,
  `-0.5054 +- 0.0072`, `-0.4912 +- 0.0087`, `-0.4702 +- 0.0131` for `rho = 0, 0.3, 0.5, 0.7, 0.85`.

  Two, not one, and the reason is a decoy rather than a nuance. Sharing one field between the regressor
  and the error makes it an omitted confounder, and measured that way the certificate reports slopes
  `-0.001 .. +0.027` -- **indistinguishable from the non-summable arm below**, so the bug would read as
  "the rate broke" rather than as a broken plant. Nothing in the slope separates them; the point
  estimate does. Hence `worst_mean_error` is part of the returned curve and gated in the tests. On the
  run above it is `0.00492`; on a matched pair at reduced settings it is `0.0138` with two fields and
  `0.3377` with one, a `24x` gap.

  The negative control is the half that makes those numbers mean something: one arm replaces the decay
  with a **fixed** count of super-blocks, so `theta_s` never decays and Condition ND(b) fails. Its slope
  is `+0.0000 +- 0.0103` -- the rate is gone, not merely worse, and the separation from the nearest
  summable arm is `28.2` standard errors.

  What A3' actually moves is the CONSTANT, and that is predicted rather than observed: the bread is free
  of `rho` (a unit-variance field has unit variance whatever its correlation length), so `G*MSE` must be
  AFFINE in the HAC sum `sum_{d != 0} psi(d) = 2 rho^2/(1 - rho^2)`. Fitted, `G*MSE = 0.2205 + 0.1182 *
  sum psi` with `R^2 = 0.99487` across arms whose HAC sum spans `0` to `5.207`; the worst point is
  `8.8%` off, against the `4.1%` Monte-Carlo standard error of an MSE from `1200` draws.

  `validation/cross_cluster_hac.mac` carries the symbolic side: the HAC sum `2r/(1-r)` with `r = rho^2`,
  and the finite-`G` Bartlett-weighted sum `s_G = 2 sum_{d=1}^{G-1} (1 - d/G) r^d` whose deficit obeys
  `lim_G G*(s_inf - s_G) = 2r/(1-r)^2` -- both at residual `0` against the stated form, and re-summed
  independently at 40 digits (worst residual `8.2e-16`). That deficit is why the fitted slope comes out
  SHALLOWER than `-1/2` at high decay: `s_G` reaches its limit from below, so `G*MSE` rises with `G`.
  It predicts `+0.005383` on `G in [80,1280]` and `+0.002691` on `[160,2560]` -- halving as the window
  doubles, the shape the measurement shows -- and accounts for `17.2%` and `36.9%` of the measured
  gaps, no more. The sign and the walk are derived; the magnitude at the low window is not.

  Two arguments are rejected at the boundary rather than silently mismeasured. A decay of `1` is **not**
  the limiting case it looks like: an AR(1) at `phi = 1` is a field CONSTANT across clusters, which is
  exactly the common shock KMS's conditional definition conditions on, and which the cross-fit nuisance
  intercept absorbs -- measured, that arm reports `G*MSE = 0.117` against `0.240` for independent
  clusters, i.e. LESS dependence, not more. Fewer than four decay arms is also refused, since below that
  `hac_r_squared` is `1.0` by construction and says nothing.

- **Linear constraints on the action sequence: budgets and rate limits (L3, L3.1).** Every solver
  took a box on each action and nothing else, while the plans that get executed carry a total budget
  and a limit on how far a lever moves per step -- both linear in the flattened actions, neither a
  box. `LinearConstraint(matrix, lower, upper)` states them over the row-major flattened sequence
  (step `k`, lever `j` is column `k*m + j`), two-sided with `+-inf` for an absent side, and
  `LinearConstraint.rate_limit(horizon, caps)` builds the bands. `projected_gradient_solve`,
  `projected_gradient_control`, `pessimistic_solve`, `pessimistic_control` and `causal_plan` take
  `constraints=`; `Lever(cap_per_step=...)` carries a rate limit into `prescribe`, whose plan log
  names the levers it limited. `SolverResult.constraint_violation` reports the returned plan's worst
  row excess, and `stationarity` is measured against the constrained projection. Calls without
  constraints take the old code path and return bit-identical results.

  Every iterate stays feasible, so a solve stopped by its step budget still returns a plan that can
  be executed. Only the projection changed: Dykstra's algorithm onto `box ∩ rows`, with the rows
  coloured into mutually orthogonal classes projected at once and the box last in every sweep,
  warm-started from the previous projection's increments; then a dual active-set polish from those
  increments, kept only if the primal-dual pair passes the projection's KKT conditions. An empty
  feasible set is refused before the solve by one linear program, since Dykstra cannot detect it.

  Against the alternative -- a Powell-Hestenes-Rockafellar augmented Lagrangian with the box in its
  inner solve -- under a decision rule registered before the first run: on three plans where both
  limits bind, the shipped solver lands within a relative `8.9e-8`, `1.3e-8` and `4.7e-10` of the
  exact or best-of-two reference optimum with violations at rounding, at `1/38` to `1/94` of the
  augmented Lagrangian's gradient and cost evaluations; the augmented Lagrangian misses the `1e-6`
  accuracy gate on the oscillator (`4.1e-6`). Against the exact least-distance projection on 3000
  random polytopes, the shipped projection is at most `4.3e-12` away, and none runs out its sweeps.

  The property test found two defects on the way, both now pinned. Stopping when the iterate stops
  moving stopped one instance after 31 sweeps at a point breaking a row by `7.8e-2` -- a sweep can
  hand the iterate back unchanged while the increments still travel -- so the projection stops on the
  increments (Birgin & Raydan 2005). And near a vertex where one more constraint is nearly active,
  Dykstra holds the iterate still for thousands of sweeps while an increment drains: 17 of the 3000
  ran out the cap, up to `2.7e-3` from the projection. A polish on the active set the increments'
  signs name left 10 of them, and a primal-dual active-set correction 9 -- every one a vertex at
  which the increments named exactly one constraint too many, so that the set was over-determined
  and the solve singular. Stepping only as far as the first multiplier that would change sign -- the
  ratio test of Goldfarb & Idnani (1983) -- releases it. That polish is trusted only through its KKT
  check, which reads complementary slackness off the multipliers themselves: a check on feasibility
  and on the signs the method believes it holds accepted points up to `0.91` from the projection
  when its steps were starved, and `test_the_polish_vouches_only_for_the_projection` holds the line.

  Under a rate limit `plan_regret_bound` is still priced against the box alone, so it is
  conservative rather than tight. The decision, the registered rule and every number above are in
  `docs/adr/0001-linear-action-constraints.md`, reproducible by counts with
  `scripts/bench_linear_constraints.py`.

- **The barrier condition held inside the solve: `causal_plan(barrier=...)` (L3).**
  `certify_safety` audits a finished plan against the worst-case control-barrier condition
  `grad h . xdot >= -alpha h` over the identified set, and until now that was all anything did with
  it: a plan could come back and fail its own audit, and the only enforcement was truncation or the
  one-step filter. `BarrierConstraint(barrier, alpha, gamma, cvar_gap)` carries the audit's
  arguments into `causal_plan`, which holds the condition at every planned step by
  Powell-Hestenes-Rockafellar augmented-Lagrangian rounds around the same descent -- one multiplier
  per step, the box and the linear rows kept in the descent's projection, the plan's support and
  uncertainty penalties kept in its objective, and the safeguards of Birgin & Martinez (2014). The
  audit stays the source of truth: `CausalPlan.safety` is `certify_safety` run on the finished
  plan, and the solve and the audit form the condition through one shared helper.
  `prescribe(hold_constraints=True)` hands its constraints to the solve the same way; it is off by
  default, so no existing schedule moves.

  The rounds aim a relative `1e-6` inside the condition, because an active step solved exactly sits
  on the boundary, where rounding alone fails the audit about half the time -- measured rather than
  supposed: the one-step filter clips onto that boundary, and fails its audit by at most `1.7e-16`
  on 16 of 40 steps. Against the exact QP optimum, or the better of SLSQP and trust-constr, on a
  two-state plant, an oscillator's velocity floor at `gamma = 1` and `2`, and a capacity limit on
  SIR, the held plan certifies every step where the barrier-free plan meets the condition at 7 of
  12, 34 and 32 of 40, and 72 of 100 steps, and it costs `2.5e-7`, `7.0e-6`, `2.2e-5` and `6.1e-6`
  above the optimum, relative. A smaller back-off buys a smaller gap and stops converging on SIR;
  filtering the free plan instead costs `1.84` and `1.64` above the optimum on the oscillator; a
  quadratic penalty without the multipliers reaches the same plans at a penalty two to five decades
  larger, converging on SIR only at its ceiling. A barrier the free plan already clears changes no
  action, status or iteration count, even when that solve stopped on its budget.

  Only the answer is held, not every iterate: a budget-stopped solve, or a condition no admissible
  action can meet, comes back short, and the audit says so rather than anything raising. Where
  `grad h = 0` at a planned step -- a constant barrier, a ball at its centre -- `certify_safety`
  cannot price a radius and raises, as it did before; `causal_plan(barrier=...)` inherits that and
  raises after the solve. `certify_safety` is bit-identical to before on 51 audits in both
  precisions, and `chc.support`'s penalised descent now accepts `support=None`. The decision, the
  measured alternatives and the mutation check of the tests are in
  `docs/adr/0002-barrier-in-the-solve.md`.

- **A receding horizon warm-started from its last plan: `RecedingHorizon.step(x)`, and
  `causal_plan(warm_start=...)` (L3).** `chc.mpc.RecedingHorizon` holds `causal_plan`'s arguments
  and plans from each measured state; `step` returns the whole `CausalPlan`, so the audit reaches
  the caller with the action it covers. Each step starts the descent from the last plan shifted one
  step, and a held barrier's rounds from their last multipliers shifted the same way, under a
  penalty chosen afresh; the barrier-free solve still runs first, so a slack barrier still changes
  no action. `causal_plan(warm_start=...)` is the actions half, for a caller's own loop; the start
  is projected onto the box and the rows before the first step, so it need not be admissible.

  Counted in descent steps over closed loops of ADR 0002's barrier instances -- 40 steps of an
  oscillator under velocity floors of `0.8` and `0.3`, 60 of SIR under a capacity limit -- the
  controller takes 35 %, 36 % and 3 % fewer than cold solves at the default cap, with the realised
  cost within `2e-6` of theirs. The multipliers are most of it where the barrier binds: the shifted
  actions alone save 21 %, 2 %, and on SIR cost 4 % more. At a 100-step cap the controller saves
  29 %, 15 %, and costs 5 % more on SIR, and its closed loop costs within `5e-6` of the converged
  one's, where the cold loop's costs 0.26 % more on the looser floor. Carrying the grown penalty
  over as well was measured and rejected: the next rounds stalled 12 % to 112 % above the optimum
  while reporting `converged`.

  **Replanning compiles nothing.** Each `causal_plan` call compiled two to five programs afresh:
  the cost history, built from a Python list whose length is the step count; the last cost, read
  by indexing on the device; the trajectory's eager `lax.scan`; and `pessimistic_solve`'s
  stationarity gradient, a closure re-traced per call. The conversions now run on the host and the
  two programs compile once, and a test holds three steps of a controller to zero compilations,
  with the caches cleared first. Across 70 outputs of the solvers and plans in both precisions every
  value is bit-identical to before except `pessimistic_solve`'s `stationarity`, which moved by
  `3e-13` relative in `float64` and `4e-5` in `float32`, where the residual's cancellation amplifies
  the gradient's last bits. A barrier passed as a new `lambda` each call still compiles the descent
  each call; the controller holds one. Across processes JAX's persistent cache needs its threshold
  lowered as well as its directory set: at the default one second it wrote none of a first step's
  programs, and at `jax_persistent_cache_min_compile_time_secs = 0` a second process loaded all 73
  compile requests from disk.

  Each step is one `causal_plan`, so nothing outside its horizon carries over: a budget row caps
  each window rather than the run, and a rate limit does not reach back to the action already
  applied. The decision, the table and the rejected alternatives are in
  `docs/adr/0003-receding-horizon-warm-starts.md`.

- **`plan_regret_bound`: how far a finished plan is from the best one the same box allows
  (L3.2).** `DecisionCertificate` shipped with no `regret_bound` because nothing took a
  `CausalPlan`, and the obvious candidate does not survive a box. Result 6's self-certifying
  `|grad J|^2/(2 mu)` needs no optimum, which is what makes it a certificate -- but at a lever the
  gradient holds against its own bound `grad J` is nonzero while the true regret is zero, so it
  charges regret at the optimum itself. On a `2x1` LQ plant whose box `[-0.2, 0.2]` clips the
  unconstrained optimum away, all 12 actions pinned and the realised gap exactly `0`, it reports
  **`55.83`**.

  What replaces it is the same certified gain maximised over the *feasible* moves only:
  `bound = sum_i max{ -g_i d - (mu/2)d^2 : lo_i - U_i <= d <= hi_i - U_i }`. Clipping subtracts
  exactly a perfect square (`gain(d0) - gain(d) = (mu/2)(d - d0)^2`), so the box can never loosen
  the bound, and at a pinned lever the maximiser is `d = 0` and the term is **exactly** zero. That
  plant's bound is `0.0`; a `2x2` plant with one tight lever reports `9.8e-8` where Result 6's
  reports `384.5`.

  It is not vacuous. Against the best cost the same box allows, on deliberately unconverged solves,
  bound/realised comes out at **`1.06`, `1.30`, `1.33`, `1.75`** -- at plans where Result 6's bound
  is `292x` and `1105x` looser.

  And the modulus is allowed to collapse. `gain(d) <= -g d`, whose maximum over an interval sits at
  an endpoint, so the bound is capped by the **Frank-Wolfe gap** `sum_i max(-g_i a_i, -g_i b_i)` --
  which does not mention `mu` and is finite on any bounded box. As `mu -> 0` the bound converges to
  it linearly while `|grad J|^2/(2 mu)` diverges. `gain` is also non-increasing in `mu`, so a
  conservative modulus is looser and never invalid; for a plant affine in the action
  `H - R = B'QB >= 0` makes `lambda_min(R)` a valid one with no eigenvalue solve, and the sampled
  curvature reproduces `lambda_min(H)` to 12 digits.

  The box separates, so `per_lever` sums to the bound and names which lever carries the worst-case
  cost. Where the measured curvature is negative the certificate reports `inf` and `ok=False`: no
  convexity argument applies there, and a finite number would be a fabrication. The bound is on the
  **planning objective** -- how far the planning model is from the plant is the Gronwall tube's
  question, and the two must not be added.

  This also closes the one property `tests/test_decision_properties.py` could not write: over
  random boxes and random solver budgets the bound never falls below the realised optimality gap.
  It has to be checked against a deliberately unconverged plan -- against a converged one
  `bound >= 0` passes it by accident.

  Derived in `validation/constrained_plan_regret.mac`, proved in
  `proofs/constrained_plan_regret.v`.

- **A coercive energy for the port-Hamiltonian residual, and the radius it finally prints (A20).**
  `PortHamiltonianResidual` documented `H' = -dH' R dH <= 0` as making `H` a Lyapunov function, "so
  the residual can't blow up off-support like a black box can". The inequality is real -- it is an
  identity of `(J - R) grad H` and the certificate reproduces it to `2.7e-15` -- but it holds for
  **any** energy network whatsoever, so it cannot tell a useful energy from a useless one. Both
  arms of the new certificate report `H' <= -9.9e-9`; the number separates nothing.

  What `H' <= 0` buys is confinement to `{ H <= H(x0) }`, and that bounds the state only if the set
  is bounded. A `tanh` MLP read out linearly is bounded **in `x`**, so every sublevel set above its
  supremum is the whole space: measured as the log-log slope of its range against the box it is
  measured on, the shipped energy scores **`0.074`** -- it saturates. Its gradient decays in every
  direction too, so the unforced flow has near-equilibria everywhere far from the data, which is
  precisely the off-support regime the docstring was claiming to cover: gradient descent on `H`
  from a `7x7` grid of starts reaches **3** distinct rest points.

  `PortHamiltonianResidual(..., energy="icnn", convexity=eps)` swaps in an input-convex network
  (Amos-Xu-Kolter: `softplus` activations, recurrent weights forced nonnegative through `softplus`)
  plus a quadratic floor, giving `H(x) >= (eps/2)|x|^2`. Its range exponent is **`1.24`**, and
  `invariant_radius(level)` returns `sqrt(2 level/eps)` -- the forward-invariant ball, checked
  against the realised excursion of the unforced flow (`6.00` inside a predicted `25.81`). For the
  MLP the same call returns `inf`, which is the honest answer rather than a missing field. And
  because `grad H` of an `eps`-strongly convex function is injective, the convex energy has
  **exactly 1** critical point, with `|grad H| <= 3.8e-4` at every reported rest point so the
  counts are about `H` and not about how far a finite descent happened to get.

  The strong-convexity constant is measured, not assumed, and the measurement has to be taken far
  out: near the origin the network's own curvature dominates the floor and overstates it. Over
  probes spanning the whole `30x` sweep the smallest Hessian eigenvalue of the convex energy is
  **`0.250000000095`** against a declared `eps = 0.25` -- once every `softplus` unit saturates the
  ICNN is affine and what is left is exactly the floor -- while the `tanh` energy reaches
  **`-0.068`**.

  Derived in `validation/convex_port_hamiltonian.mac`, proved in
  `proofs/convex_port_hamiltonian.v`.

- **The van Trees floor when the effect is a MATRIX, and the alignment a scalar plant hides
  (A18).** Result 57 discharged Result 10's `needs LAM` annotation by working in action space,
  where the one-step LQ regret is exactly a squared error, and closed with *"the multivariate case
  has the same structure with `psi'` a Jacobian and the floor a trace."* It does -- and the
  conclusion changes, which is why `multivariate_action_floor` is a new entry point rather than a
  widened signature.

  The regret identity survives at any dimension: `J(u,B) - J(u*(B),B) = (u-u*)' M (u-u*)` with
  `M = B'QB + R`, exactly and for every `u`. So `E[regret] = tr(M Sigma)`, and because trace
  against a PSD weight is monotone in the PSD order, the matrix van Trees inequality
  `Sigma >= Psi' G^-1 Psi'` becomes `E[regret] >= tr(M Psi' G^-1 Psi')`. At `p = q = 1` that is
  Result 10's constant unchanged, and on two decoupled channels it is `h1 C(b1,x1) + h2 C(b2,x2)`
  -- both reproduced to `4.4e-16`.

  The scalar floor is a **product** of a curvature and an information; this one is a **trace** that
  interleaves them, so it decomposes over the eigendirections of the information as
  `sum_i (Psi' v_i)' M (Psi' v_i)/lambda_i`. Confounding therefore stops having a price and starts
  having an **alignment**: cutting the information along one direction by `k` raises the floor by
  `1 + (k-1) a_w/sum(a)`. Measured with the same `k = 4`, the direction the optimal action leans on
  most costs **`3.40x`** and a direction in the kernel of `Psi'` costs **`1.0000000000`** -- exactly
  nothing. Even the worst single direction falls short of `k`, because `Psi'` has rank 2 in a
  4-dimensional parameter family and `80%` of the weight sits in one direction. A scalar plant has
  one direction, always sits at the first corner, and reports `V_exp/V_conf`.

  Result 57(d)'s knife edge becomes one entry of a vector: a channel at `rr = b^2` carries weight
  `1.2e-32` against its neighbour's `0.074`, so confounding *it* is free. And the bound still binds
  where it should -- a Hodges estimator drives the pointwise error to exactly `0` against the
  unbiased Cramer-Rao floor while sitting `31.6x` above the van Trees floor, `19x` worse than the
  efficient plug-in's `1.67x`.

  `Psi'` comes from differentiating `M u* = -B'Qx` rather than from autodiff -- `chc.regret` is
  numpy/scipy only and a `jax` import there would pull the accelerator stack into a module that
  never needs it -- so the certificate checks it against a central finite difference on square and
  both rectangular shapes (`1.0e-10`).

  Derived in `validation/multivariate_van_trees.mac`, proved in `proofs/multivariate_van_trees.v`.

- **A cap schedule and a spending budget, and the invariant that survives both (A17).** Result 56
  answered "how long do you explore under a per-round action cap" with a single number,
  `n* = sqrt(K T/(A c))/cap`, and recorded as honest scope that a cap which *varies* over rounds,
  or a total budget on top of the cap, changes the feasible set so that `n*` is no longer a
  formula. `capped_exploration_policy` now takes `cap` as a per-round sequence and an optional
  `budget`, and the constant-cap path is left numerically untouched.

  What replaces the formula is an invariant. Differentiating the objective along the greedy fill
  gives `dF/dn = cap(n) [A - K c (T - n)/(I0 + c S(n))^2]`, and the cap is a strictly positive
  factor -- it cannot move a root. So the stopping **mass** is cap-free and the stopping **round**
  is whatever prefix sum reaches it: `n* = min{n : sum_{t<=n} cap_t >= min(B, S*)}`, an index read
  off the schedule. Across five schedules at `T = 4000` -- constant, both ramps, a dead first
  third, and uniform noise -- whose blocks differ by **6.9x in length**, every one stops within
  **half a cap** of the predicted mass.

  `predicted_mass` is that root taken against the *remaining* horizon, `A(I0 + c S)^2 = K c (T-n)`,
  solved as a fixed point of the integer map. Result 56's closed form is its `n << T` limit and
  runs **25% high** once the caps open late, so the field would otherwise report a target the
  policy knowingly misses.

  Two consequences worth naming. A dead actuator early on is not an approximation: `m` rounds under
  a zero cap add exactly `m K/I0` and hand the rest of the horizon to the *same* problem -- block
  length, mass and cost all match the shifted solve, to `1e-13` on the cost. And once a budget is
  spent the cost curve is **exactly** flat, because a round that explores nothing adds one
  estimation term and removes one exploitation term at the same information; the policy therefore
  takes the first minimiser rather than letting floating-point noise pick among the ties.

  Cross-checks that can fail: the `O(T)` sweep against a projected-gradient solve of the full
  convex program on a random box (`1.9e-6`), the digamma identity against the explicit harmonic sum
  it replaces (`1e-13`), and the greedy fill against the same mass spread uniformly, reversed, and
  shifted one block later.

  Derived in `validation/capped_exploration_schedule.mac`, proved in
  `proofs/capped_exploration_schedule.v`.

- **A dual-weighted error estimate that does not need its adjoint written out (A16).** Result 55's
  estimator is exact, and the exactness belongs to the *affine* reduced problem: its 2x2 transition
  matrix is the LQ one and cannot be told otherwise. `adjoint_weighted_error(field, times,
  trajectory, rate, terminal_row)` takes any field and builds the adjoint by linearising it, so the
  same construction runs on a game with no closed form. The pairing identity behind it needs no
  structure at all -- only that the adjoint is driven by the **transpose**, and with the
  untransposed Jacobian it fails by exactly `(j21 - j12)(z2 d1 - z1 d2)`, i.e. it is correct
  precisely on a self-adjoint field.

  `CongestedMeanFieldGame` is the game that makes this measurable: pay for distance from a
  congestion-shifted target, `(q/2)(x - c m - gamma m^3)^2`. The value function stays quadratic in
  `x`, so the Riccati root never sees `gamma` and the reduction to `(m, S)` survives, but the
  two-point problem is nonlinear and there is no closed form -- `solve` shoots on `S(0)` from the LQ
  answer. At `gamma = 0.6` it moves `S(0)` by 72%.

  Measured by `nonlinear_dwr_certificate()` on a manufactured error `yhat = y + eta p`, whose true
  value is known exactly so that "the estimate is first-order" cannot be confused with "the solver
  is bad": on an affine field the relative error is **flat at `6.3e-7` across a 16x sweep in `eta`**
  and that floor is quadrature (halving the step divides it by `3.7`); on the congested field the
  absolute error fits an exponent of **`2.03`**, so the remainder is the second variation and the
  relative error is first-order. Two controls make the adjoint earn its place: keeping the defect
  and swapping in the *affine* linearisation costs exactly one order (exponent **`1.02`**, `196x`
  worse at the smallest perturbation), and using the affine field for both -- what the Result 55
  estimator does if pointed at a congested game -- gives a **constant** `0.19` error, exponent
  `7e-8`: it stops tracking entirely.

  Derived in `validation/nonlinear_dwr.mac`, proved in `proofs/nonlinear_dwr.v`.

- **The finite-population gap, priced rather than fitted (A13).** Result 49 returns a
  Fokker-Planck density, which is the `N -> infinity` limit, and nobody deploys to infinity. Under
  the *mean-field* optimal control the feedback is a function of an agent's own state and of
  deterministic coefficients, so the closed-loop agents are **independent** OU processes and the
  empirical mean is a sample mean of `N` i.i.d. draws. That makes the gap exact at every `t` and
  every `N` -- `E[(m_N - m)^2] = v(t)/N` -- rather than an asymptotic rate with an unnamed constant.

  `MeanFieldSolution.finite_population_rms(n)` is that closed form;
  `MeanFieldSolution.simulate_population(...)` runs the primitive plant under the same feedback so
  the two can be compared without one reading the other. `finite_population_gap_certificate()`
  measures four arms: the gap against the closed form (worst relative error 4.8% at
  `R = 400`, exponent `-0.4989` against a Monte-Carlo standard error of `0.0120`); the
  falsification, where one shared Brownian path drives every agent and the exponent collapses to
  `0.0003`; a fixed coupling gain, which moves the constant to the rate `A + kappa` (ratio `0.98`
  against the moved constant, `1.74` against the unmoved one); and `kappa = c/N`, the scaling an
  N-player Nash actually has, whose bias matches its leading-order constant to `0.5%` under common
  random numbers and sits at `0.21` of the fluctuation at `N = 512`.

  So the exponent is the part that transfers and the constant is the part that moves. Derived in
  `validation/finite_population_gap.mac`, proved in `proofs/finite_population_gap.v`. The
  1-Wasserstein *density* gap is a separate claim with a different constant (Fournier-Guillin) and
  the certificate does not assert it.

- **`CausalGraph.unrolled(...)`: lagged edges, without a second kind of graph.** A time series has
  one more thing to say than a cross-section -- *when* a parent acts -- and the obvious way to carry
  it would fork `d_separated`, `adjustment_set`, `_proper_backdoor` and every other method on a
  lag-aware edge type. Instead the time index goes into the node name: an edge `("spend", "sales", 1)`
  unrolls to `spend[t-1] -> sales[t]`, and the Perkovic criterion runs on the result *unchanged*. The
  cost is node count, `(lags + 1)` times the variable count, which is nothing at this scale.

  `("x", "x", 1)` -- the ordinary autoregressive term -- is accepted, because it is not a self-loop
  once time is explicit; `("x", "x", 0)` is rejected, because within a slice it is. A latent variable
  is latent in every slice, latency being a property of the variable rather than of the moment it
  acted. `CausalGraph.lagged_name(name, lag)` is there so a caller naming a treatment does not
  hand-format `"spend[t]"` and drift from what the constructor produced.

  The argument is `lags=`, **not** `horizon=` as the design note proposed. In this library `horizon`
  is a plan length (`prescribe`), and one name meaning two things is how a caller gets a graph one
  slice short.

- **Supply-chain hardening (L6).** `SECURITY.md` with a threat model that says plainly what is *not*
  in scope -- wrong numbers are correctness bugs and belong in the public tracker, where they can be
  argued about -- and what is: any path where a log record, an exception or a `Provenance` carries
  caller data beyond the column names it was given. `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1).
  Dependabot on `uv.lock` and on GitHub Actions, the second being the one that actually gets
  exploited: every workflow here holds `id-token: write` or `contents: write`. CodeQL over `python`
  **and** `actions`, at `security-extended`. OpenSSF Scorecard. Private vulnerability reporting,
  secret scanning and push protection enabled on the repository.

  Releases now also carry a **SLSA build provenance** attestation
  (`actions/attest-build-provenance`), which is a different claim from the PEP 740 one PyPI already
  had: PyPI's says "uploaded by this workflow", this one says "built from this commit", and it
  verifies with `gh attestation verify` without going through the index at all. The PEP 740
  attestations were checked rather than assumed -- `/integrity/.../provenance` returns both
  artifacts, publisher `causaldyn/causal-hybrid-control` via `release.yml`.

  README gains a **stability statement**: what 0.x promises, three tiers by what a break costs you,
  and the road to 1.0.

### Changed

- **`chc.mintime` is filed experimental, not evolving.** It solves the scalar double
  integrator's time-optimal problem in closed form and nothing more general, which is the
  README's definition of a module that carries one result. The tier table is new in this
  release, so no published promise moves.

- **`MatrixRatioAccuracy.ok` is deprecated for `status`: `"convicted"` or `"not_convicted"`, never
  `"certified"` (D13).** `ok = True` read as a certificate, and the refinement residual behind it
  is an estimate, guaranteed to majorise the error only once the per-node convergence rate reaches
  2 (`residual_bounds_iff_rate_reaches_two`). A rate is a ratio of two errors; the certificate holds
  one difference between two grids and no reference value, so nothing it evaluates measures one.
  Nor can the channel count stand in for it: the rate passes 2 on some `q = 3` grids, and on a
  correlated `q = 2` anchor one step from the existence boundary the default grid's rate is below 2
  and the residual understates the error (`test_the_ratio_status_can_convict_and_cannot_certify`
  measures both against the exact answer). `status` is a `chc.regret.MatrixRatioStatus`, derived
  from the bars rather than stored: `"convicted"` when the relative residual, or the isotropy bar
  where the channels are exchangeable, exceeds `tolerance`, and `"not_convicted"` otherwise, which
  is evidence and not a certificate.

  **Deprecated**, removed in 0.7.0: `ok` stays through 0.6.x as a property that raises a
  `DeprecationWarning` and returns `status == "not_convicted"`. Replace `cert.ok` with
  `cert.status == "not_convicted"` and `not cert.ok` with `cert.status == "convicted"`. `ok` is no
  longer a constructor argument, so drop `ok=` where you construct a `MatrixRatioAccuracy`
  yourself. No numeric behaviour changed: `status` is `"convicted"` exactly where `ok` was `False`.

- **`composition_transfer_certificate` now says why its fitted slopes are not the integers, and
  the difference is derived rather than tolerated.** The certificate reports
  `2.048478 / 4.012425 / 6.002273` against a theoretical `2 / 4 / 6`, and that excess had been
  read as agreement-up-to-noise. There is no noise in it -- the certificate is deterministic. With
  `e = delta^p` and `t = log(delta)`, `log R = const + 2 p t + lam e + 2 c2 e^2 + O(e^3)`, so an
  ordinary least-squares fit over a finite window necessarily reports
  `2 p + lam cov(t, e^(p t))/var(t) + 2 c2 cov(t, e^(2 p t))/var(t)`, with
  `lam = (2 b^3 - 6 b rr)/(rr^2 - b^4)` and `c2 = (b^6 - 8 b^4 rr + 5 b^2 rr^2 - 2 rr^3)/(2 (rr^2
  - b^4)^2)`. New derivation `validation/order_transfer_window.mac` (Maxima, cross-checked in
  giac); the two terms account for `4.09e-2` of the `4.85e-2` excess at `p = 1`, and what is left
  is one more power of `delta` across four windows.

  The same derivation bounds the window from the other end, which is the part that changes what a
  reader should do. `u*(b + e) - u*(b)` is a cancellation, so the regret's relative error grows as
  `delta_lo` falls: at `delta in [1e-5, 2e-4]` the `p = 3` fit reads `6.035`, and the two-channel
  and three-channel `delta^4` sweeps in `multivariate_interference_certificate` and
  `exposure_map_certificate` return `nan` outright, because the regret has underflowed to exactly
  zero and the fit takes `log 0`. The same 12-point fit at 60 digits reproduces the two-term
  prediction to `4.3e-25`, which is what identifies the miss as rounding rather than mathematics.
  No behaviour changed; `slopes` returns what it always did.

- **The statistical results the proofs cite are now named predicates in the theorem types, not
  prose in the file headers.** Five files -- `proofs/c2_end_to_end.v`, `van_trees.v`,
  `clustered_van_trees.v`, `action_van_trees.v`, `multivariate_van_trees.v` -- declare each cited
  input as a `Definition ... : Prop` carrying its citation (`CrossFitRemainder` for CCDDHNR 2018
  Lemma 6.1, `ClusterRobustSampling` for Hansen-Lee 2019 Theorem 2, `LocalQuadraticRegret` for
  Mania-Tu-Recht 2019, `ScoreIdentity` and `InformationDecomposition` for Gill-Levit 1995 and
  Gassiat-Stoltz 2024, plus `ClusteredVanTreesFloor`, `LowerLipschitzRegret`, `ActionVanTreesFloor`
  and `PsdDominates`), and the theorems are stated in those names. Three composed statements were
  added that read entirely in that vocabulary: `van_trees_floor_from_cited_inputs`,
  `clustered_regret_floor_from_cited_inputs`, `action_regret_floor_from_cited_inputs`.

  Nothing is assumed that was not assumed before -- every definition unfolds to the inequality the
  statement already carried -- and nothing became an `Axiom`. That choice is the point: an `Axiom`
  would make `Print Assumptions` list the citations by name, which reads like the stronger audit
  and is the weaker formalisation, because it turns theorems that are true outright into theorems
  true only if our transcription of the cited result is, and it would put those files outside
  Stdlib's classical reals. So the audit command is `Check <theorem>` (the cited names appear in
  the type) and `Print <Name>` (what was assumed under it); `just assumptions` still reports every
  lemma resting on Stdlib's four axioms and nothing else.

  A `grep` for one predicate now enumerates every result that rests on that paper, across files,
  which a header comment cannot do.

- **`capped_exploration_policy` documented `n* = sqrt(K T/(A c))/cap` as if it were exact; it
  over-states the stopping mass by a CONSTANT.** Under a constant cap the stopping round is
  `n = S/cap`, so the remaining horizon is itself a function of the mass and the first-order
  condition is a *quadratic* in `w = I0 + c S`: `A w^2 + (K/cap) w = K c T + K I0/cap`. Subtracting
  the balance the closed form solves -- the same one with the horizon held at the full `T` --
  removes `T` entirely and leaves `A(w0^2 - w^2) = K c S/cap`. That is exact at every finite
  horizon, not asymptotic: the cap-free form is an **upper** bound on the mass, and the gap is at
  most `K/(2 A c cap)`.

  So what the closed form drops is a constant, not a vanishing remainder, and the constant is the
  only place the cap level enters the mass above `O(1/sqrt(T))`. At the defaults and `cap = 0.01`
  the ceiling is `2.0165`, approached strictly from below (`1.834, 1.959, 1.998, 2.011, 2.015` over
  `T = 1e4 .. 1e8`) with the residual decaying as
  `(K + 4 A I0 cap) sqrt(K/(A c)) / (8 A c cap^2 sqrt(T))`. It is the tight actuator this hurts: at
  `T = 4000` the over-statement is `0.50%` of the mass at `cap = 0.316` and `236.5%` at
  `cap = 0.001`.

  No numeric behaviour changed -- `predicted_mass` already solved the quadratic as a fixed point,
  which is why the docstring and the code disagreed silently. `capped_exploration_policy` and
  `_self_consistent_mass` now say what is actually computed and where the closed form stands
  relative to it.

  Derived in `validation/capped_exploration_schedule.mac` STEP 7, proved in
  `proofs/capped_exploration_schedule.v` section (H), confirmed to 60 digits over nine horizons by
  `validation/capped_exploration_o1.gp`, and the `T = 3` optimum independently certified by z3 and
  cvc5 in `validation/capped_exploration_t3.smt2`.

### Fixed

- **`certify_safety` raised on a safe plan that crossed a flat point of its barrier.** A smooth
  barrier has states where its gradient vanishes, such as the centre of a ball `1 - |x|^2`, and
  there the identification radius `Delta * |grad h|` is zero at every sensitivity level, so the
  step holds at every `Gamma` or at none. `barrier_gamma_star` treated the zero norm as invalid
  input and raised, so a plan resting at the centre of its safe set could not be audited at all.
  It now returns `inf` where the step's threshold radius is nonnegative and `nan` where it is
  negative, the answers its other cases already give; a negative norm still raises.

- **`prescribe` raised on a plan starting in the middle of a two-sided bound, and checked any tie
  against an average of its margins.** The facade audited `h = min_j` of the bound margins through
  `certify_safety`, which reads `h`'s gradient, and `jnp.min` averages tied gradients. The two
  margins of a two-sided bound tie at its midpoint with opposite ones, so there the gradient was
  zero, the step's check vacuous and `gamma_star` raised `ValueError`: a pendulum at rest inside
  `|omega| <= 1` could not be prescribed at all. Reading the first tied margin instead would still
  certify a state leaving fast through the other, so the audit now runs `certify_safety` on each
  margin as its own barrier and certifies a step only if every margin at the minimum there is, the
  right derivative of a minimum being the smallest of its tied terms'. Off a tie it is the old
  audit field for field, which a test pins, and no number `mmm_demo.py` prints moved. A tied step's
  `gamma_star` is the weakest tied margin's, an upper bound on what a single action reaches. A held
  solve still takes one barrier, whose gradient at a tie is now the first tied margin's rather than
  zero; `plan.safety` carries the per-margin audit, as the certificate does, and `max_levers` ranks
  its candidates under `hold_constraints` on that audit too. Ranked on the solve's own, greedy kept a
  lever whose plan left through the untested bound at the first step and whose certificate then
  cleared none of it.

- **`DecisionCertificate.trustworthy_steps` trusted a plan whose tube was never evaluated.** Since
  0.5.0 it dropped a `None` prefix instead of counting it as zero, which its own docstring promised,
  so a plan with no error bound took the barrier's prefix as its answer: the confounded arm of the
  marketing-mix case study, whose fit carries no channel error, reported 12 trustworthy steps. An
  unevaluated tube now contributes zero. A missing barrier still does not limit the answer, because
  `None` there means no state was bounded rather than that a check was skipped. `mmm_demo.py` also
  called its `+4.3%` "more cumulative sales"; it is lift, cumulative sales over the do-nothing arm,
  and the README's spine numbers now match what `spine_demo.py` prints (13.59, 38.97, 1.17).

- **Three accuracy statements in `exact_matrix_ratio_moment` and `MatrixRatioAccuracy` held only in
  part.** At `q = 2`, a correlated `Omega` (`rho = 0.5`) is not "a flat factor of about 11" over the
  exchangeable error: that holds up to margin 2 only, and at margins 4 and 8 the factor grows from
  `10.9` to `128` and from `15.9` to `202` between 20 and 40 nodes, so correlation also slows the
  convergence. At `q = 3` the per-node rates came from grids that stopped at 7 nodes for `n = 7`;
  taken to 9 (`just paper-2` in `causaldyn-bench`), the geometric-mean rates over 4-9 nodes are
  `1.60` at `n = 5` and `2.16` at `n = 7`, so six digits need 31 and 21 nodes, not `~20-32`. And
  the refinement residual majorises the error iff the rate reaches 2 only for an error that keeps its
  sign and its largest entry; in general residual / true error is at least `|rate - 1|` (reverse
  triangle inequality), so a rate of 2 always suffices, and at `n = 7` with 8 nodes the residual
  majorised at `1.04` with the rate at `1.77`. No numeric behaviour changed.

- **`dual_weighted_error_estimate`'s docstring divided by `den(T)` twice.** Since 0.4.0 it has
  written the identity as `S_hat(0) - S(0) = (eps - int z.g) / den(T)` with the normalised adjoint
  `z(s) = Phi(T-s)^T v / den(T)`, which puts `den(T)` under the interior term twice. The identity is
  `eps/den(T) - int z.g` with that `z` (`validation/mean_field_dwr.mac` STEP 3c); the code weights by
  `v^T Phi(T-s)` and divides once, so it was never wrong, and the certificate's `1.7%` is the code's
  number. The statement had joined STEP 2's un-normalised form to STEP 3's normalised weight. No
  numeric behaviour changed.

- **`panel_estimator_certificate`'s docstring quoted a table this routine does not produce.** The
  measured column came from an exploratory script that drew its panels from `jax.random.key(20000 +
  s)`; the routine draws from `key(seed + draw)` with `seed=20260904`, and nobody ran it at its
  defaults before the table was pasted in. It reproduces the quoted column exactly at `seed=20000`,
  so the code was never wrong -- the provenance was. At its own defaults the `phi = 0.9` verdict is
  unchanged in kind (every cell conservative, now by 17% to 31%, and on two further streams by 15%
  to 32%), but the `phi = 0.3` claims do not survive: at `g >= 6` the predicted reduction is 2% to
  7%, 300 draws cannot resolve it, and `ok` is False there on two streams of three. The docstring now
  carries the routine's own output and says so. No numeric behaviour changed.

- **`numpy>=2.0`, which is what the code already required.** `chc.deep_galerkin` calls
  `np.trapezoid`, added in numpy 2.0 under that name, while the floor said `>=1.26`. Nothing
  noticed because every resolution in practice pulls a jax that pins `numpy>=2.1`; a user who
  pinned an old jax would have got an `AttributeError` from a declared-supported configuration.
- **Two more stale copies of the version, found by looking for siblings of the one 0.5.1 fixed.**
  `CITATION.cff` and the README's BibTeX block both still said `0.3.0` -- so GitHub's "Cite this
  repository" and any paper citing this library were naming a version two minors old. Same cause as
  `__version__`: a hand-maintained duplicate of `pyproject.toml`'s `version`, agreeing with itself
  and therefore invisible.

  `tests/test_release_metadata.py` now pins all of them -- `CITATION.cff`, the README BibTeX, and
  `SECURITY.md`'s supported-versions row -- against `pyproject.toml`, which is the file a release
  commit edits. Confirmed each assertion fails when the stale value is put back.

- `CONTRIBUTING.md` said Python 3.12–3.14; the floor has been 3.11 since the lint matrix was
  widened.

- **A carryover-blind baseline for the marketing-mix case study, and what it measured.**
  `run_marketing_mix` gains a `myopic` arm: the *same identified fit* the `adjusted` arm plans from,
  spent on this week's return alone, at the same total budget. Its purpose is to separate what
  identification buys from what the objective's HORIZON buys, which the previous three arms could
  not distinguish -- `flat` is neither identified nor forward-looking, so `adjusted > flat` credited
  both at once.

  A rule constant in time is not an approximation of myopia on this plant, it is myopia's exact
  answer: the immediate increment `gamma_c * spend_c` is linear in spend, so "re-optimise every week
  for this week's sales" fills the highest-`gamma` channel to its ceiling and spills to the next,
  with the same answer every week.

  What it then measured is not what it was built to show. Over eight seeds (`causaldyn_bench`
  Track M), mean lift over doing nothing: `adjusted 46.56`, `myopic 46.88`, `flat 44.11`,
  `confounded 36.70`. Adjusting for the season is worth `+9.9` and wins at **8 of 8** seeds; looking
  past this week is worth `-0.3` with its sign flipping **5/3**, inside `6.2%` of the mean lift.
  Both identified rules beat the equal split at 8 of 8.

  And the design that flips it is one line: a myopic rule loses when the carryover ordering
  *contradicts* the immediate one, not merely because carryover exists. Here `beta_c/theta_c` ranks
  the channels `(1.29, 1.50, 1.60)` against `gamma_c`'s `(0.50, 0.20, 0.35)` -- the two disagree
  about the top channel but agree about which to drop. Re-parameterise to `beta/theta` of
  `(0.07, 8.00, 1.60)` at unchanged `gamma`, so the myopic ordering is untouched by construction,
  and the whole-horizon plan wins **6 of 6** by `2.11..3.40`. The module's honest scope now says so;
  the case study's headline is the identification, and the horizon is a second, smaller and
  plant-dependent effect.

- **Docstrings and docs pages pointed into a repository no reader can open.** Module and function
  docstrings cited `plans/<n>` and `discoveries/theorems.md`, paths in the author's research
  repository, which is not public, so the API reference sent a reader to nothing. A pointer that
  carried a result now names the public file that holds it -- a proof under `proofs/`, a derivation
  under `validation/`, a page of the site -- and one that only recorded where an idea came from is
  gone. `tests/test_docs_self_contained.py` fails on such a path anywhere under `src/chc/` or
  `docs/`, or in a notebook.

## [0.5.1] — 2026-09-09

### Fixed

- **`chc.__version__` was a literal, and it reported `0.3.0` from a 0.5.0 install.** It had been a
  second copy of `pyproject.toml`'s `version` since 0.3.0 and both releases since forgot it, which
  is what a second copy does. Caught by installing 0.5.0 from the index and asking the wheel what
  it was -- not by any check in the repo, since the literal agreed with itself everywhere.

  It matters past the cosmetic because of what reads it. `Provenance.chc_version` is the field that
  says which version produced the numbers beside it, and a caller reading `chc.__version__` to
  stamp their own artefacts was recording a version that did not. (`Provenance` itself was already
  correct: it has read package metadata since it was written.)

  Fixed at the producer -- `__version__` now comes from the same
  `chc.panel.installed_version()` the provenance uses, so there is one source of truth and it is
  the metadata `uv build` writes. `installed_version` is exported, since a caller stamping their own
  records should not have to reach for a private name. A test pins `chc.__version__` against
  `importlib.metadata.version`, and it fails when the literal is put back.

## [0.5.0] — 2026-09-09

### Added

- **The fit and the planner were using different integrators, and `prescribe` now does not.**
  `fit_causal_residual` reads the state rate off the log as a forward difference
  `(x_next - x)/dt`, while `causal_plan` and `rollout` integrate with RK4. Fitting one map and
  planning with the other is a deterministic bias, and not a small one: on a linear plant at
  `theta*dt = 0.7` the decay comes back `-0.502` against a true `-0.700`, and -- the number that
  actually steers the optimiser -- **the control channel comes back `0.574` against a true
  `0.800`**, a quarter of it gone. The gap is exactly the RK4 amplification
  `1 + z + z^2/2 + z^3/6 + z^4/24`, which is how it was identified rather than guessed at.

  New `integrator=` argument on `fit_causal_residual`. `"rk4"` closes the gap by **defect
  correction** -- fit, step the fitted field with RK4, add the leftover `(x_next - RK4(F))/dt` back
  onto the target rate, refit -- rather than by inverting RK4 in closed form, which does not exist
  for a nonlinear field. It recovers `-0.698` and `0.798` on the same log. It stops **per state**
  rather than on a pooled criterion, which was the one real subtlety: a state the model cannot
  represent has a defect floor orders of magnitude above one it can, and pooling let the
  marketing-mix plant's seasonally-driven sales row halt the adstock rows at half their remaining
  gap. Every solve downstream of the target rate is separable across output columns, so freezing one
  column's target while another keeps moving is well defined.

  It is not free. The corrected target carries the defect's noise, so the channel's standard error
  grows -- `0.016` to `0.061` on the `chc.mmm` plant. The bias removed was deterministic and the
  variance added is not, which is the trade, stated rather than hidden.

  **Defaults differ on purpose.** `fit_causal_residual` keeps `"euler"`, so no shipped fit changes
  meaning and a caller whose panel is genuinely discrete-time (a weekly budget is not a sample of an
  ODE) keeps the one-step map as the model. `prescribe` defaults to `"rk4"`, because it *knows*
  where the field is going. `CausalDynamicsFit` gained `integrator` and `integrator_defect`, the
  latter being the RMS one-step defect under whichever map was asked for -- the honest check that
  the fixed point converged, and it floors at the observation noise rather than at zero.

  The `chc.mmm` headline numbers moved and its conclusion did not: adjusted still beats a
  matched-budget flat split, now by 4.4 / 4.3 / 7.5 / 8.0% across four seeds against
  4.3 / 4.8 / 7.7 / 8.3 before. That is the expected shape, since every arm there is audited on the
  true plant rather than on the planner's own forecast -- which is exactly what the module's honest
  scope note said the gap did and did not touch.

- **`prescribe` now says what it is doing while it does it, and says failure in a type.** Each
  decision point emits one stdlib `logging` record on `chc.decision`, keyed by `chc_event` --
  `precision`, `adjustment`, `fit`, `abort`, `plan`, `certificate` -- with the numbers a downstream
  JSON handler would want as `extra` fields (the fitting method, the identification radius, the
  overlap, the solver status and iteration count, `Gamma*`, the certified horizon, and the wall
  time of the fit and of the solve). No handler is installed and no level is set: a library that
  calls `basicConfig` takes a decision that belongs to the application.

  Two records are `WARNING` rather than `INFO`, being the two worth waking someone for: a panel
  built without `JAX_ENABLE_X64=1`, and a graph under which no observed set identifies the effect.
  The precision one is a **warning and not a refusal** -- JAX is single-precision by default, the
  harm is plant-specific, and `Provenance.x64` already travels with every result -- so a caller who
  needs the guarantee asserts on the provenance rather than having a default chosen for them.

  New `DecisionError(ValueError)` and `NotIdentifiedError(DecisionError)` replace the bare
  `ValueError`s. Both remain `ValueError` subclasses, so nothing that caught the old type stops
  catching them; what they buy is that a caller falling back to `chc.sensitivity`'s partial-
  identification path can trigger on the *one* failure this library exists to produce, instead of
  matching on a message. A column that is simply absent still raises `KeyError`, matching `Panel`
  lookup: a missing name is a lookup failure, not a bad decision.

- **`tests/test_decision_properties.py`: one hypothesis invariant per layer of the facade.**
  Projection idempotence and box membership; the §40 certified prefix monotone in the assumed
  `Gamma`; the schedule inside the lever band over random boxes; `to_json` surviving `json.dumps`;
  the panel fingerprint blind to dictionary order and not to a changed value; d-separation symmetric
  over random DAGs; and the canonical adjustment set never containing the outcome or a descendant of
  the treatment.

  That last one is stated on the *output* rather than by asking `is_valid_adjustment_set`, and the
  difference was measured, not assumed: both methods read the same `forb`, so a consistency check
  between them is a tautology. Dropping `Y` from `forb` -- the exact pre-release defect a
  brute-force cross-check caught before 0.5.0 -- leaves the consistency property green and fails
  the output property. Every property here was confirmed to fail under a mutation of the code it
  claims to constrain.

- **`chc.mmm`: marketing-mix budget scheduling, the case study `prescribe` was built for.** A
  saturating carryover plant where the confounding is not hypothetical -- media spend is planned
  *against demand*, so a model fitted on the log credits the channel with the season.

  ```
  | arm        | total spend | cumulative sales |    lift | lift / extra spend |
  | adjusted   |      41.677 |           84.048 | +42.984 |            +1.0779 |
  | confounded |      35.710 |           78.739 | +37.674 |            +1.1110 |
  | flat       |      41.677 |           82.257 | +41.193 |            +1.0330 |
  | none       |       1.800 |           41.064 |  +0.000 |                nan |
  ```

  Three readings of one log by the same optimiser. **At matched budget the prescribed schedule buys
  4.3% more cumulative sales than an equal split** (4.4 / 4.3 / 7.5 / 8.0% over four seeds), by
  front-loading to build carryover and then tapering. The **confounded** arm -- an empty adjustment
  set asserted, which is what fitting the log directly amounts to -- credits every channel with the
  season and inflates them unevenly (`2.23x`, `4.84x`, `3.04x`), so it believes it needs less
  budget, spends 14% less and buys 88% of the lift (0.78-0.88 over four seeds).

  Two things the module exists to say out loud. **Return-per-unit-spend rewards under-investment**
  under diminishing returns: the confounded arm looks *better* on it (`1.111` against `1.078`) while
  buying less, which is why the arms are compared at matched budget and a test pins that inversion.
  And **cumulative sales, not terminal sales, is the metric**: an optimiser that understands
  carryover front-loads and tapers, which raises the area under the curve and lowers the endpoint.
  The first draft of this module scored on the endpoint and duly ranked the flat split first.

  The plant is control-affine by construction, with each channel acting twice: an immediate
  incremental return `gamma_c` that is the **control channel** and is what gets confounded, and a
  carried-over return `beta_c` through a saturating adstock that is part of the **drift**. The
  adstock rows are mechanical and are handed to `prescribe` as `known=`, so the fit has only the
  sales row to learn. Every arm is audited by rolling its schedule out on the *true* plant, as
  `chc.spine` does, rather than on the planner's own forecast.

  **A library finding fell out of the `known=` check.** `fit_causal_residual` reads the state rate
  as a forward difference `(x_next - x)/dt` while `causal_plan` rolls out with RK4, so at a coarse
  `dt` the residual silently absorbs the gap between the two integrators. It is not small: at
  `theta*dt = 0.7` the fitted decay is `-0.503` against the `-0.7` handed over as known, a 28%
  discrepancy that is pure discretisation. The test asserts the residual on those rows equals the
  closed-form RK4 amplification gap rather than asserting it is zero -- which is both honest and a
  stronger check, since anything else leaking into a "known" row now fails it.

- **`chc.prescribe` runs the whole chain in one call** (`chc.decision`). Panel of logs in,
  certified intervention schedule out: adjustment set from the graph, control channel from
  cross-fit Robinson DML, constrained plan with a Gronwall tube, barrier priced against
  confounding. No new estimator, no new solver, no new guarantee -- what did not exist was a way to
  run the existing layers in that order without re-deriving the wiring, so every demo was five
  imports and forty lines.

  ```python
  panel = Panel.from_frame(logs, unit="region", time="week")
  graph = CausalGraph.from_edges([("demand", "incentive"), ("demand", "supply"), ...])
  out = prescribe(
      panel,
      levers=[Lever("incentive", -2, 2, unit_cost=0.05)],
      target=Target("supply", 1.0),
      constraints=[Constraint("wait", hi=0.5)],
      adjustment=graph,
      horizon=15,
      dt=0.1,
      tolerance=0.5,
  )
  print(out.report())
  ```

  **The causal assumption is a required argument.** `adjustment=` takes either a `CausalGraph`, from
  which the set is *derived* and can come back `not_identified`, or a sequence of names, which
  *asserts* it. There is no default, because the default would be "adjust for nothing" -- a causal
  claim, not the absence of one.

  **Two axes, never merged.** `DecisionCertificate` reports identification (about the data and the
  graph) separately from certification (about model error and the barrier), following
  `CausalPlan.certificate_status` vs `solver_status`. A plan fully certified over a channel nothing
  identifies is a trustworthy tube around a meaningless action, and `trustworthy_steps` is the one
  number that respects both -- zero whenever the effect is not identified, whatever the tube says.
  An unidentified effect produces **no schedule at all**: `Prescription.schedule` raises, as
  `CausalPlan.certified_actions` already does, rather than hand back actions that look like every
  other schedule and mean nothing.

  **Omitting `tolerance=` switches the tube off** instead of setting it to infinity. This library
  cannot know how much trajectory error a caller accepts, and a certificate at infinite tolerance
  passes over the whole horizon while proving nothing.

  `Prescription.report()` is Markdown from string templates -- no plotting dependency, so the
  output is deterministic and a test asserts on it; `to_json()` is schema-versioned; `reach()`
  ranks levers by fitted channel **times box width**, because a large coefficient on a lever that
  may barely move is not a large lever. Ranked from the same fit that produced the plan, so the
  ordering cannot contradict the schedule printed beside it.

  The three-arm test is the load-bearing one: the same logs read three ways. Adjusted for the
  confounder the channel comes back `0.81` against a true `0.80`; with an empty adjustment
  *asserted* it comes back `2.09`; with the confounder declared latent there is no schedule.

  Two deviations from the plan's specification, both deliberate. `Lever.cap_per_step` is **not**
  shipped: the solver constrains a box, not a rate, so the field would have been silently ignored,
  which is worse than absent -- it waits on general constraints (Dykstra). And
  `DecisionCertificate` carries no `regret_bound`, because nothing in `chc.regret` takes a
  `CausalPlan` and a fabricated one would be the only uncertified number on a page of certified
  ones.

  The module is `chc.decision`, not `chc.prescribe`: the headline export is a *function* named
  `prescribe`, and a same-named module inside the same package is shadowed by it -- after
  `import chc.prescribe`, `chc.prescribe.Lever` raises `AttributeError`. It was the library's only
  such collision, and a check for the class is now trivial (`iter_modules` against `__all__`).

- **`chc.graph.CausalGraph` derives the adjustment set instead of asking the caller to type it.**
  Every effect estimator here takes `covariates=("x", "z")` -- a causal claim entered by hand, whose
  two failure modes are silent. Adjusting for a collider *opens* a path that was closed (M-bias);
  adjusting for a mediator removes part of the effect being estimated. Neither raises, neither fits
  worse, and both change the number.

  `CausalGraph.adjustment_set(treatment=..., outcome=...)` returns the canonical set of Perkovic,
  Textor, Kalisch and Maathuis (2018), `Adjust(X, Y, O) = (an(X u Y) n O) \ forb(X, Y)`, which is
  valid **iff any set of observed variables is** -- so one construction answers both questions, and
  a failed check is a proof that nothing else would have worked either. The result is an
  `AdjustmentSet` carrying `status` beside `covariates`, because an empty tuple means two opposite
  things: *identified, nothing to adjust for* (a randomised lever) and *not identified* (confounded
  through a latent). `__bool__` reads the status, not the length, so the first is truthy.
  `not_identified` names the latents whose measurement alone would flip the verdict -- the blame a
  caller can act on, rather than the longer list of latents that merely sit on some open path.

  Also `d_separated` (Koller-Friedman Bayes-ball), `is_valid_adjustment_set`, `parents` /
  `children` / `ancestors` / `descendants`, and `require_columns`, which names every missing column
  at once. Treatment and outcome accept a name or a sequence of names, since the multi-lever case
  is the one this library exists for. Pure Python over names and sets -- no NumPy, no JAX.

  **Verified against implementations that share no code with it.** `d_separated` is checked on
  random DAGs against textbook path enumeration (16 808 cases in the scratch sweep, > 500 kept in
  CI), and the canonical set against exhaustive search over every subset of the observed nodes
  (2 697 cases, both branches exercised). That sweep found one real defect before release: with no
  causal path from `X` to `Y`, `cn(X, Y)` is empty, so the literature's `forb = de(cn) u X` does not
  contain `Y`, and the construction offered to adjust for the *outcome* -- which d-separates `X`
  from `Y` trivially and certifies nothing. `forb` here is `de(cn(X, Y)) u X u Y`.

- **`chc.panel.Panel` checks a long panel's `(unit, time)` index once, and pivots it once.**
  The estimators want panel data in two incompatible shapes -- a dense `(n_units, n_periods)` matrix
  for `chc.did` and `chc.scm`, flat named columns everywhere else -- and callers have been pivoting
  between them by hand. That pivot is where the quiet failures live: a duplicated `(unit, time)` row
  keeps whichever value was written last, a missing one becomes a zero, and neither surfaces until
  an estimate is already in a slide. `Panel.from_frame(data, unit=..., time=...)` refuses all three
  and names the column *and* the entity: which unit appeared twice at which period, which unit has
  no row at which period, which column is `nan` for whom. `wide(name)` is the checked pivot;
  `codes()` ranks labels rather than assuming they are `0..T-1`; `cluster=` is declared once, where
  it belongs, since it is a property of the sampling design and not of the estimator.

  `Provenance` travels with the panel: a sha256 over the column bytes, the library version, the row
  count, the column names, an optional `seed=` for simulated data, and
  **`jax.config.jax_enable_x64`**. The last is not decoration -- this
  library has already been bitten by it, since a threefry key spends a different number of bits per
  element at the two settings and therefore draws a *different* sample from the same seed. A seed
  alone does not name a dataset. Two panels agreeing numerically but differing in dtype hash
  differently, which is the honest answer, because they will not produce the same numbers.

  The private `Panel` type alias in `chc.did` and `chc.scm` -- a wide `NDArray[float64]`, never
  exported -- is renamed `Outcomes`, so one name means one thing.

- **`exact_matrix_ratio_moment` works at any channel count the route allows, not just two**
  (`chc.regret.exact_matrix_ratio_moment`). The channel count is read off `regressor_cov`'s shape
  (`q = regressor_cov.shape[0] // n`), so the signature is unchanged for existing two-channel
  callers and `nodes` now defaults per `q` (40 at `q = 2`, 6 at `q = 3`).

  The enabling identity is that Isserlis' pairings are a sum over the symmetric group,
  `E[prod_i z'K_i z] = sum_{sigma in S_m} 2^(m - c(sigma)) prod_{cycles} tr(...)`, whose weights
  sum to `(2m-1)!!`. That retires the hand-written three-form table rather than generalising it --
  one definition covers every `q`, it reproduces the shipped `q = 2` numbers to `2.3e-15`, and it
  is *faster* than the special case it replaced, because prefix sharing turns 25 920 word
  evaluations at `q = 3` into 3 336 batched gemms.

  Two limits, with different causes, both enforced. The Ingham-Siegel route needs `s = 2` at every
  `q` while `Gamma_q(s)` converges only for `s > (q-1)/2`, so the ROUTE ends at `q <= 4` --
  structural, and no amount of compute buys past it. The plan ends one step earlier, at `q = 3`,
  because `q = 4` would need `5760 x 5040 = 29` million terms.

  Accuracy is reported, not assumed, and at `q = 3` what it reports is a percent, not six digits.
  The cone is six-dimensional, and the grid was taken as far as it will go against the Wishart
  anchor `E[M^-1] = I/(n-q-1)`:

  | nodes | points | abs err, `n = 5` | abs err, `n = 7` |
  |---|---|---|---|
  | 4 | 4 096 | 2.92e-1 | 9.55e-2 |
  | 5 | 15 625 | 4.68e-2 | 5.67e-2 |
  | 6 | 46 656 | 8.66e-2 | 1.87e-2 |
  | 7 | 117 649 | 6.69e-2 | 1.12e-2 |
  | 8 | 262 144 | 4.64e-2 | -- |
  | 9 | 531 441 | 2.76e-2 | -- |

  **1.6 digits for 531 441 points.** The measured rate is `1.6x` per node at `n = q + 2` and `2x`
  at `n = q + 4`, so six digits would need `nodes ~ 20-32`, i.e. `6e7` to `1e9` points: not
  expensive, unreachable. An earlier draft of this entry read the two-point `4.2-6.2x` slope as a
  rate and predicted six digits at `nodes ~ 11-13`; the full curve withdraws that. The `q = 3`
  default is 6 rather than 8 for the same reason -- at `n = 5`, `nodes = 8` evaluates 17x the
  points of `nodes = 5` and is no more accurate (`4.64e-2` against `4.68e-2`). Wall-clock figures
  that appeared in an earlier draft are withdrawn: the same cell measured 3218 s and 1499 s on the
  same machine depending on load, while the accuracy column is bit-identical across both runs.

  Convergence is monotone only with margin from the existence boundary: at `n = q + 2` the
  sequence goes `4.68e-2, 8.66e-2, 6.69e-2, 4.64e-2, 2.76e-2`.

  Seven ways out were measured and all seven lost. Four rules -- a Smolyak sparse grid on nested
  open Fejer-2, per-axis Cholesky scaling, Aitken extrapolation over three grids, and whitening
  the cone by `E[M]^-1/2`. Three diagnosable mechanisms, each of which would have had a fix, were
  ruled out by measurement: ill-conditioning (`cond(tilt) <= 1038` over the whole grid), a peak
  the grid straddles (the top node carries under 1.6% of the mass), and a truncated tail
  (enlarging the domain strictly hurts -- `4.7e-2 -> 7.8e-2 -> 3.1e-1 -> 5.7` at 1x, 2x, 5x, 10x
  the probe scale). What is left is ordinary slow convergence in six dimensions with no lever
  attached, and the docstring says so rather than quoting a convergence the tool does not have.

  An eighth way out, randomised QMC, lost too -- and its failure was mis-diagnosed once before it
  was measured. Scrambled Sobol at `q = 3, n = 5` beats the grid at 4 096 points (`1.5e-1` against
  `2.9e-1`), loses at 16 384, and at 65 536 has a replicate spread larger than its error. An
  earlier draft blamed the half-line map's Jacobian at the cube boundary; measured, the transformed
  integrand is nonnegative, its tail exponent is at least 4 on every ray and the dominant points
  are interior. What they share is a `T` within a few percent of rank one (the three largest carry
  `eig(T) = [350, 0.20, 0.10]`, `[255, 0.86, 0.03]`, `[83, 0.97, 0.11]`), a corner of measure
  `~3e-5` under the Cholesky map, so per-point contributions have kurtosis `1 300-1 900` and one
  point can carry 10% of the sum. The grid sees it from the other side: at `nodes = 5` the three
  outermost `l00` nodes carry 99% of the `(0,0)` entry. In spectral coordinates `T = Q Lambda Q'`
  the kurtosis is `6.6` against `128` at `n = q + 4` but stays near `940` at `n = q + 2`. The two
  cells fall either side of a moment condition: for `B > 0` the sandwich lies between
  `lambda_min(B) M^-1` and `lambda_max(B) M^-1`, so it is square-integrable under the Wishart law
  iff `E[W^-2]` is, and von Rosen's `E[W^-2] = (n-1) I / ((n-q)(n-q-1)(n-q-3))` poles exactly at
  `n = q + 3` -- one step past the `n = q + 1` pole of `E[W^-1]`. Both checked: Maxima identity 28
  verifies the pole for `q = 1..5` and integrates the exact `q = 1` case `1/((n-2)(n-4))` at
  `n = 5..10`, and Monte Carlo at `q = 2, 3, 4` matches the formula to `0.06-0.43%` at margin `+3`.
  That rules out sample-and-average on the
  boundary cell; it does not rule out every map, and the tensor rule converges there regardless, so
  what is bounded is the rescue rather than the integral.

  **A second new anchor, with CORRELATED channels.** For `numerator = denominator = I` and
  `regressor_cov = kron(R, I_n)`, `vec(X) ~ N(0, R (x) I_n)` gives `X'X ~ Wishart_q(n, R)`, so the
  sandwich collapses to `E[(X'X)^-1] = R^-1/(n - q - 1)`. It is the first anchor here whose answer
  is NOT isotropic -- at `q = 2` the off-diagonal is `-r/((1-r^2)(n-3))`, which a rule blind to the
  channel correlation could not produce -- and a 4e6-draw Monte Carlo confirms it to 2.5e-4. It
  generalises: for `regressor_cov = kron(R, S)` and `denominator = S^-1` the answer is
  `(tr(BS)/n) R^-1/(n - q - 1)` for any PSD numerator `B`, which contains every anchor this
  function has. No matrix square root is needed to see it -- factor `S = FF'` and `R = GG'` for any
  invertible factors, and `X = F Z G'` for a standard `Z` makes the denominator `G (Z'Z) G'` (`S`
  cancels entirely) and the numerator `G Z' (F'BF) Z G'`, so the `Omega = I` anchor applies to the
  bracket and `tr(F'BF) = tr(BS)`. Checked symbolically (Maxima identity 30, on symbolic `Z`, `F`,
  `G` and `B`), formally (`proofs/general_q_ratio_moment.v` section (G): the pole is the same
  `E[W^-1]` pole, the Wishart constant is the degeneration, and the three-way scaling law
  `beta*sigma/rho`), and numerically -- at `q = 2, n = 6` the rule matches it to `2.5e-7` relative
  while every plausible variant of the formula (`tr(B)` for `tr(BS)`, `tr(B)tr(S)/n^2`, `R` for
  `R^-1`) is off by more than `0.1`.

  The same factorisation makes a Kronecker `regressor_cov` **reducible** -- run the isotropic
  problem on the congruences and conjugate back -- and that was proposed as a fast path. It is
  **not shipping.** Measured against the direct route the accuracy ratios over three cells are
  `1.82x`, `1.49x` and `0.65x`: the reduction loses on one of them, so the branch would move the
  answer's error by less than a factor of two in an unpredictable direction while adding a second
  implementation to keep in sync. The mechanism proposed for the expected win was wrong too --
  conjugating by `R^-1/2` was supposed to amplify the error by `cond(R)` and amplifies it by
  `0.90-0.94x`. The identity ships as an exact test and a lemma; the branch does not.

  **What the new anchor then corrected was three claims made from it in a first draft, all wrong
  for one reason: they compared numbers computed in different normalisations.** The `n = 7` column
  of the accuracy table is an ABSOLUTE max-entry error while the `n = 5` column is both, and the
  correlated cell had been quoted as a single entry's relative error. Recomputed in one convention
  (max entry, relative):

  - the correlated cell is 1.6x and 1.4x worse than the exchangeable one on the two coarse grids,
    0.63x on the third and 1.3x on the fourth -- not "2x worse at every size";
  - `matrix_ratio_certificate`'s residual / true error there is 2.42, 5.80, 1.44 at
    `nodes = 5, 6, 7` -- CONSERVATIVE, and more so than on the exchangeable cell (2.06, 3.64,
    0.78). The claim that it understated by 41x is withdrawn;
  - and what governs the `q = 2` accuracy is the MARGIN from the existence boundary, not the shape
    of `B` or `Om`. At `nodes = 40` the relative error is 7.34e-6, 4.59e-8, 3.35e-11, 4.23e-13 at
    `n = 5, 6, 8, 12`, and an anisotropic `B` at `n = 6` reproduces the isotropic numbers exactly.
    Both earlier qualifiers -- "machine precision only when the numerator is a multiple of the
    identity", then "only on isotropic cells" -- are withdrawn in favour of the margin.

  The repair named above was built and closed on its budget rather than shipped. A tensor rule in
  spectral coordinates -- ordered eigenvalues through a gap parameterisation, so the Vandermonde is
  a polynomial rather than an absolute value, and an `SO(3)` product rule that is EXACT on 27 nodes
  whenever `regressor_cov = I` -- is 31.8x more accurate than the shipped grid at the matched
  46 656 points on `n = q + 4` (both sides the `(0,0)` entry's relative error). It still misses six digits (3.63e-4 at 74 088 points), does not win at all
  on the existence boundary, and is only 7x better on a correlated cell where both rules are
  erratic. A 7x constant does not pay for a second coordinate system and its Haar quadrature.

  A new exact anchor with an ANISOTROPIC numerator: for `Omega = I`, `C = I` and any PSD `B`,
  `E[M^-1 X'BX M^-1] = (tr B / n) I / (n - q - 1)` (polar decomposition `X = HT`, `H` Haar and
  independent of `T`, `E[H'BH] = (tr B / n) I`; Maxima identities 25-27). It is the first check of
  the general code with a numerator that is neither the identity nor a projection, and it
  the first cell where `B` can be varied against a known answer at all. With a random
  positive-definite `B` the rule lands at `7.7e-6, 1.2e-7, 1.1e-8, 2.0e-9` for
  `nodes = 20, 40, 60, 80`. Those are ABSOLUTE errors at `n = 7`; recomputed as relative errors
  they match what `B = I` gives on the same cell, so the reading of them as "algebraic off
  `B` proportional to the identity" is withdrawn -- see the normalisation note above. What governs
  the `q = 2` accuracy is the margin, and `B` moves only the constant.

  The error bar comes free where it matters: on an exchangeable problem the exact answer is
  isotropic, so half the observed spread of the diagonal lower-bounds the largest entry error with
  no reference value in hand -- measured at 77% and 99% of the true error. It is a necessary
  condition only: a grid can be isotropic and uniformly wrong.

- **`matrix_ratio_certificate` -- the same value, plus what the grid is worth**
  (`chc.regret.matrix_ratio_certificate`, `MatrixRatioAccuracy`). At `q = 3` the returned array
  carries a percent-scale quadrature error and reveals nothing about it, and the isotropy bar above
  only exists on exchangeable problems -- precisely not the anisotropic ones, where convergence is
  worst. This attaches the grid-refinement residual `max|X(nodes) - X(nodes-1)|`, which works on any
  problem. Cost is one coarser grid, about 26% at `nodes = 5`.

  It is an ESTIMATE, not a bound, and exactly when it fails is now known rather than tabulated. A
  refinement residual measures the STEP, not the remainder: for a monotone same-signed error
  sequence it is identically `e(k-1) - e(k)`, confirmed to `5e-5` relative against the exact
  anchor. So `residual / true = r - 1` with `r` the per-node decay, and the residual majorises the
  error **iff `r >= 2`**. Below that it under-states by construction. The measured `q = 3` rates
  are `1.30, 1.44, 1.68` and the measured ratios are `0.30, 0.44, 0.68` -- `r - 1` to two decimals.
  Over 13 cells the ratio ranges `0.30x` to `5.26x` and falls below 1 in five, each one a cell
  whose rate is under 2. An earlier draft of this entry claimed "conservative in 6 of 6 cells";
  that is withdrawn.

  A three-grid rate estimator was designed and rejected on measurement. Under geometric decay
  `residual(k-1)/residual(k)` would equal `r`, making the certificate self-diagnosing for about 4%
  extra cost; measured, the residual ratios are flat (`0.96, 1.09`) while the error ratios are
  `1.44` and `1.68`. The error sequence is not geometric, so no Richardson-type correction exists
  and none was shipped.

  The certificate now carries a SECOND bar where one exists: `exchangeable`, `isotropy_bar` and
  `relative_isotropy_bar`. On an exchangeable problem the exact answer has a constant diagonal, so
  half the observed diagonal spread is a **proved** lower bound on the largest entry error -- and
  it costs nothing, being a function of the returned matrix. The precondition is decided rather
  than assumed: `Omega` must be invariant under permuting the `q` channels of `vec(X)`, which
  `q - 1` transposition checks settle, so a channel-asymmetric problem gets `nan` instead of a
  wrong number. `ok` now requires both bars, which can only tighten it.

  What it is worth, measured at `q = 3, n = 5` against the exact anchor: bar/true error is
  `0.99, 0.55, 0.45, 0.46, 0.48` at `nodes = 5..9`, against the residual's
  `5.26, 0.86, 0.30, 0.44, 0.68`. The bar is far steadier -- 0.45-0.55 past the coarsest grid,
  where the residual swings 17x. It does NOT rescue the cells the residual missed: at a 1%
  tolerance both convict all of them, so this is a safety net, not the fix. Nor is the steadiness
  a calibration -- five cells of one problem family is the evidence base that produced the
  retracted rate claim above.

- **The delayed-network panel leaves the cycle, and the network estimator reports uncertainty**
  (`chc.network_causal.torus_adjacency`, `DelayedNetworkPanel(graph=...)`,
  `estimate_network_effects(exclude_neighbours=...)` and its new `direct_se` / `spillover_se`).
  `DelayedNetworkPanel` was cycles-only, so Result 52's design law could only ever be tested on the
  one topology it has a closed form for. It now takes any **regular** adjacency as nested tuples --
  regular because the `neighbours` column is rectangular and a varying degree would need a sentinel
  every consumer would have to know about. `graph=None` keeps the cycle and a byte-identical draw.

  `estimate_network_effects` returns **cluster-robust** influence-function standard errors,
  clustered on `cid`. Which coefficient the correction reaches is decided by which regressor is
  smooth: measured clustered / i.i.d. is `0.93` on the direct effect and `1.87` on the spillover,
  because the exposure is a shell sum while the treatment's exogenous part is i.i.d. across units.
  One i.i.d. SE for both would understate exactly the coefficient interference is about.

  `exclude_neighbours=True` is the Emmenegger-style baseline -- drop every training row whose unit
  neighbours a test unit. It is off by default and it raises rather than fitting on nothing when
  the test fold's hop-1 neighbourhood covers the training fold, which is what happens at `K = 2` on
  a `3x4` torus or a random cubic graph. Measured against it (`causaldyn-bench` Track N, `C_12`,
  `g = 2`, 120 draws): exclusion costs **+66%** MSE, contiguous graph blocks **+37%**, and the
  Result 52 design ties the graph-blind unit split. The law's own mass ratio -- `0.720` cycle,
  `0.974` torus, `0.966` cubic -- forecasts which topology has a design effect at all, and is right
  on all three.

- **The fold design is a MAXIMUM cut, and the exact optimum is now reachable at any `m`**
  (`chc.regret.fold_exactness_certificate`, `FoldExactnessCurve`; `optimal_fold_partition` gained
  `FoldDesign.route` and `banded_exact=`). Two things.

  **A naming correction with teeth.** Result 52 reduced the cross-fit variance to the same-fold
  2-walk mass `sum_f 1_f' Q 1_f` and called minimising it "the minimum-weight balanced cut". That
  mass is `1'Q1 - 2*cut` with `1'Q1` partition-free, so minimising it is **maximising** the cut of
  `Q(x)`: the problem is a max-bisection. The distinction is not cosmetic -- max-bisection has a
  constant-factor SDP approximation and min-bisection has none. Every formula and Rocq lemma of
  Result 52 was and remains correct; only the sentence drawn from them was inverted. What made the
  wrong name feel right is that `Q`'s edges are 2-WALKS: the optimum keeps *adjacent* units
  together (adjacency cut 6 of 12 on `C_12`, against parity's 12).

  **An exact route past the enumeration limit.** On a circulant the objective collapses to circular
  offset counts and `Q(x)` has bandwidth `2*dmax` -- set by the spillover truncation, never by `m` --
  so a dynamic program over `(window of B labels, running balance)` returns the global optimum in
  `O(4^B m^2)`: **1.0 s at `m = 240`**, where enumeration would walk `~1e70` designs. It reproduces
  enumeration to `2.8e-14` on all fifteen cells of `m in {10..18}`, and it refuses `m <= 2*band`,
  where the offsets `b` and `m-b` name the same pair and the collapse double-counts.

  That separates two numbers the previous certificate conflated. Past the enumeration limit the
  spectral-plus-swap fallback is exactly optimal in **one cell of twelve** (shortfall `0.00-2.06%`
  over `m in {24, 60, 120, 240}`), so the earlier "it finds the optimum on all eighteen instances"
  was a small-`m` fact read as a general one; and the Ky Fan bound's own looseness is `0.58-2.61%`
  and **flat in `m`**. What `FoldDesign.gap` reports is the two stacked, so it always dominates the
  true shortfall: `eps` certified implies `eps`-optimal, while a large gap convicts nothing.

  Cross-checked outside Python: polymake 4.15 maximises the same objective by exact rational LP over
  the 35 balanced cut vectors at `m = 8` and returns `3376/125`; Normaliz 3.11.1 counts the
  hypersimplex's lattice points at `m = 8, 10, 12, 14` as `C(m, m/2)`, all 0/1.

- **Result 51's `Psi` measured against a real cross-fit estimator** (`chc.regret.
  panel_estimator_certificate`, `PanelEstimatorGate`). Result 51 shipped `Psi` saying in its own
  scope note that it is a functional of the process, "not a re-derived estimator". This runs the
  comparison. The partition enters `Psi` once, linearly, with positive weight, and with a
  block-diagonal covariance over `g` independent clusters every partition-free factor cancels from
  the RATIO, leaving a Mobius function of the cluster count with `|ratio - 1| <= C/g`. **The design
  law is a finite-cluster statement**: more data as more clusters erases it, more data as longer
  panels or larger clusters does not.

  Against a ridge-polynomial DML fit over 300 draws (`m=12`, `p=12`, `K=2`): six cells of six agree
  on the sign, both predicted and measured wash out toward 1 with `g`, the functional is
  **conservative in every cell** -- the estimator gains 5-23% more from the good partition than
  `Psi` predicts -- and the bootstrap interval covers the prediction in **two cells of six**. So
  `Psi` is a ranking rule, not a point predictor of an estimator's variance ratio. The certificate
  gates the sign, the washout and the conservatism, and **counts coverage without gating on it**.

- **Folds on both axes of a delayed-network panel** (`chc.network_causal.panel_covariance`,
  `kronecker_spectrum`; `chc.regret.optimal_fold_partition(time_axis=...)`,
  `space_time_fold_certificate`, `SpaceTimeFoldCurve`). Result 51 showed the delayed-network
  covariance is separable only at `delta = 0`; Result 52 designed folds on the space axis and said
  so. The two-axis problem is not intractable. Writing `Sigma = sum_q P_q (x) T_q` with
  `P_{-q} = P_q'` and `T_{-q} = T_q'`, each `+-q` pair splits into a symmetric and an antisymmetric
  channel, so the **Kronecker rank is at most `2*dmax`** -- set by the spillover truncation, never
  by the graph diameter or the panel length -- and never `2*dmax+1`, because the `q = 0` and
  `q = dmax` factors are symmetric on every graph. Exactly `dmax+1` when the shell operators commute
  (cycle: `2, 3, 4, 5`) against `2*dmax` when they do not (path: `2, 4, 6, 8`), and `1` at
  `delta = 0`. Reproduced independently in Octave (`validation/space_time_folds.m`) and verified
  against 2e5 simulated panels.

  Two consequences for the design. A panel too short to resolve a shift cannot see the coupling it
  is designing for: once `delta*q` passes `p-1` the temporal factors become proportional and the
  rank saturates below the law (4 against 5, 7 against 8). And **two different mistakes cross over**
  -- scoring a time-constant fold with the cross-sectional weight costs `3.3, 8.7, 2.8, 0.3%` over
  `delta = 1..4`, while freezing the time axis costs `0.3, 3.0, 13.3, 19.5%`. At short delay the
  mistake to fix is the weight; at long delay it is the axis. `time_axis=None` is the default and
  reproduces the previous behaviour exactly.

- **Gamma is unfalsifiable, but it is not uncalibrated** (`chc.uncertainty.benchmark_gamma`,
  `negative_control_gamma`, `gamma_benchmark_certificate`, `GammaBenchmark`,
  `GammaBenchmarkCertificate`). Result 32 ships `Gamma` as the analyst's input and says so at every
  use. Two calibrations turn it into a number that can be argued about. **Benchmarking** drops an
  observed covariate from the propensity: the two fits differ by exactly the kind of odds ratio the
  MSM bounds, so `Gamma_j = exp(quantile_i |logit e(x_i) - logit e_{-j}(x_i)|)` is the sensitivity a
  confounder as strong as covariate `j` would generate (Cinelli-Hazlett, in MSM units).
  **Negative-control calibration** inverts a known-null outcome for the smallest `Gamma` that
  reconciles it -- a *lower bound* on the confounding actually present, so assuming less is refuted
  by the data rather than merely unappealing, and `inf` when the sample lies wholly on one side of
  zero and the model class is refuted instead.

  `multiples_of_strongest` is `log(Gamma)/log(Gamma_strongest)`, an **exponent**: odds ratios compose
  multiplicatively, so a confounder twice as strong as the benchmark is `Gamma_s^2`, not `2*Gamma_s`.
  The two readings coincide at `Gamma_s = 2` and nowhere else above 1 (Rocq
  `linear_scale_coincides_once`).

  Two measurements changed the design. The MSM's own statistic is the **sup** over units, and under
  an unbounded covariate the sup is an extreme order statistic: measured `309 -> 382 -> 397 -> 734`
  as `n` runs `500 -> 4000 -> 32000 -> 128000`, while the 95th percentile sits at `22, 24, 19, 19`.
  A benchmark that quadruples because more data arrived is not a benchmark, so `quantile` defaults
  to 0.95 and the chosen value is reported; pass `quantile=1.0` for the uniform bound. And the MSM
  interval is **not symmetric about the mean** -- a positive estimate is reconciled by the lower
  endpoint, a negative one by the upper, and the two read opposite tails. Reusing the upper tail for
  both understates the confounding: on a right-skewed null it returns a finite `Gamma` where the
  true answer is that no `Gamma` reconciles the sample at all.

  `validation/gamma_benchmark.mac` also collapses the shipped three-constant bound to one blend,
  `mu + (1 - 1/Gamma)*(CVaR - mu)`, verified against the code to 4.4e-16.

- **What a setpoint-tracked log identifies, and what it manufactures**
  (`chc.dynamics_id.closed_loop_gain_attribution`, `closed_loop_attribution_certificate`,
  `ClosedLoopAttribution`). Result 41 ended with an open item: why the interaction coefficient `b1`
  of `dx/dt = d + a*x + (b0 + b1*x)*u` comes out large and negative on a tracked zone. It is a
  property of the log. A proportional loop puts every sample on an affine manifold `x = c + m*u`
  with `m = -1/gain`, and restricted to it the four-term class collapses to a quadratic in the
  action where only `b1` reaches the `u^2` term. So **the interaction is the identified coefficient
  and the pole is not** -- the inverse of the usual reading -- and `b1 = C/m = -gain*C` with `C` the
  curvature of the response in the action.

  Two arms separate an interaction the plant *has* from one the loop *manufactures*. With a real
  `b1 = -0.30` the fit returns it exactly at every gain while the drift error stays at ~0.06 and the
  design's condition number is `3.7e16`. With **no** interaction but a curvature the class cannot
  represent, the fit answers `-gain*C`, growing linearly: `-0.073, -0.145, -0.378, -1.163` over
  gains `0.5, 1, 2.6, 8`. At gain 2.6 a curvature of 0.1454 is reported as `-0.37804`, against the
  `-0.3779` measured on the emulator. Exploration off the manifold is the remedy and it is cheap:
  `sigma = 0.05` drops the condition number to 893 and recovers the drift exactly.

  This also refutes the guess that `b1 = -1/gain`: that is the manifold *slope*, and it moves the
  opposite way in the gain -- the interaction grows with a tighter loop, the guess shrinks.

- **Global strong monotonicity of the congestion equilibrium**
  (`chc.games.equilibrium_monotonicity_certificate`, `EquilibriumMonotonicityCertificate`).
  Result 39 (b) bounds `||(I - S')^{-1}||` at the equilibrium -- an implicit-function derivative, so
  it prices infinitesimal perturbations, and the entry said so. `F'(x) = I + kappa*J(s(x))` with `J`
  a covariance matrix, so `F' >= I` at *every* `x`: `F` is 1-strongly monotone globally, and a
  finite operator perturbation moves the equilibrium one-for-one rather than only to first order
  (measured 0.829 <= 1 over 24 perturbations). On the fixed-mass tangent space the pairwise form of
  the variance gives a computable bound `1 + kappa*n*s_min^2`, exactly attained at the two-point
  uniform `s` -- the same configuration that makes the Popoviciu bound of Result 39 (a) sharp. z3
  and cvc5 both return unsat on the negation at `n = 3`.

  The measurement that matters for using it: the *tangent* improvement is local and **evaporates**
  over a box. Near a corner the softmax approaches a vertex, `s_min` collapses, and both the
  measured tangent modulus and its bound fall back to 1 (1.000183 over the box against 1.0521 on a
  ball around the equilibrium). Quoting Result 39 (b)'s strictly-better constant globally is the
  mistake this certificate exists to prevent; what survives globally is the ambient 1, which is what
  the finite-perturbation bound needs.

### Changed

- **`equilibrium_transfer_certificate` now measures the regularity its order claim assumes**
  (new fields `constrained_slope`, `vertex_regret`). The quadratic order needs the leader's optimum
  to move smoothly with the operator; an active constraint destroys that. With the budget constraint
  active the log-log slope falls from `1.973` to `1.135`, and at a vertex the argmax is locally
  constant, the plan does not move, and the regret is identically zero across the whole sweep -- not
  a degraded rate but the absence of one. The assumption was in the docstrings; it is now in the
  output, where it can fail.

- **The minimax LQ controller over a partially identified effect** (`chc.regret.minimax_action`,
  `minimax_lq_policy`, `minimax_lq_certificate`, `MinimaxAction`, `MinimaxBranch`,
  `MinimaxLQPolicy`, `MinimaxLQCertificate`). Result 33 proved by counterexample that certainty
  equivalence is *not* minimax for the LQ loss and closed with "a minimax LQ controller over the
  identified interval is not built in this repo". It is now, in closed form: the stage cost is
  convex in the effect so the inner maximum sits at an interval endpoint, the two endpoint branches
  cross at exactly two points (`u = 0` *and* the equalising action `target/b_hat`), and a convex
  piecewise quadratic is minimised at a branch minimiser or a kink -- four candidates, evaluated,
  exact. `minimax_lq_policy` runs the same form as a robust Riccati recursion, so the horizon policy
  is linear feedback rather than a minimax search.

  Three things fell out that are worth knowing before using it. The *optimistic* endpoint never
  supplies the answer -- the choice is between the CE action for the pessimistic endpoint and the
  equalising action, decided by `curvature*b_lo*halfwidth <= effort`. The correction has **no fixed
  sign**: the robust action is smaller than CE only when `curvature*b_lo*b_hat < effort`, and larger
  otherwise, so "be robust, act less" is a statement about expensive effort rather than about
  pessimism. And the dynamic-programming adversary that re-picks the effect every step -- normally a
  strict relaxation of a constant unknown effect -- buys nothing here, because the robust action
  always leaves the lower endpoint worst; a constant `b_lo` attains the value, measured to machine
  precision on 500 random instances. The horizon value is therefore the constant-effect worst case,
  not an upper bound on it.

  Scalar state and scalar effect. The multivariate lift is not built: with a matrix effect the inner
  maximisation is over a matrix ball and the endpoint argument does not survive.

- **`lam_unc = 1` is now a bound, not a knob** (`chc.adjoint.costate_norms`,
  `chc.adjoint.perturbation_cost_weights`, `ConfoundingRobustPenalty.certified`,
  `chc.uncertainty.confounding_cost_bound_certificate`). Result 38 (b) recorded that the §34
  inequality bounds the per-step *transition* error while the objective needs a cost-to-go
  multiplier `L_{V,t+1}`, and that `lam_unc` was absorbing it as an unidentified scale. The
  multiplier is now supplied, so the penalty at `lam_unc = 1` is an upper bound on what a
  mis-identified control channel can cost, in units of cost.

  It took three pieces, and the middle one only appeared because the certificate was written to
  fail. The adjoint norm `||lambda_{t+1}||` is the first-order sensitivity; the exact RK4 input map
  `dt (I + dtJ/2 + (dtJ)^2/6 + (dtJ)^3/24)` converts a *field* error into a *state* error (its
  spectral norm is 0.99990 on the shipped certificate, near `dt` but not `dt`, and it is not always
  on that side); and a second-order deviation tube closes the Taylor expansion. Without the third,
  the bound **fails at every radius** -- at the optimum the Cauchy-Schwarz step is nearly tight, so
  the positive `O(radius^2)` curvature the first-order expression drops is enough to break it. An
  adversary reaches 1.014 of the first-order term at radius 0.005 and 1.69 at 0.2, while the shipped
  weights hold at 0.995 and 0.953. `||lambda||` alone was a calibrated estimate, not a bound.

  `confounding_cost_bound_certificate` is the gate, and it attacks rather than samples: projected
  gradient ascent on the control-channel error over the spectral-norm ball, from several starts and
  both signs. Random sampling was the first version and hid a violation -- in four parameters it
  underestimates the worst case by more than the margin being tested. The bound is exact for a
  linear plant with a quadratic cost (the objective is exactly quadratic along a perturbation
  direction) and carries an `O(radius^3)` remainder otherwise; `radius = 0` returns the first-order
  weights, which is how the certificate reports both.

- **Per-lever action bounds** (`chc.control.Bound`, `broadcast_box`, `check_box`). `u_lo` / `u_hi`
  on `projected_gradient_control`, `lbfgs_box_control`, `box_stationarity`, `pessimistic_control`,
  `causal_plan` and `mpc_control` now take a scalar, a per-lever `(m,)` array, or a full
  `(horizon, m)` schedule. A real actuator set is rarely a cube -- a budget and a discount move in
  different units over different ranges -- and a single scalar pair forced the caller to widen every
  lever to the loosest one, which is a *larger* feasible set than the plant has. Purely widening:
  a vector spelling out the old scalar reproduces its answer exactly (asserted, not approximated).

  Two things are rejected rather than broadcast, because both were silent wrong answers rather than
  errors. A 1-D bound is read as **per-lever**, never per-step: for `m == 1` a `(horizon,)` array
  would broadcast along the lever axis and constrain the wrong thing, so a time-varying bound has to
  be spelled out in two dimensions. And an inverted box now raises -- `jnp.clip` with `lo > hi`
  returns `hi` everywhere without complaint.

  The box also stopped being static to the compilation: it enters the jitted program as an array, so
  a caller sweeping boxes compiles once rather than once per box value.

- **The solver says why it stopped, not only where it landed** (`chc.control.SolverResult`,
  `SolverStatus`, `projected_gradient_solve`, `chc.support.pessimistic_solve`). The tuple-returning
  `projected_gradient_control` / `pessimistic_control` could not distinguish a descent that reached
  its stopping rule from one that ran out of budget, so a planner acting on the second was acting on
  an unfinished solve with nothing to warn it. Three states: `converged` (the backtracking line
  search could not lower the cost by more than `tol` -- the method's own stopping rule),
  `max_iterations` (the budget ran out first), `no_progress` (not one step was accepted, so the
  answer *is* the caller's guess).

  The status deliberately does not claim optimality. A stalled line search is a statement about
  steps, not about gradients, so the stationarity residual `||u - P_box(u - grad J)||` is returned
  beside it and the caller judges. It is measured on the **augmented** objective for
  `pessimistic_solve`, since the penalties are what that descent actually minimised.

  Worth stating because it is the case the feature exists for: on the two-lever instance in the
  tests, a 5 000-step budget leaves the residual at `1e-4` -- an answer that looks finished -- while
  the descent in fact needs 5 574 steps under float64. A small residual is not evidence that the
  solve completed.

  `CausalPlan` gained `solver_status` and `solver_iterations`, which answer a **different** question
  from `certificate_status`: the certificate is about the model (how far the plan can be trusted
  given the error budget), the solver status is about the optimisation. A fully certified plan built
  on a truncated solve is a trustworthy tube around a suboptimal action, and nothing in the tube
  said so. The two existing functions are unchanged thin wrappers, so no caller has to move.

- **Fold design off the cycle** (`chc.network_causal.graph_shells`,
  `chc.regret.fold_heuristic_certificate`, `FoldHeuristicCurve`). `optimal_fold_partition` always
  took a shell decomposition, but the only way to *build* one was `cycle_shells`, so Result 52's
  design law could not be applied to a real topology. `graph_shells` computes distance shells for
  any undirected graph by repeated boolean products -- `dmax` is the spillover truncation and is
  small, so this beats a Python BFS and stays in NumPy. It reproduces `cycle_shells` exactly on
  cycles, preserves the partition property `tr(S_d S_e) = 0` that Result 51 rests on, and leaves
  out-of-range and out-of-component vertices in no shell, which is the right reading of a
  truncated spillover model rather than an invented distance.

  `fold_heuristic_certificate` then measures the thing Result 52's honest-scope note left open. The
  note says the design law is closed-form only on vertex-transitive graphs and that beyond them the
  problem "degrades to combinatorial search". **Measured, and it degrades in the closed form, not
  in the answer:** on nine topologies -- cycle, path, star, barbell, grid and four Erdos-Renyi
  graphs -- at both `m = 12` and `m = 16`, the spectral-plus-swap fallback returns the *exact*
  enumerated optimum on all eighteen instances, ratio `1.0` to machine precision. The random arm is
  there on purpose: the structured graphs all have a cut a human can see, which is the case a
  spectral relaxation is built for, so on their own they would flatter the heuristic.

  The Ky Fan gap is reported beside the ratio because the two are different quantities: at the true
  optimum the bound is still loose by 0.5-3.4%, so a large gap says the *certificate* is weak, not
  the design. And the comparison stops being available exactly where a design would be used -- at
  an `m` too large to enumerate -- which the certificate says rather than hides.

### Fixed

- **`projected_gradient_control` and `pessimistic_control` crashed outright on float32 actions
  under `jax_enable_x64`.** Reproduced on the released 0.4.0 wheel, so this predates the per-lever
  work that surfaced it: `lax.while_loop` rejected the body with *"carry input and carry output
  must have equal types"*. The cause is one line down from the symptom. The descent treats the
  actions' dtype as the working precision, but the gradient does not follow it --
  `control_gradient_adjoint` differentiates a cost whose `Q`/`R`/`Qf`/`x_target` are whatever
  `jnp.array` produced, which with x64 enabled is float64 even when the actions are float32 -- so
  `us - lr * grad` promoted and the candidate re-entered the carry one dtype wider than it left.
  Fixed by casting the candidate back at the point that decides what the carry holds, rather than
  by widening the actions or narrowing the gradient at any of the call sites. `chc.uncertainty`
  already carried a note that a float32 run is a *different* computation, not a cheaper one; this
  is the same lesson one layer down.

- **A green local `ty` was a red CI `ty`, and the gap was structural rather than a slip.**
  `Panel.provenance` read `jax.config.jax_enable_x64`, which jax 0.11 declares on `Config` and jax
  0.10 only injects at import time -- and `uv.lock` resolves 0.11 at Python >= 3.12 and **0.10.2
  below it**, so the check passed on the 3.14 development environment and failed on CI's 3.11
  runner. Fixed by asking the question through a declared public function instead:
  `jax.dtypes.canonicalize_dtype(np.float64) == np.float64`, which is the same fact by
  construction, since `float64` canonicalises down to `float32` with x64 off. Confirmed by
  reverting the fix and watching 3.11 fail again.

  The loop that missed it is now in the `justfile`: `just types-matrix` runs `ty` on 3.11 / 3.12 /
  3.13 / 3.14, each in its own environment so `.venv` is not swapped underneath the caller, and
  `just all` includes it. One interpreter is not enough to type-check a package whose lockfile
  resolves different dependency versions across its own supported range.

- **`CappedExplorationPolicy` was advertised in `chc.__all__` but never imported into it**, so
  `from chc import CappedExplorationPolicy` raised `ImportError` and the return type of the public
  `capped_exploration_policy` had no name at the top level. Fixed at the producer -- the class is
  now imported from `chc.regret` -- rather than by deleting the advertisement, since a function in
  the public namespace returning a type that is not in it is the defect, not the symptom. A new
  `tests/test_public_api.py` pins three namespace invariants that nothing was checking: every
  advertised name resolves, no name is advertised twice, and **no export shadows a submodule**.

## [0.4.0] — 2026-09-03

### Added

- **Result 51 -- the non-separable half of the delayed-exposure gate** (`validation/delayed_network_exposure.mac`,
  `proofs/delayed_network_exposure.v`). Derivation and proof only; no API change. Result 43 priced a
  violated fold structure on an exchangeable cluster, and `delayed_exposure_gate.mac` STEP 7 showed a
  delay is FREE under a separable covariance with unit-level folds (`tr(T)` cancels, `dPsi/dphi = 0`).
  The remaining route is a delay that PROPAGATES THROUGH THE NETWORK -- shell-`d` neighbours arriving at
  lag `delta*d` -- and there `Psi` is a POLYNOMIAL in `phi^delta` of degree the spillover truncation:

  ```
  Psi = (m^2/(tr(Au)^2 v0)) * sum_l u_l phi^(delta l),  Au = r^2 P_fold + P_within,  r = K/(K-1)
  u_l = sum_{|d-e|=l} g_d g_e [ tr(S_d S_e) - r^4 n_d'n_e/m + (r^4-1)(K/m) W_de ]
  ```

  Row-level cross-fitting over-weights the fold-contrast subspace by exactly `r^4` (16 at `K=2`, 5.06
  at `K=3`, 1.52 at `K=10`), so MORE FOLDS is the primary lever -- one Result 43's exchangeable law
  cannot see. Three consequences with numbers: the delay-proof same-fold edge fraction is
  `theta*(K) = K^3/(4K^3-6K^2+4K-1)`, graph-free and always above `1/K`, so random folds undershoot
  and the delay drives `Psi` down monotonically; exact delay-proofness is an INTEGER constraint
  (`8m/15` on `C_m` at `K=2`, so `15 | m`, with a verified `C_30` witness); and `Psi` can dip `14.7%`
  BELOW both endpoints, so checking `phi = 0` and `phi = 1` does not bound the penalty. Reduces to
  STEP 7 at `delta = 0` and to Result 43 on a complete graph, with `c(m,K)` now closed-form and its
  excess exactly `(10m-4)/(m+2)^2` at `K = 2`.

  Certified by `chc.regret.delayed_network_certificate`, which measures `Psi` on trajectories drawn
  from the GENERATIVE definition rather than from the Kronecker formula (all eight cells within 1.5
  Monte-Carlo standard errors at 4e5 draws), and which also measures the design law's LIMIT: the
  `theta*` rule is a `D = 1` statement, and on `C_6` the shell-1<->shell-2 term (`-13.44`) is larger
  than the `+11.20` an aligned partition buys, so alignment SHRINKS the damage (6.57x swing vs 1.34x
  on the certificate's grid) rather than removing it.

- **The panel that makes Result 51's `delta` and `phi` FITTED, and the crossover law that needs them
  both** (`chc.network_causal.DelayedNetworkPanel`, `estimate_propagation`, `within_ar1`;
  `chc.regret.delayed_network_certificate` gains `crossover` and `trace_gap`).

  *The new law.* `tr(Au) = r^2(K-1) + (m-K)` counts eigenvalue multiplicities and `v0` never sees the
  fold operator, so both normalisers are partition-free (`trace_gap` measures exactly 0) and equal
  `Psi` between two partitions is a bare root of `sum_l (u1_l - u2_l) x^l`. Those coefficients carry no
  `delta` -- on `C_6` with `gammas = (1, 7/10, 2/5)` they are `(26, -392/5, 32)` identically at
  `delta = 1,2,3,4` -- so the design crossover is fixed in `x = phi^delta`, at
  `x* = (49 - sqrt(1101))/40 = 0.3954669988481472` (Maxima; the certificate matches to 15 digits).
  Below `x*` ALIGNED folds win, above it ALTERNATING ones do. The `phi` threshold is `x*^(1/delta)`:
  `0.3955` at `delta = 1` but `0.6289` at `delta = 2` -- **the same persistence flips the
  recommendation when the delay changes**, which is why reading `phi` off a panel is not enough.
  Proved in `proofs/delayed_network_exposure.v` (`fold_trace_partition_free`,
  `crossover_is_difference_root`, `x_star_is_the_crossover`, `longer_delay_favours_alignment`).

  *At `D = 1` it closes, and closing it REFUTES the obvious generalisation.* `tr(Au^2) = m - r^4 +
  (r^4-1)K` counts eigenvalue multiplicities just as `tr(Au)` does, so the whole `d = 0` block is
  partition-free and cancels, taking `r`, `K` and `m` with it:

  ```
  x*(D=1) = -(g1 / 4 g0) * Delta W_11 / Delta e_in
  ```

  with `W_11` the same-fold length-2 walk count and `e_in` the same-fold edge count -- verified to
  `1.6e-15` over 72480 partition pairs across `C_6, C_8, C_10, P_6, P_8, K_6` at three values of
  `g1`. So the crossover is exactly LINEAR in the spillover decay ratio, the graph contributing only
  an integer ratio. And unlike the graph-free `theta*`, **`x*` is graph-DEPENDENT**: same-fold edges
  do not determine same-fold 2-walks, and `C_10` and `P_6` carry partition pairs at identical
  `(theta_1, theta_2)` that disagree on `x*`. Tested as a refutation, not left as an open question.

  *The estimator.* `estimate_propagation` runs a shell-resolved panel local projection whose rows are
  cut inside one unit's trajectory, and regresses the peak lag on shell distance through the origin.
  It recovers `delta` exactly (`1.000 / 2.000 / 3.000` at truths `1 / 2 / 3`, degenerate intervals,
  not censored) and reads the spillover truncation off the flat tail (`D_hat = 2`); a shell past the
  truncation has no direct edge, so its peak stops advancing, and including that point halved the
  slope. `within_ar1` inverts the Nickell bias of the within transform, `(1+phi)/(p-1)`: raw `0.5580`
  against `0.6` at `p = 40`, corrected `0.599 / 0.600 / 0.603`. The lag matters -- building the
  exposure at lag 0 instead of the true 2 costs 69% of the spillover estimate (`0.599 -> 0.187`) and
  inflates the direct effect (`1.001 -> 1.413`).

  *`Psi` is an estimator's variance, under conditions.* For `theta_hat = u'A eps / u'A u` with an
  isotropic regressor and a disturbance carrying `Sigma`, the two partitions' variance ratio measured
  `0.7195 +- 0.0032` against the law's `0.7150` -- the first time `Psi` has been tied to an estimator
  rather than to a process. But two conditions decide whether it bites, and both were measured: with
  i.i.d. outcome noise the ratio is `1.0028 +- 0.1003` (the fold assignment cannot matter at all --
  hence the new `disturbance_scale` knob, the analogue of Result 43's cluster random effect), and with
  the shipped degree-2 ridge nuisance it is `0.986 +- 0.099` (rank 15 against 5760 rows is nowhere near
  `Au (x) I_p`). Swapping in the residualiser whose Gram IS `Au (x) I_p` moves the direct coefficient's
  variance ratio to `0.59-0.66` -- a 34-41% reduction from the partition alone.

  *And it moves realised COVERAGE.* On the premise-matched design (60 clusters, 4000 replications,
  `M'M = Au (x) I_p` verified exactly) the cross-fit hat leaves BOTH arms unbiased (`+9e-5`,
  `+3.7e-4`) while a textbook standard error understates the realised spread in both -- and by
  different amounts, so a nominal 95% interval realises `0.862 +- 0.006` under alternating folds
  against `0.820 +- 0.006` under aligned ones. At `phi = 0.6, delta = 1`, `x = 0.6` is above `x*`,
  where the law says ALTERNATING wins, and it does: choosing the partition by the crossover law is
  worth **4.2 points of interval coverage** (5.1 sigma). The realised variance ratio
  `(0.01612/0.01920)^2 = 0.705` independently reproduces the law's `0.7150`.

- **`fold_groups` on `estimate_network_effects`** -- opt-in graph-aware cross-fitting. `None`
  reproduces the historical row permutation byte-for-byte; a supplied labelling permutes and chunks
  the distinct labels instead, keeping each group whole. The default is deliberately untouched: the
  function is public API in 0.2.0 and moving every existing user's numbers silently is not a fix.
  Random rows sit at `theta ~ 1/K`, always on the undershooting side of `theta*` at `D = 1`.

- **`fold_groups` on `estimate_network_effects_gnn` as well -- kept because it was measured, and
  measured to do something the law does not predict.** 400 paired replications on
  `DelayedNetworkPanel` (both designs share each draw; arm correlation 0.88 / 0.97, so the ratio is
  bootstrapped over seeds): parity-vs-block unit folds move the DIRECT effect's variance to
  `0.887` [0.803, 0.976] and the SPILLOVER effect's to `0.999` [0.950, 1.052]. The direct channel
  gains ~11%; the spillover channel is inert; Result 51's scalar `0.715` falls outside BOTH
  intervals. A scalar `Psi` cannot be channel-dependent by construction, so this is the measurement
  that makes the two-column sandwich necessary rather than merely sharper -- Result 51 (j). The
  obvious mechanism (the exposure is a neighbour average and so carries no fold-contrast energy) was
  first tested through a crude proxy and rejected there: the design moves `frac_fold(u)`
  0.0015 -> 0.0030 and `frac_fold(e)` 0.00006 -> 0.00183, differences far too similar to explain
  11.3% against 0.07%. Result 51 (j') below withdraws that rejection -- what failed was the proxy,
  not the idea, which survives in its quadratic-form version.

- **The matrix sandwich behind the channel asymmetry, and the coupling hypothesis REJECTED** --
  Result 51 (j'). Derivation and measurement only; no API change. For the *linear* cross-fit the
  residualisation is an explicit linear map (`A[test,test] = I`,
  `A[test,train] = -phi_te (phi_tr' phi_tr + lam I)^-1 phi_tr'`), so
  `theta_hat = (R0' M R0)^-1 R0' M y` with `M = A'A`, and
  `Cov(theta_hat | draw) = (R0' M R0)^-1 R0' M Sigma M R0 (R0' M R0)^-1` exactly. On 200 paired draws
  it predicts **both** channels -- direct `0.9099` against a measured `0.8904` [0.8033, 0.9812],
  spillover `0.9826` against `0.9814` [0.9182, 1.0531] -- while the scalar `Psi = 0.715` falls outside
  both. The operator was checked against the shipped estimator's own coefficients (`3.8e-7`, the
  float32/float64 gap) and `Sigma` against 40000 draws of the generative disturbance (2%, the
  Monte-Carlo error at that count).

  *Two candidate mechanisms killed by measurement.* Nuisance leakage measures **six orders** below the
  noise term (`1e-8` against `7e-2`), and zeroing the off-diagonal of `R0' M R0` moves the prediction
  only `0.9099 -> 0.9088` and `0.9826 -> 0.9802` -- so the asymmetry is **not** the cross-channel
  coupling. With the bread decoupled each channel is `r'M Sigma M r / (r'M r)^2` for its **own**
  regressor, which is the `Omega`-generalisation applied per channel: the exposure is a neighbour
  average and overlaps `M` and `Sigma` differently from the unit-level treatment. That withdraws the
  earlier `frac_fold` rejection above -- the proxy failed, the idea did not.

  *Scope.* Exact for the linear cross-fit only. The GNN figures come from a learned nuisance for which
  no such `A` exists; the linear estimator on the same panel measures `0.890 / 0.981`, so the
  qualitative asymmetry is shared but the numbers are not interchangeable. A first 150-replication run
  with an independent-arm standard error put everything within `1.0-1.7 sigma` and could decide
  nothing -- the pairing is what makes the comparison identified at all.

- **`chc.regret.exact_ratio_moment`** -- the exact `E[(R'BR)/(R'CR)^2]` for `R ~ N(0, Om)` as one
  resolvent quadrature (an `eigh` plus `scipy.integrate.quad`), Result 51 (l)/(m)'s consumer. Call
  with `numerator = A Sigma A`, `denominator = A` to get the exact variance of the scalar cross-fit
  estimator where the plug-in trace law is 7-11% off and opens a wrong-partition band. Existence is
  a tail exponent and is ENFORCED, not assumed: `k >= 3` nonzero denominator eigenvalues, `k >= 5`
  when the numerator loads on the denominator's null space -- the plug-in number exists in both
  divergent cases, which is exactly how a truncation gets quoted where the moment does not exist.
  Tested against chi-square closed forms (`E[1/chi2_n] = 1/(n-2)`, the split-off null-space case
  `2/3`), both divergence guards, and the (m) immunity: the plug-in crossover bisected in `phi`
  lands the exact ratio on `1` to `1e-7` at `Om = I`.

- **The fold-spectrum law (Result 52)** (`validation/fold_spectrum_law.mac`,
  `proofs/fold_spectrum_law.v`). Derivation only; no API change. The fold partition enters Result
  51's sandwich only through `tr(A^2 S_d S_e)`, and `A^2 = I - r^4 E + (r^4-1) F` -- squaring the
  cross-fit residualiser promotes `r^2` to `r^4` and nothing else -- so `Psi` is AFFINE in the
  same-fold weighted 2-walk count with positive weight: the variance-optimal fold design is the
  MINIMUM-weight balanced graph bisection under delay-dependent weights
  `Q(x) = sum g_d g_e x^|d-e| S_d S_e`. On a cycle this diagonalises over Fourier modes: the
  optimal fold frequency is `cos(theta_star) = -g0 x/(2 g1)`, width-2 stripes beat BOTH partitions
  `delayed_network_certificate` compares (by up to +55% of `Psi` at small `phi`; contiguous blocks
  are never optimal for `m >= 8`), and
  `lambda_parity - lambda_stripes = 4 (g0 x - g1)(2 g2 x - g1)` puts parity exactly between
  `x = g1/g0` and `x = g1/(2 g2)` -- `7/10` and `7/8` at the docstring gammas. At the estimator
  level the plug-in thresholds are panel-length-invariant (the time block enters the trace through
  its diagonal), while `exact_ratio_moment` moves the lower threshold up (`0.70 -> 0.76-0.86`
  across tested panels) and erases the upper, re-entrant one entirely: the plug-in law predicts a
  design regime the exact moment does not have.

- **The time-fold law (Result 53)** (`validation/time_fold_law.mac`, `proofs/time_fold_law.v`).
  Derivation only; no API change. Folds that cut TIME under AR(1): the partition enters the
  sandwich only through the same-fold `phi`-weighted pair count, and the mode score is the AR(1)
  spectral density `(1-phi^2)/(1-2 phi c + phi^2)` -- strictly increasing in `c = cos theta` for
  every `phi`, so the variance-optimal time-fold design ALTERNATES time points between folds at
  every `phi`; the contiguous half-split (the default of most panel pipelines) is the WORST
  balanced design, exhaustively over all partitions at `p <= 14`, with a plug-in price up to 6.9x
  and an exact-moment price of 2.46x at `phi = 0.99` (quote the exact one -- the plug-in headline
  is itself Jensen-inflated). No thresholds, unlike the spatial fold-spectrum law: the time kernel
  is completely monotone in the lag (second difference `phi^r (1-phi)^2`), which places the
  alternating optimum in the Hubbard most-homogeneous family and extends the law to any
  convex-decreasing correlation profile. Scope: nuisance cross-fitting variance, NOT forecasting
  model evaluation -- blocked/hv-CV keeps time contiguous to stop evaluation leakage, and this law
  prices that choice instead of overruling it.

- **The van Trees arm on `information_lower_bound_certificate` -- Result 10's `needs LAM` caveat,
  discharged** (`validation/action_van_trees.mac`, `proofs/action_van_trees.v`). Result 10's own
  scope note recorded that its Cramer-Rao floor is a delta-method statement for UNBIASED estimators
  and that a rigorous version needs local-asymptotic-minimax or van Trees on the estimand `u*(b)`.
  Both caveats dissolve, and the constant does not move.

  The one-step LQ regret is EXACTLY `(b^2+rr)(u - u*(b))^2` -- a squared error in the ACTION, for
  every `u`, with nothing linearised. Result 10 reached a squared error in the EFFECT by linearising
  `u*(b)`, and that step is what forced the "local" caveat. Applying van Trees (already formalised
  for this line in Result 42) to `psi(b) = u*(b)` and multiplying by that exact curvature gives
  `n E[regret] >= n (b^2+rr)(E_lambda psi')^2/(n V_id/sigma^2 + I(lambda))`, whose limit is
  `C sigma^2/V_id` -- the SAME constant, for every estimator, biased or not. The finite-`n`
  shortfall is explicit and `O(1/n)`.

  The new arm is the one that shows this was worth doing. A Hodges estimator drives the regret AT
  `b` to exactly `0` -- ratio `0.000000` against the unbiased Cramer-Rao floor, which is the
  concrete reason that floor was never a minimax statement -- while sitting `144.7x` above the van
  Trees floor, the price superefficiency pays off-centre; the efficient plug-in clears the same
  floor by `2.73x`. The bound separates the two by ~53x instead of being vacuous for both. The
  knife-edge caveat `rr = b^2` survives, `psi'` vanishing there being a property of the problem.
  New fields: `van_trees_action_floor`, `hodges_pointwise_ratio`, `hodges_bayes_ratio`,
  `plugin_bayes_ratio`.

- **`chc.regret.capped_exploration_policy` -- the capped exploration policy, and a REFUTATION of the
  conjecture that a cap makes tapering right** (`validation/capped_exploration.mac`,
  `proofs/capped_exploration.v`). `minimax_exploration_certificate` left one item open ("a matching
  causal policy under a per-round action cap is still open") and one conjecture unchecked ("a
  per-round action cap -- which every real actuator has -- is what makes a taper the right shape").
  The conjecture is wrong, and its docstring is corrected in the same commit.

  The regret `A sum_t v_t + K sum_t 1/(I0 + c S_{t-1})` depends on the schedule only through its
  PREFIX sums and is strictly decreasing in them, so moving exploration earlier at equal budget
  strictly lowers it -- an exchange argument that never mentions the cap. The Hessian is a sum of
  rank-one PSD terms, so the objective is convex and that argument yields a GLOBAL optimum: saturate
  the cap on a prefix, then stop. A clipped burst.

  The optimal block length is `n* = sqrt(K T/(A c))/cap`, and the leading cost there is
  `2 sqrt(A K T/c)` -- with `K = A (du*/db)^2` and `c = eta/sigma^2`, EXACTLY the uncapped constant
  `c_causal sqrt(T)`. So the cap's entire price is the harmonic sum `(K/(2 c cap)) ln T + O(1)`:
  ADDITIVE and logarithmic against a `sqrt(T)` floor, not a constant factor. Measured at
  `cap = 0.03`, the ratio to the uncapped floor falls `1.131 -> 1.077 -> 1.036` over three decades
  of `T` while the clipped taper stays `36%` above the optimum; the shipped block matches a
  projected-gradient solve of the full convex program to seven decimals at every cell. The
  counter-intuitive part, and the reason the conjecture failed: `n*` grows like `sqrt(T)/cap`, so a
  TIGHTER actuator explores for LONGER, not more gently -- a cap is a rate constraint, and the
  response to a rate constraint is duration, not shape.

  Cross-checked: eight Maxima residuals all 0, six Rocq lemmas (including the AM-GM floor and its
  equality case), and four `QF_NRA` negations returning `unsat` from z3 AND cvc5.

- **`chc.deep_galerkin.dual_weighted_error_estimate` -- Result 49's blind residual, fixed**
  (`validation/mean_field_dwr.mac`, `proofs/mean_field_dwr.v`; a fourth arm on
  `lq_mean_field_certificate`). Result 49 measured a Deep Galerkin solve whose own residual FALLS
  as its answer degrades near the mean-field obstruction, and could only advise gating neural
  solvers on closed forms -- useless outside the LQ family, where no closed form exists. Because
  the reduced fixed point is affine, the error is an EXACT quotient rather than a first-order
  estimate::

      S_hat(0) - S(0) = (eps - int_0^T z(s).g(s) ds) / den(T),   z(s) = Phi(T-s)^T v / den(T)

  with `g` the model's own reduced defect and `z` the exact adjoint solution, `z(T) = v/den(T)`.
  Since `Phi` is entire, the determinant is the ONLY factor that can blow up, and its zero is
  SIMPLE -- so Result 49's pole exponent, fitted as `-0.998`, is exactly `-1`.

  The estimator reads `S`, `m` and `P = V_xx` off the trained network by differentiation and
  integrates the transition matrix from the model's OWN closed-loop rate, never calling
  `game.solve()`. Measured over eight horizons on the anti-monotone instance, rank correlation
  with the true error: raw residual `-0.667`, residual conditioned by `1/|den|` `+0.405`, this
  estimator `+1.000` with worst relative discrepancy `6%` -- at a horizon where the error is `72`
  and the raw residual is near its smallest. The middle number is the part worth keeping: scalar
  conditioning is necessary but NOT sufficient; what carries the information is the projection of
  the defect onto the adjoint mode. The anti-correlation itself is forced rather than
  architectural -- the reduced residual is homogeneous of degree 1 in `(m, S)`, so a bounded
  approximator facing a diverging solution keeps a small residual by construction.

  Cross-checked on five independent systems: Maxima (five residuals, all 0), Rocq (six lemmas),
  giac (same identities, independent route), z3 AND cvc5 (four `QF_NRA` negations, `unsat` from
  both), Octave (the identity from `expm`/`trapz` with an arbitrary wrong trajectory, `9.6e-14`
  relative), and PARI/GP at 60 digits (`den'(T*)` against its closed form, agreeing in every
  digit; residue `1.000000...`). Scope: exact for the affine family; for a non-quadratic game the
  same construction is the standard dual-weighted residual and is first-order.

- **`chc.regret.exact_matrix_ratio_moment` -- the exact MATRIX ratio moment, and Result 54 with it**
  (`validation/matrix_ratio_moment.mac`, `proofs/matrix_ratio_moment.v`). `exact_ratio_moment`
  priced the SCALAR cross-fit estimator exactly; the two-channel (direct, spillover) estimator needs
  `V = E[(X'AX)^-1 X'A Sigma A X (X'AX)^-1]` for a Gaussian `n x 2` block `X`, which Result 51 (j')
  recorded as blocked. Route, derived rather than cited: `M^-1 = adj(M)/det(M)` turns every sandwich
  entry into signed sums of THREE quadratic forms, the Ingham--Siegel identity
  `det(M)^-2 = (2/pi) int_{T>0} det(T)^(1/2) etr(-TM) dT` replaces the determinant by a Gaussian
  tilt with covariance `(I + 2 Om (T (x) A))^-1 Om` -- so a SINGULAR `Om` (the normal case: the
  spillover column is a deterministic map of the own column) is handled natively, nothing inverts
  `Om` -- and the Isserlis three-form moment closes each entry. The cone integral runs in Cholesky
  coordinates, which cannot leave the cone.

  Anchored three ways, each able to fail: the Ingham--Siegel constant to 8 digits; the Wishart law
  `E[(X'X)^-1] = I/(n-3)` and its Haar generalisation `(tr Sigma / n) I/(n-3)` for a correlated
  numerator, both to 6; and a 10^6-draw Monte Carlo on a correlated-channel geometry within 1.6
  standard errors. Existence is the inverse-Wishart threshold `n >= q + 2` and is ENFORCED -- below
  it the integral diverges (visible as node-count disagreement, `7.57` vs `8.50` at `n = 3`) while a
  plug-in sandwich still quotes a number.

  What it measures. On the delayed-network panel (`C_6`, `p = 5`, `phi = 0.6`) the matrix Jensen gap
  is `13-23%` -- LARGER than the scalar `7-11%` on the same family, because the determinant couples
  the channels, reaching `+41.5%` under strong channel correlation. The plug-in sandwich OVERSTATES
  the alternating design's advantage by 2-3 points of the per-channel ratio (direct `0.827` exact vs
  `0.808` plug-in; spillover `0.895` vs `0.868`) while keeping the ordering: as in Results 52 and 53,
  plug-in ORDERINGS are sturdier than plug-in MAGNITUDES. Scope: `q = 2` channels (the adjugate route
  is what keeps the degree manageable) and Gaussian `X`; cost is `O(nodes^3 (2n)^3)`, seconds at
  `n = 30`, not a hot-path tool.

- **`chc.regret.optimal_fold_partition` -- Result 52's design law as a solver with a certificate.**
  The fold partition enters the sandwich only through the same-fold weighted 2-walk count with
  positive weight, so the variance-optimal design is the minimum-weight BALANCED `K`-cut under
  `Q(x) = sum g_d g_e x^|d-e| S_d S_e`. Small instances (`K = 2`, at most `exhaustive_limit`
  balanced bisections) are enumerated exactly; larger ones run Fiedler-style spectral rounding plus
  balanced-swap local search from several starts. Every result carries the Ky Fan spectral lower
  bound `(m/K)(1'Q1/m + sum of the K-1 smallest eigenvalues on the mean-free subspace)` and the
  relative gap to it, so a local-search answer that cannot be certified says so instead of passing
  silently. Returns a frozen `FoldDesign`.

- **`chc.reachability.higher_order_barrier_gap` -- the relative-degree-2 hole in the pointwise
  barrier check, closed.** `barrier_reachability_gap` recorded a trap: at PURE relative degree 2
  (`B'grad h == 0`) the first-order condition contains no `B` at all, so its verdict is INVARIANT to
  the disturbance radius while the true backward-reachable tube shrinks -- the filter certifies a
  set the plant cannot hold. The higher-order lift `psi1 = grad h . f + alpha1 h` is control-free by
  exactly that degeneracy, and testing
  `robust_hamiltonian(grad psi1, f, B, u_max, radius) >= -alpha2 psi1` on `{h >= 0} and {psi1 >= 0}`
  puts the radius back in through `B'grad psi1 != 0`. Measured on the double integrator: the
  first-order barrier fraction is IDENTICAL at radius `0` and `0.8` while the reachable fraction
  falls, and the second-order one is strictly smaller at `0.8` -- then saturates at the drift-only
  verdict once the radius swallows the lifted channel, which is the zero-action rule reappearing one
  level up. Returns a frozen `HigherOrderBarrierGap`.

- **The Jensen gap in Result 51's `Omega`-generalisation: the free trace correction, the EXACT
  resolvent-integral moment, and the attribution it settles** (`validation/omega_jensen_gap.mac`,
  `proofs/omega_jensen_gap.v`). Derivation only; no API change. Result 51 (i) blamed
  the `7-11%` looseness of `Var(theta) ~ tr(A Sigma A Om)/tr(A Om)^2` on `E[X/Y^2] != E[X]/E[Y]^2`
  "growing with `Om`'s conditioning". Both halves are now measured. The effect itself is a **trace
  formula in the same two matrices the law already forms**, so it costs nothing:

  ```
  E[X/Y^2] / (tr(B Om)/tr(C Om)^2) - 1 = -4 tr(B Om C Om)/(tr(B Om) tr(C Om)) + 6 tr(C Om C Om)/tr(C Om)^2
  ```

  with `B = A' Sigma A`, `C = A'A`. `Var(X)` never enters -- the `dx^2` coefficient of the delta
  expansion is exactly 0, because `X` appears linearly. Every residual in the file is 0 and the
  Isserlis moments are *verified* at `n = 2` rather than cited. The sign is not free: the `Cov` term
  enters negative and the `Var(Y)` term positive, so the plug-in is **not conservative by
  construction**, and at `Sigma = I` it collapses to `+2 tr(C Om C Om)/tr(C Om)^2 > 0`.

  *Measured.* Sixteen single-arm configurations at `4e5` draws on the panel's exact
  `Om = I (x) ((kappa^2 QQ' + I) (x) T)`: on all thirteen where the gap is resolved (`>= 9 sigma`) the
  formula has the right sign, `measured/predicted` lands in `[0.77, 1.14]`, and it predicts the
  `phi = 0.95, K = 2` row where the gap **reverses sign** (`+2.07%` measured, `+2.18%` predicted).
  Twelve of the thirteen sit below 1, so the second-order form OVER-states the gap by `10-30%` --
  a truncation whose neglected terms carry the opposite sign.

  *At ratio level the effect is operator-dependent.* The law is quoted as a RATIO of two fold
  designs, where a gap common to both arms cancels. On the ridge cross-fit operator it does: across
  `cond(Om)` from `1.1e1` to `7.8e4` the plug-in ratio errs `+0.05% / +0.06% / +0.08%` (all
  `~1 sigma`) for `cond <= 2.8e2` even though the single-arm gaps there reach `2.3%`; it becomes
  resolvable only past `cond ~ 1e3`, is **not monotone** (`-1.75%` at `1.2e3` but `+0.20%` at
  `7.3e3`), and reaches `+4.1%` at `3.8e4`, where the correction cuts it `4x`. So "growing with
  `Om`'s conditioning" is not a safe summary -- Result 51 (k).

  *And the EXACT moment closes the question* -- Result 51 (l). `1/Y^2 = int_0^inf t e^{-tY} dt` plus
  the tilted-Gaussian moment `E[(R'BR)e^{-tR'CR}] = det(I+2t Om C)^{-1/2} tr(B (I+2t Om C)^{-1} Om)`
  turn `E[X/Y^2]` into a one-dimensional resolvent integral (Magnus 1986); both identities are
  verified in STEPs 5-6 (residual 0 at `n = 1, 2`, the symmetric cross term integrating to zero),
  and STEP 7 pins the tail `t^{-n/2}` -- the moment is INFINITE at `n = 2` while the delta-method
  number exists at every `n`. On Result 51 (i)'s actual geometry (`A = A_u (x) I_p`) the integral
  matches a fresh 300k-draw run in every cell (five of six per-arm cells within `0.8 sigma`, worst
  `2.2 sigma`; all three ratios within `1.2 sigma`) and explains the recorded `7-11%` COMPLETELY: exact ratios `0.7187 / 0.3374 / 0.4004` against plug-in
  `0.7150 / 0.3036 / 0.3721` and re-measured `0.7221 / 0.3377 / 0.3986` (`+-0.0031 / 0.0012 /
  0.0015`). Per arm the gaps carry OPPOSITE signs (`+6.9%` parity vs `-3.8%` block at
  `Om = I (x) T_0`), so in the ratio they COMPOUND to `+11.1% / +7.6%` -- while on (k)'s ridge
  operator they were nearly equal and cancelled. The ratio-level effect is the DIFFERENCE of two
  per-arm gaps; whether it cancels is a property of the fold-operator pair. So (i)'s original
  attribution was RIGHT; an earlier draft of (k) withdrew it on a cross-geometry transplant and was
  re-scoped. The `Om`-generalisation now has an exact quantitative form, with the trace correction
  as its free `~1%` approximation (always from above here). Isserlis (1918) and Magnus (1986) are
  the citations; both identities enter the file verified, not cited.

  *The design consequence* -- Result 51 (m). At `Om = I` the plug-in crossover `x*` is EXACT to all
  orders: both fold operators share the spectrum `{0, r^2, 1}` and `P_fold + P_within = I - P_mean`
  is partition-free, so the two spectral loading differences satisfy `d_1 = -d_r` while the plug-in
  crossover imposes `r^4 d_r + d_1 = 0` -- both vanish (STEP 9a), and the resolvent bracket factors
  as `(r-1)(r+1)(2 r^2 t + r^2 + 1) > 0` (STEP 9b), so exact and plug-in NEVER disagree in sign
  there: the (h) rule picks the right partition at every `phi`, proved in
  `proofs/omega_jensen_gap.v` (`isotropic_loading_differences_vanish`,
  `isotropic_bracket_positive`, `plug_in_and_exact_agree_in_sign`; Stdlib Reals only) and measured
  as a `0.0000` crossover shift at both `delta = 1` and `delta = 2`. At `Om != I` the crossover
  SHIFTS toward later switching and there is a wrong-partition band: `phi in [0.1993, 0.2075]`
  (`I (x) T_0`) and `[0.1899, 0.1953]` (panel) at `delta = 1`, widening to `[0.3925, 0.4079]` and
  `[0.3822, 0.3960]` at `delta = 2` -- inside it the plug-in law recommends the partition the exact
  variance disfavours, and the remedy costs one `eigh` plus a scalar quadrature. Non-Gaussianity is
  priced too: elliptical kurtosis moves the second-order gap AFFINELY, `(1+kap)*rel + kap`
  (STEP 8a, Rocq `elliptical_gap_affine`), and for scale mixtures (multivariate t) homogeneity
  gives `E[X/Y^2] = E[W/nu] * E_gauss` EXACTLY -- `t_10` draws agree with the Gaussian integral at
  `0.3 / 1.6 sigma`, while parameterising by the variance instead of the scale errs by exactly
  `-2/nu = -20%`. The trap is the bookkeeping, not the tails.

- **`DelayOscillationTask` -- the leaderboard row where ignoring a delay is a *bifurcation*, not a
  tuning error.** An incentive moves supply `tau` later, so the plant is `x' = channel*u(t - tau)`;
  proportional feedback closes it to `x' = -channel*K*x(t - tau)`, whose exact boundary is
  `channel*K*tau = pi/2` (`chc.delay.delay_margin` at pole 0). Three arms minimise the **same** cost
  by the **same** grid search on the **same** Euler scheme, differing only in the delay they assume:

  ```
  controller            cost      regret    viol     ood
  oracle                0.57        0.00    0.00    0.00
  delay-aware           0.57        0.01    0.00    0.00
  delay-blind       18954.07    18953.50    0.90    0.97
  ```

  *The blind arm fails on its own terms.* It is handed no penalty -- only no delay -- so its optimum
  is the memoryless `sqrt(q/r)`: `3.1013` on the shipped weights against an analytic `3.1623`, the
  2% gap being explicit Euler's `-ln(1 - dt K)/dt > K`. That gain is **1.97x past `pi/2`**, so the
  loop rings up. `delay-aware` closes the whole gap by estimating the delay from the log
  (`chc.irf.delay_estimate`) and turning the interval into a design (`chc.delay.robust_delay_design`)
  -- the first place the two halves of this line run as one chain.

  *The gate is the measured boundary, not the claim.* Sweeping gains on the true plant, the largest
  decaying is `1.5543` and the smallest growing `1.5647` against `pi/2 = 1.5708` -- a relative gap of
  `-0.39%` bracketing the `-1/(2m) = -0.50%` at `m = tau/dt = 100` derived for explicit Euler with an
  exact integer lag. The row therefore *re-measures* a closed form from elsewhere in the package.

  HONEST NOTES. (1) **The safety columns fire here**, which is the mirror image of
  `CausalDynamicsTask`, where a mis-scaled channel concedes regret while `viol = ood = 0`. Both traps
  are real; neither column is a general detector. (2) The blind arm's *cost magnitude* is an artefact
  of `state_cap` clipping a divergent trajectory -- read the ordering and the constraint columns, not
  the number. (3) The delay is estimated from the **rate**: the plant is an integrator, so the level's
  impulse response is a *step*, and `delay_estimate` correctly returns an interval spanning the
  plateau rather than inventing a mode. (4) `tau` sits at 3.33 observation samples, deliberately off
  the grid, which is what `peak_lag(refine=True)` exists for -- it recovers `0.947` of a true `1.0`
  where the integer argmax can only say `0.900`, and the residual 5.3% is not noise but the derived
  shrinkage `f/(4-6f)`, which at `f = 1/3` predicts `0.950`. (5) **That bias has a sign.** Across six
  logs every estimate lands *below* the truth -- the destabilising direction -- so seeds do not
  average it away; the realised 7.7% shortfall is harmless only against the ball's tolerable 76.6%, a
  factor of 10. (6) Scored on a **single seed** on purpose: the closed loop is deterministic given the
  gain, and the ~1% seed spread in the estimate is quantised away by the gain grid, so a multi-seed CI
  would be degenerate rather than informative.

- **`delay_ball`, `delay_design_loss` and `robust_delay_design` -- what Result 44 does *not* survive
  when the uncertain quantity is the delay (Result 50).** Result 44 gives a symmetric ball in the
  dynamics error with a regret quadratic in its radius. Ask the same question about an estimated
  *delay* and **both halves fail, for the same reason**: the decay-optimal design sits at a
  **defective** characteristic root.

  *The ball is a half-line.* Designing `K^ = 1/(e tauhat)` and running it against the true `tau`
  puts the loop gain at `kappa = 1/(e r)`, `r = tauhat/tau`, and the exact boundary caps `kappa` at
  `pi/2`. Since `kappa` is antitone in `r`, the admissible set is `r > 2/(pi e) = 0.23420`:
  under-estimating a delay by more than 76% of it destabilises, **over-estimating never does, at any
  magnitude**. The radius is relative -- a fraction of `tau`, with no length scale -- where Result
  44's `0.0555` is an absolute norm bound.

  *The loss is a square root on one side and linear on the other.* Substituting `s = -1 + u` turns
  the characteristic equation into `(u - 1)e^u + 1 = eps`, whose left side has a vanishing first
  derivative -- the double root. One inverted series `u = w - w^2/3`, `w = sqrt(2 eps)`, covers both
  regimes by which way `w` points: `sqrt(2 eps) - 2eps/3` over-estimating (two real roots) and
  `2|eps|/3` under-estimating (a complex pair leaving the axis). At the same `|eps| = 0.05` those
  are `0.287` and `0.033` -- **8.8x apart from the identical absolute error**. No exponent describes
  both sides, so `J - J* <= C |dtau|^2` has no analogue and `DelayBall` carries a floor with no
  ceiling.

  *So the two directions want opposite things, and the interval decides.* `robust_delay_design`
  takes the ends of a delay interval -- `chc.irf.DelayEstimate.lo` and `.hi` are exactly that -- and
  returns the minimax `tauhat`. Because the loss is asymmetric the answer is **not the centre**: on
  `[0.8, 1.25]` it lands at `0.837` against a geometric mean of `1.0` and halves the worst case,
  `0.528` to `0.270`. The rule has a stated domain -- the shift depends on `hi/lo` alone, deepens to
  `0.754` near `hi/lo = 3.2`, then **crosses back above the mean at `hi/lo = 13.25`**, where the low
  end nears the stabilising floor and its saturating loss takes over. It is a regime, not a law.

  *Verified three ways.* `validation/delay_ball.mac`: the root's multiplicity, the substitution
  residual `0`, the inversion coefficient `-1/3`, the exact complex branch `p = -q cot q` with
  trigonometric residual `0`. `proofs/delay_ball.v` (Stdlib Reals, standard axioms only) leaves the
  design constant and the boundary **abstract**, so what is machine-checked is that *any* rule with
  gain inversely proportional to the assumed delay has this shape -- including `no_upper_radius`, the
  half-line stated as an unbounded-above existence claim. `delay_ball_certificate` brackets the
  floor in `(0.9, 1.1)` of its derived value with the loop genuinely diverging below it, and matches
  the derived loss to the simulated decay rate within `0.93 * dt/tau`, measured flat over an 8x
  range of `dt`.

  *No Lyapunov-Krasovskii functional, deliberately.* An LKF gives a sufficient condition with an
  unquantified gap; the characteristic equation gives the exact boundary. That is also why there is
  no conservatism figure to report against Result 44's 15.5x -- there is no slack to measure.

- **`delay_estimate` -- the shipped IRF turned into a delay with an interval around it.** A lagged
  edge in a causal graph is a claim nobody can check without one. `chc.irf.delay_estimate` locates
  the peak of the identified local-projection IRF and prices it by a **moving-block percentile
  bootstrap** over the aligned projection rows, refit and re-peaked on every resample. Blocks, not
  rows: a local projection's rows overlap by construction, so an i.i.d. row bootstrap would destroy
  the dependence that sets the width. The block length `lags + horizon + 1` is exactly the window,
  which is also the separation at which two rows stop sharing an observation.

  *The sub-step refinement is off by default, and the measurement is why.* Fitting a parabola
  through the peak and its neighbours is the textbook time-delay-estimation move, and on a causal
  impulse response it is **biased**: the response is one-sided -- zero before arrival, decaying
  after -- so it is maximally asymmetric at exactly the point being located, and the vertex lands
  at `lag + phi/(2(2 - phi))` (residual `0` in `validation/delay_estimate_bias.mac`), which is
  `0.409090...` of a step late at `phi = 0.9` -- the measured mean was `5.409` for a true lag of 5.
  That bias is free of the sample size, so it does not shrink with data, and it is three times the
  bootstrap width, so it would have silently decided the answer. Measured coverage of a nominal 95%
  interval with the refinement on: **0.000** over 40 replications; with the integer argmax:
  **1.000**. `refine=True` remains available and earns its place where the response is smooth
  across the grid -- on a delay falling halfway between two samples it recovers `5.503 +- 0.044`
  where the argmax can only quantise to `5.475 +- 0.499`. Even there it is exact only for a
  symmetric peak: Maxima puts a lag split `(1 - f, f)` across two bins at `f/(4 - 6f)`, so `f = 1/2`
  is recovered exactly and `f = 1/3` comes back as `1/6`. It moves the right way, continuously, and
  is not unbiased -- which is the whole reason it is not the default.

  *Lag augmentation is offered, not imposed, because the benefit could not be measured here.*
  `local_projection_irf` gained a `lags` argument (Montiel Olea & Plagborg-Moller 2021), which fixes
  the asymptotic variance of a single projection coefficient under persistence. The peak, though, is
  a location statistic invariant to a common rescaling of the IRF, and the block bootstrap already
  handles the serial dependence non-parametrically: over 40 replications at `phi in {0.98, 0.999,
  1.0}` coverage was 0.95-1.00 with and without, and the widths agreed to 3%. So the default stays
  `0` and the docstring says what was and was not measured.

  *The three degenerate cases are answered by the estimate, not by a guard.* A flat IRF is not
  rejected -- the peak wanders and the interval comes back spanning 78% of the horizon. A
  sign-flipping response is located on `|beta|` and reported with its sign in `peak_response`. A
  peak pressed against the last horizon is flagged `censored`, meaning the response is still rising
  at the edge; an effect that never arrives inside the horizon is *not* censored, because there is
  nothing at the edge to see, and the width is what reports it.

  One branch was deleted rather than tested: the parabolic fit's degenerate-denominator guard is
  unreachable, because `argmax` returns the *first* maximum and so the left neighbour is strictly
  smaller, making the curvature strictly negative.

- **`delay_margin` and `delay_margin_certificate` -- how much measurement delay a loop survives,
  and evidence that the number is where the derivation says.** For `x' = a x - K x(t - tau)` the
  margin is `tau_c = arccos(a/K)/sqrt(K^2 - a^2)`, from the imaginary-axis crossing of
  `lambda - a + K exp(-lambda tau)`; both real and imaginary residuals are exactly `0` in Maxima
  (`validation/delay_margin.mac`), and the Python agrees with the 30-digit table to `5e-11`. At
  `a = 0` this is the textbook `K tau = pi/2`.

  *Two facts that fall out of the formula rather than being cited.* Margin is antitone in gain, so
  every unit of loop gain is bought with delay tolerance; and `tau_c -> 1/a` as `K -> a+` while
  decreasing in `K` from there, which recovers the classical single-real-unstable-pole limitation
  -- an unstable pole `a` admits **no** controller past `tau = 1/a`.

  *Computed from the exact characteristic equation, deliberately not from the delay line.* The two
  available discretisations err in opposite directions, both derived: the `m`-stage chain of
  `DelayedDynamics` sits `+pi^2/(8m)` **above** the true boundary (optimistic), and explicit Euler
  with an exact integer lag sits `-1/(2m)` **below** it (conservative; series `pi/2 - pi e/4` in
  `e = 1/m`). `pi^2/8 = 1.23` against `1/2`, so the optimistic error is also the larger one. The
  certificate therefore simulates with `exact_delayed_rollout`: a conservative simulator that still
  destabilises past `tau_c` is evidence, an optimistic one staying stable just inside it would not
  be. Its `ratios` step over the `~1/(2m)` band where the discretisation rather than the plant
  decides, and it brackets the boundary in `(0.95, 1.05) * tau_c` on all three test plants -- with
  the far side actually unstable, so the certificate can fail.

  *Rocq* (`proofs/delay_margin.v`, Stdlib Reals only, no axioms beyond the standard three): the
  algebraic core -- `a^2 + w^2 = K^2`, `(a/K, w/K)` on the unit circle (which is what makes a
  simultaneous `cos = a/K`, `sin = w/K` possible at all), positivity of the crossing frequency, and
  the `a = 0` branch with its antitonicity. The transcendental half -- that `tau_c` is the
  *smallest* positive crossing, and the `1/a` limit -- stays in Maxima and the certificate, which
  is the same scoping the rest of `proofs/` uses. One lemma was stated strictly (`w < K`) and is
  false at `a = 0`, where the two coincide; it ships non-strict, with the strict version guarded on
  `0 < a`.

- **`chc.delay` -- a delayed plant that every existing solver already knows how to solve.** A
  discrete delay `x(t - tau)` is not a finite-dimensional vector field, so it cannot be a
  `chc.dynamics.Dynamics`. The `m`-stage linear chain is one: `x' = f(t, x, b_m, u)` with
  `b_i' = (b_{i-1} - b_i) m/tau`, which is also the first-order upwind discretisation of transport
  along the delay line. `DelayedDynamics` presents that as an ordinary vector field on
  `z = [x, b_1, ..., b_m]`, with `augment_state` / `state_of` / `delayed_of` / `state_trajectory`
  to move between the two views and `lift_cost` to embed a cost on `x` into one on `z`.

  *Why augmentation rather than a DDE solver.* A method-of-steps solver would have needed the
  discrete adjoint, both projected-gradient solvers, the barrier and the pessimism radius rebuilt
  against it, and `diffrax` -- already a dependency -- does not solve DDEs. Augmenting instead
  makes the claim testable rather than architectural, and it is tested: on a delayed plant the
  discrete adjoint agrees with autodiff to **1.7e-16**, and `projected_gradient_control`,
  `causal_plan` and `mpc_control` run with no delayed variant of anything.

  *What the approximation costs, derived and not asserted* (`validation/delay_chain.mac`; the
  chain's transfer function `(1 + s tau/m)^-m` is its kernel's Laplace transform, so the moments
  come straight off it). The applied delay is Erlang `(m, m/tau)`: mean exactly `tau`, but variance
  `tau^2/m`, so it is *smeared* with relative spread `1/sqrt(m)`. On `x' = -a x(t - tau)` the
  chain's Hopf boundary is `a tau = m tan(pi/2m) sec^m(pi/2m)` -- characteristic residual exactly
  `0` in Maxima -- tending to the true `pi/2` from **above** with relative excess `pi^2/(8m)`
  (measured against the closed form to `1e-6` at `m = 10` and `8e-6` at `m = 50`).

  The direction of that second error is why the delay margin is not read off this object: the chain
  is **optimistic** about stability. It is the right tool for simulating a delayed plant and the
  wrong one for certifying it. The two errors also converge at different speeds -- `O(1/m)` for the
  margin against `O(1/sqrt m)` for the kernel -- so a stability question needs far fewer stages
  than a reproduce-the-waveform question; `stages_for_spread` sizes the second.

  *A cap that an eigenvalue argument gets wrong by exactly a factor of two.* The buffer block is
  defective -- one Jordan block, the eigenvalue `-m/tau` repeated `m` times -- so its spectrum says
  little about what an explicit integrator does to it. Read as advection, the upwind symbol covers a
  disc of radius `m/tau` centred at `-m/tau` and so reaches `-2m/tau`, giving a CFL condition
  `m dt/tau <= 1.3926` rather than RK4's real-axis limit `2.7853`. `max_stages` returns the CFL
  bound. The first implementation here used the eigenvalue and would have permitted twice as many
  stages as are safe; the failure it would have caused is silent then catastrophic -- at
  `tau/dt = 50` the buffer is bounded through `m = 75`, reaches `2.4e1` at `m = 80` and `8.8e30` at
  `m = 100`. `tests/test_delay.py` asserts both sides of that cliff, so a cap that stopped being
  real would fail the suite.

- **Milestone J closed as *measured, not needed* (`runtime/`, outside the wheel)** -- the crate that
  once lived here was deleted (`367a52f`) for being an unmeasured reimplementation, and the
  milestone's own gate was a *measurement* nobody had taken: "identical closed-loop results on
  golden trajectories; single-binary MPC step within the latency budget". Both halves are now taken.
  `runtime/` is a `nalgebra`-only mirror of the control loop (RK4, discrete adjoint,
  projected-gradient OC over a box); `hatchling` packages only `src/chc`, so the published wheel is
  untouched and no dependency is added.

  *Parity, exactly.* `runtime/parity_check.py` compares three arms on the same LQ instance -- the
  Rust binary, `chc.control` as shipped, and the same recursion compiled into one XLA program. All
  three return cost `3.686190095`, first control `-2.965207777`; worst gap **0.00e+00**. The timings
  are therefore of programs doing identical arithmetic, which is the only thing that makes them
  comparable at all.

  *Latency, and the verdict.* Steady state per solve on an idle machine, alternated across two
  rounds: Rust **2.99 / 2.99 ms**, compiled JAX **3.48 / 3.49 ms**, `chc.control` as shipped
  **114.6 / 113.9 ms**. Rust beats a compiled JAX runtime by **1.16x** -- the same order, and not a
  margin that justifies maintaining the control loop twice in two languages. Cold start, `hyperfine`
  in both orderings (476x and 510x, so not startup drift): 4.7 ms against 2.28 s, which is
  interpreter and JAX import cost and is answered by a warm process rather than a rewrite.

  *The finding is about Python, not Rust.* The 38x that looked like a language gap is
  `projected_gradient_control` being a Python loop that spends one dispatch per gradient and one per
  backtracking trial, up to 41 per outer step. Compiling the identical recursion recovers 33x of it
  inside JAX -- see `runtime/mpc_latency.py`'s `steady-jit` arm, whose answer is bit-identical to the
  shipped path.

- **A bound-constrained quasi-Newton beside the projected gradient (`chc.control`)** -- `plans/10`
  §4 asked for a bespoke NLP solver, which is the wrong call for the reason `plans/03` already
  gives (acados and Clarabel occupy that slot). The weak link is the hand-rolled solver every
  `plan`/`mpc`/`benchmark` call site uses, and SciPy is already a core dependency, so the item is
  reframed: `lbfgs_box_control` hands the *same* discrete-adjoint gradient to L-BFGS-B, which
  curves the step with a limited-memory secant approximation and takes the box natively. Same
  signature, same `(controls, cost history)` return, so it is a drop-in.

  A correction to the item's premise while it is being closed: the existing
  `projected_gradient_control` is steepest descent with a *backtracking line search*, not Adam.

  `nlp_solver_certificate` measures the difference instead of asserting it, and `box_stationarity`
  -- the residual `||u - P_box(u - grad J)||`, zero exactly at a KKT point -- makes the comparison
  independent of both a reference solution and a wall clock. Sweeping the control weight, which is
  what sets the conditioning of the reduced Hessian: at `R = 0.001` the first-order solver exhausts
  its 150-step budget at stationarity 1.2e-01 and **19.2%** above the optimum; at `R = 0.01`,
  4.7%; at `R = 0.1` it is fine, 0.003%. L-BFGS-B reaches stationarity below 1.2e-04 everywhere, in
  18-82 iterations. SLSQP and trust-constr were measured too and agree with L-BFGS-B to six digits
  on every instance, so neither is shipped: their extra capability is general nonlinear constraints,
  which this problem does not have, and trust-constr costs 5-10x the wall clock for the same answer.

  The certificate asserts *both* directions -- a gap above 5% on the ill-conditioned instance and
  below 0.5% on the well-conditioned one -- so it fails if the difference stops being about
  conditioning. **Call sites are deliberately unchanged**: swapping the solver under
  `benchmark`/`mpc`/`plan` would move every published leaderboard and regret number at once, which
  is a separate decision with its own blast radius, not a side effect of adding a solver.

- **The deep ensemble trains as one sharded program (`chc.uncertainty.fit_ensemble`)** -- it was a
  Python loop calling `fit_residual` K times, so a K-member ensemble cost K x `steps` device
  dispatches and used exactly one core no matter how many were free. The members are now a single
  stacked parameter pytree: `jax.vmap` over the member axis, `jax.lax.scan` over the Adam steps, and
  the stack committed to `NamedSharding(_member_mesh(K), P("member"))`, which degrades to a
  one-device mesh with no branch at the call site. The signature, the key derivation and the
  returned `EnsembleResidual` are unchanged. Measured at K=8, 2000 steps, warmed up and alternated
  A-B-A-B: serial 8.03 s, stacked on one device 2.25 s (3.6x, from collapsing the dispatches),
  stacked over an 8-device mesh 0.80 s (10.3x total, so sharding contributes 2.8x on top).

  `sharded_ensemble_certificate` checks it against a serial oracle built from the untouched public
  `fit_residual`, and states *every* agreement in ULP of the working dtype: parameters 232 ULP,
  final loss 186, member disagreement 16 under float64, and 82 / 173 / 146 under float32 -- one
  2000-ULP budget covers both, where an absolute threshold passes under float64 and fails under
  float32 for no reason but the dtype. The parity horizon is short on purpose. Adam on this loss is
  chaotic, so a one-ULP difference in reduction order is amplified without bound with the step
  count: measured 1.3 -> 6.6 ULP over 5 -> 200 float32 steps, then **7557 ULP at 400**, against a
  smooth 1.5 -> 12.9 over the same range in float64. What is certifiable is the equivalence of the
  *recursion*, not bit-agreement of a chaotic trajectory. A subprocess test forces
  `--xla_force_host_platform_device_count=8` (the flag is read when the backend initialises, so it
  cannot be set in-process) and asserts the member axis really spans the mesh. **The GPU half is
  untested here**: an NVIDIA GPU is present but no CUDA jaxlib is installed, and adding one is a
  dependency decision rather than a tool call.

- **The coupled mean-field game in `chc.deep_galerkin`** -- the module solved a 1-D Poisson BVP and
  `chc.transport` carried a forward density with no diffusion and no backward value equation; the
  two halves had never been coupled. `solve_mfg_dgm` now trains `V(t,x)` and `log rho(t,x)` jointly
  on the backward HJB and forward Fokker-Planck residuals, joined by `alpha* = -(b/r)V_x` and by the
  population mean. Both boundary conditions are structural rather than penalised: the density
  carries its initial Gaussian as an exact factor and the value carries the terminal cost evaluated
  at the network's *own* terminal mean, which is where the coupling enters the value side.
  `LQMeanFieldGame.solve` is the gate -- an exact closed form (stationary Riccati root plus a 2x2
  trace-free two-point boundary value problem) that annihilates both PDE residuals to 5e-15.
  On the monotone instance the neural solve reproduces it: control 0.057%, mean 0.21%, density 0.46%.

  The gate also prices the failure. The transition matrix turns oscillatory exactly at
  `c = 1 + r a^2/(q b^2)`, and past it the equilibrium degenerates at a horizon available in closed
  form -- `arccot(k/w)/w`, always finite whatever the terminal weight, against the monotone branch
  where it exists only when `k > lam`. Approaching it, `|S(0)|` diverges with measured pole exponent
  -0.998, and the Deep Galerkin solve's error rises 7.9x while its own residual *falls* 6.7x, so a
  residual-based stopping rule reports its cleanest convergence where the answer is worst
  (`lq_mean_field_certificate` asserts that inversion, not merely the error). Derived in
  `validation/lq_mean_field.mac` (eleven residuals, all zero), proved in `proofs/lq_mean_field.v`
  (20 theorems, Stdlib Reals only), cross-checked in `z3` and `cvc5`. Theorems doc: Result 49.

  Fixed while building it: `MeanFieldDGM.quadrature` was an inexact-array field of an `eqx.Module`,
  so `eqx.filter(model, eqx.is_inexact_array)` handed the integration nodes to the optimiser and
  they drifted 0.63 within 300 steps, silently corrupting every mean and mass. The grid is now
  derived from static scalars and cannot be a parameter.

- **`chc.residual.SpectralResidual` + the periodic plant in `chc.transport`** — `plans/18` E was
  skipped under a kill-criterion whose sole reopening condition was tying a learned spectral
  operator into `chc.transport`, so both halves land together and the criterion stays live.
  `advection_diffusion_field` / `advection_diffusion_propagator` give a translation-invariant plant
  with an exact spectral solution operator; `SpectralResidual` IS a circulant on that grid,
  parameterised by its first column (a bijection, unlike a free half-spectrum, whose imaginary parts
  at DC and Nyquist are an unidentified gauge). What it buys over `LipschitzResidual`: its operator
  norm `max_k |lambda_k|` is ATTAINED on a named Fourier mode rather than bounded -- measured ratio
  1.000000, against a generic input's 0.607 and a Schur bound measured 113x slack -- and gains
  multiply exactly under composition, so the Result 28/30 rollout tube is tight rather than merely
  valid (the product-of-norms bound is 32.3x larger on this plant's own two operators). It also
  beats an MLP with 130x more parameters by ten orders of magnitude on held-out one-step error, and
  is translation-equivariant to machine precision where the MLP is off by 0.50 -- a structural gap
  no further training closes. Two findings recorded rather than hidden: fitted by Adam on the MLP's
  own budget the circulant LOSES, because its kernel entries are O(nu n^2 / L^2) = 134.8 away from a
  small initialisation and 400 steps at lr 0.02 travel 8 -- the right estimator is the closed-form
  per-mode least squares in `fit_spectral_residual`, since a circulant is linear in its kernel; and
  the Nyquist bin of a first derivative must be zeroed on an even grid, which is not a patch but the
  correct discrete answer, since the sampled derivative of `(-1)^j` vanishes everywhere. Derived in
  `validation/spectral_circulant.mac`, machine-checked in `proofs/spectral_circulant.v`, with the
  circulant matvec cross-checked against a dense product and the existing `toeplitz_matvec`
  embedding. `chc.toeplitz` gains `circulant_symbol` / `circulant_matvec` /
  `circulant_operator_norm`.

- **Convection-diffusion in `chc.galerkin`** — the module solved only `-u'' = f`, a symmetric
  positive-definite operator where testing with the trial space is optimal by Céa's lemma. The whole
  point of a Petrov-Galerkin method is the case where that fails. `convection_diffusion_1d` adds the
  advection term, whose element integrals are ANTISYMMETRIC (`+-s/2`), so the matrix is no longer
  SPD; `convection_diffusion_exact` is the analytic boundary-layer solution; `optimal_upwind` is the
  nodally-exact SUPG parameter `coth(Pe) - 1/Pe`; and `convection_diffusion_certificate` exhibits
  the whole dichotomy. Above the cell Péclet number `Pe = s*h/(2*eps) = 1` the discrete amplification
  `(1+Pe)/(1-Pe)` turns negative while the exact `exp(2*Pe)` never does, which forces consecutive
  nodal differences to ALTERNATE -- proved as a sign statement, not observed in a plot. Full
  upwinding is monotone but amplifies by exactly `1 + 2*Pe`, the first two terms of `exp(2*Pe)`,
  hence first-order (measured slope 0.959); the optimal parameter is nodally exact. That last
  measurement is reported in ULPs of the working dtype, because the absolute error is 6.05e-9 under
  float32 and 1.07e-16 under float64 and a threshold tuned to either would silently pass at the
  other. Derived in `validation/convection_diffusion.mac`, machine-checked in
  `proofs/convection_diffusion.v`, cross-checked as `unsat` by both z3 and cvc5.

- **`chc.symbolic`** — the extraction `RBFKANLayer` was already promising. Its docstring advertised
  each edge as "an extractable 1D curve (interpretable)" with no API behind it, and an
  interpretability claim with no way to exercise it is not a feature. `kan_edge` returns the exact
  scalar edge map (reconstruction tested to 1e-12), `extract_symbolic_edge` fits it against a
  nine-function library by EXHAUSTIVE best-subset (a greedy path can lock in a wrong first term --
  `sin z` and `z - z^3/6` are close on a short range), and `symbolic_extraction_certificate` plants
  a known formula and recovers it. Two structural facts the API now states rather than assumes: an
  edge's intercept is a GAUGE, since a constant moves freely between an edge and the bias, so only
  the total is identified and centring makes the decomposition unique; and a single layer represents
  only additively separable functions, which the mixed second difference turns into a PROVED error
  floor `sup|F - A| >= |mixed F|/4`, equal to `r^2` for `x*y` on `[-r,r]^2` -- measured 9.72 against
  the proved 9.00. The extracted formula also extrapolates where the layer cannot: outside the grid
  the RBFs have decayed and the layer degenerates to its silu term, 34.65 error against the
  formula's 4.22e-4. Derived in `validation/symbolic_kan.mac`, machine-checked in
  `proofs/symbolic_kan.v`.

- **`conjugate_time_certificate`** (`chc.regret`) — bounds the horizon on which every other constant
  in this module is valid. `confounded_turnpike_certificate` reads as "a long horizon is benign", and
  that is true only for a POSITIVE-DEFINITE stage cost; its hypothesis was never priced. Under an
  indefinite one -- a state that is rewarded rather than penalised, as a growth or market-share
  objective is -- the reverse-time Riccati solution is a uniform rotation of its phase and escapes at
  `t_conj = (pi/2 + phi0)/mu` with `mu = sqrt(-(a^2 + (b^2/r) q))`. Three objects blow up at three
  DIFFERENT orders there: the cost-to-go has a simple pole with residue `-r/b^2` (free of `a`, `q`
  and the terminal weight), the gain sensitivity `L_K` a DOUBLE one, and the regret constant
  `C ~ L_K^2` a fourth-order one -- so inspecting the cost alone understates the obstruction by two
  orders. And `d t_conj/db < 0`: more control authority moves the obstruction EARLIER. The certificate
  carries a positive-definite arm where the same algebra runs with `tanh` and nothing diverges.
  Derived in `validation/conjugate_time.mac`, machine-checked in `proofs/conjugate_time.v`.

- **`ce_explicit_constant_certificate`** (`chc.regret`) — computes the two constants every earlier C1
  statement took as a hypothesis. `proofs/c2_end_to_end.v` universally quantifies over an arbitrary
  `0 <= cc` in `regret <= cc*||dB||^2` and cites Mania-Tu-Recht's LOCAL quadratic bound; nothing
  computed the ball on which a certainty-equivalent gain stabilises the TRUE plant, and nothing
  computed `cc`. The lever is that the Lyapunov increment is an EXACT perfect square in the gain
  error, `Q + K'RK' + (A-BK')'P(A-BK') - P = (K'-K)'R_K(K'-K)` with `R_K = R + B'PB`, for every gain
  and with no smallness assumed -- so the Mania-Tu-Recht citation leaves the regret half entirely and
  stays only as a comparison point. Summing it along the perturbed loop gives
  `rho = theta/(2 beta_B L_K)` and `C = 2 kappa_P ||R_K|| L_K^2 ||x0||^2 / theta` with
  `theta = 1 - sqrt(1 - eta)`, `eta = lmin(Q + K'RK)/lmax(P)`. Inside `rho` the controller provably
  stabilises with the checkable Lyapunov certificate `(A-BKhat)'P(A-BKhat) <= (1-theta/2)^2 P`; the
  sweep runs past `rho` on purpose and shows the controller really does destabilise there. Derived in
  `validation/ce_explicit_constants.mac`, machine-checked in `proofs/ce_explicit_constants.v`.

- **`cluster_fold_leakage_certificate`** (`chc.regret`) — prices what a *violated* cross-fitting
  assumption costs on a clustered design, which none of the cited theorems do: CCDDHNR assume i.i.d.
  rows, Hansen–Lee assume independent cluster scores as a primitive, Chiang–Kato–Ma–Sasaki assume
  folds are already cluster-level. Splitting folds by row rather than by cluster is **not** a bias —
  Frisch–Waugh–Lovell cancels for any fold assignment — it silently substitutes a within-cluster
  estimator whose variance obeys `Psi = c(m,K)*(1 - rho_ICC)` with `c(m,2) = m*(m+14)/(m+2)^2`, so
  every constant derived from the cluster-robust variance belongs to a different estimator and a
  sandwich computed after row folds under-covers. For a cluster-*measurable* exposure — which is what
  a partial-interference spillover is — the channel is annihilated outright and the estimate loses
  exactly that coefficient. Derived in `validation/cluster_fold_leakage.mac`, machine-checked in
  `proofs/cluster_fold_leakage.v`.

- **`minimax_exploration_certificate`** (`chc.regret`) — the sequential exploration lower bound as an
  infimum over **policies**, not over a schedule class, with the constant written out:
  `c_causal = 2·A·|du*/dθ|·σ/√η_exp`. `adaptive_exploration_certificate` bounded an assumed
  `1/√t` family and carried its numerator as an opaque `K`; replacing the schedule template with the
  conditional-variance identity `E[(u_t − u*)²] = Var(u_t | F_{t−1}) + (E[u_t | F_{t−1}] − u*)²`,
  which holds for every policy, removes the template and names `K = A·(du*/dθ)²·σ²`. The bound is
  taken over a `T^{-1/4}` neighbourhood; a `T^{-1/2}` one carries prior information of order `T` and
  is vacuous. Two things follow from making it tight rather than merely valid: a front-loaded design
  **attains** the floor (to 4e-5), and the best `1/√t` taper sits at exactly `√2` above it, so the
  taper is optimal only when a per-round action cap forbids the burst. Derived in
  `validation/minimax_exploration.mac`, machine-checked in `proofs/minimax_exploration.v`.

### Changed

- **A gradient-learned delay was built, measured, and *not shipped* -- it fails its own
  kill-criterion.** `plans/24` F proposed a `DelayResidual` carrying `tau = softplus(alpha)`, to be
  kept only if it (a) recovered `tau` inside `chc.irf.delay_estimate`'s interval **and** (b) beat an
  unconstrained lag-`m` residual at equal parameter count. It passes (b) and fails (a).

  *One design note first, because it removes the usual machinery.* The interpolation trick these
  methods use (arXiv 2304.01329) exists to differentiate through a **discrete** history buffer.
  `DelayedDynamics` has no discrete buffer: `tau` enters as the chain rate `stages/tau`, which is
  already smooth, so the learnable version is one scalar and no interpolation at all.

  *(b) passes, and not narrowly.* On a nonlinear delayed plant, a structured arm (62 parameters, one
  of them `tau`) reaches test rollout MSE `5.9e-4` against `1.04e-3`-`2.91e-3` for an unconstrained
  arm that sees the whole buffer at a matched 65 parameters -- 1.8x to 4.9x better. The structured
  arm is also **flat in the nominal delay** (`5.83`-`5.94e-4` across a 4x range of it) where the
  unconstrained arm degrades 2.8x once the nominal is wrong. The inductive bias is real.

  *(a) fails, for two independent reasons.* On an actuation-delay plant where both routes estimate
  the *same* `tau`, `delay_estimate` returns `0.9995` with interval `[0.9991, 1.0003]` -- 0.12% of
  `tau` wide. The gradient recovers `1.0399`/`1.0406` from initial guesses `0.4`/`1.0`, a **4% bias**
  that no seed averages away, and `3.6594` from an initial `2.2` -- a **local minimum** at 3.7x the
  truth carrying 2.3x the training loss. So it is dominated as an estimator: biased where the
  statistical route is exact, basin-dependent, and offering a point where the other offers an
  interval. (Notably the *state*-delay variant showed no local minima across a 8x range of
  initialisations; the basin problem appears when the delay moves to the actuation path.)

  *The one gap that would reopen it.* `delay_estimate` reads `d x_{t+h} / d u_t`, so it sees
  **actuation** delay only; asked about a plant whose delay sits on the state-feedback path it
  correctly returns `0` with `censored=True`. The chain's `tau` has no such restriction. A learned
  delay earns its place if and only if the target is a state delay, where there is no statistical
  competitor -- not as a second way to estimate an actuation delay.

- **`chc.irf` accepts array-likes, which is what it always did.** `_projection_design`,
  `local_projection_irf`, `delay_estimate` and `structured_irf` annotated `data` as
  `dict[str, Array]` while their bodies only ever call `jnp.asarray` on the values. `dict` is
  invariant in its value type, so a perfectly valid `{"x": np.diff(...), "u": ...}` was rejected.
  Widened to `Mapping[str, ArrayLike]`, which is both the real contract and covariant.

- **The solver budget is now a cap the stopping rule can reach, not a bill paid per step** --
  `steps` defaults to `10_000` in `projected_gradient_control`, `pessimistic_control` and
  `causal_plan`, and `inner_steps` to `10_000` in every `chc.benchmark` control task. This is the
  answer to "should `lbfgs_box_control` replace the projected gradient at the call sites", and the
  answer is no: the measured defect was **under-solving, not the algorithm**.

  *The evidence.* On the instances the control benchmarks actually solve, the old 300-step budget
  left the *model* arms 6.3% and 7.5% above their own optimum while the *oracle* arms were within
  0.001% and 0.007%. That asymmetry sat inside every published regret -- the two things being
  compared were not equally solved. Given its own stopping rule the same projected gradient
  converges at 3973 and 5821 steps to within **0.045%** of L-BFGS-B, which is 60-110x slower in
  wall clock and cannot be compiled at all (SciPy crosses the Python boundary on every iteration,
  which would end `chc.mpc` as a real-time loop). So the reference solver stays the reference and
  the workhorse gets a budget it can finish in.

  *What made a loose cap safe.* The outer loop is a `while_loop` rather than a fixed-length `scan`,
  with the cost history written into a preallocated buffer, so the descent stops exactly where the
  Python `break` did. An instance that converges in 6 steps costs the same at a cap of 300 and of
  12000 (0.40 ms vs 0.40 ms; under the scan it was 0.59 -> 4.01 ms). No benchmark solve reaches the
  new cap -- the largest uses 5821 of 10000 -- so no published number is budget-dependent any more.

  *What moved, and why it is the right direction.* Solved properly, the **greedy baseline gets
  worse**: it exploits the learned model further, so its regret on the true plant rises
  (`causaldyn-bench` D-control `support-shift/greedy` 5.557 -> 6.799). Truncation had been
  regularising the baseline by accident. Every conclusion keeps its sign and the margins widen: the
  12-seed `run_multiseed` gate was re-run and every CHC controller's regret CI is still disjoint
  from its baseline's -- support-shift pessimistic 2.40 [2.34, 2.45] vs greedy 6.80, up from 5.56.
  `chc.mpc` is the deliberate exception and keeps `inner_steps = 40`: there the budget is a
  per-decision latency choice, priced in its docstring at 0.3-0.4% of closed-loop cost for 1.5-2.4x
  less time, because a warm start hands each replan a nearly-optimal iterate.

- **Three more per-call `jit` caches hoisted to module level** (`chc.epidemic`, `chc.meanfield`,
  `chc.transport`) -- the same defect as `pessimistic_control`, found by auditing for the pattern
  rather than waiting for it to resurface. Measured as three identical back-to-back calls, where a
  cache that never survives shows up as a second call no cheaper than the first: `optimal_npi`
  397 -> 143 ms, `MeanFieldControl.plan` 1160 -> 430 ms, `MeanFieldTransport.plan` 372 -> 83 ms.
  The two planners are frozen dataclasses of scalars, hence hashable, hence legal static arguments;
  `epidemic_cost` and its gradient are jitted where they are defined. Bit-identical -- these are
  the same jitted functions with a cache that now outlives the call. `chc.games` was audited too
  and does *not* recompile, so it is left alone.

- **Both projected-gradient solvers now run inside one compiled program** (`chc.control`,
  `chc.support`) -- nested `while_loop`s, the outer over the descent steps and the inner over the
  backtracking, with the cost history written into a preallocated buffer. Signatures, semantics and
  the `1 + accepted steps` history length are unchanged; only the trim to the accepted prefix still
  happens on the host. (This entry first shipped a fixed-length `scan` with a `done` flag, which is
  *equivalent* to the Python `break` -- line-search failure is deterministic in the iterate -- but
  still paid for every skipped step. The entry above replaced it, because only a `while_loop` makes
  an unused step free, and that is what a loose default budget needs.)

  *Verified against the loop it replaced, not asserted.* `tests/test_control.py` and
  `tests/test_support.py` keep a plain Python oracle -- deliberately not imported from `chc`, since
  an oracle sharing the implementation under test cannot detect it changing -- and check agreement
  in **ULP of float64** across all nine `chc.residual` backends plus the penalised objective. Worst
  gap **19 ULP** over 200 outer steps; accepted-step counts identical everywhere, including an
  instance that converges in 6 of 400 steps. On the Milestone-J LQ instance the shipped path is now
  bit-identical to the Rust binary as well (`runtime/parity_check.py`, worst gap `0.00e+00`).

  *Not bit-identical at float32, and the difference is visible downstream.* One fused program does
  not reduce in the same order as separately-dispatched calls, so at float32 the iterate drifts by a
  rounding step and, over a couple of hundred iterations, the answer moves in its last few digits.
  Measured, not inferred: on `causaldyn-bench`'s D-control and D-planner instances the old and new
  solvers agree to all 16 printed digits at float64 and differ in the 4th significant figure of a
  *regret* at float32 (2.4177742 -> 2.4169483, 1.58024e-3 -> 1.57833e-3) -- a regret being a
  difference of costs, which amplifies the underlying ~1e-5 relative shift. Nothing semantic
  changed; the float64 oracle test is what pins that down, which is why it is the gate.

  *Measured, same script before and after, idle machine.* Warm solve, 200 steps, MLP residual:
  `projected_gradient_control` **106 ms -> 30 ms** (3.5x), `pessimistic_control` **943 ms -> 50 ms**
  (18.9x). Cold, compilation included: 828 -> 716 ms and 1259 -> 954 ms, so there is no
  cold-versus-warm trade-off to weigh -- the fused program compiles cheaper than the three separate
  jits it replaced. (Figures re-taken on the shipped `while_loop`; the superseded `scan` was 26 and
  48 ms warm, 651 and 944 cold -- faster on this instance, because a 200-step cap it can never
  exceed is the one case a fixed-length scan is built for.) Milestone J's `chc.control` arm falls
  from **114 ms to 4.5 ms**, which changes its margin (Rust 3.28 ms, so 1.38x) without changing its
  verdict.

- **`pessimistic_control` recompiled its augmented objective on every call** (`chc.support`) --
  `eqx.filter_jit` caches on the wrapped function object, and the jitted objective, its gradient and
  the task cost were built *inside* the function body, so each call got an empty cache. Three
  identical back-to-back solves cost 1259 / 959 / 943 ms: the second call was not cheaper than the
  first, which is the signature of a cache that never survives. The compiled kernel is now a
  module-level function whose captured values are arguments; the same three solves cost
  954 / 53 / 50 ms. Every `chc.benchmark` task that sweeps a penalty weight paid this per solve.

- **`nlp_solver_certificate` made a precision claim in the wrong unit** (`chc.control`) -- it
  asserted `worst_lbfgs_stationarity < 1e-3`, an absolute threshold on a residual whose floor is
  set by the working dtype. It passed at float64 (1.15e-04) and reported `ok=False` at float32
  (5.03e-03) for no reason but the arithmetic, and no test caught it because `conftest.py` forces
  float64. The claim being made is comparative, so it is now stated comparatively:
  `least_stationarity_ratio > 10`, the projected gradient's stationarity over L-BFGS-B's, which
  holds at both precisions (24x at float32, 242x at float64).

- **The `R = 0.01` instance in `nlp_solver_certificate` was labelled "ill-conditioned"** when its
  4.7% gap sits between the certificate's own thresholds (`> 5%` and `< 0.5%`). It is the
  intermediate case and now says so. A previous changelog entry claimed this rename had been made;
  `git log -S` shows the string was never committed, so the claim was wrong and this is the fix.

### Fixed

- **The sdist shipped whatever was lying in the working tree, and could not build a wheel.**
  `[tool.hatch.build.targets.sdist]` was absent, so hatchling fell back to "everything `.gitignore`
  does not exclude" -- and `.gitignore` named `.venv/` while the local environment was `.venv311`,
  outside the pattern. `.hypothesis/` was never listed at all. Built locally, the 0.4.0 sdist came to
  **226 MB** across 6 076 stray files, and `uv build` then failed to produce a wheel from it at all
  (`symlink path ... is absolute, but external symlinks are not allowed` -- the venv's interpreter
  symlink). CI never saw this, because a fresh checkout has neither directory, which is exactly why it
  survived two releases: the published 0.3.0 sdist is 1.07 MB and correct. The fix is an **allow-list**
  rather than another ignore pattern, so the artefact no longer depends on the state of a contributor's
  tree -- the sdist carries the Rocq proofs and Maxima derivations the docstrings cite, and it must be
  reproducible. Contents reproduce the published 0.3.0 sdist exactly, plus the new `justfile`; the
  0.4.0 sdist is 1.33 MB and the wheel builds. `.gitignore` gained `.venv*/` and `.hypothesis/` too,
  since the mismatch was a real hole in it.

- **Three Maxima derivations had never run to completion, and nothing checked.** `maxima -b` exits 0
  after a parse error -- and still echoes the batch filename on the way out -- so neither the exit code
  nor the last output line detects an aborted batch. CI compiles every `proofs/*.v` on each push but ran
  no `validation/*.mac`, so the CAS half of a result was verified once by hand and never again.
  `constrained_ce_regret.mac` (dead since `b503cdf`, 3 of 12 `print`s ran) and `clustered_van_trees.mac`
  (dead since `ce39593`, 0 of 5 ran) both contained `du*/db` inside a `/* */` comment, whose `*/` closed
  the comment early; `confounded_turnpike.mac` hit EOF on `limit`'s "Is `|g|-1` positive, negative or
  zero?" for want of an `assume`. All three fixed and re-run under Maxima 5.50: **every previously
  published formula is confirmed** -- see the provenance notes on Results 13, 14 and 25 in
  `discoveries/theorems.md`. The newly executing part of `constrained_ce_regret.mac` added STEPs 4a-4g:
  the active set is the bounded interval `[b^-, b^+]` with `b^-*b^+ = rr`, not a half-line, and the
  interior sensitivity's zero `b = sqrt(rr)` sits strictly inside it, so both thresholds are genuine
  kinks with opposite-signed inactive-side slopes.
- **`validation/run_all.sh`** runs all 56 derivations in ~4 s and greps the output for
  `incorrect syntax`, Maxima's `-- an error.` banner, a Lisp error or a dropped `MAXIMA>` prompt.
  Mutation-tested: reintroducing the original `clustered_van_trees.mac` defect makes it exit 1.

- **`regret_scaling` and `interference_regret_certificate` silently conditioned on the stabilising
  event** (`chc.regret`); both now return an `infinite_fraction` array, so `RegretCurve` has a fourth
  field. Each `continue`d past draws where the perturbed model is unstabilisable, and dropped draws
  whose gain fails to stabilise the TRUE plant via an `np.isfinite` filter. Regret is `+inf` on that
  event, so `E[R]` does not exist and the reported `exponent` was a quantity conditional on the
  complement -- presented as if it were unconditional. The share is now reported rather than deleted.
  `ce_explicit_constant_certificate` gives the explicit radius inside which it is 0 by construction.

- **The C2 certificates did not implement assumption A8** (`chc.regret`), so the values returned by
  `multichannel_control_certificate`, `end_to_end_c2_certificate` and `clustered_lower_bound_certificate`
  have all moved. A8 asks for `K >= 2` folds of **whole clusters**; all three built folds as
  `np.mod(np.arange(n), 2)` — row parity — while the cluster id sat one line above, unused, leaving
  every cluster in both folds. `validation/clustered_rate_check.R` had the identical construction, so
  the independent-stack cross-check reproduced the same fold rather than catching it. Folds are now
  `np.mod(cid, 2)`. No order and no qualitative conclusion changed (the leak is not a bias); the
  measured constants did: full-orth slope 3.53 -> 3.82, cluster-SE -0.58 -> -0.55, G-sweep
  -0.89 -> -1.08, the `G^{-1}` plateau `c0` 0.18 -> 0.19, and the R cross-check -0.502 -> -0.541.

- **`adaptive_exploration_certificate` ignored its `sigma` argument** (`chc.regret`), so its returned
  `lower_bound`, `schedule` and cumulative-regret arrays are all different now. The van-Trees floor
  numerator is `K = C·σ²` with `C = A·(du*/db)²`; the function computed `C` under the name `coeff`
  and consumed it where `K` belongs, silently pinning `σ² = 1` while its signature advertised
  `sigma=0.5`. The cause was a name rather than a missing multiplication — the two quantities are
  spelled apart in `validation/adaptive_exploration.mac` but the Rocq file calls the numerator `C`,
  and the code followed the Rocq spelling while implementing the Maxima quantity. They are now named
  apart in the code too (`c_curv` vs `k_vt`). Nothing symbolic changed: the derivation and the proofs
  were already correct. Passing `sigma=1.0` reproduces the old output exactly. A test asserts the
  bound is linear in `σ`, since `ruff` does not flag an unused keyword argument.

## [0.3.0] — 2026-08-01

### Added

- **Named data enters as a mapping, a pandas frame or a polars frame** (`chc.frames`). The
  estimators (`chc.estimators`) and the g-methods (`chc.gmethods`) used to spread whatever they were
  handed with `{**data}` / `for name in data`. That reads a pandas frame correctly and a polars one
  **silently wrong**: `dict(frame)` and iteration both yield polars' columns as *values*, so code
  keying on column names received column data and nothing raised. `as_columns` now normalises once
  at the entry point and recognises a frame structurally — `.columns` plus `frame[name]` — so
  neither library becomes a dependency of the wheel. A mapping passes through **unconverted**, which
  keeps the library's own JAX arrays on the device and leaves the entry points usable under
  `jax.jit`; only the frame branch materialises, and it stops at NumPy so the caller keeps deciding
  precision.

- **`ControlAffineResidual.closed_loop_jacobian(x, u)`** (`chc.residual`) — `∂(a_θ + B_θ u)/∂x`, the
  linearisation an MPC horizon actually follows. `drift_jacobian` is the drift at `u = 0` and its
  docstring claimed a non-negative eigenvalue meant "the plant runs away on its own"; that holds only
  at `degree = 0`. With a state-dependent channel the fitted class is closed under an affine change
  of actuator coordinates `u = alpha v + beta` with `a -> a + beta b1`, so the drift spectrum reports
  where the actuator's units put their zero rather than whether the plant decays. Found on BOPTEST: a
  zone whose actuator is a setpoint in `[15, 25] °C` read `+6.42` from the drift and `-1.40` from the
  closed loop at the setpoint it actually held. The claim is corrected; the stability question to ask
  is `sup` over the admissible action set, which for an affine decay is attained at a box endpoint.
  Derivation and cross-checks in `validation/actuator_reparametrisation.{mac,py}`.

- **Causal identification of the residual's control channel** (`chc.dynamics_id`). Until now every
  residual in the library was fitted by prediction error, which under a confounded logging policy
  learns the **observational** control response — measured, the trained channel is `0.02` where the
  truth is `1.0`, and the planner inherits that. `fit_causal_residual` estimates it instead from the
  Robinson moment lifted from a scalar effect to a state-dependent matrix, with cross-fitting:
  channel error `0.002`. Control payoff on the same plant: regret `0.014` against the
  prediction-error fit's `6.41`. When the confounder is never logged, a 2SLS variant identifies the
  channel from an exogenous action shifter instead — consistent, but at a **variance premium** worth
  stating rather than burying: `0.10` channel error and `0.13` regret, because the shifter explains
  only ~18% of the action's variance.
  `solve_channel_moment` exposes the moment alone, so `g` and `m` may come from any learner rather
  than only the built-in ridge-polynomial default. With neither an adjustment set nor an instrument
  the fit reports `identified=False` and points at `chc.sensitivity` instead of returning a confident
  wrong answer.
- **`ControlAffineResidual`** (`chc.residual`) — `r_θ(x, u) = a_θ(x) + B_θ(x) u`, the plant class
  `chc.plan.certify_safety` and `chc.spine` already assume. Restricting identification to it puts the
  identification and safety layers on the same object: `control_channel(x)` is bit-identical to
  `∂r/∂u`, which is what `certify_safety` differentiates out. A general nonlinear residual has no
  partialling-out moment and gets no guarantee from this estimator.
- **`CausalDynamicsTask`** (`chc.benchmark`) — the leaderboard row, with `oracle` / `causal-id` /
  `causal-iv` / `mse-id`. Its honest trap is that the failure is **silent on the safety columns**: the
  attenuated channel makes the biased planner under-actuate (`max|u|` 0.22 against the oracle's 2.49),
  so it never touches the box or leaves the logged action support and reports `viol = ood = 0` while
  conceding most of the achievable improvement. Regret is the only column that sees it.
- **Two ways to read the half of the fit that is *not* identified causally.**
  `ControlAffineResidual.drift_jacobian(x)` returns `∂a_θ/∂x`, the companion to the existing
  `control_channel(x)`, and `CausalDynamicsFit.drift_error` carries the drift stage's own
  homoskedastic OLS scale beside `channel_error`. Both exist because of a failure on a real building
  emulator (`causaldyn-bench` Track D-causal), where three of four arms came back with a **positive**
  thermal pole: a trending outdoor temperature, present in `adjust_for` but absent from the drift's
  own regressors, gets charged to positive feedback in the state, and the fitted plant heats itself.
  An MPC plans on `a_θ(x) + B_θ(x) u` and only the second term is interventional, so a drift with a
  non-negative eigenvalue describes a plant that runs away on its own and no channel accuracy
  rescues the horizon. `drift_error` is deliberately a *different* object from `channel_error` —
  conditional on the fitted channel, whose uncertainty it does not propagate, and homoskedastic: a
  scale, not coverage.

### Changed

- **`CausalPlan` no longer certifies a plan it never checked.** With no error model supplied
  (`model_error` left at its default) the Gronwall tube is identically zero, and the old code reported
  that as `certified_horizon == horizon` — a full-horizon safety pass obtained by proving nothing.
  `uncertainty_tube` and `certified_horizon` are now `None` in that case, a new
  `CausalPlan.certificate_status` property distinguishes `"not_evaluated"` from `"uncertified"` /
  `"partial"` / `"certified"`, and `certified_actions` raises rather than handing back the whole
  sequence via a `None` slice. **Breaking** for any caller that indexed those two fields
  unconditionally. `causal_plan` also rejects a negative `model_error`, which is not an error budget.
- **The three safety modes are named apart** in `chc.plan`'s documentation and in the README, because
  the word "safety" was doing the work of all three: **plan** (`causal_plan` — box constraints in the
  solve), **audit** (`certify_safety` — read-only on a finished plan), **filter**
  (`robust_safety_filter` — the only one that changes an action). Stated plainly: no barrier or tube
  enters the objective, so `causal_plan` can return a plan that fails its own audit. A
  state-constrained (CBF-QP) solve does not exist yet.
- CI gates the formal claims too: a `proofs` job compiles all 37 `proofs/*.v` under Rocq 9.2, pinned
  because the proofs use the post-rename `From Stdlib Require Import`.

### Fixed

- **The nuisance stage is now scale-invariant, and was silently not.** `_cross_fit_residuals` built
  its degree-2 polynomial basis on the caller's raw covariates, so `ridge=1e-6` penalised a column of
  order 1 and its square of order 400 by the same absolute amount, and the Gram inherited whatever
  units the caller happened to log in. Found on a real building emulator (`causaldyn-bench` Track
  D-causal), where the zone enters in Celsius at ~21 beside already-standardised weather: condition
  number **1.4e11**, past what float32 carries, and the fit returned `nan` — while the same rows in
  float64 fitted fine, which is what identified it as conditioning rather than data. Standardising
  the covariates first drops the condition number to order 10 — on a reproducible stand-in with that
  geometry (768 rows, zone at 21 ± 0.9 beside three standardised columns) the degree-2 Gram goes
  from `2.7e10` to `2.4e1` — makes float32 reproduce float64 to 4 decimals, and makes the estimate
  *exactly* invariant to the units and origin of the adjustment set. Two things this exposed are
  worth stating: reverting the fix, an offset of `1e5` returns a **finite** channel wrong by 1.34
  against a baseline error of 0.009 — silently wrong is the worse failure — and `tests/conftest.py`
  enables `jax_enable_x64`, so **no test in this suite can fail from float32 conditioning**, which is
  how the defect survived all of them.
- `fit_causal_residual`'s `folds` documentation no longer claims that own-sample residualisation
  reintroduces bias. Measured across ten regimes, `folds=1` is never worse than cross-fitting and at
  small `N` is 5–10× better: residualising `y` and `u` by the same linear projection whose span
  contains both nuisances is Frisch–Waugh–Lovell, so it is exactly unbiased and out-of-fold prediction
  only adds variance. Cross-fitting is insurance against nuisance learners that are adaptive to the
  sample or saturated (1-NN including the row itself sends the channel to exactly zero), and the
  tests now assert that case rather than the false one.
- `HybridDynamics`'s docstring said causal design "will live" in the residual's feature map. It does
  now, in `chc.dynamics_id`, and the docstring points there.

## [0.2.0] — 2026-07-29

Work landed on `main` since `v0.1.0`. The theme is **guarantees**: most of it is a machine-checked
result line at the causal↔control seam (Maxima derivation → Rocq proof → numeric certificate), with the
matching runtime primitives shipped alongside. The proof scripts themselves are in `proofs/` and the
symbolic derivations in `validation/`.

### Added

- **Sensitivity-aware control under hidden confounding** (`chc.sensitivity`, a facade over
  `chc.regret` + `chc.uncertainty`). Bounded-density-ratio (marginal MSM) worst-case effect as a CVaR
  mixture → pessimism-radius inflation (`confounding_robust_inflation`, `msm_worst_case_mean`,
  `confounding_robust_radius`); the confounding regret floor is *second order* in the effect bias
  (`confounding_robust_lq_regret`, plus a matrix Frobenius lift); a **minimax controller** whose gain
  the radius shifts under asymmetric over/under-shoot loss (`confounding_robust_control`, sign
  dichotomy, piecewise improvement gap); the radius inside the replanning tube
  (`confounding_robust_closed_loop_bound`). Grounded on a synthetic observational confounded
  marketplace, then lifted into a genuine receding-horizon **closed loop** on a confounded plant
  (`confounding_robust_tracking_loop`, `confounding_robust_tracking_benchmark`).
- **`ConfoundingRobustPenalty`** (`chc.uncertainty`) — a `PenaltyModel` carrying the sensitivity radius
  into the general pessimistic-control stack (`radius·Σ‖u_t‖`, from the *transition*-error bound
  `‖Δ_B·u_t‖ ≤ radius·‖u_t‖`; an identification-radius regulariser rather than a certified cost bound,
  since the latter needs a cost-to-go Lipschitz multiplier `lam_unc` currently absorbs), and **`ConfoundingRobustTask`** (`chc.benchmark`), its leaderboard row: under a
  *hidden* confounder no estimator can help, and the radius still cuts regret ~40% vs
  certainty-equivalence with separated multi-seed CIs.
- **Certified planning** (`chc.uncertainty`, `chc.residual`) — certified-Lipschitz rollout-error tubes
  via discrete Grönwall feeding the pessimism radius, with time-varying tubes, constraint tightening,
  a certified-safe horizon and a closed-loop (replanning) variant; **`ContractiveResidual`** with a
  certified negative log-norm, which replaces the `e^{LT}` growth with a bounded radius; a
  **port-Hamiltonian** residual with a machine-checked damping-injection Lyapunov certificate;
  **`WassersteinPenalty`**, a W1-DRO distribution-shift margin.
- **`NestedCVaRPenalty`** (`chc.uncertainty`) — a time-consistent aggregation of ensemble
  disagreement in the same `PenaltyModel` slot. `EnsembleUncertainty` *sums* member variance along the
  trajectory, so one very bad step averages away against many quiet ones; this replaces the sum with
  `rho_t = c_t + CVaR_alpha[rho_{t+1}]`, and `static_penalty_trajectory` keeps the other adversary
  (commit to one member for the whole horizon) so the two are comparable. `nested_risk_certificate`
  checks the ordering that must hold — nested ≥ static ≥ risk-neutral, collapsing at `alpha = 1` — and
  the gap is the price of time consistency, which is what a receding-horizon controller needs if it is
  not to chase its own tail across re-solves. Scoped honestly: with the members re-evaluated
  independently the recursion collapses to `Sum_t CVaR_alpha[c_t]`, a risk-averse *aggregation* rule
  rather than a dynamic-programming solve of a nested-risk MDP.
- **`chc.pathway`** — one `causal_pathway(target)` API over the temporal causal graph, with
  Rocq-certified walk-sum / geometric-truncation / weakest-link structural laws.
- **Marketplace layer** — `chc.matching` (Kantorovich OT dispatch with dual surge prices) and
  `chc.marketplace` (offline causal control under equilibrium interference, where naive and MOPO-style
  baselines go negative); influence-function standard errors and CIs on the cross-fit DML effect.
- **Certified strategic layer** (`chc.games`) — `fixed_point`, a differentiable equilibrium solver that
  iterates to a *relative* residual and returns an `EquilibriumSolution` carrying `residual` and
  `converged`, with the backward pass as the implicit-function VJP (`jax.custom_vjp`, adjoint solved as
  its own fixed point) rather than an unrolled loop; `congestion_contraction_modulus` /
  `congestion_damping` / `congestion_contraction_certificate` to certify or refuse a configuration
  before it runs (`spec(J) ⊆ [0, ½]` sharp ⟹ the uniform Jacobian bound is below 1 iff
  `0 < d < 4/(2+κ)` — sharp over the class of congestion maps, sufficient for any one game — with
  `d* = 4/(4+κ)` certifying every `κ`); `equilibrium_transfer_certificate`, which measures the equilibrium's
  *local* conditioning — exactly 1 in the ambient norm uniformly in `κ` (attained only along the mass
  direction that mass conservation never excites) and strictly below 1 on the fixed-mass tangent space
  where displacements actually live — while the naive contraction constant `1/μ` is loose by up to
  100×. So a `C/μ²` regret bound must not take its constant from *this* solver's contraction margin.
- **`chc.barrier`** — the sensitivity radius spent on a *constraint* instead of on the objective:
  the robust control-barrier margin guaranteed against every effect in the identified set
  (`robust_barrier_margin`), its maximiser — exactly zero once the radius swallows the control
  channel, which is optimal and not conservatism (`robust_safe_action`), the closed-form certified
  action set and the least-restrictive filter that clips a nominal action into it
  (`admissible_action_interval`, `robust_safety_filter`), the sharp radius at which certification
  dies (`identification_radius_threshold`) and the sensitivity level it corresponds to
  (`barrier_gamma_star`) — *the largest sensitivity-model level under which the barrier stays
  certified* (a model parameter, not a measured amount of hidden confounding). Both
  thresholds are **case-split** rather than one formula: a self-satisfying drift gives `inf`, a
  deficit beyond what a perfectly identified channel delivers gives an empty set, and `Δ(Γ)`
  saturating at the CVaR gap gives `Γ* = inf`. The measured consequence: safety margin degrades at
  **first** order in the effect bias — until the radius swallows the channel, past which the loss
  saturates at `U·|g|` — while performance regret degrades at second, because the envelope theorem
  protects an interior optimum and not a binding constraint. `safety_filter_benchmark` pays that argument in a closed loop on an
  unstable plant whose reference sits past the limit: the radius spent on the constraint never
  leaves the safe set, the same-sized budget spent the regret way violates on 93% of steps.
  Re-exported through `chc.sensitivity`.
- **`chc.plan.causal_plan`** — the one-call spine: a `CausalPlan` carrying the actions *together with*
  the certified error tube and the `certified_actions` prefix, so a caller cannot take the plan and
  leave the certificate behind. With no safety arguments it is exactly `projected_gradient_control`;
  each safety argument switches on one existing layer, and an uncertainty penalty without a support
  model is rejected rather than silently ignored.
- **`chc.plan.certify_safety`** — the other half of the spine: §40 evaluated along a finished plan, so
  the safety result has a consumer instead of staying an orphan primitive. Returns the certified
  *prefix* (does the action the planner chose still clear the barrier at this `Γ`?) next to the plan's
  `Γ*` (could **any** admissible action have, and up to which level?) — two questions that come apart
  in both directions and are diagnostic together. The plan-level `Γ*` is the minimum over steps and is
  *attained*: `Δ(Γ)` is increasing, so each step certifies on a down-set and the plan certifies on
  their intersection; a step that certifies at no `Γ` empties it and reports `nan` rather than being
  skipped. A separate call on a finished plan rather than a planner argument — it audits, it does not
  silently change the actions. Re-exported through `chc.sensitivity`.
- **`chc.spine`** (`scripts/spine_demo.py`) — the four layers on one decision, because until now every
  layer had its own demo and none of them ran end to end. Two zones of a mobile driver pool, one
  incentive lever whose `[+b, -b]` column *is* driver conservation, and a supply floor in the zone the
  lever drains: an effect fitted from confounded logs (naively and with the backdoor adjustment), a
  constrained plan with its Grönwall tube, a `certify_safety` audit of that plan, and finally the same
  plan executed on the **true** plant so the offline numbers can be checked against what happened. The
  confounded arm plans a cost of 13.6 and pays 38.5; `Γ*` separates the two arms *before either acts*
  (7.46 vs 1.18) with no access to ground truth. Deliberately control-affine — `certify_safety` reads
  the channel off the Jacobian at `u = 0`, which is exact for an affine plant and only a linearisation
  otherwise, so the softmax-equilibrium market of `chc.marketplace` is the wrong plant to certify.
- **`chc.reachability`** — a Hamilton–Jacobi backward reachable tube whose adversary is the §32
  identification radius: `V(x,T) = max_u min_{ΔB} min_s h(ξ(s))` by Lax–Friedrichs on a 2-D grid, with
  the same robust-margin algebra as `chc.barrier` but `p = ∇V` solved for rather than assumed. It
  exists to price the barrier certificate, and `barrier_reachability_gap` is that price:
  `valid_cbf` makes the CBF theorem executable (condition on all of `{h ≥ 0}` ⟹ the tube **is**
  `{h ≥ 0}`, checked to a cell), and `certified_but_unreachable` measures where the *pointwise* §40
  check certifies a state no controller can hold — on a relative-degree-2 barrier the §40 verdict is
  identical at every radius while the true tube shrinks. Verified against two analytic solutions (a
  rigidly sliding level set to `1e-5`; the double-integrator braking parabola to 100% off-boundary
  agreement), with a CFL guard that refuses rather than reporting an optimistic safe set.
- **Regret / guarantee line** — the orthogonal-to-control transfer theorem (order `p` → `2p`, scalar
  and multivariate-LQ), multi-channel network control (debias *every* channel), the adaptive
  information-exploration duality with its `√T` lower bound, the C2 end-to-end theorem with a clustered
  van-Trees lower bound and an exposure-map generalisation, plus a batch of scoped propositions and
  corollaries (doubly-robust control, H∞-as-pessimism, constrained piecewise-quadratic regret,
  confounded turnpike, transportability, ensemble heterogeneity, partial-identification sign threshold).

### Changed

- Eleven rounds of external review folded in as **scope and honesty corrections**, not new claims: the
  explicit-Euler contraction factor was wrong (`√(1+2μΔt+L²Δt²)`, sufficient step `Δt < 2c/L²`); the
  confounding effect error needed the control magnitude to be dimensionally right; the `§35`
  improvement gap is piecewise (the undershoot-dominant branch was unproved while the benchmark ran in
  it); `§32` is the bounded-density-ratio *marginal* special case of Tan's MSM, not the full model, and
  its monotonicity argument is feasible-set nesting; the confounded-marketplace benchmark is
  *observational*, not a randomised switchback. Several results were relabelled to their honest status
  (order-transfer *lemma*, local-not-global, scalar-not-universal, `≈`-not-`=`). Round eleven: the
  equilibrium conditioning of `1` is an *ambient*-norm statement saturated by the mass-conservation
  direction, and the binding number on the fixed-mass tangent space is strictly smaller; the safety
  margin loss is `U·min(d,|g|)` and so first-order only while control authority lasts; the zero-action
  rule in general reads "the identified interval contains zero", the symmetric ball being one case;
  and the `§38` premium is quoted with both normalisations because they differ by an order of
  magnitude.
- Documentation counts corrected after an audit found a silently drifting entry count in the research
  log; the README test count was stale by two releases.

### Fixed

- `ConfoundingRobustPenalty` used `‖u‖`, whose gradient is NaN at `u = 0` — exactly where the solver
  starts — so `0·NaN` poisoned every step and the control stayed pinned at zero. Now a smoothed
  `√(‖u‖²+ε)`, which zeroes the gradient at the origin and preserves the linear bound.
- The congestion equilibrium ran a fixed trip count and returned whatever point it reached. Outside
  the contraction region that is a 2-cycle, not an equilibrium: at `βc = 200` it returned a point with
  residual 3.21 on a mass of 6.0 and most of the mass on the *least* attractive zone, and no caller
  could tell. The solver now reports convergence; the root cause was the hard-coded damping `d = ½`,
  whose ceiling is `βc < 6`, so `congestion_damping` supplies the modulus-optimal `d*` that contracts
  for every `βc`. Both shipped users (`chc.marketplace`, causaldyn-bench Track H) sit at `βc = 5`,
  inside the certified region, and their docstrings now say so executably.
- The convergence tolerance was absolute while the residual carries the units of the state, so a
  float32 solve at the shipped mass could not reach `1e-8` and reported failure at a residual of
  3.8e-07. The residual is now relative (`‖x−T(x)‖ / max(1, ‖x‖)`).

### Notes

The repository moved to the `causaldyn` organisation and is public as of this release; all project
URLs point there. This is the **first version published to PyPI** — `0.1.0` below was prepared and
tagged locally, then overtaken by 71 commits before it was ever pushed, so it never reached an index.

## [0.1.0] — 2026-07-19

Prepared but never published; superseded by `0.2.0`. `chc` is a small JAX library that fuses
**physics-structured hybrid dynamics**, **causal identification**, and **constrained optimal control**,
made safe on offline/confounded data by an explicit **pessimism/support** layer — evaluating decisions
as interventions, not correlations.

### Added

- **Hybrid dynamics & sensitivity** — additive `f_known + r_θ` (`chc.dynamics`); MLP / RBF-KAN / graph /
  zero residual backends (`chc.residual`); RK4 rollout (`chc.integrate`); a hand-written discrete adjoint
  verified against autodiff and finite differences, plus an adaptive `diffrax` continuous adjoint
  (`chc.adjoint`); Lie–Trotter / Strang–Marchuk operator splitting (`chc.splitting`).
- **Causal frontier** — pluggable effect estimators (backdoor OLS, IV/2SLS, cross-fitted Double ML,
  sensitivity + refutation, VanderWeele–Ding **E-values**) behind one Strategy interface
  (`chc.causal`, `chc.estimators`), with lazy EconML/DoWhy adapters; the **R-learner** CATE meta-learner;
  staggered-adoption **DiD** — Callaway–Sant'Anna group-time ATT and the de Chaisemartin–d'Haultfoeuille
  DID_M (`chc.did`); **augmented synthetic control** (`chc.scm`); Robins **g-methods** for time-varying
  treatment (`chc.gmethods`); autocorrelation-robust CI testing + lagged-parent **discovery**
  (`chc.independence`, `chc.discovery`); network/interference-aware DML with a learned GNN nuisance
  (`chc.network_causal`).
- **Offline safety & guarantees** — density-distance support penalty (`chc.support`) plus **calibrated**
  deep-ensemble + split-conformal uncertainty (`chc.uncertainty`); IPS/SNIPS off-policy value + overlap
  gate (`chc.offpolicy`); an **LQ certainty-equivalence regret bound** and a local nonlinear certificate
  via linearisation (`chc.regret`, `chc.lqr.linearized_regret_certificate`).
- **Control** — projected-gradient optimal control and receding-horizon MPC (`chc.control`, `chc.mpc`);
  LQR / Riccati (`chc.lqr`); Koopman-LQR (`chc.koopman`); mean-field control (`chc.meanfield`); optimal
  transport (`chc.transport`); differentiable Stackelberg games (`chc.games`); PMP time-optimal bang-bang
  (`chc.mintime`); classical step-response metrics (`chc.metrics`).
- **Structured operators & dynamic effects** — Toeplitz FFT matvec, Levinson–Durbin, Gohberg–Semencul
  inverse + few-sample covariance (`chc.toeplitz`); impulse-response / local-projection dynamic effects
  (`chc.irf`); Galerkin FEM and a mesh-free Deep Galerkin Poisson solver (`chc.galerkin`,
  `chc.deep_galerkin`).
- **Benchmark & real-data validation** — oracle-regret tasks (pricing, inventory, support-shift,
  model-uncertainty) with a leaderboard and multi-seed bootstrap CIs (`chc.benchmark`); a causal-methods
  leaderboard vs naive baselines (`chc.causal_bench`); the **LaLonde-Dehejia-Wahba** external causal
  benchmark (`chc.lalonde`, recovers the randomised ATE from CPS-confounded data). The control loop is
  validated live on a real **BOPTEST** `bestest_hydronic_heat_pump` emulator (via the `causaldyn-bench`
  sibling), where the identification + forecast-MPC beat the tuned built-in baseline on every KPI.
- **Tooling** — `src`-layout, `uv`-managed, `py.typed`; `ruff` + astral `ty` gates; CI test matrix on
  Python 3.12 / 3.13 / 3.14.

[1.7.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.7.1
[1.7.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.7.0
[1.6.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.6.0
[1.5.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.5.0
[1.4.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.4.0
[1.3.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.3.1
[1.3.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.3.0
[1.2.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.2.0
[1.1.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.1.1
[1.1.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.1.0
[1.0.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v1.0.0
[0.24.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.24.1
[0.23.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.23.0
[0.22.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.22.0
[0.21.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.21.0
[0.20.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.20.1
[0.20.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.20.0
[0.19.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.19.0
[0.18.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.18.0
[0.17.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.17.0
[0.16.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.16.0
[0.15.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.15.1
[0.15.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.15.0
[0.14.4]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.14.4
[0.14.3]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.14.3
[0.14.2]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.14.2
[0.14.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.14.1
[0.14.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.14.0
[0.13.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.13.0
[0.12.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.12.1
[0.12.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.12.0
[0.11.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.11.0
[0.10.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.10.0
[0.9.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.9.0
[0.8.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.8.0
[0.7.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.7.0
[0.6.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.6.0
[0.5.1]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.5.1
[0.5.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.5.0
[0.4.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.4.0
[0.3.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.3.0
[0.2.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.2.0
[0.1.0]: https://github.com/causaldyn/causal-hybrid-control/releases/tag/v0.1.0
