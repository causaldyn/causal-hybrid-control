# The decision lifecycle

A decision taken from logs goes through six stages:

1. **Identify** what the logs can say about the levers.
2. **Plan** under the limits the business states.
3. **Evaluate** the plan before acting on it.
4. **Experiment** where the logs cannot say enough.
5. **Deploy** one step at a time.
6. **Adapt** when the world moves.

This page files the library by stage. For each stage it lists what is built, where it is
documented, and what is not built yet. Every name below is importable from `chc`. Entries marked
*experimental* may change or be withdrawn in any minor release; see the
[stability tiers](api/index.md).

## 1. Identify: what the logs can say about the levers

- **`Panel` and `prescribe`'s adjustment set.** The causal assumption is a required argument. A
  graph that does not identify the effect raises `NotIdentifiedError` instead of returning a
  schedule. See the [quickstart](quickstart.md) and [identification](concepts/identification.md).
- **`fit_causal_residual`.** It fits the lever's channel in a hybrid model by cross-fitted
  orthogonalisation, or through an instrument when the confounder is latent. When the channel
  class cannot fit every state, `weights` (*experimental*) points it at the states a one-shot
  decision will be taken at. See [`chc.dynamics_id`](api/dynamics_id.md).
- **Static effects.** `estimate_effect_dml`, `sensitivity_analysis`, `refute_effect` and
  `e_value`. See [tutorial 3](tutorials/03_causal_inference_toolkit.md), and
  [tutorial 7](tutorials/07_real_data_lalonde.md) against an experimental benchmark.
- **Designs with a comparison group.** Difference-in-differences, in [`chc.did`](api/did.md), and
  synthetic control, in [`chc.scm`](api/scm.md). With the did extra (*experimental*), a staggered
  design's estimates come with their uncertainty: standard errors, an interval on the overall
  effect and a uniform band over the event study, from diff-diff's multiplier bootstrap, with the
  numbers of units at which they were measured to hold their level. A synthetic control's
  estimate comes with Abadie, Diamond and Hainmueller's placebo test, exact when the treated unit
  was drawn at random, and a conformal interval (*experimental*, no extra).
- **Effects that take time.** Impulse responses and `delay_estimate`, in
  [`chc.irf`](api/irf.md).
- **No adjustment set at all.** The sensitivity level [Γ](concepts/gamma.md) bounds the effect
  instead of pointing at it; see
  [tutorial 5, robust control](tutorials/05_confounding_robust_control.md).

## 2. Plan: the actions, under what the business states

- **`prescribe`.** From a panel to a schedule with its certificate, in one call. It takes:
  - `Lever`: a box, a limit on how far it moves in one step, and a quadratic price on its use;
  - `Target`: a level, or a schedule of levels;
  - `Constraint`: a bound on a state;
  - `Driver`: a forecast the plan cannot move;
  - `PeriodBudget`, as `budgets=`: at most so much spent per period, with what a unit more
    would buy read back from `Prescription.budget_prices()`.

  See the [quickstart](quickstart.md) and [`chc.decision`](api/decision.md).
- **`causal_plan`, the solver underneath.** It takes the box, linear rows over the whole sequence
  (`LinearConstraint`: a budget, a rate limit), a barrier held in the solve (`BarrierConstraint`)
  and offline [pessimism](concepts/pessimism.md). See [`chc.plan`](api/plan.md).
- **`CausalPlan.shadow_prices()`.** What each row costs the plan: the budget's price, per unit.
- **`CausalPlan.stationarity` and `CausalPlan.constraint_violation`.** How near the plan is to a
  first-order optimum, and how far it breaks its box and rows. Each is read in the descent's
  scaled variables, so it is the same in any units, and each has a tolerance and a status. The
  certificate and the JSON record carry both.
- **`CausalPlan.decision_weight()`** (*experimental*). What an error in the lever's one-step
  channel costs the plan, to second order: `W`, the Hessian of its regret in the channel's entries.
  Its entries are the ones the drift monitor watches, so a radius or a detected move can be priced
  in the plan's own cost.
- **`CausalPlan.planned_cost_bias()`** (*experimental*). How far the plan's own cost reads from
  what it pays the plant, in expectation over the channel's error, with its sign, and the cost
  corrected for it; `chc.misspecification.planned_cost_bias` reads the error off a fit's influence.
- **`minimax_action`.** The robust action over an identified interval, minimising the worst cost
  or the worst regret. See [`chc.regret`](api/regret.md).
- **`chc.regret.minimax_regret_move`** (*experimental*). How much of a move whose value is linear
  to make when confounding up to `Γ` and the estimate's noise both leave its sign open: the whole
  move, a share, or none, with the minimax regret.
- **The case studies**, each one decision from its logs to a plan:
  - [pricing under confounding](case-studies/pricing.md);
  - [an epidemic under hospital capacity](case-studies/epidemic.md);
  - [a pendulum from a confounded log](case-studies/pendulum.md);
  - [media budgets](case-studies/media-budgets.md);
  - [marketplace dispatch](case-studies/marketplace-dispatch.md);
  - [driver supply, end to end](case-studies/driver-supply.md);
  - [confounded incentives, closed loop](case-studies/confounded-incentives.md);
  - [a heat pump on a live building emulator](case-studies/boptest.md).

## 3. Evaluate: before acting

- **The error tube.** `CausalPlan.certificate_status` and `CausalPlan.certified_actions` say how
  far ahead the model's error and the plant's own noise keep the plan inside tolerance, over the
  plan's steps, by its integrator's map. The model's part is a bound where the per-step error supplied is one, and a
  scale where it is a standard error, as under `prescribe`; the noise's holds at each step with
  probability 0.95. See [the scopes](concepts/certificates.md#scopes).
- **`certify_safety`.** Where along a finished plan's predicted path a barrier's guarantee survives
  unmeasured confounding, checked pointwise, and `Γ*`: the largest level at which every step along
  that path still has an admissible action that meets the condition, a ceiling for the problem
  along the path rather than for the plan.
- **`plan_regret_bound`.** How far the plan's cost can be from the optimum on the planning model,
  from its own gradient: a certificate on a linear model or a curvature the caller supplies, a
  diagnostic where the curvature is sampled (`status`).
- **The reachable tube.** [`chc.reachability`](api/reachability.md) computes the backward
  reachable tube under a partially identified effect.
- **`evaluate_plan` and `certify_evaluation`.** They estimate what deploying a plan would cost,
  from logs of another policy, with an interval. Before any cost is read, the certificate says
  whether the logs can, and refuses by name when a weight the method needs has infinite variance.
  Four methods: per-decision importance sampling over episodes, marginalised importance sampling,
  doubly robust, and fitted Q evaluation, which works where every weight is refused. A plan is an
  `AffinePolicy`, held for ever, or an `AffineSchedule`, whose gain and offset change with the step
  and which three methods read over episodes: importance sampling, and, experimentally, doubly
  robust and fitted Q, each step's Q fitted backward; `AffineSchedule.open_loop` builds one from
  a sequence of actions. Every number is exact for a linear-Gaussian loop and an affine plan, and
  no more. See [`chc.evaluation`](api/evaluation.md).
- **A prescription's `evaluate`.** It evaluates the prescribed schedule from a later panel, before
  it is deployed, by importance sampling over episodes: the panel's windows of `H + 1` consecutive
  periods, on the plan's model linearised at their mean. It reads the panel as a target trial
  emulated from it. A plan made on groups (`clusters=`) is evaluated on the same groups, at the
  cost of each group's mean state, the cost it was chosen on
  ([ADR 0155](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0155-a-plan-made-on-groups-is-evaluated-on-its-groups.md));
  a lever the log never moved stays at its level and out of the weights. The windows start on
  calendar periods every unit shares, so a unit that leaves the panel does not decide where its
  windows start. The intervals come from resampling the units,
  the whole evaluation run again on each draw; on a panel of one unit, with none to resample, the
  windows' influences are read across their time by cosines, against Student's `t`
  ([ADR 0083](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0083-one-unit-s-windows-read-across-their-time-zeros.md)).
  A draw the certificate refuses is left out; the record counts the draws read, and past 5 % of
  them refused calls the intervals inconclusive. The estimate reports the first-order bias of its
  normalised weights and warns where it passes 0.05 of the half-width
  ([ADR 0095](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0095-the-draws-a-bootstrap-reads-and-the-bias-of-normalised-weights.md)).
  With few units the draws' intervals cover short of 0.95; `interval="jackknife"` leaves each unit
  out in turn instead, which narrows that shortfall and does not close it
  ([ADR 0160](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0160-a-prescription-s-evaluation-may-read-its-intervals-from-the-jackknife-over-units.md)).
  And the plan is set against the policy that logged the panel, the
  difference's interval read within each draw
  ([ADR 0049](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0049-a-prescription-evaluated-as-a-target-trial.md)).
  It refuses a plan whose levers were logged on a column outside its state, and one made against
  driver forecasts. It also asks the panel, as `prescribe` asks the one it fits, whether the levers
  read anything besides the state and their recorded parents, or read those through more than a
  quadratic, and logs it at `INFO` when they did
  ([ADR 0136](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0136-a-floor-on-the-regret-itself-and-what-the-logger-check-cannot-see.md))
  (*experimental*): a premise failing, not a measured cost
  ([ADR 0028](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0028-asking-the-panel-what-the-logger-read.md)).
  See [`chc.decision`](api/decision.md).
- **An evaluation's record** (*experimental*). `to_json()` writes an evaluation, from
  `evaluate_plan` or a prescription's `evaluate`, as plain JSON beside the decision's record: the estimate, its
  intervals, the certificate, the logger check, how it was asked for and a digest of the decision
  it evaluated. It has no reader; an audit makes the evaluation again from the panel and the plan.
  See
  [`chc.evaluation`](api/evaluation.md).
- **A logged draw tests the graph** (*experimental*). Where the logger added a random draw to the
  levers and logged it, `prescribe(..., dither=<column>)` fits the channel again with the draw as
  its instrument and reads the plan's channel against it in the plan's own regret.
  The prescription's field `.dither_check` holds the contrast and its p-value, and a rejection at 5 % is
  logged as a warning and named in the report; the plan is the one without it, bit for bit.
  See [`chc.decision`](api/decision.md).
- **`off_policy_value`.** It weights one step at a time. So it estimates a candidate's value on
  the logger's own states, which is the contextual-bandit value. That is not the value of
  deploying a plan on a plant with memory. See [`chc.offpolicy`](api/offpolicy.md).

## 4. Experiment: where the logs cannot say enough

- **Exploration.** `optimal_exploration_certificate`, `adaptive_exploration_certificate` and
  `capped_exploration_policy` price how much exploration a controller should inject while its
  effect is not identified, and on what schedule. Each is weighed against the control the
  exploration costs. See [`chc.regret`](api/regret.md).
- **`design_experiment`** (*experimental*). It says how many units to run in each zone before a
  one-shot decision, and whether to run any: the regret the experiment removes, against what it
  spends. The verdict is deploy, experiment or abstain, with the reason. Every number it reports is
  Monte Carlo's, re-solving the decision on every draw; its local model only chooses the units. A
  channel the logs do not identify enters as a wide prior. Scope: a static decision over zones,
  linear in each zone's channel, with a box on the levers. See
  [`chc.experiment`](api/experiment.md).
- **`design_switchback` and `read_switchback`** (*experimental*). Which switchback to run in a zone
  whose state carries the lever's past, for a named effect: the channel, the effect of holding the
  lever on for `H` periods, or the steady state. The design is aligned to the effect, so the
  persistence estimate is orthogonal to it, and the plan quotes each effect's standard error and
  minimum detectable effect at the least favourable persistence. Without a trusted state model only
  model-free readings are planned. `read_switchback` reads the effect off the data, with a
  standard error from the data, and warns when the data reject the first-order state the plug-in
  rests on. `restate_mde` re-reads an effect's standard error from the run's first periods, an
  internal pilot, and restates the minimum detectable effect the whole run can detect, so a plan
  whose working model missed a second state or spillover is corrected by the run itself.
  `read_switchback(..., se="design")` reads a local projection of a lever drawn by a fair coin
  each period with its standard error over the coins, the noise held fixed, so a noise that
  persists or trends does not move the interval's level; it is several times wider than the
  model's. `baseline="moving"` reads that estimate against the reading `H` periods back instead of
  the first: unbiased still, with its variance over the coins derived, and narrower where the
  outcome persists, though wider on a noise that alternates. `read_switchback(..., jackknife=True)` removes the 1/T bias of the plug-in and of the
  local projection by the half-panel jackknife, with a standard error of its own, read on one zone
  as on many. `randomisation_test` draws the design's schedule again to test the sharp null that the
  lever moves nothing: exact at any number of blocks and whatever the plant's memory, where
  `read_switchback`'s interval is asymptotic. `randomisation_interval` inverts it under the working
  model's joint null of persistence and channel, exact given a range for the persistence. Scope: a
  first-order state per zone, and a plan that takes the zones as independent. See
  [`chc.switchback`](api/switchback.md).
- **`shadow_price_effect`** (*experimental*). An experiment on a matching market treats some of the
  rows, and they compete with the control rows for the same columns, so the naive difference is not
  what treating every row would do. It reads that global effect off the rows' rents in the
  experiment's own matching, with a standard error, the second-order bias left at the treated
  share, which vanishes at one half, and an alarm near the LP limit, where that bias stops being
  second order. Strata fixed before the assignment post-stratify it. `shadow_price_interval` is the
  range the exact LP leaves at `eps = 0`. See [`chc.matching`](api/matching.md).
- **`probe_design`** (*experimental*). It designs the probe for a dynamic plan's whole decision,
  not one lever's effect. The plant is linear, the decision is its LQR gain, and the gain is
  re-solved on a least-squares fit of the whole plant after the probe runs. The probe is Gaussian,
  drawn afresh each period and added to the loop's action; the design is its covariance over the
  levers, at a cap on its power. It minimises the re-solved gain's expected regret to first order:
  the decision weight traced against the inverse of the information the probe gives the fit
  (Wagenmaker, Simchowitz and Jamieson 2021). The fit learns the channel from the probe alone and
  the closed loop from the state's excitation, and the design weighs both. It reports that regret
  beside a white probe's of the same power, and what each probe adds to the average cost while it
  runs. A weight on the channel alone gives the static dither covariance's design. Scope: Gaussian
  noise, a probe uncorrelated over time, and first order in the length of the run. See
  [`chc.experiment`](api/experiment.md).

## 5. Deploy: one step at a time

- **`RecedingHorizon`.** It runs `causal_plan` from each measured state, warm-started, and returns
  the certificate with every step. `PeriodBudget` caps what each period spends, from a ledger the
  caller measures. See [`chc.mpc`](api/mpc.md).
- **`robust_safety_filter`.** It clips one nominal action into the certified interval, at one
  state. See [`chc.barrier`](api/barrier.md).
- **`exit_probability`** (*experimental*). How likely the deployed loop is to leave a barrier's
  safe set within `K` steps under the plant's noise: a bound, by Ville's inequality, where the
  barrier holds in expectation, `E[h(x') | x] >= alpha h(x) + slack` (Cosner, Culbertson, Taylor
  and Ames, RSS 2023). The barrier is a `QuadraticBarrier`, bounded above as the bound needs. On
  a `LinearGaussianPlant` under an `AffinePolicy` the condition is read exactly at every state;
  under a callable feedback, a safety filter say, at the states given. It refuses an open-loop
  plan, and `certify_safety` neither reads nor returns it. The bound is loose: on a scalar
  Gaussian loop it read 0.896 where the loop leaves within ten steps with probability 0.420.
  See [`chc.barrier`](api/barrier.md).
- **`DeploymentGate`.** It runs a candidate policy in shadow of the baseline, per zone, and after
  each batch says deploy, hold, experiment or roll back. It can be read at any time: at every
  read, the expected share of wrong deploys across zones is at most `alpha`. That holds when the
  propensities were logged at decision time, zones do not spill over, and a decision's reward does
  not depend on earlier ones. A `DecisionLog` is the versioned record each decision stores for it:
  the action, the propensity it was drawn with, a flag for a clipped action and the dither as
  drawn. With `alpha_futility` (*experimental*), an experiment whose candidate is not worth
  `min_effect` returns to shadow, each such stop wrong with probability at most `alpha_futility`.
  On a plant with memory, `block_length` and `burn_in` (*experimental*) run the experiment in
  blocks: each block runs one policy, drawn at random, and the gate reads a `BlockBatch` of them
  after each block's burn-in, so that a deploy certifies the sustained effect, not the effect of
  one decision. With `check_burn_in` (*experimental*) the gate in blocks also tests whether a
  block's read mean moves with the block before, and warns to raise `burn_in` when it does. With
  `centred` (*experimental*), the experiment reads each reward less a level set from the arms'
  earlier rewards: the guarantees hold, and where rewards sit far from 0 a deploy comes in far
  fewer decisions or blocks. In blocks, set `check_burn_in` with `centred`: a centred
  experiment also deploys sooner a candidate whose read periods still see the block before. A
  deployed zone in blocks runs the candidate in every block, so it has no baseline block to read
  harm from, and only a drift alarm rolls it back. With `rollback_baseline_share` (*experimental*)
  each deployed block runs the baseline with that probability, and the rollback reads the blocks
  since the deploy: each wrong rollback has probability at most `alpha_harm`, and the zone gives
  up that share of the candidate's gain. A rollback that reads every decision since the deploy is
  slow to see a candidate that turns worse long after it; with `rollback_restart` (*experimental*)
  its evidence also starts again every that many decisions or blocks, discarding none, and each
  wrong rollback still has probability at most `alpha_harm`. From 1.7.0 it starts again every 250
  by default, the starts weighted as the drift alarm's epochs; `rollback_restart=0` keeps the
  reading since the deploy. See [`chc.gate`](api/gate.md).

## 6. Adapt: after deployment

- **`SplitConformal`.** It calibrates an ensemble's next-state intervals on held-out logs. They
  cover while the logs and the loop are exchangeable, so a run of steps outside them says the
  model no longer describes the plant. See [`chc.uncertainty`](api/uncertainty.md).
- **`MissRateAlarm`** (*experimental*). It watches for that run. It calibrates a split-conformal
  radius on held-out one-step innovations, whitened at the noise's AR(1) persistence, and bounds
  their miss rate by its exact Beta law. It alarms once the deployed innovations miss more often
  than that bound allows. On a plant the model still describes, it ever alarms with probability at
  most `delta`. Unwhitened, AR(1) noise clusters the misses, and the alarm sounded on a correct
  plant several times as often as `delta`. See [`chc.gate`](api/gate.md).
- **`OnlineRadius`** (*experimental*). It keeps a radius per horizon and moves it after each
  scored prediction: up after a miss, down otherwise. On any sequence of scores, also one the plan
  steers through its own states, each horizon's long-run miss rate comes within a stated bound of
  `alpha`. See [`chc.gate`](api/gate.md).
- **`ConformalPessimism` and `ConformalHorizon`** (*experimental*). `ConformalPessimism` moves a
  pessimism weight after each decision by the loss the decision realised: up after a loss above
  the target, down after one below it (the conformal controller of Lekeufack et al., 2024). The
  mean loss then comes within a stated bound of the target on any sequence on which a weight of at
  least `safe` keeps the loss at the target. A loss that rises again with the weight has no such
  weight: the weight then reaches its cap, which logs a warning. `ConformalHorizon` sets a
  `RecedingHorizon`'s `lam_unc` to the weight before each plan. See [`chc.gate`](api/gate.md).
- **`channel_drift_evalues` and `DriftAlarm`** (*experimental*). They watch a deployed plan's
  channel through the Gaussian dither its decisions log. Each decision gives e-values that every
  entry of the channel still lies within its identification radius of the model's. They hold
  whatever the model gets wrong in the drift, the noise law or the policy. `DriftAlarm` alarms on
  them with an average run length of at least its target while the channel holds, and
  `DeploymentGate` holds or rolls back a zone on them. Scope: a plant affine in the action over one
  step, a dither drawn as stated and logged as drawn, applied whole or cut by a box on its own
  action, and a radius that covers the identification error.
  See [`chc.gate`](api/gate.md).
- **`channel_move`** (*experimental*). It re-reads the channel off the same dither once it has
  moved: how far each entry lies from the model's, with a covariance, and with older decisions
  forgotten at a constant rate. Its `price` reads the move in the plan's own cost, through
  `CausalPlan.decision_weight()`. That gives two expectations: what keeping the plan loses,
  estimated without bias, and what a plan re-solved on the estimate would lose to its noise.
  Compared on one log, they choose on the log's own error. Its `keep_or_replan` re-solves the plan
  on the estimate, on the plan's one-step map with the move added, and tests the two expectations
  against each other. Where re-planning does not pay, it re-plans with probability at most its
  `level`, for one read of the move. Read the move once, after a `DriftAlarm` sounds: read again
  as decisions arrive, the test re-plans wrongly more often. See [`chc.gate`](api/gate.md).
- **Not built:** a re-solve on the plan's continuous-time field, since the move is a one-step one
  and under RK4 it would pass through the step's stages; and a comparison of the kept and the
  re-solved plan that holds its level at every read.
