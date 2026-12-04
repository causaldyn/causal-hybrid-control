# ADR 0146 — A deployed zone in blocks may keep a randomised baseline, and a designed test's intervals read its innovations

**Status:** accepted, 2026-10-27. Amends ADR 0090 (the gate reads plants with memory in blocks)
and ADR 0092 (a designed test is read from the periods it left blank). Amended 2026-10-27, before
any release: the centred rollback's level `c` starts again at the DEPLOY, from the deployed blocks
alone, where it had continued from the experiment's. The DEPLOY comes at a read the blocks before
it decide, and each later level reads only the deployed blocks before its own, so it is still
fixed before the block's draw and `E[x] = V_new - V_base` holds as in STEP 3 of
`validation/gate_block_rollback.mac`; which level is read moves only the second moment, by
`(c - c*)^2 / (q (1 - q))` (its STEP 8). The rollback numbers below were measured on zones put
into `deployed` with an empty level. Deployed through the gate instead, by twenty experiment
blocks the candidate won outright and then the same stream, the continued level took the lab
turn's centred rollback to 14.75%, 52.5% and 86.75% (medians 260, 230 and 195 blocks), the turn
on the plant of order 1 to 68.25%, 98.5% and 100% (medians 1310, 875 and 680), and the worse
candidate's medians to 1040, 470 and 320; with the level started again, the gate's own path
gives back every rollback number below to the bit. Wrong rollbacks stay within `alpha_harm`: 0 of
1000 paths in each of the six lab cells.
Amended 2026-10-27: the
`serial="ar1"` intervals hold their level at the true AR(1) coefficient; with it estimated, few
donors or a long post period lower it. On factor panels AR(1) at 0.95, 10 post periods, at
`alpha = 0.1`, they covered 0.854-0.858 at the last periods on 2 donors and 0.864-0.870 on 4, where
the true coefficient gives 0.904-0.912 and 0.886-0.898. A donor jackknife or bootstrap of the
coefficient, added to the forecast's variance, brought 4 donors to 0.888-0.905 and moved 19 by at
most 0.4 points, but cannot move 2, whose gaps are one series and its negative; the intervals stay
as built, and the docstring states the table.
Amended 2026-11-06: **a rollback that starts again on a grid**, opt-in, for blocks and per
decision. The rollback reads every decision since the DEPLOY in one e-process, and while the
candidate is no worse each constant bet pays the margin and the increments' variance at every
decision: on blocks of one period at a mean of 0.5, `q = 0.2`, centred, 5000 equal blocks left the
largest bet at -965 nats on average, and a turn 0.12 worse 5000 blocks after the DEPLOY was rolled
back within 3000 blocks on 0.070 of 1000 paths, against 0.925 at the DEPLOY. Per decision the
module's own example, +0.06 for 3000 decisions and -0.06 after, was caught on 3 of 200.
`GateConfig(rollback_restart=K)` reads instead `N_t = sum_k w_k E_k(t)`, `E_k` the mixture over
the constant bets started `(k - 1) K` decisions (blocks) after the DEPLOY and 1 before it, a
start not yet opened counted at its weight. Per bet the started e-processes add up to
`A_t = (A_(t-1) + w_t)(1 + lam Y_t)`, one number a bet. The weights are the drift alarm's epochs',
0.9 and then `0.1 / ((k - 1) k)`, or, with `rollback_horizon=H`, `1 / ceil(H / K)` for each start
within `H`. This is not the restart the alternatives below set aside: that one discards the
evidence at each read and states a new claim each time. Here nothing is discarded; each `E_k` is a
test supermartingale under the rollback's own null, every decision since the DEPLOY within
`delta_harm` given the past, and so is their convex mixture, so Ville's inequality bounds a wrong
ROLLBACK by `alpha_harm` at every read, as before. What a ROLLBACK says narrows to the decisions
since one of the starts. A drift alarm still rolls a deployed zone back and retires it, so the
grid is never started again on an alarm; `log_rollback` in the gate's records is the e-value the
rule reads, the mixture's when the restart is set, and the records carry `rollback_restart` and
`rollback_horizon`. Unset, every e-value and verdict is what it was (the suite's digest).
Measured through the gate, read every 10 blocks, rolled back within 3000 blocks of the turn, 1000
paths:

| turn after the DEPLOY | unset | every 250, epoch weights | every 250, alike over 10 000 |
|---|---|---|---|
| 0 blocks | 0.925 | 0.929 | 0.732 |
| 1000 | 0.686 | 0.761 | 0.790 |
| 5000 | 0.070 | 0.340 | 0.770 |

At least 0.8 within 3000 blocks of a turn 5000 blocks in is out of the epoch weights' reach: the
21st start carries `0.1 / 420`, 8.2 nats below the first's 0.9, some 2500 blocks of evidence at
this contrast. Alike weights reach the late turn and pay at the
DEPLOY: on the lab turn above, 40 blocks after the DEPLOY, 0.53 of 400 paths against 0.965 unset
and with the epoch weights. Per decision, the example was caught on 185 of 200 paths with the epoch
weights every 250 decisions and on 198 alike over 10 000. Wrong rollbacks: a candidate that did
not turn, within 8000 blocks, 6 of 1000 paths unset and with the epoch weights, 4 alike, at an
`alpha_harm` of 0.05; the six lab cells above, 1000 paths each, none at `K` 250 or 10 with either
weighting. The default stays unset: which weights a default would carry, a turn at the DEPLOY or
one long after it, is a separate decision.
Amended 2026-11-25: **the default moves to `rollback_restart=250` with the epoch weights in
1.7.0, after a `FutureWarning` in 1.6.0.** The epoch weights do not trade the DEPLOY for the late
turn. Read since the DEPLOY, the rollback's e-value is `U = 0.9 M_1 + 0.1`, `M_1` the bets'
mixture since the DEPLOY; started again with `m` starts opened, it is
`N = 0.9 M_1 + sum_(k=2..m) w_k M_k + 0.1 / m`, and the later weights sum to `0.1 (1 - 1 / m)`.
So `N >= U - 0.1` on every path and at every `K`, attained where every later start has lost all
(`validation/gate_rollback_restart.mac`): the restarted rollback fires wherever `U` reaches
`1 / alpha_harm + 0.1`, 0.005 nats past the threshold at an `alpha_harm` of 0.05. Read through the
gate, on a candidate as good as the baseline for 3000 decisions after its DEPLOY and 0.12 worse
after, `N` fell below `U` by at most 0.058 at `K` 1, 7 and 250, and each rolled back 15 to 18 reads
before `U` did (`tests/test_gate.py`). Alike weights carry no such bound. Measured on the 18 power
cells of the Consequences below, its three candidates that turn or are worse, centred and plain,
at `q` 0.1, 0.2 and 0.3, 400 paths each, every setting on the same stream (unset, which reads as
`0` does; epochs every 10, 50 and 250 blocks; alike every 250 over 10 000), by
`scripts/bench_gate_restart.py`, section `blocks`:

| cell | unset | epochs, `K` 10 / 50 / 250 | alike |
|---|---|---|---|
| lab turn 40 blocks after the DEPLOY, centred, `q` 0.1 / 0.2 / 0.3 | 0.3125 / 0.965 / 0.9975 | at least as many in each, at most +0.035 | 0 / 0.53 / 0.96 |
| the same, plain | 0.0875 / 0.46 / 0.6175 | at least as many, at most +0.0275 | 0 / 0.0875 / 0.2325 |
| order 1, 0.1 worse from the DEPLOY, centred: every path; median blocks | 800 / 420 / 310 | 740-775 / 400-420 / 310 | 1265 / 760 / 550 |
| the same, plain, within 4000 blocks | 0.3875 / 0.6525 / 0.82 | at least as many in each | 0.195 / 0.4625 / 0.6375 |
| order 1, +0.1 for 100 blocks then 0.1 worse, centred, within 1900 | 0.895 / 0.9975 / 1 | 0.91-0.9175 / 0.9975 / 1 | 0.8025 / 0.9975 / 1 |
| the same, plain | 0.0875 / 0.20 / 0.3275 | at least as many in each, at most +0.0525 | 0.0375 / 0.0925 / 0.17 |
| wrong rollbacks: order 1's null, every share, plain and centred (the lab's null: 1000 paths, `K` 10 and 250, above) | 0, but 1 path at `q` 0.3 plain | the same | 0 |
| before the turn of the +0.1 candidate, plain, `q` 0.3 | 1 path | 1 path | 0 |

Per decision, the module's example turning after 3000 decisions was caught within 3000 on 3 of
200 paths unset and on 179, 185 and 187 started every 50, 250 and 1000 decisions; turning after
10 000, within 6000 on none of 200 unset and on all 200 at each `K`, after a median of 2400, 2150
and 2175 decisions. The example's candidate as good as the baseline after its first 3000
decisions was rolled back on none of 200 paths in the 20 000 after, unset or at any `K`
(`scripts/bench_gate_restart.py`, section `decisions`). `K` = 250 is the measured default: 10 and
50 read a turn near the DEPLOY a little sooner, and a turn long after it later, since the start
after the turn weighs less: after 10 000 decisions, 12.9, 9.7 and 7.0 nats below 1 at `K` 50, 250
and 1000, where 1000 may open up to 1000 decisions after the turn
(`validation/gate_rollback_restart.mac`, STEP 4). `0` keeps the reading since the DEPLOY; in blocks
without a `rollback_baseline_share` the rollback has no evidence and the default reads nothing,
as now.
Amended 2026-12-05: **1.7.0 makes it so.** `GateConfig.rollback_restart` is 250 by default and the
`FutureWarning` is gone; `None` is refused. In blocks without a share the default is accepted and
the rollback reads as at `0`; a `rollback_horizon` there is refused, as the restart it needed was
before. The table's cells re-run on the same stream with the default
(`scripts/bench_gate_restart.py`, setting `default`) read the epoch weights' column at `K` 250 on
every cell, rate, median and wrong rollback alike.

## Context

Two opt-in readings left a gap their own ADRs named.

- **The gate in blocks has no rollback on evidence.** ADR 0090 made the gate's evidence
  design-based on a plant with memory: each block draws its policy with a known probability, the
  first `b` periods are burned, and the block's read mean, weighted by the inverse of that
  probability, is one increment. Once a zone is deployed it runs the candidate in every block.
  Its rollback e-process then reads the baseline's weight on blocks that never ran the baseline:
  it has no evidence, and only a drift alarm rolls the zone back. A candidate that turns worse
  after its DEPLOY is kept for good.
- **The designed test's intervals assume exchangeable gaps.** ADR 0092's `serial="ar1"` filters
  the treated unit's gaps to their AR(1) innovations, which keeps the test's size at 5% where the
  errors persist. Its split-conformal intervals still ranked the raw blank gaps: at coefficient
  0.8 the 80% intervals covered 70.7%. ADR 0092 listed "intervals for persistent gaps" as not
  built, since one period's effect is not one innovation's, and it listed no check of the AR(1)
  model the filter rests on.

## Decision

- **`GateConfig.rollback_baseline_share`** (*experimental*), unset by default, needs a
  `block_length`, and lies in `(0, 1)`. Set to `q`, a deployed zone's blocks run the baseline with
  probability `q` and log `q`, and the candidate's log `1 - q`; the gate refuses a deployed batch
  logged otherwise. A deployed zone is then an experiment whose candidate share is `1 - q`, and the
  rollback e-process reads that experiment's harm increment.
  - **The weights.** The candidate's weight is `1 / (1 - q)` on its blocks and the baseline's
    `1 / q` on its own, so `D = w_new - w_base` has mean 0 given the past, and `D (1 - R)`, with
    `R` the block's read mean, has mean `V_base - V_new`. It is at least `-1 / q`, and the
    rollback bets on `(D (1 - R) - delta_harm) / (1 / q + delta_harm)`, at least -1 and of mean at
    most 0 while the candidate is not `delta_harm` worse. With `centred`, the increment is ADR
    0135's `x = D (R - c)` at the candidate share `1 - q`, and the rollback bets on
    `(-x - delta_harm) / (B'(c) + delta_harm)`, `B'(c) = max((1 - c) / (1 - q), c / q)`; the level
    `c` continues from the experiment's.
  - **The burn-in** is the shadow blocks' and the experiment's: the first `b` periods of every
    deployed block are not read. Under carryover of order `p <= b` the read periods see only their
    own block's policy, so a ROLLBACK claims, design-based, that the baseline beat the candidate by
    more than `delta_harm` over the blocks read since the DEPLOY, each block given the past.
  - **What it does not change.** Without the share every increment, verdict and log record is as
    before; with it, the shadow and experiment blocks are read as before, and a drift alarm still
    rolls a deployed zone back.
- **`blank_period_inference(serial="ar1")`'s intervals read the innovations.** From the last
  blank gap `u_0`, post period `k`'s gap is `u_k = tau_k + rho^k u_0 + sum_(j=1..k) rho^(k-j)
  e~_j`, the `e~` innovations that carry the gaps' level. The blank periods' `T_B` innovations,
  the first against the last fitting period's gap as in the test, are draws of the same law. With
  their mean `m` and standard deviation `s`, `a_k = sum_(j<k) rho^j` and
  `v_k = sum_(j<k) rho^(2j)`, the interval is
  `u_k - rho^k u_0 - m a_k +- t_(T_B - 1)(1 - alpha / 2) s sqrt(v_k + a_k^2 / T_B)`: the
  prediction interval of a `k`-step forecast of an AR(1) with a known coefficient and an unknown
  level, exact for normal innovations (Box and Jenkins, *Time Series Analysis*, 1970, chapter 5,
  with the level's error added as in a regression's prediction interval). Infinite with fewer than
  two blank periods. The default reading's intervals do not change.
- **`BlankPeriodInference.ar_check_p_value`**, under `serial="ar1"`, `None` otherwise, checks the
  AR(1) model on the donors' gaps the coefficient was estimated from, filtered by it. Each donor's
  innovations less their own mean are multiplied at lags 1 and 2 and summed over the donors period
  by period. Under the model the innovation vectors are i.i.d. over time whatever their covariance
  across donors, which the donors' common factors make far from diagonal, so each lag's total is
  read against its spread over the periods, less its mean under the model, `-(n - h) / n` times
  the squares' total over `n - 1` for a series of `n` demeaned terms. The squares of the two
  ratios, summed, are read against a chi-square with 2 degrees of freedom, a portmanteau in the
  manner of Box and Pierce (JASA 1970) and Ljung and Box (Biometrika 1978) with a variance robust
  to the donors' cross-correlation. It is reported and refuses nothing.
- These are fixes under `serial="ar1"`: the intervals move toward the level they state, and the
  check adds a field. The default reading's every output is digested by a test.

## Consequences

Measured through the shipped code; counts and rates only, no wall time.
`validation/gate_block_rollback.mac` and `validation/scm_ar1_intervals.mac` hold the identities,
the bounds, the second moments, the planning approximation and the sample-point checks;
`tests/test_gate_blocks.py` and `tests/test_scm_blank_inference.py` the tests.

- **A wrong ROLLBACK stays within `alpha_harm`.** On the lab's plant, in blocks of 50 with 40
  burned, read every 5 blocks over 20 000 periods, ADR 0090's candidate, deployed, 0.0096 worse in
  the long run and so inside `delta_harm = 0.02`, was rolled back on none of 1000 paths at `q`
  0.1, 0.2 and 0.3, plain or centred. On a plant of order 1 whose candidate costs 0.2 now and repays
  it a period on, exactly as good sustained, in blocks of 2 with 1 burned, it was rolled back on 0
  to 0.25% of 400 paths of 2000 blocks at the three shares.
- **The burn-in carries the design here too.** On that plant a baseline block after the
  candidate's reads the repayment in its first period, so without a burn-in it reads 0.1 better
  than the candidate. With no period burned the rollback fired on 30%, 51% and 65% of the paths
  plain, and on all of them centred.
- **A candidate that turns worse is rolled back; without the share, never.**
  - On the lab's plant, a deployed candidate that turns, 40 blocks after its DEPLOY, to acting
    `N(1, 1)`, 0.157 worse than the baseline: centred, the rollback fired on 31%, 96.5% and 99.75%
    of 400 paths within the 360 blocks left, after a median of 320, 215 and 155 blocks from the
    turn; plain, on 9%, 46% and 62%. Without the share, on none.
  - On the plant of order 1 with Gaussian noise of sd 0.2, a candidate 0.1 worse sustained from its
    DEPLOY, blocks of 2 with 1 burned: centred, every one of 400 paths rolled back, after a median
    of 790, 410 and 330 blocks at `q` 0.1, 0.2 and 0.3, against 793, 454 and 350 by the planning
    approximation; plain, 36.8%, 71.5% and 82% of the paths within 4000 blocks. Without the share,
    none.
  - The rollback reads the contrast since the DEPLOY, as without blocks. A candidate +0.1 better
    for its first 100 blocks and then 0.1 worse was rolled back centred on 89.5%, 99.5% and 100% of
    400 paths within 1900 blocks of the turn, after a median of 1145, 770 and 610 blocks.
- **The cost.** A deployed zone gives up `q` times the candidate's sustained gain per period: its
  mean reward is `V_new - q (V_new - V_base)`, exactly on a plant whose reward is affine in its
  recent actions, as the tests' plants of order 1 are. At `q = 0.2` and a gain of 0.03, the lab's
  better candidate, that is 0.006 a period. The share is the price of watching the DEPLOY on
  evidence, and a caller who trusts the drift alarm leaves it unset.
- **The intervals cover at their level.** On the bench's designed panels (19 donors, 15 fitting,
  5 blank and 5 post periods, the factors' and errors' coefficient equal), 2000 a case:

  | coefficient | default at 0.2 | `"ar1"` at 0.2 | at 0.1 | at 0.05 | check rejects at 5% |
  |---|---|---|---|---|---|
  | 0 | 83.0% | 79.6% | 89.6% | 94.8% | 2.5% |
  | 0.5 | 79.3% | 79.7% | 89.9% | 94.9% | 3.6% |
  | 0.8 | 70.3% | 79.6% | 89.6% | 94.8% | 4.9% |
  | 0.8, 10 blank | 72.1% | 79.4% | 89.6% | 94.8% | 4.5% |
  | 0.8, effect 2 | 70.1% | 79.4% | 89.5% | 94.6% | 5.9% |

  The default's intervals at 0.1 and 0.05 are unbounded with 5 blank periods. The `"ar1"`
  intervals' median widths at 0.2 are 3.64, 4.38 and 5.38, against the default's 3.64, 3.95 and
  4.36: at 0.8 they are wider by the persistence they now carry. The panel-level standard error
  of a coverage is at most 0.009, so each is within one or two of its level. The estimated
  coefficient, 0.77 for 0.8, accounts for the shortfall that remains: on 2000 other panels of the
  same kind at 0.8, the same intervals covered 80.4% at 0.2 with the true coefficient and 79.7%
  with the estimate.
- **The check sees an AR(2), and little of a mismatch.** On 600 panels whose errors are an AR(2)
  with coefficients 0.5 and 0.3, it rejected at 5% on 62%. On panels whose factors persist at 0.8
  and errors at 0, or the reverse, the gaps are not AR(1), and it rejected on 12% and 8%. A
  single AR(1) coefficient fitted to them filters most of their persistence.
- **Thirteen mutations of the change were each caught by a test:** six of the rollback (no burn-in
  in deployed blocks, the wrong bound, the wrong share in the centred increment, the logging
  check, the reward for its complement, the share ignored), four of the intervals and three of the
  check.

## Alternatives considered

- **A rollback e-process restarted at each read, or a CUSUM over the blocks.** It would catch a
  turn sooner, but the gate's rollback, with or without blocks, reads the contrast since the
  DEPLOY, and its guarantee is stated so; a change of what a ROLLBACK claims is a separate
  decision.
- **Running baseline blocks on a fixed schedule rather than at random.** A schedule is not a
  design: a block's draw must be independent of the past for the weighted contrast to have its
  mean given the past.
- **Shadow evidence in a deployed zone**, the baseline's propensity of the candidate's action. In
  blocks the action is the policy, and the baseline's propensity of the candidate's block is 0.
- **Split-conformal intervals on the innovations, scaled by `sqrt(v_k)`.** Exact at the first
  post period for any law of the innovations, and at every period for normal innovations of mean
  0; but the gaps carry a level, the innovations then have mean `(1 - rho) mu`, and the `k`-step
  error's mean `mu (1 - rho^k)` outgrows the scale. At 0.8 it covered 78.6% at the fifth post
  period, and at 0.05 and 0.1 it is unbounded with 5 blank periods.
- **A centred split-conformal interval.** It leaves the exact rank at every period and is the
  widest of the three.
- **Conformal intervals over ordered tuples of blank innovations.** With 5 blank periods and a
  5-step error the tuples are permutations of the same 5 values, whose weighted sums barely move
  at `rho` near 1; a valid rank over disjoint tuples needs `T_B >= k / alpha` blank periods.
- **A pooled Ljung–Box over the donors as if they were independent.** The donors' gaps share the
  factors, and it rejected 5.3%, 6.8% and 10.7% at lags 1 and 2 where the model holds; read period
  by period, 3.2%, 2.8% and 4.0% on the same 600 panels. Lag 1 alone has little power, since the
  coefficient is fitted to it; three lags rejected 5.3% to 6.2% where it holds, and saw the AR(2)
  no better.
- **A refusal when the check rejects.** Not done: it is a diagnostic beside an estimate whose
  error it cannot repair, as the gate's carryover check is.
