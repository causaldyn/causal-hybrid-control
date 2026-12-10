# Confidence sequences from the gate's e-processes

The [deployment gate](../api/gate.md) returns a verdict per zone and no interval. Three functions
of `chc.gate`, all *experimental*, read the same evidence on its own:

- `betting_eprocess(stream, mean)` returns the gate's betting e-process against a mean after every
  observation or block;
- `confidence_sequence(stream)` returns, after every observation or block, the interval of means
  that no e-process has rejected;
- `ebh(e_values)` is the e-BH procedure the gate reads over its zones.

An analyst who looks every day gets an interval at every look, and may act on it at any look.

## What the interval is

For observations `x_t` in `[0, 1]` and a mean `m`, the bet on a mean above `m` reads the increment
`Y_t = (x_t - m) / m`, and the bet on a mean below it `Y_t = (m - x_t) / (1 - m)`. Each increment
is at least -1. The e-process is the gate's: the mixture, with equal weights, over the twelve
constant bets `lam_k = 0.9 * 2^-k` of the wealth `prod_t (1 + lam_k Y_t)`. While every
observation's mean given the past is `m`, both e-processes are test martingales. By Ville's
inequality, each one ever reaches `2 / alpha` with probability at most `alpha / 2`.

`confidence_sequence` reads the means on a grid, with steps of at most `resolution` (`1e-3` by
default):

- `lower` is the largest grid mean at which the bet on a mean above it has reached `2 / alpha`,
  at that observation or before;
- `upper` is the smallest grid mean at which the bet on a mean below it has.

Each factor of the first e-process falls as `m` rises, and each factor of the second rises, so
each side rejects every mean beyond a point. The interval `[lower, upper]` therefore holds every
mean that neither side has rejected, rounded outward to the grid. It leaves the true mean out at
some time with probability at most `alpha`, at any number of looks. A mean once rejected stays
rejected, so the ends move only inward. A `lower` above `upper` says that no mean is left: the
mean moved, or the one-in-`1 / alpha` event happened.

This is the betting confidence sequence of Waudby-Smith and Ramdas (2024, JRSSB 86(1), 1-27),
read with the gate's fixed mixture of bets instead of a predictable plug-in bet.
`validation/betting_confidence_sequence.mac` checks, in exact rationals, the recursion, each
factor's mean under the null, Ville's inequality on every path of short streams, the monotonicity
in `m`, the lower end on a stream of ones, and e-BH.

## In blocks: design-based

A [`BlockBatch`](../api/gate.md) holds the blocks of an experiment on policies. Each block drew
the candidate with a probability `rho` in `(0, 1)` and logged the chance of its draw. Then `mean`
is a contrast `m` in `[-1, 1]`, and both functions read the gate's own block increments: `R`, the
block's mean reward after its first `burn_in` periods, weighted by `D = 1 / rho` where the block
ran the candidate and `D = -1 / (1 - rho)` where it ran the baseline.

- The bet on a contrast above `m` reads `Y = (D R - m) / (1 / (1 - rho) + m)`. This is the gate's
  DEPLOY e-process at the margin `delta = m`.
- The bet on a contrast below `m` reads `Y = (D (1 - R) + m) / (1 / (1 - rho) - m)`. This is the
  gate's harm e-process at `delta_harm = -m`.

Given everything before a block, `D R` has mean the block's read mean under the candidate less
that under the baseline. The argument uses no randomness but the design's draw. The interval is
therefore design-based: it holds whatever the dependence between the rewards, a plant's state
included. It covers the contrast as long as every block's contrast, given the blocks before, is
the same. That holds where the burn-in covers the plant's carryover (see the gate's page).

## Reading it as a decision

At a daily look, with a margin `delta`:

- **deploy** where `lower > delta`: the candidate beats the baseline by more than `delta`;
- **roll back**, or keep the baseline, where `upper < -delta_harm`;
- **hold** otherwise, and keep the experiment running.

Each side of the interval spends `alpha / 2`. A gate of one zone spends all of `alpha` on its
DEPLOY, so it deploys on less evidence than the interval needs to pass `delta`.

Across zones, `ebh` over each zone's `betting_eprocess` at `delta` keeps the expected share of
wrong deploys among those made at most `alpha`, whatever the dependence between the zones. Freeze
a zone's e-value at its deploy, as the gate does, and the deployed set stays self-consistent at
every look.

## What is covered

- **Observations with a known bound.** Rescale a known range `[a, b]` to `[0, 1]` before reading.
- **Any dependence over time.** The null is that every observation's mean, given the past, is `m`.
  Neither independence nor a stationary law is needed. Each side also holds on its own composite
  null: where every mean given the past is at most `m`, `lower` passes `m` with probability at
  most `alpha / 2`, and `upper` likewise where every mean is at least `m`.
- **Blocks with a logged design.** The block's draw probability is logged at the draw, and the
  burn-in covers the carryover.

## What is not covered

- **Unbounded metrics.** Revenue, a basket's value or a latency with no cap give no bound to
  scale the increment by. Clipping at a cap changes the mean that is covered.
- **Ratio metrics.** A click-through rate as clicks over impressions, or revenue per session, is a
  ratio of two means. The interval covers one mean, not a ratio, and a delta-method reading of a
  ratio is not time-uniform.
- **Delayed outcomes.** Each increment must be read once its outcome is known, before the next
  look acts on it. A conversion that arrives days after its exposure is not covered.
- **A contrast that moves.** The interval covers one mean. Where the mean drifts, it covers
  neither the old nor the new value, and an empty interval may be the only sign.
- **Spillover and fitted propensities.** A block's reward must not depend on another zone's
  draw. A draw probability fitted to the logs afterwards is not the design's, and the
  design-based argument does not hold.

## Measured

All at `alpha = 0.05`, measured once on 2026-12-09.

**Coverage.** Over 2000 streams of 5000 observations or blocks each, the share of streams on
which `[lower, upper]` ever left the true mean out, against the bound `alpha` plus three standard
errors, 0.0646 (standard errors 0.002 to 0.003):

| Stream | Left out | The exact set left it out |
|---|---|---|
| i.i.d. Bernoulli(1/2) | 0.0130 | 0.0140 |
| i.i.d. Bernoulli(1/10) | 0.0125 | 0.0165 |
| i.i.d. uniform on `[0, 1]` | 0.0160 | 0.0195 |
| blocks of AR(1) draws, contrast 0, `rho = 1/2` | 0.0135 | 0.0155 |
| blocks of AR(1) draws, contrast 89/480, `rho = 1/2` | 0.0090 | 0.0090 |
| blocks of AR(1) draws, contrast 89/480, `rho = 1/4` | 0.0140 | 0.0140 |

The blocks are five periods of the state `s' = s / 2 + v / 2`, `v = (1 - tau) w + tau u`, `w`
uniform on `[0, 1]` and `u` 1 in a candidate block; the reward is the state, which runs on across
blocks, and the first two periods are burned. Read so, the contrast is `89 tau / 96` in every
block. The exact set is the set of means neither e-process has rejected, which the reported
interval holds; `tests/test_gate_eprocess.py` repeats three rows.

**Width.** At `n = 1000`, over 200 i.i.d. Bernoulli streams, each read by all three, the mean
width against the betting sequences of `ville` 0.1.0 (a grid of 10 000) and `confseq` 0.0.11
(`hedged_cs`, a grid of 1000), which are not dependencies of `chc`:

| Mean | `confidence_sequence` | `ville` | `confseq` | Ratio, against the narrower |
|---|---|---|---|---|
| 1/2 | 0.098 | 0.125 | 0.126 | 0.78 |
| 1/10 | 0.061 | 0.066 | 0.067 | 0.92 |

Both references bet a predictable plug-in amount that shrinks like `1 / sqrt(t log t)`; the
gate's mixture of constant bets puts its weight on the bet the data favour. On single streams the
ratio ran from 0.48 to 1.34.

**Decisions under daily looks.** On the Gymnasium plants of Track P in `causaldyn-bench`,
`Pendulum-v1` about its hanging equilibrium and `MountainCarContinuous-v0` about its valley floor,
each on the modelled channel and on one moved to 1.25 times it: four zones, each stepped through
its own `step` with process noise. Two policies, Track P's LQR plan with its offset at 0.1 or at
0.8 of the actuator bound and its dither; the reward `exp(-c)`, `c` the plan's quadratic stage
cost. Blocks of twice the burn-in, which is where the plan's closed loop has kept 1% of a start
(20 steps on the pendulum, 31 on the car); 24 blocks a day, 30 days, 200 paths, a decision final
once made. Against it, a 95% Wald interval of the same increments, read at the same looks:

| Scenario | True contrast | Interval: decided right, median day | Wald, read daily |
|---|---|---|---|
| alike (A/A) | 0 | held on 0.985 to 1.000 of paths per zone | held on 0.665 to 0.695 |
| candidate better | +0.38 to +0.54 | deployed on all, day 2 | deployed on all, day 1 |
| candidate worse | -0.54 to -0.38 | rolled back on all, days 4 to 8 | rolled back on all, day 1 |
| offset 0.2 against 0.1 | -0.33 to -0.24 | rolled back on 0.99 to 1.00, days 9 to 11 | rolled back on 0.995 to 1.000, deployed on up to 0.005, days 1 to 2 |

With the two policies alike, the interval decided wrongly on 7 of 800 zone paths, and on 7 of 200
paths in at least one of the four zones; the Wald interval, on 77% of paths. Read at every look,
the interval held the design's contrast on 0.965 to 1.000 of paths per zone. e-BH over the four
zones' e-values at 0, frozen at a deploy, deployed in every zone where the candidate was better
and in none where it was worse; with the policies alike, on 2 of 200 paths.
