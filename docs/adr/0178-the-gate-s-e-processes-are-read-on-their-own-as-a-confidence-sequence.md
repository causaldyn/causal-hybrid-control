# ADR 0178 — The gate's e-processes are read on their own as a confidence sequence

**Status:** accepted, 2026-12-09. Three experimental names in `chc.gate`; no verdict, log record,
public signature or number of the gate moves.

## Context

`DeploymentGate` holds betting e-processes, one mixture over twelve constant bets per zone and
side, and reads e-BH over its zones. It returns a verdict per zone and nothing else. An analyst who
looks every day gets a decision and no interval, and cannot ask the gate's evidence about a margin
the gate was not configured with.

The i.i.d. case is served elsewhere: the betting confidence sequences of Waudby-Smith and Ramdas
(2024) are implemented in `confseq` and `ville`. The blocked reading is the gate's own (ADR 0090):
an experiment on policies, each block's read mean weighted by the inverse of its logged draw
probability, design-based whatever the plant's memory.

## Decision

- **The arithmetic moves to a private module, `chc._eprocess`**, as the robust covariances live
  in `chc._robust_cov`. The constant bets, the evidence classes `_Evidence` and
  `_RestartEvidence`, the epoch weights and e-BH move there verbatim: every line removed from
  `gate.py` is in the new module. The module imports NumPy and nothing from `chc`. `gate.py`
  imports what it reads, so `from chc.gate import _BETS, _Evidence` and the gate's tests work as
  before.
- **Three public names, experimental, in `chc.gate`.** `betting_eprocess(stream, mean)` returns
  the gate's e-process against a mean after every observation or block. `confidence_sequence(
  stream)` returns, after each, the interval of means that neither one-sided e-process has
  rejected. `ebh(e_values, alpha)` is the e-BH the gate reads. They stay in `chc.gate`, not in a
  new module: they read a `BlockBatch`, they are the gate's evidence, and the gate's page renders
  them beside it.
- **The interval spends `alpha / 2` on each side.** The lower end is the largest grid mean at which
  the e-process betting on a mean above it has reached `2 / alpha`, then or before; the upper end
  the smallest at which the one betting below has. This is the hedged capital process of
  Waudby-Smith and Ramdas with `theta = 1/2`, read with the gate's bets. Each side is an
  e-process of its own composite one-sided null, so each end keeps its `alpha / 2` where only one
  side's null holds, and a lower end above `delta` is the DEPLOY e-process at `delta` past
  `2 / alpha`.
- **A grid, rounded outward.** The means are read on a grid with steps of at most `resolution`,
  `1e-3` by default. Each factor is monotone and convex in the mean
  (`validation/betting_confidence_sequence.mac`), so each side rejects every mean beyond a point,
  and the reported ends are the rejected grid means next to the set that is left. Only the grid
  means between the ends are updated, a chunk of observations at a time, each chunk about `2^20`
  floats.
- **Blocks read the gate's increments.** For a `BlockBatch` the mean is a contrast in `[-1, 1]`,
  and the two sides are the gate's DEPLOY e-process at `delta = m` and its harm e-process at
  `delta_harm = -m`. A test feeds the same blocks to a gate and checks that its evidence is what
  `betting_eprocess` returns.

## Consequences

- **Coverage.** Over 2000 null streams of 5000, the interval left the mean out on 0.0130 of
  i.i.d. Bernoulli(1/2) streams, 0.0125 of Bernoulli(1/10) and 0.0160 of uniform ones, and on
  0.0135, 0.0090 and 0.0140 of streams of blocks of AR(1) draws (contrast 0 at `rho = 1/2`,
  89/480 at `rho = 1/2` and at `1/4`), against `alpha` plus three standard errors, 0.0646. The
  set of means neither e-process rejected, which the interval holds, left it out on 0.0090 to
  0.0195. On 100 streams of each kind the interval missed exactly where the e-processes at the
  grid means beside the mean said it would.
- **Width.** At `n = 1000` on 200 i.i.d. Bernoulli streams read by all three, the mean width was
  0.78 times that of `ville` 0.1.0's and 0.78 times `confseq` 0.0.11's betting sequence at a mean
  of 1/2 (0.098 against 0.125 and 0.126), and 0.92 and 0.90 times at 1/10. Both are oracles only,
  run once outside the project; neither is a dependency.
- **Decisions under daily looks.** On Track P's Gymnasium plants in `causaldyn-bench`, four zones,
  read every 24 blocks for 30 days over 200 paths, a deploy where the lower end passed 0 and a
  rollback where the upper end did: with the two policies alike, 7 wrong decisions in 800 zone
  paths, against a daily 95% Wald interval's 253; a better candidate deployed on every path by a
  median of day 2, a worse one rolled back on every path by a median of days 4 to 8, and one 0.24 to 0.33
  worse rolled back on 0.99 to 1.00 of paths by days 9 to 11, where the Wald interval also
  deployed it on up to 0.005. The concepts page holds the tables.
- The gate's tests pass unchanged: no verdict moves.
- `__all__` lists 895 names, three more, and the index of experimental entries 125.
- "Confidence sequences" among the concepts states what is covered and what is not: unbounded
  metrics, ratio metrics, delayed outcomes, a contrast that moves, spillover and fitted
  propensities.

## Alternatives

- **The predictable plug-in bets of Waudby-Smith and Ramdas, as `confseq` and `ville` use.**
  Rejected: the interval would no longer be the gate's evidence, and a lower end past `delta`
  would not be the gate's DEPLOY e-process past `2 / alpha`. On i.i.d. Bernoulli data it was not
  narrower either (above).
- **One two-sided e-process, the mean of the two sides, against `1 / alpha`.** Its sublevel set is
  an interval too, and slightly narrower. Rejected: under a one-sided composite null only one side
  is a supermartingale, so the ends lose their one-sided guarantees and their reading as the
  gate's DEPLOY and harm evidence.
- **Exact ends by root finding.** Each end is the root of a monotone function of the mean at each
  time, but the running intersection needs the largest root reached so far, one search per
  observation. The grid reads every observation in one pass and reports ends at most one step
  wide of the exact set.
- **A new module, `chc.eprocess`.** Rejected: a module takes a tier, and these functions read the
  gate's `BlockBatch` and are the gate's evidence.
