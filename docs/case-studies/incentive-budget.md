# An incentive budget by zone and day-part

Four zones on a ring, each with idle drivers, open requests and an incentive stock, and two levers
per zone: an incentive and a price. An operator logged 48 periods a day while raising both levers in
a zone whenever its demand shock rose, which raises demand and takes drivers off the road at once.
The decision: hold every price at the list price, and spend the incentive money the log shows the
operator spending on zone 0 — the same amount in each of four day-parts of six steps, over all four
zones' incentives — so that zone 0's open requests come down a schedule, 15 % over the day, without
either neighbour's idle supply falling below the level it keeps with no lever moved.

**Every number here is by construction.** CHC wrote this plant
([ADR 0017](https://github.com/causaldyn/causal-hybrid-control/blob/main/docs/adr/0017-the-marketplace-plant.md)),
and wrote it to put the confounding in the levers' effects, so whatever the adjusted arm wins over
the unadjusted one is the mechanism the plant was built to show. No claim about a market follows
from it, and none about a method: fitting a response model and then optimising against it, and
paying zone bonuses priced by a budget's shadow price, are both published (arXiv 2407.19078,
arXiv 2611.32001). What the page shows is the library's pieces composing on one decision, every
schedule run on the true plant, the losses printed beside the wins.

## The decision in `prescribe`'s words

No keyword was added for it:

```python
prescribe(
    panel,
    levers=[Lever("incentive_<i>", 0.0, 1.0, unit_cost=0.05) for each zone]
    + [Lever("price_<i>", 0.0, 0.0) for each zone],           # the list price, a box of one point
    target=Target("queue_0", value=schedule),                  # 24 steps, four day-parts
    constraints=[Constraint("supply_1", lo=6.0), Constraint("supply_3", lo=4.0)]
    + [Constraint(state, lo=-inf) for every other state],
    budgets=(PeriodBudget(weights=[1, 1, 1, 1, 0, 0, 0, 0], amount=amount, period=6),),
    adjustment=system.graph(),
    known=system.stock_dynamics(),
    integrator="euler",                                        # the default; see below
    horizon=24,
    tolerance=sqrt(8),
    x0=start,
)
```

Four seams showed, and each is a limit of this statement rather than a keyword:

- **One amount for every day-part.** A `PeriodBudget` holds one `amount` in each `period` steps from
  the plan's first, and `prescribe` refuses a budget whose periods start elsewhere, so a day-part
  with a budget of its own is not expressible. This case spends the same in each.
- **The floors are audited, not held.** `hold_constraints=True` would hold them in the solve, but
  `Prescription.budget_prices()` refuses a held plan. The certificate's barrier audit prices the
  floors, and the run on the true plant counts the logs where a neighbour falls below its floor.
- **A state with no bound enters as one with an infinite bound.** A column reaches the fit only as
  the target or a constraint, and the fit needs the whole state; `Constraint(state, lo=-inf)` names
  it and bounds nothing.
- **The fit steps by Euler's map, not RK4's.** The plant's sampler steps the log by RK4, and
  `integrator="rk4"` fits the field whose RK4 step reproduces it. That fit did not run here: its
  Newton matrix carries one forward-mode tangent per coefficient, 1404 at four zones, and it
  outgrew the 4 GB this case runs in on a log of 16 days. `prescribe` has no keyword that shrinks
  the channel's basis, as `fit_causal_residual(channel_degree=0)` does on the expert path, and it
  fits before it checks identification, so the blind arm pays the fit as well. Under linear
  matching the log's one-step map is affine, so an Euler step of an affine field can be it; under
  harmonic matching neither map's class holds it.

```bash
uv run python scripts/zone_budget_demo.py
```

What it printed when this site was built:

```text
--8<-- "docs/output/zone_budget_demo.txt"
```

The arms read the same 20 logs under each matching law, and every schedule is run on the true plant
at the expected shock, zero, since the plan is made for an average day:

- `adjusted` — the graph derives the adjustment set, every zone's shock;
- `unadjusted` — an empty adjustment set asserted, which is what fitting the log as it stands
  amounts to;
- `blind` — the same graph with the shocks declared latent: nothing identifies the channel, and
  `prescribe` returns no schedule;
- `even split` — the same budget spent evenly over the zones and the steps;
- `logged` — each lever held at its mean over the log, prices included: the status quo, at its own
  spend, which is not the budget;
- `oracle` — `causal_plan` on the true plant, with the same cost, box and budget rows.

## Which arm lost where

The numbers below are from the run this page was written from; the tables above are this build's.

**The certificate trusted no step, on any log, under either law.** The adjusted arm's tube holds
one step within `sqrt(8)`; the barrier clears none, and `Gamma*` reads `no_level` on all 40 logs: at
some step no admissible action keeps a floor even against the channel's sampling error alone. The
plant bore it out. The adjusted schedule took a neighbour below its floor on 19 of the 20 harmonic
logs and on all 20 linear ones, and its planned cost was below what it paid by 3.6 to 4.2 on
average. No step certified, and that is the result; neither the plant nor the decision was tuned
to make one certify.

**The unadjusted arm's own fit read the other way.** Its barrier clears all 24 steps, at a median
`Gamma*` of 5.3 under harmonic matching and 4.4 under linear, and the plan took a neighbour below
its floor on every log. Its empty adjustment set is asserted, so it is fitted as the observational
regression, with no errors and no tube, and the certificate trusts none of its steps. Read on that
fit, the barrier alone would have vouched for it: a confounded fit audits its floors against
itself.

- **Against the unadjusted arm, the adjusted one lost under harmonic matching and won under linear
  matching, by little either way.** Under harmonic matching it cost more on 13 of 20 logs, 1.7 more
  on average, with an interval clear of zero. Under linear matching it cost less on 14 of 20, 1.1
  less on average, with an interval that holds zero. The unadjusted fit's planned cost was the
  further from what it paid, by 10 to 12, and where its fit saw no use for the money it left up to
  nine tenths of a day-part's budget unspent, so its spend is not matched in every day-part.
- **Against the even split of the same money, the adjusted arm won under linear matching**, 7.5
  less on average and less on 17 of 20 logs, **and drew under harmonic matching**: 1.3 less on
  average, an interval that holds zero, less on 12 of 20. The even split kept both floors on every
  log; the planned arms, held to neither, crossed one on every log but one of the adjusted arm's.
- **The oracle cost less on every log**, by 3.0 to 3.4 on average: what knowing the plant is worth
  here. It spends the whole budget on zone 0; the adjusted arm moves a quarter to a half of it to
  other zones, for effects on zone 0 its fit reads and the true plant does not give.
- **The logged operator cost far less, and is not comparable.** It spends about four times the
  budget and raises prices, which turns away about 30 riders over the plan's 24 steps; the cost
  does not price them.
- **Budget prices.** Under linear matching the adjusted arm prices each day-part within 8 % of
  the oracle; under harmonic matching at about twice the oracle's price. The unadjusted arm's
  prices are a quarter to a half of the oracle's under both laws.
- **Float32.** In the last table float32 keeps the adjusted arm's trust, none, and moves 14 of its
  43 certificate fields. The one that changes what a reader is told is the noise-persistence
  test's: in the run this page was written from, its p-value read 7e-5 at float32 against 0.79 at
  float64, so float32 alone warned that the tube's noise may not be the plant's.

## Scope, and it bounds what the numbers mean

- Under linear matching the plant is affine, and the oracle's plan is the optimum of a strictly
  convex quadratic program. `tests/test_zone_budget_demo.py` derives that optimum from its KKT
  conditions and holds the oracle to it within the bound its own descent guarantees, computed on
  the machine that runs the test. Under harmonic matching there is no closed form: the oracle is a
  local optimum on the true plant.
- The cost prices zone 0's open requests and the incentives. It does not price the riders a price
  rise turns away, which is how the logged operator's surcharge lowers the queue; its row counts
  them.
- The plan is open loop over one day and made for the expected shock. Deployed, it would be
  re-planned from each measured state (`chc.RecedingHorizon`).
- The certificate reads the tube against `tolerance=sqrt(8)`: one driver or one request of error in
  each zone's supply and queue, root mean square, fixed before any run. The Euler fit gives the
  barrier an absolute radius, a sensitivity model's bound on the channel's error, so `Gamma*` is the
  level of confounding past which some step's floor no admissible action keeps; `no_level` says
  that one is lost even at `gamma = 1`, against the channel's sampling error alone.

## Record and replay, and precision

The record is `Prescription.to_json()`, and `Prescription.from_json(record, panel, model=known)`
makes the decision again on the same panel and checks that it gives the record back, every number to
the bit; the script prints that it did. The arms run in float64, unlike the other case studies,
since the test holds their numbers to a closed form. The last table runs the adjusted arm of one log
at float32 on the same panel and prints every field of its certificate that differs from float64's.

Code:
[`scripts/zone_budget_demo.py`](https://github.com/causaldyn/causal-hybrid-control/blob/main/scripts/zone_budget_demo.py),
through [`prescribe`](../api/decision.md) and the plant in [`chc.zones`](../api/zones.md).
