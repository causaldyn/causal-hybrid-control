# Case studies

Each one is a script in
[`scripts/`](https://github.com/causaldyn/causal-hybrid-control/tree/main/scripts), and each page
gives the one command that reproduces it and shows what that command printed when this site was
built. The BOPTEST heat pump is the exception: it runs in `causaldyn-bench` against a live
emulator, and its page quotes the committed results of that run.

| case study | the decision | command |
|---|---|---|
| [Pricing under confounding](pricing.md) | steer a KPI to target from logs whose action was aimed at the customers most likely to churn | `uv run python scripts/flagship_demo.py` |
| [Flatten the curve](epidemic.md) | the least intervention that holds an epidemic at hospital capacity | `uv run python scripts/epidemic_demo.py` |
| [A pendulum from a confounded log](pendulum.md) | raise a pendulum and hold it, from a log whose torque an operator used to cancel the wind | `uv run python scripts/pendulum_demo.py` |
| [Media budgets](media-budgets.md) | which channel to spend on, and when, from logs planned against demand | `uv run python scripts/mmm_demo.py` |
| [Marketplace dispatch](marketplace-dispatch.md) | which drivers to send where, and the surge prices that fall out of the same optimisation | `uv run python scripts/run_marketplace_demo.py` |
| [Driver supply, end to end](driver-supply.md) | an incentive between two zones, from confounded logs to a certified plan run on the true plant | `uv run python scripts/spine_demo.py` |
| [An incentive budget by zone and day-part](incentive-budget.md) | how to spend an incentive budget over four zones and four day-parts to hold one zone's open requests to a schedule, from a log whose levers chased demand | `uv run python scripts/zone_budget_demo.py` |
| [Confounded incentives, closed loop](confounded-incentives.md) | an incentive under hidden confounding, when churn costs more than wasted budget | `uv run python scripts/run_dynamic_confounding_demo.py` |
| [A heat pump from a weather-compensated log](boptest.md) | hold a house at a target above its comfort bound, on a live building emulator, from the log a weather-compensated controller left behind | `just boptest-prescribe-live` in `causaldyn-bench` |

Run them from a checkout after `uv sync`. All but one run at JAX's default precision; the incentive
budget enables `x64`, since a test holds its numbers to a closed form at double precision, and it
prints the certificate fields float32 moves. See [the dtype policy](../concepts/dtype-policy.md).
