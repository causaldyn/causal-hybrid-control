"""The economic planner's derivation, read on the code that implements it.

``validation/economic_plan.mac`` condenses a period's value into a quadratic in the levers, solves
one zone, two coupled zones and the same zones under a guardrail that binds in closed form, names
the largest eigenvalues the planner refuses by, and evaluates the gap its certificate reads. The
tests in ``tests/test_economic.py`` hold :func:`chc.economic._condense`,
:func:`chc.economic.economic_plan` and :func:`chc.economic._gap` to those numbers, and the gap to
the optimum of random instances found without the planner.
"""

from __future__ import annotations

FORMAL_LINKS = {
    "chc.economic._condense": {
        "cites": ("economic_plan.mac",),
        "tests": ("test_economic.py::test_the_condensed_quadratic_is_the_value_on_the_response",),
    },
    "chc.economic._gap": {
        "cites": ("economic_plan.mac",),
        "tests": (
            "test_economic.py::test_the_gap_reads_step_6",
            "test_economic.py::test_random_concave_plans_match_the_enumerated_optimum",
        ),
    },
    "chc.economic.economic_plan": {
        "cites": ("economic_plan.mac",),
        "tests": (
            "test_economic.py::test_one_zone_prices_inside_the_box_as_maxima_does",
            "test_economic.py::test_two_coupled_zones_reach_maxima_s_stationary_point",
            "test_economic.py::test_a_binding_guardrail_reaches_maxima_s_lagrangian_optimum",
            "test_economic.py::test_maxima_s_non_concave_values_are_refused",
        ),
    },
}
