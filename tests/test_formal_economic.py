"""The economic planner's derivation, read on the code that implements it.

``validation/economic_plan.mac`` condenses a period's value into a quadratic in the levers, solves
one zone, two coupled zones and the same zones under a guardrail that binds in closed form, names
the largest eigenvalues the planner refuses by, and evaluates the gap its certificate reads. The
tests in ``tests/test_economic.py`` hold :func:`chc.economic._condense`,
:func:`chc.economic.economic_plan` and :func:`chc.economic._gap` to those numbers, and the gap to
the optimum of random instances found without the planner.

``validation/effect_box_vertex.mac`` derives two Michaelis-Menten channels' best return in closed
form and its convexity in the coefficients; ``tests/test_effect_box.py`` holds
:func:`chc.research.effect_box.box_readings` to that best and to no point inside a box regretting
more than its worst corner.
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
    "chc.research.effect_box": {
        "cites": ("effect_box_vertex.mac",),
        "tests": (
            "test_effect_box.py::test_the_library_best_at_a_corner_is_maxima_s_closed_form",
            "test_effect_box.py::test_no_point_inside_the_box_regrets_more_than_the_worst_corner",
        ),
    },
}
