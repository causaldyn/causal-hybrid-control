"""The dither check's closed forms and the dither covariance's, tied to the tests that read them.

``validation/dither_hausman.mac`` derives the adjusted channel's bias under an omitted fresh
confounder, the contrast's null variance and its noncentrality, and the void case;
``validation/dither_persistence.mac`` the lean a drift on the states alone reads of a covariate
that persists, which the instrumented fit's drift holds;
``validation/dither_covariance.mac`` derives the matrix geometric mean, its value, the binding
case at forty digits and the white dither's search bound; ``validation/dither_unmoved.mac`` its
least cost on a prior with no information along the directions a log never moved, the Schur
complement's limit and two optima at forty digits; ``validation/dynamic_probe_design.mac`` the
dynamic probe's regret, the split of its information and its optimum at forty digits. The tests
that read them on the float code live beside the code they test.
"""

from __future__ import annotations

FORMAL_LINKS = {
    "chc.decision.DitherCheck": {
        "cites": (
            "confounded_log_equivalence.mac",
            "dither_check_size.py",
            "dither_hausman.mac",
            "dither_persistence.mac",
        ),
        "tests": (
            "test_dither_check.py::test_a_planted_confounder_is_rejected",
            "test_dither_check.py::test_a_logger_of_the_state_and_its_draw_alone_is_void",
            "test_dither_check.py::"
            "test_a_persistent_covariate_the_graph_holds_leaves_both_fits_one_drift",
            "misspecification/test_misspec_dither.py::test_size_on_a_graph_that_is_right",
            "misspecification/test_misspec_dither.py::test_power_on_a_confounder_the_graph_omits",
            "misspecification/test_misspec_dither_persistence.py::"
            "test_size_on_a_graph_that_holds_a_persistent_covariate",
        ),
    },
    "chc.experiment.dither_covariance": {
        "cites": ("dither_covariance.mac",),
        "tests": (
            "test_dither_covariance.py::test_the_two_lever_example",
            "test_dither_covariance.py::test_a_prior_below_the_optimum_is_subtracted",
            "test_dither_covariance.py::test_a_binding_prior_matches_the_forty_digit_solution",
            "test_dither_covariance.py::test_the_diagonal_case_is_water_filling",
        ),
    },
    "chc.experiment.unmoved_dither": {
        "cites": ("dither_unmoved.mac",),
        "tests": (
            "test_unmoved_dither.py::test_two_levers_that_cost_alike_take_the_rational_optimum",
            "test_unmoved_dither.py::test_a_rank_one_optimum_matches_the_forty_digit_solution",
            "test_unmoved_dither.py::test_a_singular_prior_the_closed_form_clears",
            "test_unmoved_dither.py::"
            "test_a_prior_grown_along_its_range_tends_to_the_schur_closed_form",
            "test_unmoved_dither.py::"
            "test_the_design_is_dither_covariance_s_at_its_weight_and_precision",
            "test_unmoved_dither.py::"
            "test_a_designed_dither_identifies_the_channel_at_the_predicted_error",
        ),
    },
    "chc.experiment.probe_design": {
        "cites": ("dynamic_probe_design.mac",),
        "tests": (
            "test_probe_design.py::test_the_scalar_plant_reads_maxima_s_phi",
            "test_probe_design.py::test_one_state_two_levers_reach_maxima_s_optimum",
            "test_probe_design.py::test_a_weight_on_the_channel_alone_is_dither_covariance",
            "test_probe_design.py::test_the_split_reads_what_the_whole_inverse_does",
        ),
    },
    "chc.experiment._white_dither": {
        "cites": ("dither_covariance.mac",),
        "via": "dither_covariance",
        "tests": (
            "test_dither_covariance.py::"
            "test_a_prior_with_a_zero_eigenvalue_gives_the_white_dither_without_a_warning",
            "test_dither_covariance.py::test_one_lever_s_white_dither_is_the_search_s_lower_bound",
        ),
    },
}
