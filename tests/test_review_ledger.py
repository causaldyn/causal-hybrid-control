"""Every defect the October 2026 reviews named is tied to the tests that hold its fix.

Three reviews named defects by ID: of 0.12.1 (5 October), of 0.18.0 (17 October) and of 0.19.0
(20 October). ``N`` and ``K`` are identification, ``P`` and ``Q`` planning and certificates, ``M``,
``R`` and ``DLM`` the media mix, response curves and the DLM; a research module's remark goes by
the module's name, and the twelve historical defects of the 5 October review by their own. The
repository's records name no review ID: the changelog states each defect by its counterexample,
and the tests carry it in their docstrings. ``REVIEW_LEDGER`` maps each ID to its symptom, its
status, the tests that hold it, and where the change is recorded: a changelog entry, named by its
release and a phrase of its text, or an ADR.

A status is ``fixed`` (the behaviour changed, and a test holds the change), ``refused`` (the case
now raises rather than being read), ``rescoped`` (the remark is answered by a narrower claim, not
by the behaviour it asked for) or ``by-design`` (the review found the behaviour right, or it is a
stated premise). Each status but ``fixed`` carries a ``note`` of one sentence that says why.

Where the review's own text is on no disk, the row says ``text not available`` rather than guess
it. Two IDs have no text at all, ``NOT_ON_DISK``, and no row.

This file fails when an ID is listed twice, a listed test does not exist or would not be
collected, a ``fixed`` row names no test, a status is unknown or lacks its note, or a record is
not found where the row says.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEXT_NOT_AVAILABLE = "text not available"
STATUSES = ("fixed", "refused", "rescoped", "by-design")

NOT_ON_DISK = {
    "Q10": "in neither the registry nor the 0.19.0 review's tables; only a rerun's output is kept",
    "Q14": "in neither the registry nor the 0.19.0 review's tables; only a rerun's output is kept",
}

REVIEW_LEDGER: dict[str, dict[str, Any]] = {
    # identification, review of 0.18.0
    "N1": {
        "symptom": "Text periods sorted as text: '10' before '2'",
        "status": "fixed",
        "tests": ("tests/test_panel.py::test_undeclared_text_periods_are_refused",),
        "record": ("CHANGELOG 0.20.0: Undeclared text periods are refused", "ADR 0128"),
    },
    "N2": {
        "symptom": "One stray period set the panel's grid: 950 transitions became 2",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_a_stray_period_off_the_log_s_step_is_refused_rather_than_read_as_its_grid",
            "tests/test_decision.py::test_a_period_off_every_grid_is_refused_rather_than_ranked",
        ),
        "record": (
            "CHANGELOG 0.19.0: one stray period that sets an inferred grid is refused",
            "CHANGELOG 0.20.0: undeclared numbered periods off every uniform grid are refused",
        ),
    },
    "N3": {
        "symptom": "Time-zone-aware dates held as objects were not read as dates",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_aware_dates_held_as_objects_are_read_on_their_own_wall_clock",
            "tests/test_decision.py::test_hourly_stamps_across_a_summer_time_change_are_read_on_their_instants",
            "tests/test_panel.py::test_a_pandas_column_of_aware_timestamps_is_held",
        ),
        "record": (
            "CHANGELOG 0.19.0: time-zone-aware dates held as objects are read as dates",
            "CHANGELOG 0.20.0: Time-zone-aware stamps at more than one time of day",
        ),
    },
    "N4": {
        "symptom": "The adjustment set was built for the target state only",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_a_constrained_state_whose_channel_is_confounded_leaves_the_effect_unidentified",
        ),
        "record": (
            "CHANGELOG 0.19.0: the adjustment set for the levers' effect on every modelled state",
        ),
    },
    "N5": {
        "symptom": "The RK4 fit's standard error ignored the drift's error",
        "status": "rescoped",
        "tests": (
            "tests/test_dynamics_id.py::test_the_rk4_channel_error_covers_the_spread_a_covariate_s_push_left",
            "tests/test_dynamics_id.py::test_the_rk4_channel_error_carries_the_rk4_gain_the_spread_carries",
        ),
        "record": (
            "CHANGELOG 0.19.0: holds each non-driver covariate's push in the drift over the step",
        ),
        "note": "The tests hold the fix on another plant than the registry's (14.6x and 10 % "
        "before it, not a ratio of 0.03 and coverage of 3 % to 92 %), so those numbers have no "
        "test.",
    },
    "N6": {
        "symptom": "The tube read the wrong norm of the field's error, sqrt(n m) too small",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_the_tube_s_rate_error_is_the_euclidean_size_of_the_field_s_error_over_the_states",
        ),
        "record": (
            "CHANGELOG 0.19.0: The tube's field error is the scale of the Euclidean norm",
            "ADR 0100",
        ),
    },
    "N7": {
        "symptom": "Known physics was evaluated at t = 0",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_a_known_that_reads_the_time_refuses_no_times",
            "tests/test_decision.py::test_a_declared_calendar_reads_known_physics_from_the_panel_s_first_period",
        ),
        "record": (
            "CHANGELOG 0.19.0: `times=` reads the known physics at each transition's start",
            "CHANGELOG 1.2.0: refuses `times=None` where `known` reads the time",
            "CHANGELOG 0.20.0: read `known` physics on steps counted from 1970",
        ),
    },
    "N8": {
        "symptom": "The Newton stop was relative only, so an exact log did not converge",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_the_rk4_fit_converges_where_the_known_physics_leaves_the_residual_nothing",
        ),
        "record": ("CHANGELOG 0.19.0: the rk4 Newton stop is relative to the parameters' units",),
    },
    "K1": {
        "symptom": "An empty adjustment set was read as no identification",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_an_unconfounded_empty_set_is_fitted_as_identified",
        ),
        "record": ("CHANGELOG 0.19.0: `fit_causal_residual(unconfounded=)` and `times=`.",),
    },
    "K2": {
        "symptom": "Nuisance models of a fixed degree",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_a_spline_sieve_covers_a_channel_whose_nuisances_the_polynomial_misses",
            "tests/test_dynamics_id.py::test_the_nuisance_shift_reads_a_sieve_that_misses_in_its_errors",
        ),
        "record": (
            "CHANGELOG 0.19.0: `fit_causal_residual(nuisance_knots=)` and `nuisance_shift`",
            "CHANGELOG 0.20.0: `nuisance_knots` cross-fits three sieves",
            "CHANGELOG 0.20.0: `fit_causal_residual` and `prescribe` read spline nuisances",
        ),
    },
    "K3": {
        "symptom": "`IV2SLS` ignored its covariates and gave no standard error",
        "status": "fixed",
        "tests": (
            "tests/test_estimators.py::test_iv_conditions_both_stages_on_the_covariates_it_is_given",
            "tests/test_estimators.py::test_iv_reports_the_2sls_hc3_error",
            "tests/test_estimators.py::test_iv_error_covers_the_effect",
        ),
        "record": (
            "CHANGELOG 0.19.0: `IV2SLS` conditions both stages on its covariates",
            "CHANGELOG 0.19.0: `IV2SLS.estimate`'s default `covariates` is",
        ),
    },
    "K4": {
        "symptom": "Blaming latent confounders recursed over every ordering",
        "status": "fixed",
        "tests": (
            "tests/test_graph.py::test_blaming_latents_checks_each_one_once_not_every_ordering",
        ),
        "record": (
            "CHANGELOG 0.19.0: blaming latents in `adjustment_set` costs one check per latent",
        ),
    },
    "K5": {
        "symptom": "A transition's state components were treated as independent",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_without_clusters_a_transition_s_states_are_summed_before_squaring",
        ),
        "record": ("CHANGELOG 0.19.0: a transition's states are summed before squaring",),
    },
    "K6": {
        "symptom": "`BackdoorOLS` reported a homoskedastic standard error",
        "status": "fixed",
        "tests": (
            "tests/test_estimators.py::test_backdoor_ols_reports_the_hc3_error",
            "tests/test_estimators.py::test_backdoor_ols_error_covers_under_heteroskedastic_noise",
            "tests/test_estimators.py::test_backdoor_ols_error_covers_where_a_few_rows_carry_high_leverage",
        ),
        "record": ("CHANGELOG 0.19.0: `BackdoorOLS` and `IV2SLS` report HC3 errors", "ADR 0106"),
    },
    # planning and certificates, review of 0.18.0
    "P1": {
        "symptom": "The sensitivity radius was a share of the estimate it guarded",
        "status": "fixed",
        "tests": (
            "tests/test_prescribe_radius.py::test_the_barrier_reads_the_fit_s_absolute_radius_at_each_step_by_default",
        ),
        "record": (
            "CHANGELOG 0.19.0: `ChannelSensitivity`, an absolute radius for the barrier audit",
            "CHANGELOG 0.20.0: `prescribe` reads its fit's own absolute radius on the channel",
            "ADR 0125",
        ),
    },
    "P2": {
        "symptom": "The barrier audit read the continuous condition at points only",
        "status": "fixed",
        "tests": ("tests/test_plan.py::test_a_step_whose_path_leaves_the_set_is_not_certified",),
        "record": (
            "CHANGELOG 0.19.0: The barrier audit certifies a step only where the path is in",
            "ADR 0101",
        ),
    },
    "P3": {
        "symptom": "The uncertainty radius was frozen at the initial state",
        "status": "fixed",
        "tests": (
            "tests/test_prescribe_radius.py::test_the_barrier_reads_the_fit_s_absolute_radius_at_each_step_by_default",
            "tests/test_studentised_tube.py::test_the_field_s_error_far_from_the_log_is_read_at_its_own_standard_error",
        ),
        "record": (
            "CHANGELOG 0.19.0: `prescribe`'s tube reads the field's error where the plan goes",
            "ADR 0104",
            "ADR 0125",
        ),
        "note": "Fixed under `prescribe`; `certify_safety` keeps its relative margin read at the "
        "initial state by design, as `docs/concepts/certificates.md` states.",
    },
    "P4": {
        "symptom": "Asymmetric constraints: a box [0, 5] where only a negative action helps",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_gamma_star_reads_the_box_not_the_largest_action_either_way",
        ),
        "record": ("CHANGELOG 0.19.0: `gamma_star` is read on the levers' box",),
    },
    "P5": {
        "symptom": "The rollout tube's noise model was too narrow for persistent noise",
        "status": "fixed",
        "tests": (
            "tests/test_var_noise_tube.py::test_the_radius_holds_a_var1_noise_at_each_step",
            "tests/test_noise_read_tube.py::test_the_tube_holds_its_level_over_logs_when_it_carries_its_read",
        ),
        "record": (
            "CHANGELOG 0.19.0: `DecisionCertificate.tube_autoregression`",
            "CHANGELOG 0.19.0: tube carries the error of the noise it reads off the log",
            "ADR 0105",
        ),
    },
    "P6": {
        "symptom": f"{TEXT_NOT_AVAILABLE}: the 0.19.0 review reads only 'ratio 1.05 (was 2.09)'",
        "status": "fixed",
        "tests": (),
        "record": (),
        "note": "The 0.18.0 review that names the symptom is on no disk, so no test can be tied to "
        "it.",
    },
    "P7": {
        "symptom": "The range of the logged actions was not checked",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_a_plan_that_acts_outside_the_lever_s_logged_range_says_so",
        ),
        "record": (
            "CHANGELOG 0.19.0: A `lever_range` warning",
            "CHANGELOG 0.20.0: ends the certified horizon at the first step that sets a lever",
        ),
    },
    "P8": {
        "symptom": "The upper bound lacked the step's second-order term",
        "status": "fixed",
        "tests": (
            "tests/test_confounding_penalty.py::test_an_adversary_cannot_beat_the_certified_bound_but_beats_the_first_order_one",
        ),
        "record": ("CHANGELOG 0.19.0: `ConfoundingRobustPenalty` add the step's curvature term",),
    },
    "P9": {
        "symptom": "MPC dropped the solver's status",
        "status": "fixed",
        "tests": (
            "tests/test_mpc.py::test_a_loop_whose_replans_run_out_of_their_steps_says_how_many_did",
        ),
        "record": ("CHANGELOG 0.19.0: `mpc_control` warns when replans run out of `inner_steps`",),
    },
    "P10": {
        "symptom": "The regret bound ignored the linear constraints",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_the_regret_bound_reads_the_rows_the_plan_was_solved_under",
            "tests/test_formal_control.py::test_plan_regret_bound_over_rows_holds_against_their_optimum",
        ),
        "record": ("CHANGELOG 0.19.0: `plan_regret_bound(constraints=)`",),
    },
    "P11": {
        "symptom": "LQR did not check that R is positive definite",
        "status": "fixed",
        "tests": (
            "tests/test_lqr.py::test_continuous_lqr_refuses_an_r_that_is_not_positive_definite",
        ),
        "record": (
            "CHANGELOG 0.19.0: `continuous_lqr` refuses an `r` that is not positive definite",
        ),
    },
    "Q1": {
        "symptom": "Separate constraints were labelled wrongly",
        "status": "fixed",
        "tests": (
            "tests/test_linear_constraints.py::test_rows_orthogonal_only_in_sum_take_a_class_each_for_the_planner",
            "tests/test_linear_constraints.py::test_the_planner_projects_on_classes_its_scaling_keeps_orthogonal",
            "tests/test_held_barrier.py::test_rounds_in_each_lever_s_units_colour_their_rows_in_those_units",
        ),
        "record": (
            "CHANGELOG 0.17.0: each bound's own barrier condition, not the least margin's.",
            "ADR 0081",
        ),
    },
    "Q2": {
        "symptom": "The barrier solver's result depended on the units",
        "status": "fixed",
        "tests": (
            "tests/test_held_barrier.py::test_the_held_condition_lands_on_the_exact_optimum_in_any_units_of_the_force",
            "tests/test_held_barrier.py::test_the_rounds_hold_one_plan_in_any_units_of_the_force_and_of_the_cost",
        ),
        "record": ("CHANGELOG 0.19.0: Barrier rounds read no units.", "ADR 0091"),
    },
    "Q3": {
        "symptom": "A nonlinear control channel was linearised at zero action",
        "status": "rescoped",
        "tests": (
            "tests/test_plan.py::test_a_field_not_affine_in_the_action_is_refused_rather_than_read_at_zero_action",
        ),
        "record": ("CHANGELOG 0.19.0: `certify_safety` refuses a model not affine in the action",),
        "note": "The audit refuses a model not affine in the action rather than supporting such "
        "a channel.",
    },
    "Q4": {
        "symptom": "An Euler fit was planned by RK4",
        "status": "fixed",
        "tests": (
            "tests/test_discrete_time.py::test_a_log_that_barely_persists_is_fitted_and_planned_by_its_one_step_map",
            "tests/test_discrete_time.py::test_a_barrier_held_plan_steps_by_the_map_it_audits",
        ),
        "record": (
            'CHANGELOG 0.19.0: `prescribe(integrator="euler")` plans by the map it fits.',
            "ADR 0118",
        ),
    },
    "Q5": {
        "symptom": "The error tube could switch off silently",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_a_tube_is_read_against_one_unit_of_the_state_by_default",
            "tests/test_decision.py::test_a_tube_read_against_no_tolerance_leaves_no_trustworthy_prefix",
        ),
        "record": ("CHANGELOG 0.19.0: tube was read against no tolerance reads `no_tolerance`",),
    },
    "Q6": {
        "symptom": "`prescribe` with a barrier was not invariant to the units",
        "status": "fixed",
        "tests": (
            "tests/test_cross_module_invariants.py::test_gamma_star_and_the_barrier_s_steps_read_the_same_in_any_units",
            "tests/test_cross_module_invariants.py::test_a_held_barrier_clears_every_step_in_any_units",
        ),
        "record": (
            "CHANGELOG 0.18.0: `gamma*` and the held solve read the same in any units",
            "ADR 0091",
        ),
    },
    "Q7": {
        "symptom": "The report priced a period the horizon cuts short at four times the slope",
        "status": "fixed",
        "tests": (
            "tests/test_prescribe_budget.py::test_the_report_prices_a_period_the_horizon_cuts_short_at_its_share_of_the_amount",
        ),
        "record": ("CHANGELOG 0.19.0: prices a budget period the horizon cuts short at its share",),
    },
    "Q8": {
        "symptom": "The miss-rate alarm's false alarms on a correct model (no defect: 0.020 to "
        "0.025 against 0.1)",
        "status": "by-design",
        "tests": (
            "tests/test_gate_conformal.py::test_on_a_correct_ar1_plant_whitened_innovations_alarm_at_most_delta_and_raw_ones_do_not",
            "tests/test_gate_conformal.py::test_the_bound_is_exceeded_by_the_miss_rate_with_probability_half_delta",
        ),
        "record": (),
        "note": "The 0.19.0 review lists it as correct before and after, with no regression.",
    },
    "Q9": {
        "symptom": "NaN and overflow could get a certified verdict",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_a_tube_certifies_no_step_past_the_path_s_overflow",
            "tests/test_plan.py::test_a_bound_read_off_numbers_that_are_not_finite_is_refused",
            "tests/test_decision.py::test_a_tube_whose_rate_is_not_finite_is_not_evaluated",
        ),
        "record": (
            "CHANGELOG 0.19.0: `causal_plan` a non-finite `x0`",
            "CHANGELOG 0.14.0: A number that is not finite no longer certifies a step",
        ),
    },
    "Q11": {
        "symptom": "A barrier no plan can meet read `max_iterations`",
        "status": "fixed",
        "tests": (
            "tests/test_held_barrier.py::test_rounds_from_a_plan_the_rows_and_the_box_pin_to_one_point_stay_on_it",
            "tests/test_held_barrier.py::test_an_unreachable_barrier_is_reported_by_the_audit_rather_than_raised",
        ),
        "record": (
            "CHANGELOG 0.19.0: `SolverStatus` `infeasible`",
            "CHANGELOG 1.4.0: A held barrier reads `infeasible` only at a first-order point.",
        ),
    },
    "Q12": {
        "symptom": "The tube's noise recursion and its coverage (no defect: 0.949 to 0.951)",
        "status": "by-design",
        "tests": (
            "tests/test_var_noise_tube.py::test_the_recursion_is_the_covariance_of_the_gap_and_reduces_to_ar1",
            "tests/test_var_noise_tube.py::test_the_radius_holds_a_var1_noise_at_each_step",
        ),
        "record": ("ADR 0105",),
        "note": "The 0.19.0 review lists it as correct before and after, with no regression.",
    },
    "Q13": {
        "symptom": "The tube's coverage of the plant's path (no defect: 0.98 to 0.99)",
        "status": "by-design",
        "tests": (
            "tests/misspecification/test_misspec_tube.py::test_the_tube_holds_its_level_at_every_step_where_its_premises_hold",
        ),
        "record": ("ADR 0115",),
        "note": "The 0.19.0 review lists it as correct before and after, with no regression.",
    },
    "Q15": {
        "symptom": "The feedback rollout restarted at t = 0 at each step",
        "status": "fixed",
        "tests": (
            "tests/test_lqr.py::test_dlqr_feedback_controls_step_on_the_plant_s_clock",
            "tests/test_mpc.py::test_mpc_steps_its_plant_on_the_loops_clock",
        ),
        "record": (
            "CHANGELOG 0.19.0: `dlqr_feedback_controls` steps on the plant's clock",
            "CHANGELOG 0.7.0: `mpc_control` stepped its plant at `t = 0`",
        ),
    },
    # the three remarks of the review of 0.12.1
    "model_error": {
        "symptom": f"{TEXT_NOT_AVAILABLE} as of 5 October; the registry reads: automatic "
        "`model_error` is not always a strict error budget",
        "status": "rescoped",
        "tests": (),
        "record": (),
        "note": "The tube is a bound only where the per-step error is one and a 0.95 radius under "
        "`prescribe`, as `docs/modules.md` states; no entry answers the remark by name.",
    },
    "sequential_g_formula": {
        "symptom": "`sequential_g_formula` did not validate its folds",
        "status": "fixed",
        "tests": ("tests/test_gmethods.py::test_folds_outside_two_to_the_rows_are_refused",),
        "record": (
            "CHANGELOG 0.13.0: `sequential_g_formula` refuses `folds` outside 2 to the rows",
        ),
    },
    "OPE bootstrap": {
        "symptom": "The OPE bootstrap dropped the replicates the certificate refused",
        "status": "fixed",
        "tests": (
            "tests/test_evaluation.py::test_draws_the_certificate_refuses_are_counted_and_too_many_refuse_the_evaluation",
            "tests/test_evaluation.py::test_the_bootstrap_counts_the_draws_it_read_and_says_whether_they_are_conditional",
        ),
        "record": (
            "CHANGELOG 0.18.0: bootstrap over the units says how many draws its intervals read",
            "ADR 0095",
        ),
    },
    # media mix, response curves and the DLM, review of 0.18.0
    "M1": {
        "symptom": "The season leaked into the causal return under RK4",
        "status": "fixed",
        "tests": (
            "tests/test_mmm.py::test_the_rk4_fit_holds_the_season_s_push_and_reads_the_incremental_returns",
        ),
        "record": (
            "CHANGELOG 0.19.0: holds each non-driver covariate's push in the drift over the step",
        ),
    },
    "M2": {
        "symptom": "A test explained the spread across seeds by the wrong cause",
        "status": "fixed",
        "tests": (
            "tests/test_mmm.py::test_the_confounded_arm_overrates_every_channel_and_underinvests",
            "tests/test_mmm.py::test_the_channel_ordering_is_read_across_seeds_not_off_one",
        ),
        "record": (),
        "note": "No changelog line records it; the tests' own text names the season's push.",
    },
    "M3": {
        "symptom": "Several MMM docstrings were imprecise",
        "status": "fixed",
        "tests": (
            "tests/test_mmm.py::test_the_myopic_arm_refuses_a_channel_whose_own_return_the_log_does_not_identify",
            "tests/test_mmm.py::test_the_myopic_arm_refuses_a_budget_its_levers_cannot_spend",
        ),
        "record": (),
        "note": "The 0.19.0 review read `chc.research.mmm`'s docstrings as correct; the tests hold "
        "what they say it raises, and the case study's own numbers are the bench's.",
    },
    "M4": {
        "symptom": "The myopic allocation could break the equal budget",
        "status": "fixed",
        "tests": (
            "tests/test_mmm.py::test_the_myopic_arm_refuses_a_budget_its_levers_cannot_spend",
        ),
        "record": ("CHANGELOG 0.19.0: the myopic arm refuses a budget its levers cannot spend",),
    },
    "R1": {
        "symptom": "A NaN outside the window changed the spend inside it",
        "status": "fixed",
        "tests": (
            "tests/test_response.py::test_a_return_per_unit_is_refused_where_it_is_undefined",
        ),
        "record": ("CHANGELOG 0.19.0: `marginal_roi` refuse non-finite or negative spend",),
    },
    "R2": {
        "symptom": "Negative spend was not checked",
        "status": "fixed",
        "tests": (
            "tests/test_response.py::test_a_return_per_unit_is_refused_where_it_is_undefined",
            "tests/test_response.py::test_a_return_is_refused_on_spend_that_is_not_a_spend",
        ),
        "record": ("CHANGELOG 0.19.0: `marginal_roi` refuse non-finite or negative spend",),
    },
    "R3": {
        "symptom": "ROI and marginal ROI cut the carryover past the window",
        "status": "fixed",
        "tests": (
            "tests/test_response.py::test_a_tail_counts_the_carryover_past_the_series_end",
            "tests/test_response.py::test_the_default_counts_the_kernel_s_whole_tail",
        ),
        "record": (
            "CHANGELOG 0.19.0: count the carryover past the series' end.",
            "CHANGELOG 0.20.0: `roi` and `marginal_roi` count the carryover past the window",
            "ADR 0109",
        ),
    },
    "R4": {
        "symptom": "An empty series was handled wrongly",
        "status": "fixed",
        "tests": (
            "tests/test_response.py::test_a_channel_and_its_kernel_refuse_spend_that_is_not_a_spend",
        ),
        "record": ("CHANGELOG 0.19.0: an adstock kernel refuses an empty series",),
    },
    "DLM-1": {
        "symptom": "Near-constant regressors broke the additive decomposition",
        "status": "fixed",
        "tests": (
            "tests/test_dlm.py::test_a_constant_beside_a_level_is_refused_or_held_not_carried",
            "tests/test_dlm.py::test_blocks_seen_only_through_their_sum_are_logged_as_winding_up",
        ),
        "record": ("CHANGELOG 0.19.0: filters log `dlm_windup`", "ADR 0121"),
    },
    "DLM-2": {
        "symptom": "Missing observations shifted the monitor's time index",
        "status": "fixed",
        "tests": (
            "tests/test_dlm.py::test_the_monitor_s_rows_are_the_filter_s_steps_when_some_are_missing",
        ),
        "record": ("CHANGELOG 0.19.0: `monitor_evalues` returns one row per step",),
    },
    "DLM-3": {
        "symptom": "Too few posterior draws failed after the whole run",
        "status": "fixed",
        "tests": ("tests/test_dlm.py::test_constrained_sampling_refuses_what_it_cannot_draw",),
        "record": ("CHANGELOG 0.19.0: `constrained_sample` refuses fewer than 4 draws",),
    },
    "DLM-4": {
        "symptom": "NumPy integers failed validation",
        "status": "fixed",
        "tests": (
            "tests/test_dlm.py::test_numpy_integers_are_integers_everywhere_a_count_is_taken",
        ),
        "record": ("CHANGELOG 0.19.0: NumPy integers count as integers",),
    },
    # research-module remarks, review of 0.18.0
    "irf": {
        "symptom": "The estimand under a persistent treatment",
        "status": "fixed",
        "tests": (
            "tests/test_irf.py::test_a_persistent_treatment_needs_its_own_lag_or_the_pipeline_reads_as_the_effect",
            "tests/test_irf.py::test_a_persistent_treatment_without_its_lag_is_warned_of",
        ),
        "record": (
            "CHANGELOG 0.20.0: A `persistent_treatment` warning",
            "CHANGELOG 0.19.0: local projections under a persistent treatment",
        ),
    },
    "delay": {
        "symptom": "The coverage of the delay's interval",
        "status": "fixed",
        "tests": (
            "tests/test_irf.py::test_the_interval_covers_the_true_lag_across_seeds",
            "tests/test_irf.py::test_the_interval_bounds_an_off_grid_delay_on_either_side_of_its_step",
        ),
        "record": (
            "CHANGELOG 1.4.0: `lo` and `hi` bound the delay, not only the response's peak.",
            "ADR 0158",
        ),
    },
    "pathway": {
        "symptom": "Observed confounders were left out: one flipped a source's sign",
        "status": "fixed",
        "tests": ("tests/test_pathway.py::test_an_observed_confounder_does_not_flip_the_sign",),
        "record": (
            "CHANGELOG 0.19.0: `causal_pathway` adjusts each projection for every series' past",
        ),
    },
    "discovery": {
        "symptom": "The result depended on the column order",
        "status": "fixed",
        "tests": (
            "tests/test_discovery.py::test_a_child_is_not_a_parent_of_its_parent_in_either_column_order",
        ),
        "record": (
            "CHANGELOG 0.19.0: `discover_lagged_parents` drops a parent the others explain",
        ),
    },
    "regret": {
        "symptom": "The exact regret was read as its quadratic proxy",
        "status": "fixed",
        "tests": (
            "tests/test_regret.py::test_highprob_coverage_reads_the_exact_regret_not_its_quadratic_proxy",
        ),
        "record": (
            "CHANGELOG 0.19.0: `highprob_regret_certificate`'s coverage reads the exact regret",
        ),
    },
    "van_trees": {
        "symptom": "The noise-variance factor was wrong: the risk read 1800x the bound",
        "status": "fixed",
        "tests": (
            "tests/test_regret.py::test_van_trees_posterior_mean_weighs_the_data_by_its_noise",
        ),
        "record": ("CHANGELOG 0.19.0: `van_trees_certificate` weighs the data by 1/σ²",),
    },
    "koopman": {
        "symptom": "The diagnostic's verdict moved under a shift of the state by 273.15",
        "status": "fixed",
        "tests": (
            "tests/test_koopman.py::test_a_lift_that_does_not_close_is_refused_at_any_level_of_the_state",
        ),
        "record": (
            "CHANGELOG 0.19.0: reads closure residuals over each feature's spread about its mean",
            "ADR 0103",
            "ADR 0124",
        ),
    },
    "meanfield": {
        "symptom": "The oracle was too weak, so the regret read low",
        "status": "fixed",
        "tests": (
            "tests/test_meanfield.py::test_the_oracle_is_no_worse_than_slsqp_from_the_myopic_plan",
            "tests/test_meanfield.py::test_the_oracle_is_no_worse_than_projected_gradient_from_the_myopic_plan",
        ),
        "record": ("CHANGELOG 0.19.0: `MeanFieldControl.regrets` takes a stronger oracle",),
    },
    "games": {
        "symptom": "The Stackelberg baseline is not optimal",
        "status": "rescoped",
        "tests": (
            "tests/test_games.py::test_stackelberg_allocation_finds_a_local_maximum_not_the_global_one",
        ),
        "record": ("CHANGELOG 0.19.0: `stackelberg_allocation` a local maximum",),
        "note": "The baseline is documented as a local maximum, and the test pins that it is not "
        "the global one, rather than made optimal.",
    },
    "deep_galerkin": {
        "symptom": "The PDE residual was trivially zero",
        "status": "fixed",
        "tests": (
            "tests/test_deep_galerkin.py::test_the_closed_form_residuals_read_the_solution_not_its_equations",
            "tests/test_deep_galerkin.py::test_the_residuals_read_the_stored_trajectories_not_only_their_first_rows",
        ),
        "record": ("CHANGELOG 0.19.0: mean-field residuals read the solution, not its equations",),
    },
    "galerkin": {
        "symptom": "SUPG failed for a negative transport speed",
        "status": "fixed",
        "tests": (
            "tests/test_galerkin.py::test_upwinding_follows_the_flow_when_it_runs_the_other_way",
        ),
        "record": (
            "CHANGELOG 0.19.0: the convection-diffusion Galerkin upwinds by the flow's sign",
        ),
    },
    "allocation": {
        "symptom": "Plans were constant in time, where pulsing pays 1.6 to 6x",
        "status": "fixed",
        "tests": (
            "tests/test_allocation.py::test_on_an_s_curve_the_best_flat_plan_is_not_the_best_schedule",
        ),
        "record": (
            "CHANGELOG 0.19.0: `allocate(schedule=True)` searches a spend for each period.",
            "ADR 0110",
        ),
    },
    "lift": {
        "symptom": "Inference under autocorrelated noise",
        "status": "fixed",
        "tests": (
            "tests/test_lift.py::test_serial_ar1_keeps_the_check_s_level_where_the_noise_persists",
            "tests/test_lift.py::test_fit_lift_reads_the_noise_as_an_ar1_by_default",
        ),
        "record": (
            "CHANGELOG 0.20.0: `fit_lift` reads its errors as AR(1) by default",
            "ADR 0126",
            "ADR 0163",
        ),
    },
    "independence": {
        "symptom": "The GCM test's size on small samples",
        "status": "fixed",
        "tests": (
            "tests/test_independence.py::test_gcm_test_keeps_its_level_at_the_fewest_rows_it_accepts",
        ),
        "record": ("CHANGELOG 0.19.0: `gcm_test`'s size at its fewest rows goes from 12",),
    },
    "evaluation": {
        "symptom": "MIS under a model error",
        "status": "fixed",
        "tests": (
            "tests/test_evaluation.py::test_the_mis_interval_covers_the_deployed_value_under_a_model_error",
            "tests/misspecification/test_misspec_ope.py::test_the_mis_interval_covers_under_a_wrong_model",
        ),
        "record": (
            'CHANGELOG 0.19.0: `evaluate_plan(method="mis")`',
            "ADR 0108",
        ),
    },
    "experiment": {
        "symptom": "The experiment was not compared with the Bayes-optimal decision",
        "status": "fixed",
        "tests": ("tests/test_experiment.py::test_the_regret_now_is_the_bayes_actions",),
        "record": (
            "CHANGELOG 0.20.0: `design_experiment` judges an experiment against the Bayes action",
            "ADR 0124",
        ),
    },
    "gate": {
        "symptom": "An effect that is not stationary",
        "status": "by-design",
        "tests": (
            "tests/test_gate.py::test_a_contrast_that_drifts_down_slowly_is_deployed_on_the_decisions_it_read",
            "tests/test_gate.py::test_a_contrast_that_turns_is_deployed_on_its_first_half",
            "tests/test_gate.py::test_a_restarted_rollback_catches_a_contrast_that_turns_after_its_deploy",
            "tests/test_gate_blocks.py::test_in_blocks_a_candidate_at_the_margin_under_carryover_is_deployed_at_most_alpha",
            "tests/test_gate_blocks.py::test_in_blocks_carryover_past_the_burn_in_is_warned_of_and_moves_no_verdict",
        ),
        "record": (
            "CHANGELOG 0.19.0: the gate's steady contrast",
            "ADR 0090",
            "ADR 0135",
        ),
        "note": "A contrast that holds still is a stated premise: a DEPLOY says the candidate beat "
        "the baseline over the decisions read, not that it still does.",
    },
    "metrics": {
        "symptom": "The rise time when the level is never reached",
        "status": "fixed",
        "tests": (
            "tests/test_metrics.py::test_rise_time_is_infinite_when_the_response_never_reaches_the_high_level",
        ),
        "record": ("CHANGELOG 0.19.0: `rise_time` returns `inf` when the level is never reached",),
    },
    # the twelve historical defects of the review of 0.12.1
    "plan_regret_bound": {
        "symptom": "Zero regret reported at a non-zero error",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_a_sampled_curvature_is_a_diagnostic_never_a_certificate",
        ),
        "record": ("CHANGELOG 0.13.0: certifies only on a curvature that holds over the box",),
    },
    "RK4 and Euler": {
        "symptom": "The path stepped by one integrator, the certificate by another",
        "status": "fixed",
        "tests": (
            "tests/test_plan.py::test_the_plans_tube_is_its_rk4_rollouts_and_certifies_no_step_their_gap_has_passed",
            "tests/test_discrete_time.py::test_a_log_that_barely_persists_is_fitted_and_planned_by_its_one_step_map",
        ),
        "record": (
            "CHANGELOG 0.13.0: A plan's error tube bounds the RK4 rollouts it is read beside",
            "ADR 0118",
        ),
    },
    "prescribe": {
        "symptom": "Unidentified directions were ignored",
        "status": "fixed",
        "tests": (
            "tests/test_estimability.py::test_levers_the_log_moved_together_stay_together",
            "tests/test_decision.py::test_a_lever_the_log_never_moved_gives_no_schedule",
        ),
        "record": (
            "CHANGELOG 0.14.0: A plan keeps to what the log did along the directions",
            "ADR 0054",
            "ADR 0069",
        ),
    },
    "Split conformal": {
        "symptom": "About 83 % coverage at n = 5 where 95 % was claimed",
        "status": "fixed",
        "tests": (
            "tests/test_uncertainty.py::test_split_conformal_refuses_fewer_scores_than_its_coverage_needs",
            "tests/test_uncertainty.py::test_split_conformal_reads_the_kth_smallest_score",
        ),
        "record": ("CHANGELOG 0.13.0: `SplitConformal` reads the `k`-th smallest score",),
    },
    "CVaR": {
        "symptom": "A gain of +0.041 reported where the real change was about -0.099",
        "status": "fixed",
        "tests": (
            "tests/test_cvar_allocation.py::test_a_split_the_envelopes_favour_does_not_lose_to_the_reference_on_the_curves",
            "tests/test_cvar_allocation.py::test_the_split_never_loses_to_the_reference_in_its_worst_share",
        ),
        "record": ("CHANGELOG 0.13.0: `cvar_allocate` reads its gains on the curves",),
    },
    "Ruled policies": {
        "symptom": "The cost was not computed on the action applied",
        "status": "fixed",
        "tests": (
            "tests/test_estimability.py::test_a_ruled_lever_is_priced_at_the_level_it_takes",
        ),
        "record": ("CHANGELOG 0.14.4: A lever that follows the log's rule is priced at the level",),
    },
    "Degenerate IV": {
        "symptom": "Weak checks of a degenerate instrument's rank",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_the_review_s_zero_instrument_identifies_nothing",
            "tests/test_dynamics_id.py::test_two_instruments_that_move_one_lever_leave_the_moment_short_of_rank",
            "tests/test_estimators.py::test_iv_refuses_an_instrument_that_moves_the_treatment_nowhere_beyond_the_state",
        ),
        "record": (
            "CHANGELOG 0.14.4: `estimate_effect_iv`, and `IV2SLS` through it, checked no relevance",
            "ADR 0067",
            "ADR 0071",
        ),
    },
    "NaN/Inf": {
        "symptom": "Bad data reached the error tubes",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_a_tube_whose_rate_is_not_finite_is_not_evaluated",
            "tests/test_plan.py::test_a_tube_certifies_no_step_past_the_path_s_overflow",
        ),
        "record": ("CHANGELOG 0.14.0: A number that is not finite no longer certifies a step",),
    },
    "Cluster uncertainty": {
        "symptom": "Dependent rows understated the error",
        "status": "fixed",
        "tests": (
            "tests/test_dynamics_id.py::test_the_clustered_error_is_cr1_by_hand",
            "tests/test_dynamics_id.py::test_clusters_move_the_error_and_nothing_else",
            "tests/test_robust_cov.py::test_hc3_and_cr1_read_as_numpy_by_hand",
        ),
        "record": (
            "CHANGELOG 0.16.0: A panel of several units sums the channel's scores within each unit",
            "ADR 0053",
            "ADR 0062",
            "ADR 0075",
        ),
    },
    "Serialization": {
        "symptom": "The JSON checks were too loose",
        "status": "fixed",
        "tests": (
            "tests/test_decision_record.py::test_a_record_replays_to_the_bit",
            "tests/test_decision_record.py::test_a_record_of_another_schema_or_without_inputs_is_refused",
            "tests/test_decision_record.py::test_a_record_of_another_release_or_precision_is_refused",
        ),
        "record": (
            "CHANGELOG 0.14.1: `Prescription.to_json()` writes strict JSON",
            "ADR 0055",
            "ADR 0145",
        ),
    },
    "Provenance": {
        "symptom": "A change to the input data changed the result",
        "status": "fixed",
        "tests": (
            "tests/test_panel.py::test_the_panel_does_not_change_under_its_hash",
            "tests/test_panel.py::test_a_panel_pickles_and_its_copies_stay_read_only",
            "tests/test_decision.py::test_the_run_records_what_the_fit_and_the_solve_were_given",
        ),
        "record": (
            "CHANGELOG 0.14.1: A panel's hash names its data, and the data cannot change under it.",
            "ADR 0056",
            "ADR 0063",
            "ADR 0068",
        ),
    },
    "Calendar dtype": {
        "symptom": "The result depended on the time column's representation",
        "status": "fixed",
        "tests": (
            "tests/test_decision.py::test_a_declared_calendar_reads_known_physics_from_the_panel_s_first_period",
            "tests/test_panel.py::test_dates_off_a_uniform_grid_are_refused_until_a_frequency_is_declared",
        ),
        "record": (
            "CHANGELOG 0.16.0: Dates off a uniform grid, read with no `frequency`, are refused.",
            "ADR 0058",
            "ADR 0072",
        ),
    },
}


def _ids() -> list[str]:
    """The ledger's IDs as written: a dict literal keeps the last of two equal keys, so a second
    row under one ID would replace the first without a word."""
    for node in ast.parse(Path(__file__).read_text()).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "REVIEW_LEDGER"
        ):
            assert isinstance(node.value, ast.Dict)
            return [ast.literal_eval(k) for k in node.value.keys if k is not None]
    raise AssertionError("no REVIEW_LEDGER literal")


def _collected(node: str) -> str | None:
    """Why pytest would not collect ``tests/<file>.py::<name>`` or ``::<Class>::<name>``, if not."""
    path, *names = node.split("::")
    file = ROOT / path
    if not (path.startswith("tests/") and file.name.startswith("test_") and file.suffix == ".py"):
        return "not a test file under tests/"
    if not file.is_file():
        return "no such file"
    if len(names) not in (1, 2) or not names[-1].startswith("test"):
        return "not a test's name"
    scope: list[ast.stmt] = ast.parse(file.read_text()).body
    if len(names) == 2:
        classes = [n for n in scope if isinstance(n, ast.ClassDef) and n.name == names[0]]
        if not names[0].startswith("Test") or len(classes) != 1:
            return f"no single class {names[0]}"
        scope = classes[0].body
    defined = [
        n
        for n in scope
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == names[-1]
    ]
    if len(defined) != 1:
        # a second definition under one name replaces the first, which is then never collected
        return f"defined {len(defined)} times"
    return None


def _release(version: str) -> str:
    """The text of one release's section of the changelog, its lines joined by single spaces."""
    text = (ROOT / "CHANGELOG.md").read_text()
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[)", text, re.DOTALL | re.MULTILINE
    )
    assert match, f"CHANGELOG.md has no release {version}"
    return " ".join(match.group(1).split())


def test_every_id_is_listed_once() -> None:
    ids = _ids()
    twice = sorted({name for name in ids if ids.count(name) > 1})
    assert not twice, f"listed more than once: {twice}"
    assert not set(ids) & set(NOT_ON_DISK), "an ID with no text on disk has a row"


def test_the_three_reviews_hold_83_ids() -> None:
    """76 the registry of 2026-12-04 lists and seven only the review of 0.19.0 names (N3, P6, Q6,
    Q8, Q11, Q12, Q13). A row removed is a defect no reader can find again."""
    assert len(REVIEW_LEDGER) == 83


def test_every_row_has_a_status_and_says_why_where_it_is_not_fixed() -> None:
    for name, row in REVIEW_LEDGER.items():
        assert set(row) <= {"symptom", "status", "tests", "record", "note"}, name
        assert row["symptom"].strip(), name
        assert row["status"] in STATUSES, f"{name}: status {row['status']!r}"
        if row["status"] != "fixed" or row["symptom"].startswith(TEXT_NOT_AVAILABLE):
            assert row.get("note", "").strip(), f"{name}: a {row['status']} row says why"
    rescoped = sorted(n for n, row in REVIEW_LEDGER.items() if row["status"] == "rescoped")
    assert rescoped == ["N5", "Q3", "games", "model_error"]


def test_every_fixed_row_names_a_test() -> None:
    """A fix without a test is a claim. A row whose symptom is not on disk can name none: no test
    can be tied to a symptom no reader can read."""
    for name, row in REVIEW_LEDGER.items():
        unread = row["symptom"].startswith(TEXT_NOT_AVAILABLE)
        if unread:
            assert not row["tests"], f"{name}: a test tied to a symptom that is not on disk"
        elif row["status"] == "fixed":
            assert row["tests"], f"{name}: fixed, and no test holds the fix"


def test_every_listed_test_exists_and_is_collected() -> None:
    missing = {
        test: why
        for row in REVIEW_LEDGER.values()
        for test in row["tests"]
        if (why := _collected(test)) is not None
    }
    assert not missing, missing


def test_every_record_is_where_the_row_says() -> None:
    """A changelog record is a phrase of the entry, found in the release the row names; an ADR
    record is a file under ``docs/adr``."""
    adrs = {p.name[:4] for p in (ROOT / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md")}
    sections: dict[str, str] = {}
    absent = []
    for name, row in REVIEW_LEDGER.items():
        for record in row["record"]:
            if adr := re.fullmatch(r"ADR (\d{4})", record):
                if adr.group(1) not in adrs:
                    absent.append((name, record))
                continue
            entry = re.fullmatch(r"CHANGELOG (\d+\.\d+\.\d+): (.+)", record)
            assert entry, f"{name}: {record!r} is neither a changelog entry nor an ADR"
            version, phrase = entry.groups()
            if version not in sections:
                sections[version] = _release(version)
            if " ".join(phrase.split()) not in sections[version]:
                absent.append((name, record))
    assert not absent, absent
