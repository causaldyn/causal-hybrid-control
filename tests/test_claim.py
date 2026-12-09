"""Every decision-path certificate reads as one claim (ADR 0175).

Each of the sixteen objects is built by hand from the numbers it stores, the cheapest way, with a
calibration that its own tests build for real where one is cheap. Its claim is a ``Claim``, reads
back from its strict JSON form, names the files its ``FORMAL_LINKS`` entry cites, and moves when
one of the nine planted wrong certificates of ``tests/mutants/chc_mutants.py`` is applied to it as
the plugin applies it, at the factor ``just mutants`` plants it at.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
import pytest

from chc.barrier import ExitProbability
from chc.claim import Claim, Claimed, ErrorPart, Premise
from chc.decision import DecisionCertificate, DitherCheck
from chc.dynamics import HybridDynamics, LinearDynamics
from chc.dynamics_id import CausalDynamicsFit, LagCheck, OmittedConfounderBound
from chc.evaluation import EvaluationCertificate, LoggerCheck, PlanEvaluation
from chc.gate import DeploymentGate, GateConfig, ZonePlan
from chc.graph import AdjustmentSet
from chc.independence import GcmTest
from chc.lift import LiftFit
from chc.misspecification import MisspecificationCost
from chc.plan import CausalPlan, PlanRegretBound, SafetyCertificate
from chc.residual import ZeroResidual
from chc.response import Channel, GeometricAdstock, Tanh
from chc.uncertainty import HorizonConformal, SplitConformal

ROOT = Path(__file__).resolve().parent.parent
HORIZON = 5
# Where the files a FORMAL_LINKS entry cites live; a basis may also name a fuzzer or a test.
FORMAL_DIRECTORIES = ("proofs/", "validation/")


def _contrast(p_value: float = 0.12) -> MisspecificationCost:
    return MisspecificationCost(
        cost=0.004, cost_error=0.002, noise=0.003, p_value=p_value, unseen=0
    )


def _decision() -> DecisionCertificate:
    return DecisionCertificate(
        identification="identified",
        adjustment=AdjustmentSet(("demand",), "identified", "the backdoor criterion"),
        channel_error=0.05,
        overlap=0.8,
        certificate_status="partial",
        certified_horizon=4,
        barrier_certified_steps=3,
        gamma_star=2.0,
        solver_status="converged",
        solver_iterations=40,
        regret_bound=0.01,
        regret_status="diagnostic",
        tube_rate="global",
        tube_noise=0.02,
        tube_autoregression=((0.1, 0.0), (0.0, 0.2)),
        noise_persistence=0.05,
        noise_persistence_p=0.4,
        estimability="estimable",
    )


def _dither() -> DitherCheck:
    return DitherCheck(
        dither=("draw",),
        status="tested",
        contrast=_contrast(),
        share=0.4,
        relevance=(0.8,),
        instrumented=cast(CausalDynamicsFit, None),
    )


def _safety(certified: int = 0) -> SafetyCertificate:
    return SafetyCertificate(
        barrier_values=jnp.linspace(0.5, 0.1, HORIZON),
        guaranteed_derivative=jnp.full(HORIZON, -0.2),
        required=jnp.full(HORIZON, -0.1),
        planned_certified=jnp.arange(HORIZON) < certified,
        certified_steps=certified,
        gamma_star=1.5,
        step_gamma_star=(1.5,) * HORIZON,
        radius=0.1,
        radius_model="relative",
        deviation=jnp.linspace(0.0, 0.05, HORIZON + 1),
        room_model="affine",
    )


def _plan() -> CausalPlan:
    return CausalPlan(
        actions=jnp.zeros((HORIZON, 1)),
        trajectory=jnp.zeros((HORIZON + 1, 2)),
        task_cost=1.0,
        uncertainty_tube=jnp.linspace(0.0, 0.6, HORIZON + 1),
        certified_horizon=3,
        solver_status="converged",
        solver_iterations=40,
        tolerance=0.5,
    )


def _regret() -> PlanRegretBound:
    return PlanRegretBound(
        bound=0.02,
        unconstrained_bound=0.05,
        frank_wolfe_gap=0.1,
        modulus=2.0,
        modulus_source="measured",
        gradient_norm=0.3,
        per_lever=(0.02,),
        pinned_actions=1,
        status="certified",
    )


def _evaluation_certificate() -> EvaluationCertificate:
    return EvaluationCertificate(
        method="pdis",
        certified=True,
        reason="every weight's variance is finite",
        samples=400,
        log_second_moment=0.3,
        effective_samples=296.0,
        ci_reliable=True,
        smoothing=0.0,
        one_step_margin=None,
        certified_horizon=HORIZON,
    )


def _logger_check(p_value: float = 0.4) -> LoggerCheck:
    return LoggerCheck(
        levers=("incentive",),
        given=("supply", "wait"),
        columns=("demand",),
        test=GcmTest(
            statistic=0.8,
            p_value=p_value,
            partial_correlation=np.full((1, 1), 0.02),
            detectable=np.full((1, 1), 0.12),
            clusters=40,
        ),
    )


def _evaluation() -> PlanEvaluation:
    return PlanEvaluation(
        value=1.2,
        interval=(1.0, 1.4),
        certificate=_evaluation_certificate(),
        model_correction=0.01,
        model_share=0.008,
        effective_samples=290.0,
        degrees_of_freedom=None,
        logger_check=_logger_check(),
        _settings={"entry": "evaluate_plan", "logs_sha256": "0" * 64},
    )


def _gate_config() -> GateConfig:
    return GateConfig(delta=0.0, delta_harm=0.0, min_effect=0.05, horizon=1000)


def _gate(config: GateConfig | None = None) -> DeploymentGate:
    plans = {"a": ZonePlan(0.1, 0.1), "b": ZonePlan(0.1, 0.1)}
    return DeploymentGate(plans, config or _gate_config())


def _split() -> SplitConformal:
    known = LinearDynamics(jnp.zeros((2, 2)), jnp.zeros((2, 1)))
    model = HybridDynamics(known, ZeroResidual(2))
    return SplitConformal(model=model, q_hat=jnp.asarray(1.3), dt=0.1, alpha=0.1, eps=1e-6)


def _horizon() -> HorizonConformal:
    errors = np.random.default_rng(0).normal(size=(60, 4, 2))
    return HorizonConformal.calibrate(errors, [1.0, 1.2, 1.4, 1.6], delta=0.1)


def _omitted() -> OmittedConfounderBound:
    return OmittedConfounderBound(
        estimate=0.5,
        bias_scale=0.2,
        strength=0.3,
        lower=0.44,
        upper=0.56,
        ci_lower=0.4,
        ci_upper=0.61,
        robustness_value=0.6,
        robustness_value_ci=0.5,
    )


def _exit() -> ExitProbability:
    return ExitProbability(
        bound=0.2,
        steps=10,
        alpha=0.9,
        slack=0.0,
        level=0.1,
        initial=0.5,
        upper=1.0,
        branch="inward",
        scope="everywhere",
    )


def _lag(p_value: float = 0.12) -> LagCheck:
    return LagCheck(
        coefficient=np.zeros((2, 3, 1)),
        t=np.zeros((2, 3, 1)),
        p_value=p_value,
        lag=1,
        transitions=1000,
        groups=200,
    )


def _lift() -> LiftFit:
    return LiftFit(
        channel=Channel(GeometricAdstock(0.2, length=6, normalized=True), Tanh(250.0), 1100.0),
        parameters=("kernel.retention", "curve.scale", "coefficient"),
        estimate=np.array([0.2, 250.0, 1100.0]),
        lower=np.array([0.1, 150.0, 900.0]),
        upper=np.array([0.3, math.inf, 1300.0]),
        level=0.95,
        noise_sd=55.0,
        dof=40,
        tested_adstock=(10.0, 100.0),
        tests=(),
        serial_p_value=0.4,
    )


BUILDERS: dict[str, Callable[[], Any]] = {
    "DecisionCertificate": _decision,
    "DitherCheck": _dither,
    "SafetyCertificate": _safety,
    "CausalPlan": _plan,
    "PlanRegretBound": _regret,
    "EvaluationCertificate": _evaluation_certificate,
    "PlanEvaluation": _evaluation,
    "LoggerCheck": _logger_check,
    "DeploymentGate": _gate,
    "SplitConformal": _split,
    "HorizonConformal": _horizon,
    "OmittedConfounderBound": _omitted,
    "MisspecificationCost": _contrast,
    "ExitProbability": _exit,
    "LagCheck": _lag,
    "LiftFit": _lift,
}


@pytest.mark.parametrize("name", BUILDERS)
def test_each_object_is_claimed_and_its_claim_is_a_claim(name: str) -> None:
    built = BUILDERS[name]()
    assert type(built).__name__ == name
    assert isinstance(built, Claimed)
    claim = built.claim()
    assert isinstance(claim, Claim)
    assert claim.premises, name
    assert claim.decision_use in ("refused", "conditional", "certified_within_scope")
    assert all((ROOT / path).is_file() for path in claim.basis), claim.basis


def _claim(refusals: tuple[str, ...], *statuses: str) -> Claim:
    return Claim(
        what="a bound",
        object="mean_path",
        scope={"steps": 3},
        premises=tuple(Premise(f"p{i}", cast(Any, s)) for i, s in enumerate(statuses)),
        level=None,
        error_parts=(ErrorPart("model", "e", 0.1),),
        data_digest=None,
        refusals=refusals,
        basis=(),
    )


def test_decision_use_is_refused_then_conditional_then_certified() -> None:
    """A refusal wins over every premise; a premise not ``checked`` makes the claim conditional and
    is named in ``unchecked``; only a claim whose premises are all checked is certified."""
    refused = _claim(("no tube",), "checked")
    assert (refused.decision_use, refused.unchecked) == ("refused", ())
    conditional = _claim((), "checked", "tested", "assumed")
    assert (conditional.decision_use, conditional.unchecked) == ("conditional", ("p1", "p2"))
    certified = _claim((), "checked", "checked")
    assert (certified.decision_use, certified.unchecked) == ("certified_within_scope", ())


@pytest.mark.parametrize("name", BUILDERS)
def test_each_claim_reads_back_from_its_strict_json(name: str) -> None:
    claim = BUILDERS[name]().claim()
    text = json.dumps(claim.to_json(), allow_nan=False)
    assert Claim.from_json(json.loads(text)).to_json() == claim.to_json()


def test_a_number_that_is_not_finite_is_written_as_a_string_and_read_back() -> None:
    claim = dataclasses.replace(
        _claim((), "tested"),
        premises=(Premise("p0", "tested", math.nan),),
        scope={"steps": 3, "horizon": math.inf},
        error_parts=(ErrorPart("numerical", "bound", -math.inf),),
    )
    record = json.loads(json.dumps(claim.to_json(), allow_nan=False))
    assert (record["scope"]["horizon"], record["error_parts"][0]["value"]) == ("inf", "-inf")
    assert record["premises"][0]["evidence"] == "nan"
    read = Claim.from_json(record)
    assert read.scope == {"steps": 3, "horizon": math.inf}
    assert math.isnan(cast(float, read.premises[0].evidence))
    assert read.error_parts[0].value == -math.inf


def test_a_record_whose_stated_use_its_fields_do_not_give_is_refused() -> None:
    record = _claim((), "checked").to_json()
    record["decision_use"] = "conditional"
    with pytest.raises(ValueError, match="decision_use"):
        Claim.from_json(record)
    record = _claim((), "checked").to_json()
    record["premises"][0]["status"] = "proved"
    with pytest.raises(ValueError, match="proved"):
        Claim.from_json(record)


def _reading(claim: Claim) -> tuple[Any, ...]:
    """What a planted wrong certificate must move: a premise's status or evidence, an error
    part's value, the scope or the use."""
    return (
        tuple(p.status for p in claim.premises),
        json.dumps([p.evidence for p in claim.premises]),
        tuple(claim.error_parts),
        json.dumps(claim.to_json()["scope"]),
        claim.decision_use,
    )


def _about_centre(interval: tuple[float, float], k: float) -> tuple[float, float]:
    low, high = interval
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    return centre - k * half, centre + k * half


def _parts(claim: Claim) -> dict[str, float]:
    return {part.name: part.value for part in claim.error_parts}


def test_a_narrower_tube_narrows_the_plan_s_tube_part() -> None:
    plan = _plan()
    tube = cast(Any, plan.uncertainty_tube) * 0.85
    mutated = dataclasses.replace(plan, uncertainty_tube=tube)
    assert _parts(mutated.claim())["tube"] == pytest.approx(0.85 * _parts(plan.claim())["tube"])


def test_a_smaller_channel_error_moves_the_decision_s_channel_part() -> None:
    certificate = _decision()
    mutated = dataclasses.replace(certificate, channel_error=0.05 * 0.8)
    assert _parts(mutated.claim())["channel_error"] == pytest.approx(0.04)
    assert _parts(certificate.claim())["channel_error"] == pytest.approx(0.05)


def test_a_narrower_evaluation_interval_moves_its_half_width() -> None:
    evaluation = _evaluation()
    mutated = dataclasses.replace(evaluation, interval=_about_centre(evaluation.interval, 0.8))
    assert _parts(mutated.claim())["half_width"] == pytest.approx(0.8 * 0.2)


def test_a_smaller_regret_bound_moves_its_part() -> None:
    bound = _regret()
    mutated = dataclasses.replace(bound, bound=bound.bound * 0.1)
    assert _parts(mutated.claim())["regret_bound"] == pytest.approx(0.002)


def test_a_more_significant_dither_contrast_refuses_the_check() -> None:
    """At ``p = 0.12`` the contrast does not reject and the check is conditional; a third of it is
    0.04, which rejects at 0.05, and the claim is refused. At any ``p`` the evidence moves."""
    check = _dither()
    contrast = cast(MisspecificationCost, check.contrast)
    smaller = dataclasses.replace(contrast, p_value=min(1.0, contrast.p_value * 0.33))
    mutated = dataclasses.replace(check, contrast=smaller)
    assert (check.claim().decision_use, mutated.claim().decision_use) == ("conditional", "refused")
    assert _reading(mutated.claim()) != _reading(check.claim())


def test_a_more_significant_lag_check_refuses_it() -> None:
    check = _lag()
    mutated = dataclasses.replace(check, p_value=min(1.0, check.p_value * 0.33))
    assert (check.claim().decision_use, mutated.claim().decision_use) == ("conditional", "refused")


def test_a_narrower_lift_interval_moves_every_parameter_s_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _lift()
    before = _parts(fit.claim())
    original = LiftFit.interval

    def interval(self: LiftFit, parameter: str) -> tuple[float, float]:
        return _about_centre(original(self, parameter), 0.8)

    monkeypatch.setattr(LiftFit, "interval", interval)
    after = _parts(fit.claim())
    assert after["coefficient"] == pytest.approx(0.8 * before["coefficient"])
    assert after["kernel.retention"] == pytest.approx(0.8 * before["kernel.retention"])


def test_a_larger_gate_alpha_moves_its_part() -> None:
    config = _gate_config()
    mutated = _gate(dataclasses.replace(config, alpha=min(0.99, config.alpha * 4)))
    assert (_parts(_gate().claim())["alpha"], _parts(mutated.claim())["alpha"]) == (0.05, 0.2)


def test_a_barrier_that_certifies_every_step_moves_the_scope_and_the_use() -> None:
    """The planted barrier certifies every step: the claim's scope says so, and a claim that
    certified none, refused, is no longer refused."""
    audit = _safety(certified=0)
    mutated = dataclasses.replace(audit, certified_steps=HORIZON)
    assert (audit.claim().scope["steps"], mutated.claim().scope["steps"]) == (0, HORIZON)
    assert (audit.claim().decision_use, mutated.claim().decision_use) == ("refused", "conditional")


def test_every_planted_wrong_certificate_has_a_test_here() -> None:
    """The plugin's mutants, by kind, each moved by one test above."""
    source = (ROOT / "tests" / "mutants" / "chc_mutants.py").read_text()
    (mutants,) = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "MUTANTS"
    ]
    kinds = {ast.literal_eval(key) for key in cast(ast.Dict, mutants).keys if key is not None}
    covered = {
        "tube": test_a_narrower_tube_narrows_the_plan_s_tube_part,
        "channel": test_a_smaller_channel_error_moves_the_decision_s_channel_part,
        "ope": test_a_narrower_evaluation_interval_moves_its_half_width,
        "regret": test_a_smaller_regret_bound_moves_its_part,
        "dither": test_a_more_significant_dither_contrast_refuses_the_check,
        "lag": test_a_more_significant_lag_check_refuses_it,
        "lift": test_a_narrower_lift_interval_moves_every_parameter_s_part,
        "gate": test_a_larger_gate_alpha_moves_its_part,
        "barrier": test_a_barrier_that_certifies_every_step_moves_the_scope_and_the_use,
    }
    assert kinds == set(covered)


def _formal_links() -> dict[str, tuple[str, ...]]:
    """Each ``FORMAL_LINKS`` entry's cited files, by its object, read as ``test_formal_links``
    reads them."""
    found: dict[str, tuple[str, ...]] = {}
    for path in sorted((ROOT / "tests").glob("test_formal_*.py")):
        for node in ast.parse(path.read_text()).body:
            target = node.target if isinstance(node, ast.AnnAssign) else None
            if isinstance(node, ast.Assign):
                target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "FORMAL_LINKS":
                value = cast(ast.expr, cast(Any, node).value)
                for name, entry in ast.literal_eval(value).items():
                    found[name] = tuple(entry["cites"])
    return found


def test_each_claim_s_basis_is_what_its_formal_link_cites() -> None:
    """Where the object has a ``FORMAL_LINKS`` entry, the proofs and derivations its claim's basis
    names are the files the entry cites, and every file it names exists."""
    links, linked, moved = _formal_links(), [], {}
    for name, build in BUILDERS.items():
        built = build()
        basis = built.claim().basis
        assert all((ROOT / path).is_file() for path in basis), (name, basis)
        target = f"{type(built).__module__}.{name}"
        if target in links:
            linked.append(name)
            cited = {Path(path).name for path in basis if path.startswith(FORMAL_DIRECTORIES)}
            if cited != set(links[target]):
                moved[name] = (basis, links[target])
    assert moved == {}
    assert sorted(linked) == ["DitherCheck", "HorizonConformal", "LoggerCheck", "PlanRegretBound"]
