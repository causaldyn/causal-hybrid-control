"""Every certificate of a stable or evolving module has a claim, or says why it has none (ADR 0175).

The scan reads the syntax tree of every module of ``chc`` in the stable, the evolving and the
research tier of ``docs/api/index.md``, as ``test_tier_boundary`` sorts them. A public class whose
name ends in ``Certificate`` is registered where its body defines ``claim``; a public function
whose name ends in ``_certificate`` is where the class its return annotation names is. Every
other one is a key of :data:`UNREGISTERED`, with what it certifies and why it has no claim, and a
function whose returned class is listed there is covered by the class's entry. The research tier
is one entry. The Scopes table of ``docs/concepts/certificates.md`` is written from the claim
forms by ``scripts/claims_table.py``, and is what the script writes; the list below it names, for
each certificate it keeps there, the entry here and its reason.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import get_args

from chc.claim import ClaimObject
from test_tier_boundary import INDEX, LIBRARY, _module_name, _table, _tier

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "concepts" / "certificates.md"
RESEARCH = "chc.research"

UNREGISTERED: dict[str, str] = {
    RESEARCH: (
        "the research tier: each module carries one research result, `import chc` imports none "
        "of it, and no decision path reads one; among them the interference regret of "
        "`chc.research.regret`, whose premise, the planned policy within C (e_id + e_int) of the "
        "best one, is assumed and not proved"
    ),
    "chc.barrier.barrier_confounding_certificate": (
        "a sweep of the sensitivity level on a scalar barrier problem built from its arguments, "
        "which checks the Gamma threshold, the zero-action rule and their orders; it checks the "
        "audit's algebra, not a plan, whose audit is the claim of `SafetyCertificate`"
    ),
    "chc.control.NLPSolverCertificate": (
        "a sweep of the control weight on a problem built from a seed, showing where the "
        "first-order solver suffices and where it stops short; a property of the solver, which "
        "no decision reads"
    ),
    "chc.dynamics_id.ClosedLoopAttributionCertificate": (
        "two simulated arms that tell an interaction a plant has from one a tracking loop "
        "manufactures; it shows the attribution on plants it builds, and no decision reads it"
    ),
    "chc.lqr.linearized_regret_certificate": (
        "a float, the LQ certainty-equivalence regret bound of a linearisation about "
        "(x_star, u_star), which carries no claim() read; its premise, a model error that "
        "outweighs the plant's curvature there, is local and nothing checks it"
    ),
    "chc.residual.ConvexEnergyCertificate": (
        "a check, on residuals built from a seed, that a coercive energy confines the "
        "port-Hamiltonian residual's state to a bounded set where a merely falling one does not; "
        "a property of the residual class, not of a fit a decision reads"
    ),
    "chc.residual.DampingInjectionCertificate": (
        "a check that damping injection, u = -kappa g^T dH, makes a port-Hamiltonian residual "
        "built from a seed lose energy; a property of the construction, which no decision reads"
    ),
    "chc.residual.LipschitzCertificate": (
        "sampled pairs showing that a LipschitzResidual built from a seed keeps the constant L "
        "it certifies; it checks the class's code, not a premise of a decision"
    ),
    "chc.residual.PortHamiltonianCertificate": (
        "sampled states showing that a PortHamiltonianResidual built from a seed is passive; it "
        "checks the structure's code, not a fit a decision reads"
    ),
    "chc.delay.DelayBallCertificate": (
        "a sweep of the delay estimate across the floor of `delay_ball` on a scalar loop it "
        "simulates, which checks the derivation; the floor is a closed form in the true delay, "
        "for a design no decision path makes"
    ),
    "chc.delay.DelayMarginCertificate": (
        "a sweep of the delay across the closed form of `delay_margin` on a scalar loop it "
        "simulates, which checks the derivation; `delay_margin` itself returns a float, which "
        "carries no claim() read"
    ),
    "chc.pathway.PathwayCertificate": (
        "a check that `causal_pathway` recovers a signed lever-mediator-target chain it "
        "simulates; it checks the estimator, not a pathway read off a caller's data"
    ),
    "chc.regret.adaptive_exploration_certificate": (
        "a curve of the adaptive information-exploration duality on a scalar problem given by "
        "its arguments; it prices an exploration schedule in the abstract, not a plan a "
        "decision carries"
    ),
    "chc.regret.minimax_exploration_certificate": (
        "a curve of the local-minimax sequential lower bound with its explicit constant; a "
        "lower bound over every policy, which no single decision's certificate reads"
    ),
    "chc.regret.optimal_exploration_certificate": (
        "a curve of the optimal exploration variance and its irreducible cost against Monte "
        "Carlo over seeds, on a scalar problem given by its arguments; it sizes exploration in "
        "the abstract, not for a plan"
    ),
    "chc.regret.MinimaxLQCertificate": (
        "a check of the closed form of `minimax_lq_policy` against brute force, certainty "
        "equivalence and its own DP relaxation, on a scalar problem given by its arguments; no "
        "decision carries the policy"
    ),
    "chc.uncertainty.confounding_cost_bound_certificate": (
        "an adversarial search against `ConfoundingRobustPenalty.certified` on a two-lever "
        "oscillator it builds, which reports where the bound bends; it tests the bound's "
        "derivation and returns a curve, not the certificate of a plan"
    ),
    "chc.uncertainty.ConfoundingRobustCertificate": (
        "a check that the closed-form MSM worst case equals the brute-force sharp LP bound on a "
        "grid built from a seed; it checks the closed form, not a caller's estimate"
    ),
    "chc.uncertainty.ConfoundingRobustClosedLoopCertificate": (
        "a demonstration, on a plant it builds, that the MSM-inflated closed-loop tube widens "
        "and its safe horizon shortens as Gamma grows; a plan's barrier audit is the claim of "
        "`SafetyCertificate`"
    ),
    "chc.uncertainty.ContractiveRolloutCertificate": (
        "a check that a ContractiveResidual built from a seed has a negative log-norm and a flat "
        "rollout radius; it checks the class, while a plan's tube is the claim of `CausalPlan`"
    ),
    "chc.uncertainty.GammaBenchmarkCertificate": (
        "falsifiable gates for `benchmark_gamma` and `negative_control_gamma` on simulated "
        "confounding of known strength; it checks the benchmark's calibration, not a Gamma a "
        "decision reads"
    ),
    "chc.uncertainty.LipschitzRolloutCertificate": (
        "a check, on two fields built from a seed, that the measured rollout deviation stays "
        "under the Gronwall bound; a plan's own tube is the claim of `CausalPlan`"
    ),
    "chc.uncertainty.NestedRiskCertificate": (
        "an ordering of three risk numbers on the trajectories and the ensemble given, the "
        "nested measure over the static one over the risk-neutral one; it bounds nothing about "
        "the plant, so a claim would have no premise to read"
    ),
    "chc.uncertainty.ShardedEnsembleCertificate": (
        "a parity check of the stacked, sharded ensemble fit against the serial per-member "
        "recursion; a test of the code, not a bound"
    ),
    "chc.uncertainty.TimeVaryingRolloutCertificate": (
        "a check, on a problem it builds, that the time-varying tube is a valid envelope tighter "
        "than the constant one; a plan's own tube is the claim of `CausalPlan`"
    ),
}


def _public(name: str, suffix: str) -> bool:
    return not name.startswith("_") and name.endswith(suffix)


def _returned(node: ast.FunctionDef) -> str | None:
    """The class a function's return annotation names, ``X`` of ``X`` or ``X | None``."""
    if node.returns is None:
        return None
    names = [part.strip() for part in ast.unparse(node.returns).strip("'\"").split("|")]
    named = [name for name in names if name != "None"]
    return named[0].split(".")[-1] if len(named) == 1 else None


def uncovered(sources: dict[str, str], listed: dict[str, str]) -> list[str]:
    """The public certificate classes and functions of ``sources`` (dotted names below ``chc`` to
    their source) that have no claim and that ``listed`` does not name."""
    classes: dict[str, str] = {}  # a class's qualified name: registered or not
    functions: list[tuple[str, str]] = []
    claimed: set[str] = set()
    for module, source in sources.items():
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef):
                defines = any(
                    isinstance(item, ast.FunctionDef) and item.name == "claim" for item in node.body
                )
                if defines:
                    claimed.add(node.name)
                if _public(node.name, "Certificate"):
                    classes[f"chc.{module}.{node.name}"] = "claimed" if defines else ""
            elif isinstance(node, ast.FunctionDef) and _public(node.name, "_certificate"):
                functions.append((f"chc.{module}.{node.name}", _returned(node) or ""))

    def covered(name: str) -> bool:
        return name in listed or (name.startswith(RESEARCH + ".") and RESEARCH in listed)

    missing = [name for name, state in classes.items() if not state and not covered(name)]
    for name, returned in functions:
        module = name.rsplit(".", 1)[0]
        if returned in claimed or covered(name) or covered(f"{module}.{returned}"):
            continue
        missing.append(name)
    return sorted(missing)


def _scanned() -> dict[str, str]:
    """Every module of the stable, evolving and research tiers, by dotted name below ``chc``."""
    table = _table()
    return {
        _module_name(path): path.read_text()
        for path in sorted(LIBRARY.rglob("*.py"))
        if _tier(_module_name(path), table) in ("stable", "evolving", "research")
    }


def test_every_certificate_has_a_claim_or_a_reason() -> None:
    assert uncovered(_scanned(), UNREGISTERED) == []


def test_a_planted_certificate_without_a_claim_or_a_reason_fails() -> None:
    """A public ``FooCertificate`` with no claim, and a function returning it, are each named; a
    claim read registers the class and, through it, the function."""
    source = "class FooCertificate:\n    pass\n\n\ndef foo_certificate() -> FooCertificate: ...\n"
    planted = {**_scanned(), "decision_extra": source}
    assert uncovered(planted, UNREGISTERED) == [
        "chc.decision_extra.FooCertificate",
        "chc.decision_extra.foo_certificate",
    ]
    claimed = source.replace("    pass", "    def claim(self): ...")
    assert uncovered({**_scanned(), "decision_extra": claimed}, UNREGISTERED) == []


def test_every_entry_names_a_certificate_without_a_claim_and_says_its_own_reason() -> None:
    """No entry outlives what it lists: each names a certificate the scan finds unclaimed, or the
    research tier, which holds some. No two entries give one reason."""
    scanned = _scanned()
    for name in UNREGISTERED:
        if name == RESEARCH:
            assert uncovered(scanned, {}) != uncovered(scanned, {RESEARCH: ""})
        else:
            assert name in uncovered(scanned, {}), f"{name} is not an unclaimed certificate"
    assert len(set(UNREGISTERED.values())) == len(UNREGISTERED)


def _claims_table() -> ModuleType:
    """``scripts/claims_table.py``, the script that writes the Scopes table."""
    spec = importlib.util.spec_from_file_location(
        "claims_table", ROOT / "scripts" / "claims_table.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_scopes_table_is_what_the_claim_forms_write() -> None:
    """The table between the page's two comment lines is the script's, row for row, and it has a
    row for each class the scan finds with a claim."""
    script = _claims_table()
    page = PAGE.read_text()
    assert script.written(page) == script.render(LIBRARY, INDEX), (
        "run: uv run python scripts/claims_table.py"
    )
    assert set(script.OBJECTS) == set(get_args(ClaimObject))
    claimed = {name for _, name, _ in script.claimed(LIBRARY, INDEX)}
    assert len(claimed) == 16
    rows = re.findall(r"^\| \[`(\w+)`\]", script.written(page), re.MULTILINE)
    assert sorted(rows) == sorted(claimed)


def test_each_certificate_the_page_keeps_without_a_claim_states_its_entry_s_reason() -> None:
    """Each item of the list under the table names an entry of ``UNREGISTERED`` and gives its
    reason word for word."""
    page = PAGE.read_text()
    block = page[page.index("### Certificates without a claim yet") :]
    block = block[: block.index("\n## ")]
    items = re.findall(r"^- (.+?)(?=^- |\Z)", block, re.MULTILINE | re.DOTALL)
    assert items
    for item in items:
        text = " ".join(item.split())
        named = [name for name in re.findall(r"`(chc\.[\w.]+)`", text) if name in UNREGISTERED]
        assert named, text
        for name in named:
            assert UNREGISTERED[name] in text, name
