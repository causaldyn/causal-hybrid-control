"""Every docstring that cites a proof or a derivation is tied to a test of the code it describes.

A docstring that names a file under ``proofs/`` or ``validation/``, or a Rocq lemma by name, is a
citation. Each ``tests/test_formal_*.py`` holds a ``FORMAL_LINKS`` literal that maps a cited
object (``chc.<module>.<qualname>``) to the files it cites and to the tests that check the cited
statement on the float code, or to a ``reason`` the statement cannot be checked there. This file
fails when a citation has no entry, when an entry lists other files than the docstring cites, when
a listed test does not exist, or when a cited file is missing.

An entry may name the Rocq lemmas it rests on in ``lemmas``; each must be a lemma of a ``.v`` file
the entry cites. An entry for an object of a stable-tier module that cites a ``.v`` file must name
them. The other direction holds too: every proof and derivation under ``proofs/`` and
``validation/`` is cited by a docstring or listed in ``UNLINKED`` with the file that names it and
the reason no docstring cites it.
"""

from __future__ import annotations

import ast
import fnmatch
import importlib
import inspect
import re
from pathlib import Path
from types import ModuleType

import chc

ROOT = Path(__file__).resolve().parents[1]
# The package under test: the source tree in a checkout, site-packages where a wheel is tested.
SRC = Path(chc.__file__).resolve().parent
CITED_FILE = re.compile(
    r"(?:proofs/(?:mathcomp/)?|validation/)([A-Za-z0-9_]+\.(?:v|mac|gp|smt2|m|py|input|R))"
    r"|``([A-Za-z0-9_]+\.(?:v|mac|gp|smt2))``"
)
TICKED = re.compile(r"``([A-Za-z0-9_*']+)``")
LEMMA = re.compile(
    r"^\s*(?:Lemma|Theorem|Corollary|Proposition|Fact|Remark)\s+([A-Za-z0-9_']+)", re.MULTILINE
)
# The proofs and derivations; the shell runners beside them are not.
FORMAL_SUFFIXES = {".v", ".mac", ".gp", ".smt2", ".m", ".py", ".input", ".R"}
NAMED_PATH = re.compile(r"\b(?:proofs|validation|docs|tests)/[A-Za-z0-9_./-]+\.[A-Za-z]+\b")
NAMED_OBJECT = re.compile(r"``(chc(?:\.[A-Za-z_][A-Za-z0-9_]*)+)``")

# A proof or derivation no docstring cites: its path, the file that names it (``None`` where none
# does), and why. The named file must mention it, and every path and ``chc`` object the reason
# names must exist. The R and FriCAS checks run by hand, not in CI; their reasons date the last run.
UNLINKED: dict[str, tuple[str | None, str]] = {
    "proofs/action_van_trees.v": (
        "proofs/multivariate_van_trees.v",
        "the scalar action-side van Trees floor the multivariate floor builds on",
    ),
    "proofs/box_projection.v": (
        "proofs/interference_regret.v",
        "the feasibility invariant of ``chc.control.project_box``, used there",
    ),
    "proofs/delay_ball.v": (
        "tests/test_delay.py",
        "the stabilising ball in delay space of ``chc.delay``",
    ),
    "proofs/delay_margin.v": (
        "docs/concepts/certificates.md",
        "the algebraic core of ``chc.delay.delay_margin``, cited by the docs page",
    ),
    "proofs/dither_drift_evalue.v": (
        "docs/adr/0018-a-channel-drift-monitor.md",
        "the algebra of ``chc.gate.channel_drift_evalues`` and ``chc.gate.DriftAlarm``",
    ),
    "proofs/equilibrium_transfer.v": (
        "validation/equilibrium_transfer.mac",
        "the logit equilibrium of ``chc.games`` is order-preserving and perfectly conditioned",
    ),
    "proofs/finite_population_gap.v": (
        "validation/finite_population_gap.mac",
        "behind ``chc.research.deep_galerkin.finite_population_gap_certificate``",
    ),
    "proofs/gamma_benchmark.v": (
        "validation/gamma_benchmark.mac",
        "the calibration of Gamma behind ``chc.uncertainty.gamma_benchmark_certificate``",
    ),
    "proofs/greedy_fill.v": (
        "CHANGELOG.md",
        "the greedy fill is optimal for every prefix-antitone objective; in the changelog only",
    ),
    "proofs/interference_orthogonal.v": (
        "tests/test_regret.py",
        "under interference both channels are debiased; proofs/interference_regret.v times "
        "proofs/orthogonal_control.v",
    ),
    "proofs/mathcomp/ce_explicit_constants_lift.v": (
        None,
        "the MathComp lift of proofs/ce_explicit_constants.v",
    ),
    "proofs/mathcomp/delay_ball_lift.v": (None, "the MathComp lift of proofs/delay_ball.v"),
    "proofs/mathcomp/spectral_circulant_lift.v": (
        None,
        "the MathComp lift of proofs/spectral_circulant.v",
    ),
    "proofs/mathcomp/symbolic_kan_lift.v": (None, "the MathComp lift of proofs/symbolic_kan.v"),
    "proofs/nonlinear_dwr.v": (
        "validation/nonlinear_dwr.mac",
        "behind ``chc.research.deep_galerkin.nonlinear_dwr_certificate``",
    ),
    "proofs/panel_estimator_gate.v": (
        "validation/panel_estimator_gate.mac",
        "what the panel experiment shows of Psi as an estimator",
    ),
    "proofs/plan_decision_weight.v": (
        "CHANGELOG.md",
        "the algebra of ``chc.plan.CausalPlan.decision_weight``; in the changelog only",
    ),
    "proofs/symbolic_kan.v": (
        "tests/test_symbolic.py",
        "what a Kolmogorov-Arnold layer's symbolic extraction identifies",
    ),
    "proofs/time_fold_law.v": ("CHANGELOG.md", "the time-fold law; in the changelog only"),
    "validation/actuator_reparametrisation.mac": (
        "proofs/closed_loop_attribution.v",
        "the actuator-origin dependence the closed-loop attribution starts from",
    ),
    "validation/actuator_reparametrisation.py": (
        None,
        "the numeric cross-check of validation/actuator_reparametrisation.mac",
    ),
    "validation/barrier_far_point_costs.mac": (
        "docs/adr/0169-safeguarded-rounds-keep-the-projection-where-next-states-join.md",
        "the task costs at the far point that the ADR compares",
    ),
    "validation/barrier_feasibility.py": (
        "validation/barrier_feasibility.mac",
        "the numeric cross-check of the derivation",
    ),
    "validation/barrier_lever_units.mac": (
        "docs/adr/0091-the-barrier-reads-each-lever-in-units-of-its-own-largest-action.md",
        "the barrier's audit of ``chc.plan.certify_safety`` in any units of each lever",
    ),
    "validation/bounded_approximator_blind.smt2": (
        "CHANGELOG.md",
        "the SMT route to two bounds of proofs/mean_field_dwr.v; in the changelog only",
    ),
    "validation/c2_dml_remainder.mac": (
        None,
        "the product and square terms of the cross-fit DML remainder, the nuisance rate of "
        "``chc.research.regret.end_to_end_c2_certificate``",
    ),
    "validation/capped_exploration.mac": (
        "proofs/capped_exploration.v",
        "the capped-exploration law the proof formalises",
    ),
    "validation/capped_exploration_t3.smt2": (
        "validation/capped_exploration_schedule.mac",
        "the T = 3 cap certified over the whole box",
    ),
    "validation/closed_loop_attribution.mac": (
        "proofs/closed_loop_attribution.v",
        "the derivation and the numeric anchor of the proof",
    ),
    "validation/clustered_rate_check.R": (
        "CHANGELOG.md",
        "an R check of the G^-1/2 rate of "
        "``chc.research.regret.clustered_lower_bound_certificate``; run by hand, "
        "last on 2026-12-08",
    ),
    "validation/clustered_van_trees.mac": (
        "proofs/clustered_van_trees.v",
        "the clustered van Trees floor the proof formalises",
    ),
    "validation/congestion_contraction.py": (
        "validation/congestion_contraction.mac",
        "the numeric cross-check of the derivation",
    ),
    "validation/cross_cluster_hac.mac": (
        "CHANGELOG.md",
        "the HAC constant of ``chc.research.regret.cross_cluster_mixing_certificate``; "
        "in the changelog only",
    ),
    "validation/cvar_weighted_closed_forms.mac": (
        "tests/test_cvar_allocation.py",
        "the weighted closed forms of ``chc.allocation.cvar_allocate``",
    ),
    "validation/delay_chain.mac": (
        "src/chc/delay.py",
        "the chain's moments; the module docstring breaks the path across a line",
    ),
    "validation/descent_stop_on_residual.mac": (
        None,
        "the stopping rule of ``chc.control._descend`` on the residual of "
        "``chc.control._first_order_residual``, "
        "docs/adr/0097-a-plan-reads-its-first-order-check-on-its-face.md",
    ),
    "validation/discount_dlm.mac": (
        "docs/adr/0022-a-discount-dynamic-linear-model.md",
        "the identities the docstrings of ``chc.dlm`` state",
    ),
    "validation/envelope_nonconvexity.gp": (
        "tests/test_response.py",
        "the envelope's nonconvexity at 80 digits",
    ),
    "validation/envelope_on_interval.mac": (
        "tests/test_response.py",
        "the concave envelope of an S-curve on an interval, ``chc.response``",
    ),
    "validation/equilibrium_transfer.mac": (
        "proofs/equilibrium_transfer.v",
        "the derivation the proof formalises",
    ),
    "validation/equilibrium_transfer.py": (
        "validation/equilibrium_transfer.mac",
        "the numeric cross-check of the derivation",
    ),
    "validation/exact_tube.mac": ("tests/test_exact_tube.py", "the tube's exact 0.95 radius"),
    "validation/fold_cut_duality.mac": (
        "proofs/fold_cut_duality.v",
        "the derivation the proof formalises",
    ),
    "validation/gamma_benchmark.mac": (
        "tests/test_gamma_benchmark.py",
        "the closed forms of ``chc.uncertainty.gamma_benchmark_certificate``",
    ),
    "validation/gamma_star_units.mac": (
        "tests/test_plan.py",
        "``chc.barrier.barrier_gamma_star`` in any units",
    ),
    "validation/gcm_in_sample_shrink.mac": (
        "tests/test_independence.py",
        "the in-sample shrink of ``chc.independence.gcm_test``",
    ),
    "validation/geo_spread.mac": (
        "docs/adr/0047-the-geos-spread-by-the-marginal-likelihood.md",
        "Fisher's identity for the slope ``chc.dlm.fit_geo_spread`` reads",
    ),
    "validation/goal_seek.mac": (
        "tests/test_goal_seek.py",
        "the closed forms of ``chc.allocation.budget_for``",
    ),
    "validation/hat_stiffness.mac": (
        None,
        "the stiffness stencil of ``chc.research.galerkin.poisson_1d``",
    ),
    "validation/interference_regret.mac": (
        None,
        "the derivation behind ``chc.research.regret.interference_regret_certificate`` and "
        "proofs/interference_regret.v",
    ),
    "validation/kantorovich_ot.m": (
        None,
        "the glpk optimum tests/test_matching.py holds ``chc.matching.sinkhorn`` to",
    ),
    "validation/koopman_bilinear_closure.mac": (
        "tests/test_koopman.py",
        "a linear lift of ``chc.research.koopman.KoopmanModel`` does not close",
    ),
    "validation/lqr_care.gp": (
        None,
        "the scalar root of validation/lqr_care.mac at 50 digits, ``chc.lqr.continuous_lqr``",
    ),
    "validation/lqr_care.input": (
        None,
        "the FriCAS check of the scalar root of validation/lqr_care.mac; run by hand, "
        "last on 2026-12-08",
    ),
    "validation/lqr_care.m": (
        None,
        "the Octave check of ``chc.lqr.continuous_lqr`` against validation/lqr_care.mac",
    ),
    "validation/lqr_care.mac": (
        "validation/ce_explicit_constants.mac",
        "the reference for ``chc.lqr.continuous_lqr``",
    ),
    "validation/marketplace_interference.m": (
        None,
        "driver conservation and the backdoor adjustment behind ``chc.marketplace``",
    ),
    "validation/marketplace_tilt.mac": (
        "src/chc/marketplace.py",
        "the tilt of ``chc.marketplace.pessimistic_equilibrium_allocation``, cited in a comment",
    ),
    "validation/matrix_exp.mac": (
        None,
        "the exact exponential of ``chc.splitting.exact_linear_flow``",
    ),
    "validation/matrix_ratio_moment.mac": (
        "proofs/matrix_ratio_moment.v",
        "the derivation the proof formalises",
    ),
    "validation/miss_rate_alarm.mac": (
        "tests/test_gate_conformal.py",
        "the two laws of ``chc.gate.MissRateAlarm``",
    ),
    "validation/misspec_power.mac": (
        "tests/misspecification/_misspec_counts.py",
        "the binomial floors of the misspecification tests",
    ),
    "validation/normalised_weights_bias.mac": (
        "tests/test_evaluation.py",
        "the first-order bias of weights normalised to mean one",
    ),
    "validation/partial_corr_t.mac": (
        "tests/test_independence.py",
        "the exact t of ``chc.independence.partial_corr_test``",
    ),
    "validation/persistent_noise_bias.mac": (
        "docs/adr/0064-noise-that-persists-is-read-not-removed.md",
        "the fitted channel's bias under persistent noise",
    ),
    "validation/perturbation_second_order.mac": (
        "tests/test_adjoint.py",
        "the second-order term of ``chc.adjoint.perturbation_cost_weights``",
    ),
    "validation/planner_oracles.mac": (
        "tests/test_plan_oracles.py",
        "the closed forms the planner is tested against",
    ),
    "validation/port_hamiltonian_lyapunov.mac": (
        "proofs/port_hamiltonian_lyapunov.v",
        "the derivation the proof formalises",
    ),
    "validation/projected_newton_round_sir.py": (
        "validation/projected_newton_round.mac",
        "exports the matrix of the derivation's part (5) from the library; not a check",
    ),
    "validation/space_time_folds.m": (
        "tests/test_space_time_folds.py",
        "the Kronecker structure of ``chc.network_causal.panel_covariance``",
    ),
    "validation/switchback_design_variance.mac": (
        "tests/test_switchback_design.py",
        "the design standard error of ``chc.switchback.read_switchback``",
    ),
    "validation/switchback_pilot.mac": (
        "docs/adr/0020-an-internal-pilot-for-a-switchback.md",
        "the internal pilot behind ``chc.switchback.restate_mde``",
    ),
    "validation/symbolic_kan.mac": (
        "proofs/symbolic_kan.v",
        "the derivation the proof formalises",
    ),
    "validation/synthetic_control_nnls.mac": (
        "docs/adr/0027-inference-for-a-synthetic-control.md",
        "the reduction of ``chc.scm._scm_weights`` to one NNLS",
    ),
    "validation/time_fold_law.mac": (
        "proofs/time_fold_law.v",
        "the derivation the proof formalises",
    ),
    "validation/time_units.mac": (
        "tests/test_cross_module_invariants.py",
        "a period in other units moves no step of the plan",
    ),
    "validation/tube_lever_units.mac": (
        "docs/adr/0087-the-tube-prices-each-lever-s-error-at-its-own-largest-action.md",
        "the tube's rate error in any units of each lever",
    ),
    "validation/wasserstein_dro.m": (
        None,
        "the W1 worst case that the docstring of ``chc.uncertainty.WassersteinPenalty`` "
        "contrasts the penalty with",
    ),
    "validation/wasserstein_dro.mac": (
        None,
        "the W1 worst case that the docstring of ``chc.uncertainty.WassersteinPenalty`` "
        "contrasts the penalty with",
    ),
}


def _lemmas() -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for proof in (ROOT / "proofs").rglob("*.v"):
        for name in LEMMA.findall(proof.read_text()):
            names.setdefault(name, set()).add(proof.name)
    return names


def _cited(doc: str, lemmas: dict[str, set[str]]) -> set[str]:
    files = {a or b for a, b in CITED_FILE.findall(doc)}
    if "Rocq" in doc or "proofs" in doc:
        for tick in TICKED.findall(doc):
            # ``u*`` is an optimum, ``msm_inflation_*`` a family of lemmas
            matched = fnmatch.filter(lemmas, tick) if "_" in tick.rstrip("*") else [tick]
            for name in matched:
                files |= lemmas.get(name, set())
    return files


def citations() -> dict[str, set[str]]:
    """``chc.<module>.<qualname>``, or ``chc.<module>`` for a module docstring, to its files."""
    lemmas = _lemmas()
    found: dict[str, set[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        module = ".".join(("chc", *path.relative_to(SRC).with_suffix("").parts))
        tree = ast.parse(path.read_text())

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = f"{prefix}.{child.name}"
                    files = _cited(ast.get_docstring(child) or "", lemmas)
                    if files:
                        found[name] = files
                    visit(child, name)

        files = _cited(ast.get_docstring(tree) or "", lemmas)
        if files:
            found[module] = files
        visit(tree, module)
    return found


def links() -> dict[str, tuple[Path, dict]]:
    """Every ``FORMAL_LINKS`` entry, with the test file that holds it."""
    out: dict[str, tuple[Path, dict]] = {}
    for path in sorted((ROOT / "tests").glob("test_formal_*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            else:
                continue
            if "FORMAL_LINKS" in names and node.value is not None:
                for target, entry in ast.literal_eval(node.value).items():
                    assert target not in out, f"{target} is linked twice"
                    out[target] = (path, entry)
    return out


def _functions(path: Path) -> dict[str, str]:
    """Every function of a test file, by name, to its source."""
    text = path.read_text()
    return {
        n.name: ast.get_source_segment(text, n) or ""
        for n in ast.walk(ast.parse(text))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _test_names(path: Path) -> set[str]:
    return {name for name in _functions(path) if name.startswith("test_")}


def _resolve(path: Path, test: str) -> tuple[Path, str]:
    """A linked test is a name in the linking file, or ``<file>.py::<name>`` under ``tests/``."""
    if "::" in test:
        file, name = test.split("::")
        return ROOT / "tests" / file, name
    return path, test


def _reach(path: Path, name: str) -> str:
    """The test's source and that of the file's private helpers it calls, three calls deep."""
    functions, seen, frontier, text = _functions(path), {name}, [name], ""
    for _ in range(4):
        bodies = [functions.get(f, "") for f in frontier]
        text += "".join(bodies)
        frontier = [
            f
            for f in functions
            if f.startswith("_")
            and f not in seen
            and any(re.search(rf"\b{f}\b", b) for b in bodies)
        ]
        seen.update(frontier)
    return text


def _aliases(path: Path, name: str) -> set[str]:
    """``name`` and whatever the test file imports it as."""
    found = {name}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            found |= {a.asname for a in node.names if a.name == name and a.asname}
    return found


def _module_of(target: str) -> ModuleType:
    """The longest importable prefix of ``chc.<module>.<qualname>``."""
    parts = target.split(".")
    for end in range(len(parts), 1, -1):
        try:
            return importlib.import_module(".".join(parts[:end]))
        except ImportError:
            continue
    raise AssertionError(f"{target}: no importable module")


def _reaches(path: Path, test: str, names: list[str]) -> bool:
    file, name = _resolve(path, test)
    body = _reach(file, name.split("[")[0])
    spelled = set().union(*(_aliases(file, n) for n in names))
    return any(re.search(rf"\b{re.escape(n)}\b", body) for n in spelled)


def _defined(module: ModuleType) -> list[str]:
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_") and getattr(value, "__module__", None) == module.__name__
    ]


def test_every_cited_file_exists() -> None:
    present = {p.name for p in (ROOT / "proofs").rglob("*.v")}
    present |= {p.name for p in (ROOT / "validation").iterdir()}
    missing = {
        target: sorted(files - present) for target, files in citations().items() if files - present
    }
    assert not missing, missing


def test_every_citation_has_a_link() -> None:
    cited, linked = citations(), links()
    unlinked = sorted(set(cited) - set(linked))
    assert not unlinked, f"cited without a linking test: {unlinked}"
    stale = sorted(set(linked) - set(cited))
    assert not stale, f"linked but no longer cites a proof or derivation: {stale}"
    moved = {
        target: (sorted(cited[target]), sorted(entry["cites"]))
        for target, (_, entry) in linked.items()
        if set(entry["cites"]) != cited[target]
    }
    assert not moved, f"the cited files changed; revisit the link: {moved}"


def test_every_link_names_tests_that_exist_or_a_reason() -> None:
    for target, (path, entry) in links().items():
        tests = entry.get("tests", ())
        if not tests:
            assert entry.get("reason"), f"{target}: neither tests nor a reason"
            continue
        absent = [
            test
            for test in tests
            if _resolve(path, test)[1] not in _test_names(_resolve(path, test)[0])
        ]
        assert not absent, f"{target}: {absent} not in {path.name}"


def test_every_linked_test_reaches_its_object() -> None:
    """A link is worth its name only where a test drives the cited code: one of the listed tests,
    with the private helpers of its file it calls, names the object (or imports it under another
    name). A module is reached through any name of its ``__all__``; a class or helper through
    ``via``, a function of its module whose source names it (the function that returns the class,
    the caller of the helper), or a tuple of them, each one's source naming the next and the last
    one's naming the object (a public function and the private one that does its work)."""
    unreached: dict[str, tuple[str, ...]] = {}
    for target, (path, entry) in links().items():
        tests = entry.get("tests", ())
        module = _module_of(target)
        leaf = target.rsplit(".", 1)[-1]
        if module.__name__ == target:
            names = list(getattr(module, "__all__", None) or _defined(module))
        else:
            names = [leaf]
        if "via" in entry:
            hops = (entry["via"],) if isinstance(entry["via"], str) else entry["via"]
            for hop, named in zip(hops, (*hops[1:], leaf), strict=True):
                assert re.search(
                    rf"\b{re.escape(named)}\b", inspect.getsource(getattr(module, hop))
                ), f"{target}: {hop} does not name {named}"
            names.append(hops[0])
        if tests and not any(_reaches(path, test, names) for test in tests):
            unreached[target] = tests
    assert not unreached, unreached


def formal_files() -> set[str]:
    """Every proof and derivation under ``proofs/`` and ``validation/``, from the root."""
    return {
        path.relative_to(ROOT).as_posix()
        for folder in ("proofs", "validation")
        for path in (ROOT / folder).rglob("*")
        if path.suffix in FORMAL_SUFFIXES and path.is_file()
    }


def _exists(name: str) -> bool:
    found: object = _module_of(name)
    for part in name.removeprefix(getattr(found, "__name__", "")).split(".")[1:]:
        if not hasattr(found, part):
            return False
        found = getattr(found, part)
    return True


def _stable_modules() -> set[str]:
    """The modules of the stable row of the tier table in ``docs/api/index.md``."""
    table = (ROOT / "docs" / "api" / "index.md").read_text()
    row = re.search(r"^\| \*\*stable\*\* \|([^|]*)\|", table, re.MULTILINE)
    assert row, "docs/api/index.md has no stable row"
    return set(re.findall(r"`([a-z_]+)`", row.group(1)))


def test_every_proof_and_derivation_is_cited_or_listed() -> None:
    cited = set().union(*citations().values())
    files = formal_files()
    uncited = {path for path in files if path.rsplit("/", 1)[-1] not in cited}
    unlisted = sorted(uncited - set(UNLINKED))
    assert not unlisted, f"neither cited by a docstring nor in UNLINKED: {unlisted}"
    stale = sorted(set(UNLINKED) - uncited)
    assert not stale, f"in UNLINKED but cited by a docstring, or missing: {stale}"


def test_every_unlinked_reason_holds() -> None:
    wrong: dict[str, list[str]] = {}
    for path, (named_by, reason) in UNLINKED.items():
        problems = [] if reason else ["no reason"]
        if named_by is not None:
            text = (ROOT / named_by).read_text() if (ROOT / named_by).is_file() else ""
            if not re.search(rf"\b{re.escape(Path(path).name)}\b", text):
                problems.append(f"{named_by} does not name it")
        problems += [f"no {p}" for p in NAMED_PATH.findall(reason) if not (ROOT / p).is_file()]
        problems += [f"no {o}" for o in NAMED_OBJECT.findall(reason) if not _exists(o)]
        if problems:
            wrong[path] = problems
    assert not wrong, wrong


def test_every_named_lemma_is_in_a_cited_proof() -> None:
    proofs = {path.name: path for path in (ROOT / "proofs").rglob("*.v")}
    stable = _stable_modules()
    absent: dict[str, list[str]] = {}
    unnamed: list[str] = []
    for target, (_, entry) in links().items():
        cited = [proofs[c] for c in entry["cites"] if c in proofs]
        stated = set().union(*(LEMMA.findall(path.read_text()) for path in cited))
        if missing := sorted(set(entry.get("lemmas", ())) - stated):
            absent[target] = missing
        if cited and target.split(".")[1] in stable and not entry.get("lemmas"):
            unnamed.append(target)
    assert not absent, f"not a lemma of the proofs the entry cites: {absent}"
    assert not unnamed, f"stable-tier, cites a proof, names no lemma: {sorted(unnamed)}"
