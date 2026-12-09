"""prescribe(dither=): the plan's channel against the one the logged draw instruments.

The plant is ``x' = 0.9 x + 0.5 u + c w + e``, its logger ``u = d w + s eta``: ``w`` the column a
graph may leave out, ``s eta`` the logged draw, all drawn afresh, or ``w`` AR(``persistence``) of
unit variance; ``s`` is 1 but where a test says otherwise. The check adds a fit and a reading; it
moves nothing the plan was made from.
"""

from __future__ import annotations

import logging
import math
import re

import numpy as np
import pytest

from chc import CausalGraph, Lever, Panel, Target, prescribe
from chc.decision import Constraint, DecisionError, DitherCheck, Driver

TRUE = CausalGraph.from_edges([("promo", "incentive"), ("promo", "x"), ("incentive", "x")])
EMPTY = CausalGraph.from_edges([("incentive", "x")])  # says nothing confounds the lever
LEVER = Lever("incentive", lo=-2.0, hi=2.0, unit_cost=0.05)


def _logs(
    c: float,
    d: float,
    seed: int,
    units: int = 100,
    periods: int = 6,
    persistence: float = 0.0,
    s: float = 1.0,
) -> Panel:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, units)
    # drawn only where the column persists, so the stream of a fresh one is the one it always was
    w = rng.standard_normal(units) if persistence else np.zeros(units)
    names = ("unit", "time", "x", "incentive", "promo", "draw", "rule")
    rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for t in range(periods):
        fresh, eta, e = rng.standard_normal((3, units))
        w = persistence * w + math.sqrt(1.0 - persistence**2) * fresh
        u = d * w + s * eta
        for name, value in zip(
            names, (np.arange(units), np.full(units, t), x, u, w, s * eta, 0.5 * x), strict=True
        ):
            rows[name].append(value)
        x = 0.9 * x + 0.5 * u + c * w + e
    frame = {name: np.concatenate(value) for name, value in rows.items()}
    return Panel.from_frame(frame, unit="unit", time="time", seed=0)


def _prescribe(panel: Panel, graph, **kwargs):
    return prescribe(
        panel,
        levers=[LEVER],
        target=Target("x", value=1.0),
        adjustment=graph,
        horizon=5,
        dt=1.0,
        **kwargs,
    )


CONFOUNDED = _logs(c=0.8, d=1.0, seed=1003)


@pytest.fixture(scope="module")
def pair():
    return _prescribe(CONFOUNDED, EMPTY), _prescribe(CONFOUNDED, EMPTY, dither="draw")


def test_dither_moves_nothing_the_plan_reads(pair) -> None:
    plain, checked = pair
    assert plain.dither_check is None
    assert checked.dither_check is not None
    np.testing.assert_array_equal(
        np.asarray(plain.schedule.magnitudes), np.asarray(checked.schedule.magnitudes)
    )
    # the record carries the check and the draw it was asked for, and every other key as before
    plain_record, checked_record = plain.to_json(), checked.to_json()
    assert plain_record["dither_check"] is None
    assert checked_record["dither_check"]["dither"] == ["draw"]
    assert (plain_record["inputs"]["dither"], checked_record["inputs"]["dither"]) == (None, "draw")
    for record in (plain_record, checked_record):
        del record["dither_check"]
        del record["inputs"]["dither"]
    assert plain_record == checked_record
    for part in ("drift", "channel"):
        np.testing.assert_array_equal(
            np.asarray(getattr(plain.model_fit.residual, part)),
            np.asarray(getattr(checked.model_fit.residual, part)),
        )
    lines = [line for line in checked.report().splitlines() if "dither check" not in line]
    assert lines == plain.report().splitlines()


def test_the_report_reads_each_carried_certificate_as_its_claim(pair) -> None:
    """The report's claims section has a line for each certificate the prescription carries, in
    order, with its claim's use: the dither check whose contrast rejects the plan's channel reads
    refused there, and gives the reason."""
    checked = pair[1]
    plan = checked.plan
    carried = [
        checked.certificate,
        plan,
        None if plan is None else plan.safety,
        checked.logger_check,
        checked.dither_check,
    ]
    carried = [item for item in carried if item is not None]
    report = checked.report()
    section = report[report.index("## Claims") : report.index("## Provenance")]
    lines = [line for line in section.splitlines() if line.startswith("- ")]
    named = re.findall(r"^- [\w' ]+ \(`(\w+)`\)", section, re.MULTILINE)
    assert named == [type(item).__name__ for item in carried]
    for line, item in zip(lines, carried, strict=True):
        assert f"**{item.claim().decision_use}" in line
    assert "**refused (the contrast rejects the plan's channel, p = " in lines[-1]


def test_a_planted_confounder_is_rejected(pair, caplog) -> None:
    check = pair[1].dither_check
    assert isinstance(check, DitherCheck)
    assert check.status == "tested"
    assert check.dither == ("draw",)
    assert check.contrast is not None
    assert check.contrast.p_value <= 0.05
    assert check.contrast.cost > 0.0
    assert check.share > 0.0
    assert check.relevance
    assert min(check.relevance) > 0.5
    assert "**the plan's channel is not the one the draw ['draw'] instruments**" in (
        pair[1].report()
    )
    with caplog.at_level(logging.WARNING, logger="chc"):
        _prescribe(CONFOUNDED, EMPTY, dither=["draw"])
    events = [r for r in caplog.records if getattr(r, "chc_event", None) == "dither"]
    assert len(events) == 1
    assert events[0].levelno == logging.WARNING
    assert events[0].status == "tested"


def test_the_adjusted_graph_is_tested_not_void() -> None:
    check = _prescribe(CONFOUNDED, TRUE, dither="draw").dither_check
    assert check.status == "tested"
    assert check.contrast is not None
    assert check.contrast.p_value > 0.05


@pytest.mark.parametrize("integrator", ["euler", "rk4"])
def test_a_persistent_covariate_the_graph_holds_leaves_both_fits_one_drift(integrator) -> None:
    """A promotion AR(0.9) that the logger reads and that pushes the state leans on the state, since
    its past pushed it: over these logs' five transitions a unit the drift's slope on the state
    alone reads 0.154 of its push beside the true -0.1 (``validation/dither_persistence.mac``). The
    plan's fit holds the promotion's push in its drift; up to 1.3.1 the instrumented fit held
    nothing, read that lean, and the contrast rejected the true graph at p = 0 on every seed
    0 to 2, under either integrator. It holds the adjustment set's push as the plan's fit does,
    so both read one drift, and the contrast is left the channels' difference."""
    result = _prescribe(
        _logs(c=0.8, d=1.0, seed=2, units=400, persistence=0.9),
        TRUE,
        dither="draw",
        integrator=integrator,
    )
    check = result.dither_check
    assert isinstance(check, DitherCheck)
    assert check.status == "tested"
    assert check.contrast is not None
    planned = np.asarray(result.model_fit.residual.drift)
    instrumented = np.asarray(check.instrumented.residual.drift)
    assert planned[0, 1] == pytest.approx(-0.1, abs=0.02)
    # the lean is 0.154; what is left is the channels' sampling difference
    assert abs(instrumented[0, 1] - planned[0, 1]) < 0.01
    assert check.contrast.p_value > 0.05


def test_a_logger_of_the_state_and_its_draw_alone_is_void() -> None:
    # d = 0: the lever is the draw, so the plan's fit, on the states alone, is the draw's own
    result = _prescribe(_logs(c=0.5, d=0.0, seed=3), EMPTY, dither="draw")
    check = result.dither_check
    assert isinstance(check, DitherCheck)
    assert check.status == "void"
    assert check.contrast is None
    assert np.isfinite(check.share)
    assert "dither check: void, the logger read nothing but the state" in result.report()


@pytest.mark.parametrize(
    ("dither", "kwargs", "message"),
    [
        ([], {}, "names no column"),
        (["draw", "draw"], {}, "more than once"),
        ("incentive", {}, "as the draw and as a lever"),
        ("x", {}, "as the draw and as a lever"),
        ("draw", {"adjustment": ["draw"]}, "adjustment set"),
        ("draw", {"adjustment": []}, "asserted empty adjustment set"),
        (
            "draw",
            {"constraints": [Constraint("x", hi=3.0)], "hold_constraints": True},
            "hold_constraints",
        ),
        ("draw", {"drivers": [Driver("promo", forecast=np.zeros(6))]}, "with drivers"),
    ],
)
def test_dither_refusals(dither, kwargs, message) -> None:
    graph = kwargs.pop("adjustment", EMPTY)
    with pytest.raises(DecisionError, match=message):
        _prescribe(CONFOUNDED, graph, dither=dither, **kwargs)


def test_dither_names_a_column_the_panel_has() -> None:
    with pytest.raises(KeyError, match="nowhere"):
        _prescribe(CONFOUNDED, EMPTY, dither="nowhere")


def test_dither_refuses_a_lever_that_follows_its_logged_rule() -> None:
    graph = CausalGraph.from_edges([("incentive", "x"), ("rule", "x")])
    with pytest.raises(DecisionError, match="follow the rule of the state"):
        prescribe(
            CONFOUNDED,
            levers=[LEVER, Lever("rule", lo=-2.0, hi=2.0, unit_cost=0.05)],
            target=Target("x", value=1.0),
            adjustment=graph,
            horizon=5,
            dt=1.0,
            dither="draw",
        )


@pytest.mark.parametrize("seed", [125, 144, 175, 178, 236])
def test_a_draw_of_zeros_is_refused(seed: int) -> None:
    # s = 0: the logger never draws, and the draw is logged as a column of zeros. Under the spline
    # nuisance these logs read relevances of 0.01 to 0.11 from rounding and were tested.
    with pytest.raises(DecisionError, match=r"relevances \[0\.0, 0\.0\]"):
        _prescribe(_logs(c=0.0, d=1.0, seed=seed, s=0.0), EMPTY, dither="draw")
