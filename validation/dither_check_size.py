"""The size of :class:`chc.decision.DitherCheck` as the dither weakens, and the Anderson-Rubin test
on the same logs as its oracle.

The world is the size test's (``tests/misspecification/test_misspec_dither.py``) with the draw's
strength free: the plant ``x' = a x + b u + c w + sg e``, its logger ``u = d w + s eta``, ``w`` a
column the logger reads and the plant does not, ``eta`` the draw, both drawn afresh, at
``a = 0.9``, ``b = 0.5``, ``c = 0``, ``d = sg = 1``, over 100 units and 6 periods, 500
transitions. The panel logs the draw the logger added, ``s eta``; at ``s = 1`` the logs are the
size test's. The graph says nothing confounds the lever, and at ``c = 0`` it is right: the adjusted
and the instrumented fits read one channel, ``b``. ``w`` moves the lever beyond the state and the
draw, so the check is tested, not void, at every ``s``. Log ``r`` of a strength is
``numpy.random.default_rng(r)``: the units' first states, then each period
``standard_normal((3, 100))`` for ``(w, eta, e)``. ``prescribe`` plans a 5-step tracking plan with
``dither="draw"`` and reads the check's p-value; a log the check refuses is counted apart.

The check refuses a draw only where the instrumented moment has no rank: a relevance at most
``chc._units.ROUNDING`` eps (:attr:`DitherCheck.relevance`). A relevance is a correlation, so the
draw's scale does not enter it, and a draw the logger never used reads the sample's own
correlation, about ``n^-1/2``, far above that cut: every ``s > 0`` is admitted. ``s = 0``, a
column of zeros, is the strength below, refused on 1,966 of 2,000 logs; on the other 34 the spline
nuisance's first stage read the zeros as relevant, and with ``nuisance_knots=None`` the five such
logs among the first 300 were refused.

``--oracle`` runs without the library, in a scratch environment holding ``ivmodels`` 0.10.0
(Londschien, arXiv:2508.12474), on the same logs rebuilt with NumPy alone. Its Anderson-Rubin
test, the draw the instrument, the state and a constant exogenous, ``chi2`` critical values, is
read twice: at the true channel ``b``, where its size is the level at any strength, and at the
adjusted channel, least squares of ``x'`` on a constant, ``x`` and ``u``, the score form of the
check's question, whether the adjusted channel satisfies the draw's moment.

Run, the check (an hour on three workers; rates only):
    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu uv run --frozen python validation/dither_check_size.py \\
        --out check.json
the oracle:
    uv run --no-project --with ivmodels==0.10.0 python -I validation/dither_check_size.py \\
        --oracle --out oracle.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

A, B, C, D, SG = 0.9, 0.5, 0.0, 1.0, 1.0
UNITS, PERIODS, LEVEL = 100, 6, 0.05  # LEVEL: chc.decision._DITHER_ALPHA
STRENGTHS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.001, 0.0)


def _columns(s: float, seed: int) -> dict[str, np.ndarray]:
    """One log's rows, ``(PERIODS, UNITS)`` each, in NumPy alone."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, UNITS)
    rows: dict[str, list[np.ndarray]] = {"x": [], "incentive": [], "draw": []}
    for _ in range(PERIODS):
        w, eta, e = rng.standard_normal((3, UNITS))
        u = D * w + s * eta
        for name, value in zip(rows, (x, u, s * eta), strict=True):
            rows[name].append(value)
        x = A * x + B * u + C * w + SG * e
    return {name: np.stack(value) for name, value in rows.items()}


def _rate(count: int, logs: int) -> dict[str, float]:
    rate = count / logs if logs else math.nan
    return {"size": rate, "mc_se": math.sqrt(rate * (1.0 - rate) / logs) if logs else math.nan}


def _one_log(s: float, seed: int) -> tuple[float | None, float | None, str | None]:
    """The check's p-value and smallest relevance on one log, or the refusal's message."""
    import logging

    from chc import CausalGraph, Lever, Panel, Target, prescribe
    from chc.decision import DecisionError

    logging.getLogger("chc").setLevel(logging.ERROR)
    columns = _columns(s, seed)
    frame = {name: value.ravel() for name, value in columns.items()}
    frame["unit"] = np.tile(np.arange(UNITS), PERIODS)
    frame["time"] = np.repeat(np.arange(PERIODS), UNITS)
    try:
        check = prescribe(
            Panel.from_frame(frame, unit="unit", time="time", seed=0),
            levers=[Lever("incentive", lo=-2.0, hi=2.0, unit_cost=0.05)],
            target=Target("x", value=1.0),
            adjustment=CausalGraph.from_edges([("incentive", "x")]),
            horizon=5,
            dt=1.0,
            dither="draw",
        ).dither_check
    except DecisionError as refusal:
        return None, None, str(refusal)
    if check is None or check.contrast is None:
        raise RuntimeError(f"log {seed} at s = {s} read no contrast: {check}")
    return check.contrast.p_value, min(check.relevance), None


def _check(logs: int, workers: int) -> dict[str, Any]:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import jax

    from chc.decision import _DITHER_ALPHA

    if _DITHER_ALPHA != LEVEL:
        raise RuntimeError(f"the check's level is {_DITHER_ALPHA}, not {LEVEL}")
    cells = []
    context = multiprocessing.get_context("spawn")  # JAX does not survive a fork
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for s in STRENGTHS:
            out = list(pool.map(_one_log, [s] * logs, range(logs), chunksize=8))
            p = np.array([p for p, _, _ in out if p is not None])
            relevance = np.array([r for _, r, _ in out if r is not None])
            refusals = sorted({message for _, _, message in out if message is not None})
            cells.append(
                {
                    "s": s,
                    "tested": int(p.size),
                    "refused": logs - int(p.size),
                    "refusals": refusals,
                    "rejected": int(np.sum(p <= LEVEL)),
                    **_rate(int(np.sum(p <= LEVEL)), int(p.size)),
                    "relevance_quartiles": (
                        np.quantile(relevance, [0.25, 0.5, 0.75]).tolist() if p.size else None
                    ),
                    "p_values": p.tolist(),
                }
            )
            print(json.dumps({k: v for k, v in cells[-1].items() if k != "p_values"}), flush=True)
    return {"x64": bool(jax.config.jax_enable_x64), "level": LEVEL, "logs": logs, "cells": cells}


def _oracle(logs: int) -> dict[str, Any]:
    from ivmodels.tests import anderson_rubin_test

    cells = []
    for s in STRENGTHS:
        if s == 0.0:
            continue  # the check refuses it, and the AR test has no instrument there
        at_truth, at_adjusted = [], []
        for seed in range(logs):
            columns = _columns(s, seed)
            # transitions: the state, lever and draw at t against the state at t + 1
            x, u, z = (columns[name][:-1].ravel() for name in ("x", "incentive", "draw"))
            y = columns["x"][1:].ravel()
            design = np.column_stack([np.ones_like(x), x, u])
            adjusted = np.linalg.lstsq(design, y, rcond=None)[0][2]
            for beta, sink in ((B, at_truth), (adjusted, at_adjusted)):
                _, p = anderson_rubin_test(
                    z[:, None], u[:, None], y, np.array([beta]), C=x[:, None]
                )
                sink.append(float(p))
        cells.append(
            {
                "s": s,
                "at_truth": _rate(int(np.sum(np.array(at_truth) <= LEVEL)), logs),
                "at_adjusted": _rate(int(np.sum(np.array(at_adjusted) <= LEVEL)), logs),
                "p_values_at_adjusted": at_adjusted,
            }
        )
        print(json.dumps({k: v for k, v in cells[-1].items() if not k.startswith("p_")}))
    return {"level": LEVEL, "logs": logs, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--logs", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = _oracle(args.logs) if args.oracle else _check(args.logs, args.workers)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
