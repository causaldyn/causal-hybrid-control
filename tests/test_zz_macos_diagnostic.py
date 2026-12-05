"""Temporary: what the gate reads on macOS where the first action is in units of 1e-3."""

import sys

import numpy as np
import pytest

import test_misspecification as T


@pytest.mark.skipif(sys.platform != "darwin", reason="a diagnostic for macOS only")
def test_print_the_gate_in_other_units(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    cost = T.misspecification_cost

    def keep(plan, reference, alternative, **kw):
        seen.append((plan, reference, alternative))
        return cost(plan, reference, alternative, **kw)

    monkeypatch.setattr(T, "misspecification_cost", keep)
    rows = []
    for states, lever in [((1.0, 1.0), 1.0), ((1.0, 1.0), 1e-3)]:
        g = T._gate_in.__wrapped__(states, lever, True)
        plan = seen[-1][0]
        rows.append(
            f"lever={lever} p={g.p_value!r} cost={g.cost!r} noise={g.noise!r} unseen={g.unseen} "
            f"status={plan.solver_status} iters={plan.solver_iterations} task={plan.task_cost!r} "
            f"u0={np.asarray(plan.actions)[0].tolist()} "
            f"traj_end={np.asarray(plan.trajectory)[-1].tolist()}"
        )
    pytest.fail("\n".join(rows))
