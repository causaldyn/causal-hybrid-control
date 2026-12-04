"""The private names of :mod:`chc.dlm` that mixdyn's lift path imports stay, as mixdyn calls them.

``mixdyn.models.dlm_lift`` imports the six functions below by name, and ``mixdyn.models`` imports
that module, so renaming one, or changing the arguments mixdyn passes it by position, breaks
``import mixdyn.models`` on every install that resolves this release. mixdyn's floor on this
package has no cap, so this test fails here first: a change to one of these names is a change to
mixdyn's lift path, made together with mixdyn's.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from chc import dlm

# each name, and the leading parameters mixdyn passes it by position
LIFT_PATH = {
    "_convergence": ("states", "variance"),
    "_path_covariance": ("back", "smoothed", "cs", "times"),
    "_reflected_orbit": ("mean", "offset", "velocity", "sign", "cov"),
    "_structure": ("model",),
    "_transitions": ("fit",),
    "_unit_filter": ("g", "design", "observed", "first_cov", "w"),
}


@pytest.mark.parametrize(("name", "leading"), LIFT_PATH.items(), ids=list(LIFT_PATH))
def test_mixdyn_s_lift_path_finds_its_private_dlm_name(name: str, leading: tuple[str, ...]) -> None:
    function = getattr(dlm, name)
    parameters = list(inspect.signature(function).parameters.values())
    assert tuple(p.name for p in parameters[: len(leading)]) == leading
    assert all(p.default is inspect.Parameter.empty for p in parameters[: len(leading)])
    assert all(p.default is not inspect.Parameter.empty for p in parameters[len(leading) :])


def test_mixdyn_s_lift_path_reads_the_structure_s_evolution_and_regression() -> None:
    assert {"evolution", "regression"} <= {f.name for f in dataclasses.fields(dlm._Structure)}
