"""scripts/perf_table.py: the table is written from a session's record alone, and no row runs while
the readiness gate is red.

The script is the deliverable, so the test drives the file itself rather than a copy of it. No
row is timed here: the record is written by hand, and the gate and the launcher are replaced.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _load_script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "perf_table.py"
    spec = importlib.util.spec_from_file_location("perf_table", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


perf = _load_script()


def _process(row: str, k: int, work: dict[str, Any], first: float, steady, control, peak_mib):
    return {
        "round": k,
        "row": row,
        "work": work,
        "first_seconds": first,
        "steady_seconds": steady,
        "control_seconds": control,
        "resident_kib": {"inputs": 100 * 1024, "peak": peak_mib * 1024},
        "affinity": [2],
        "x64": False,
        "blas": "scipy-openblas 0.3.30",
    }


def _session(measured: bool, control_end: float = 1.02) -> dict[str, Any]:
    """Two rounds of a task row of three seeds and a filter row, two repeats each."""
    pricing = {"call": "run_multiseed(PricingTask(), [seed])", "seeds": [0, 1, 2]}
    geos = {"call": "forward_filter_geos", "geos": 6, "periods": 104, "regressors": 4, "state": 46}
    state = {
        "load": 0.1,
        "swap_used_mib": 0.0,
        "mem_available_gib": 30.0,
        "governor": "performance",
        "max_temperature_c": 45.0,
        "uptime_hours": 0.5,
    }
    return {
        "status": "measured" if measured else perf.SMOKE,
        "measurement": measured,
        "date": "2026-12-06",
        "rounds": 2,
        "repeats": 2,
        "cpu": 2,
        "kernel": "7.3.7",
        "cpu_model": "a CPU",
        "layout": "not read (needs root)",
        "placement": "not read (needs root)",
        "versions": {"causal-hybrid-control": "1.7.0"},
        "commit": {"commit": "abc", "dirty": False},
        "gate": {
            "path": "/x/bench-ready.sh",
            "start": {"exit": 0, "output": "READY\n"},
            "end": {"exit": 0, "output": "READY\n"},
        },
        "machine": {"start": state, "end": state},
        "processes": [
            _process("pricing", 0, pricing, 2.0, [[0.1, 0.2], [0.3, 0.2]], [1.0, 1.01], 500),
            _process("geos-6", 0, geos, 0.012, [[0.010], [0.011]], [1.0, 1.0], 300),
            _process("geos-6", 1, geos, 0.014, [[0.012], [0.010]], [1.01, 1.0], 310),
            _process("pricing", 1, pricing, 3.0, [[0.2, 0.1], [0.2, 0.4]], [1.0, control_end], 600),
        ],
    }


def _report(tmp_path: Path, session: dict[str, Any]) -> list[str]:
    (tmp_path / "perf.json").write_text(json.dumps(session))
    perf.main(["report", str(tmp_path)])
    return (tmp_path / "perf.md").read_text().splitlines()


def test_the_table_holds_each_row_s_first_call_later_calls_and_peak(tmp_path: Path) -> None:
    lines = _report(tmp_path, _session(measured=True))
    assert lines[0] == "# CHC performance table, 2026-12-06"
    assert (
        "| pricing | `run_multiseed(PricingTask(), [seed])`, seeds 0-2 | 2500 (2000 to 3000) | "
        "200 | 100 to 400 | 8 | 600 |"
    ) in lines
    assert (
        "| geos-6 | `forward_filter_geos`, 6 geos, state 46 | 13 (12 to 14) | "
        "10.5 | 10 to 12 | 4 | 310 |"
    ) in lines


def test_a_smoke_session_is_headed_as_no_measurement(tmp_path: Path) -> None:
    assert _report(tmp_path, _session(measured=False))[0] == "# SMOKE: not a measurement"


@pytest.mark.parametrize(("control_end", "moved"), [(1.04, False), (1.06, True)])
def test_a_control_kernel_that_moved_over_5_percent_flags_the_session(
    tmp_path: Path, control_end: float, moved: bool
) -> None:
    text = "\n".join(_report(tmp_path, _session(measured=True, control_end=control_end)))
    assert ("the machine moved during the session" in text) is moved


def test_measure_refuses_to_start_when_the_gate_is_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_row(*args: object) -> None:
        raise AssertionError("a row ran while the gate was red")

    monkeypatch.setattr(perf, "ready", lambda gate: (1, "NOT READY -- load 2.1\n"))
    monkeypatch.setattr(perf, "launch", no_row)
    out = tmp_path / "perf"
    with pytest.raises(SystemExit, match="nothing was measured"):
        perf.main(["measure", "--out", str(out)])
    assert (out / "gate.txt").read_text() == "NOT READY -- load 2.1\n"
    assert not (out / "perf.json").exists()


def test_the_record_shows_a_gate_under_home_from_tilde() -> None:
    assert perf.shown(Path.home() / ".claude" / "bench-ready.sh") == "~/.claude/bench-ready.sh"
    assert perf.shown(Path("/x/bench-ready.sh")) == "/x/bench-ready.sh"
