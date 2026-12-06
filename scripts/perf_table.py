"""CHC's performance table: the wall time of what ``just bench`` runs, and of the dense filter over
geos, each row in a process of its own on one core with one BLAS thread.

The rows:

    pricing             ``run_multiseed(PricingTask(), [s])``, seeds 0-11
    inventory           ``run_multiseed(InventoryTask(), [s])``, seeds 0-11
    support-shift       ``run_multiseed(SupportShiftTask(), [s])``, seeds 0-11
    model-uncertainty   ``run_multiseed(ModelUncertaintyTask(), [s])``, seeds 0-5
    confounding-robust  ``run_multiseed(ConfoundingRobustTask(), [s])``, seeds 0-11
    causal-dynamics     ``run_multiseed(CausalDynamicsTask(), [s])``, seeds 0-11
    delay-oscillation   ``run_multiseed(DelayOscillationTask(), [0])``, seed 0 alone
    geos-6              ``forward_filter_geos`` over 6 geos, a state of 46
    geos-20             ``forward_filter_geos`` over 20 geos, a state of 144
    geos-50             ``forward_filter_geos`` over 50 geos, a state of 354

The first seven are the tasks scripts/run_benchmark.py scores, each with the seeds it gives them
(``FAST_SEEDS`` and ``SLOW_SEEDS``, read from it), at JAX's default precision as it runs them. A
row times one seed's call at a time: the first seed's, which pays JAX's compilation and the
task's caches, then each later seed's, ``--repeats`` times over. The delay-oscillation task runs
on one seed, as there, so its later calls repeat seed 0. ``run_multiseed`` on one seed is
``task.run(seed)`` and a mean of one. The LaLonde-DW report is left out: its data come from the
network on first use and from a cache under ``~/.cache/chc`` after it, so its row would time
whichever of the two the machine had.

The last three filter one fixed synthetic panel with :func:`chc.dlm.forward_filter_geos`, the
first 6, 20 or 50 geos of it: 104 weeks, four regressors a geo, gamma(2, 1) with 15 % of them zero,
and a KPI of a level of 50, an annual sine of amplitude 2, each geo's effects about 1 with spread
0.3, and unit noise, drawn from seed 20261206. The model is national coefficients on the four
columns, ``Regression(4, 0.99)``, and each geo's level ``Polynomial(1, 0.98)``, annual harmonic
``Seasonal(52, (1,), 0.99)`` and deviations from the national coefficients
``Regression(4, 0.995)``: a state of ``4 + 7 geos``, in the default directional form with the
variance learned from a prior of one degree of freedom. A row times the first call, then
``--repeats`` more.

Each row runs in a process of its own, pinned to ``--cpu`` with ``taskset``, one BLAS and OpenMP
thread, JAX on the CPU without its persistent compilation cache. A process times a control
kernel, 2000 Cholesky factorisations of a 64-by-64 matrix that no row shares, at its start and its
end; a control spread over 5 % across the session says that the machine moved. Each call follows a
garbage collection. A process records its resident set once its inputs are built and its peak.
Rounds alternate the rows' order, forwards then backwards.

``measure`` refuses to start unless ``--gate`` exits 0, and then leaves the gate's output in
``gate.txt``. It records that output at the start and the end, with the machine's load, memory,
swap, governor, temperatures and uptime, the memory layout as not read (it needs root), and the
versions and commit. It writes ``perf.json``, every raw time, and ``perf.md``, the table, into
``--out``, ``results/perf/<date>`` unless given, which must not hold a ``perf.json`` already;
``report`` writes ``perf.md`` again from a directory's ``perf.json``. ``--smoke`` runs whatever
the gate says, into an ``--out`` it must be given, and heads every output "SMOKE: not a
measurement".

    uv run python scripts/perf_table.py measure [--out results/perf/<date>] [--rounds 4]
        [--repeats 3] [--cpu 2] [--gate ~/.claude/scripts/bench-ready.sh] [--smoke]
    uv run python scripts/perf_table.py report results/perf/<date>
"""

from __future__ import annotations

import argparse
import datetime
import gc
import importlib.metadata
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
GATE = Path.home() / ".claude" / "scripts" / "bench-ready.sh"
TASKS = {
    "pricing": "PricingTask",
    "inventory": "InventoryTask",
    "support-shift": "SupportShiftTask",
    "model-uncertainty": "ModelUncertaintyTask",
    "confounding-robust": "ConfoundingRobustTask",
    "causal-dynamics": "CausalDynamicsTask",
    "delay-oscillation": "DelayOscillationTask",
}
GEOS = (6, 20, 50)
ROWS = (*TASKS, *(f"geos-{g}" for g in GEOS))
PERIODS, REGRESSORS, PANEL_SEED = 104, 4, 20261206
ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "0",
    "JAX_ENABLE_COMPILATION_CACHE": "0",
}
STEADY = 0.05
"""A control kernel that moves by more than this over the session says the machine moved."""
SMOKE = "SMOKE: not a measurement"


def shown(path: Path) -> str:
    """The path as the record shows it: under the home directory, from ``~``."""
    # The record is committed to a public repository, and the home directory names an account.
    if path.is_relative_to(Path.home()):
        return f"~/{path.relative_to(Path.home())}"
    return str(path)


def ready(gate: Path) -> tuple[int, str]:
    done = subprocess.run(
        ["bash", str(gate)], capture_output=True, text=True, timeout=120, check=False
    )
    return done.returncode, done.stdout + done.stderr


def machine(cpu: int) -> dict[str, Any]:
    meminfo = {
        key: int(value.split()[0])
        for key, value in (
            line.split(":") for line in Path("/proc/meminfo").read_text().splitlines()
        )
    }
    temperatures = []
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            temperatures.append(int(zone.read_text()) / 1000)
        except OSError:
            continue
    return {
        "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "load": float(Path("/proc/loadavg").read_text().split()[0]),
        "uptime_hours": round(float(Path("/proc/uptime").read_text().split()[0]) / 3600, 2),
        "mem_available_gib": round(meminfo["MemAvailable"] / 2**20, 1),
        "swap_used_mib": round((meminfo["SwapTotal"] - meminfo["SwapFree"]) / 1024, 1),
        "governor": Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        .read_text()
        .strip(),
        "temperatures_c": temperatures,
        "max_temperature_c": max(temperatures, default=None),
    }


def commit() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in ("causal-hybrid-control", "jax", "jaxlib", "numpy", "scipy"):
        found[name] = importlib.metadata.version(name)
    return found


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


# ── One row, in the process `measure` starts for it ─────────────────────────────────────────────


def control() -> float:
    """2000 Cholesky factorisations of one 64-by-64 matrix: a kernel no row shares, so that a
    machine that moved between processes shows as itself."""
    import numpy as np

    a = np.random.default_rng(0).standard_normal((64, 64))
    m = a.T @ a + 64.0 * np.eye(64)
    start = time.perf_counter()
    for _ in range(2000):
        np.linalg.cholesky(m)
    return time.perf_counter() - start


def resident_kib(field: str) -> int:
    status = Path("/proc/self/status").read_text().splitlines()
    return int(next(line for line in status if line.startswith(f"{field}:")).split()[1])


def geo_panel(geos: int) -> tuple[Any, Any, Any]:
    """The model, ``y``, ``(T, geos)``, and ``x``, ``(T, geos, 4)``: the first ``geos`` geos of
    one panel of 50."""
    import numpy as np

    from chc.dlm import GeoDLM, Polynomial, Prior, Regression, Seasonal, stacked_prior

    rng = np.random.default_rng(PANEL_SEED)
    x = rng.gamma(2.0, 1.0, (PERIODS, max(GEOS), REGRESSORS))
    x[rng.random(x.shape) < 0.15] = 0.0
    effect = 1.0 + 0.3 * rng.standard_normal((max(GEOS), REGRESSORS))
    season = 2.0 * np.sin(2.0 * np.pi * np.arange(PERIODS) / 52.0)
    noise = rng.standard_normal((PERIODS, max(GEOS)))
    y = 50.0 + season[:, None] + np.einsum("tgc,gc->tg", x, effect) + noise
    national = Prior(np.zeros(REGRESSORS), 10.0 * np.eye(REGRESSORS), 1.0, 1.0)
    regional = Prior(
        np.concatenate([[50.0, 0.0, 0.0], np.zeros(REGRESSORS)]),
        np.diag([100.0, 10.0, 10.0, *[1.0] * REGRESSORS]),
        1.0,
        1.0,
    )
    model = GeoDLM(
        (Regression(REGRESSORS, 0.99),),
        (Polynomial(1, 0.98), Seasonal(52.0, (1,), 0.99), Regression(REGRESSORS, 0.995)),
        geos,
        stacked_prior(national, regional, geos),
    )
    return model, y[:, :geos], x[:, :geos]


def calls(row: str) -> tuple[dict[str, Any], list[Callable[[], object]]]:
    """What ``row`` runs, and its calls in order, the first of them the cold one."""
    if row in TASKS:
        import run_benchmark

        from chc.research import benchmark

        task = getattr(benchmark, TASKS[row])()
        seeds = {"model-uncertainty": run_benchmark.SLOW_SEEDS, "delay-oscillation": range(1)}.get(
            row, run_benchmark.FAST_SEEDS
        )
        work = {"call": f"run_multiseed({TASKS[row]}(), [seed])", "seeds": list(seeds)}
        return work, [lambda s=int(s): benchmark.run_multiseed(task, [s]) for s in work["seeds"]]
    from chc.dlm import forward_filter_geos

    geos = int(row.removeprefix("geos-"))
    model, y, x = geo_panel(geos)
    work = {
        "call": "forward_filter_geos",
        "geos": geos,
        "periods": PERIODS,
        "regressors": REGRESSORS,
        "state": model.stacked.size,
    }
    return work, [lambda: forward_filter_geos(model, y, x)]


def timed(call: Callable[[], object]) -> float:
    gc.collect()
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def run_row(row: str, repeats: int) -> dict[str, Any]:
    import jax
    import numpy as np

    work, row_calls = calls(row)
    later = row_calls[1:] or row_calls[:1]
    gc.collect()
    inputs_kib = resident_kib("VmRSS")
    control_start = control()
    first = timed(row_calls[0])
    steady = [[timed(call) for call in later] for _ in range(repeats)]
    control_end = control()
    blas = np.__config__.CONFIG["Build Dependencies"]["blas"]
    return {
        "row": row,
        "work": work,
        "first_seconds": first,
        "steady_seconds": steady,
        "control_seconds": [control_start, control_end],
        "resident_kib": {"inputs": inputs_kib, "peak": resident_kib("VmHWM")},
        "affinity": sorted(os.sched_getaffinity(0)),
        "x64": bool(jax.config.read("jax_enable_x64")),
        "blas": f"{blas['name']} {blas['version']}",
    }


# ── The session ─────────────────────────────────────────────────────────────────────────────────


def launch(row: str, k: int, args: argparse.Namespace, out: Path) -> dict[str, Any]:
    record = out / f".{row}-{k}.json"
    argv = [
        *("timeout", "3600", "taskset", "--cpu-list", str(args.cpu), sys.executable, str(HERE)),
        *("row", row, "--repeats", str(args.repeats), "--record", str(record)),
    ]
    with (out / "perf.log").open("a") as log:
        log.write(f"== round {k}, {row}: {shlex.join(argv)}\n")
        log.flush()
        done = subprocess.run(
            argv, env=os.environ | ENVIRONMENT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if done.returncode != 0:
        sys.exit(f"{row} failed in round {k} with exit {done.returncode}; see {out / 'perf.log'}")
    process = json.loads(record.read_text())
    record.unlink()
    return {"round": k, **process}


def measure(args: argparse.Namespace) -> None:
    out = args.out.resolve()
    if (out / "perf.json").exists():
        sys.exit(f"{out} holds a perf.json already; pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    gate_start = ready(args.gate)
    if gate_start[0] != 0 and not args.smoke:
        (out / "gate.txt").write_text(gate_start[1])
        sys.exit(
            f"{args.gate} exits {gate_start[0]}, so nothing was measured; its output is in "
            f"{out / 'gate.txt'}:\n{gate_start[1]}"
        )
    measured = gate_start[0] == 0 and not args.smoke
    if not measured:
        (out / "perf.log").write_text(f"{SMOKE}\n")
    session: dict[str, Any] = {
        "status": "measured" if measured else SMOKE,
        "measurement": measured,
        "date": datetime.date.today().isoformat(),
        "rounds": args.rounds,
        "repeats": args.repeats,
        "cpu": args.cpu,
        "environment": ENVIRONMENT,
        "kernel": platform.release(),
        "cpu_model": cpu_model(),
        "layout": "not read (needs root)",
        "placement": "not read (needs root)",
        "versions": versions(),
        "commit": commit(),
        "gate": {
            "path": shown(args.gate),
            "start": {"exit": gate_start[0], "output": gate_start[1]},
        },
        "machine": {"start": machine(args.cpu)},
        "order": [],
        "processes": [],
    }
    for k in range(args.rounds):
        order = ROWS if k % 2 == 0 else ROWS[::-1]
        session["order"].append(list(order))
        session["processes"].extend(launch(row, k, args, out) for row in order)
    session["machine"]["end"] = machine(args.cpu)
    gate_end = ready(args.gate)
    session["gate"]["end"] = {"exit": gate_end[0], "output": gate_end[1]}
    (out / "perf.json").write_text(json.dumps(session, indent=1) + "\n")
    publish(out)


# ── The table ───────────────────────────────────────────────────────────────────────────────────


def rows(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Each row's first calls over the rounds, every later call, and its largest peak."""
    table = []
    for row in dict.fromkeys(p["row"] for p in session["processes"]):
        processes = [p for p in session["processes"] if p["row"] == row]
        first = [p["first_seconds"] for p in processes]
        steady = [s for p in processes for repeat in p["steady_seconds"] for s in repeat]
        table.append(
            {
                "row": row,
                "work": processes[0]["work"],
                "processes": len(processes),
                "first": first,
                "steady": steady,
                "peak_mib": max(p["resident_kib"]["peak"] for p in processes) / 1024,
            }
        )
    return table


def control_spread(session: dict[str, Any]) -> float:
    seconds = [c for p in session["processes"] for c in p["control_seconds"]]
    return max(seconds) / min(seconds) - 1.0


def ms(seconds: float) -> str:
    value = 1e3 * seconds
    return f"{value:.3g}" if value < 1000 else f"{value:.0f}"


def described(work: dict[str, Any]) -> str:
    if "seeds" in work:
        seeds = work["seeds"]
        span = f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds[0]}-{seeds[-1]}"
        return f"`{work['call']}`, {span}"
    return f"`{work['call']}`, {work['geos']} geos, state {work['state']}"


def markdown(session: dict[str, Any]) -> str:
    start, end = session["machine"]["start"], session["machine"]["end"]
    spread = control_spread(session)
    precision = {p["x64"] for p in session["processes"]}
    lines = [
        f"# CHC performance table, {session['date']}" if session["measurement"] else f"# {SMOKE}",
        "",
        f"`{Path(session['gate']['path']).name}` at the start: exit "
        f"{session['gate']['start']['exit']}; at the end: exit {session['gate']['end']['exit']}. "
        f"{session['rounds']} rounds, the rows' order alternating, each row a process of its "
        f"own; a row's later calls run {session['repeats']} times over. Core {session['cpu']}, one "
        f"BLAS thread, JAX on the CPU in "
        + ", ".join("float64" if x64 else "float32" for x64 in sorted(precision))
        + ".",
        "",
        "| | load | swap MiB | MemAvailable GiB | governor | max °C | uptime h |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {when} | {m['load']} | {m['swap_used_mib']} | {m['mem_available_gib']} | "
            f"{m['governor']} | {m['max_temperature_c']} | {m['uptime_hours']} |"
            for when, m in (("start", start), ("end", end))
        ),
        "",
        f"Memory layout: {session['layout']}. Placement: {session['placement']}. Control kernel's "
        f"spread over every process's start and end: {100 * spread:.1f} %."
        + (
            f" Over {100 * STEADY:.0f} %: the machine moved during the session, and every row "
            "carries it."
            if spread > STEADY
            else ""
        ),
        "",
        "| row | work | first call ms | later calls ms | later calls range ms | calls | peak MiB |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {r['row']} | {described(r['work'])} | {ms(statistics.median(r['first']))} "
            f"({ms(min(r['first']))} to {ms(max(r['first']))}) | "
            f"{ms(statistics.median(r['steady']))} | {ms(min(r['steady']))} to "
            f"{ms(max(r['steady']))} | {len(r['steady'])} | {r['peak_mib']:.0f} |"
            for r in rows(session)
        ),
        "",
        "The first call is a process's first: a task's first seed, which pays JAX's compilation "
        "and the task's caches, or the filter's first run. Its median is over the rounds, with "
        "their range. The later calls are a task's later seeds, or the filter again, every repeat "
        "of every round: their median and range, and how many. The peak is the largest resident "
        "set of a row's processes.",
        "",
        f"Versions: {json.dumps(session['versions'])}; BLAS "
        f"{session['processes'][0]['blas']}. Commit: {json.dumps(session['commit'])}. CPU: "
        f"{session['cpu_model']}, kernel {session['kernel']}.",
        "",
        "`bench-ready` at the start:",
        "",
        "```text",
        session["gate"]["start"]["output"].rstrip(),
        "```",
    ]
    return "\n".join(lines) + "\n"


def publish(out: Path) -> None:
    """Write ``perf.md`` from a directory's ``perf.json``, again if asked."""
    text = markdown(json.loads((out / "perf.json").read_text()))
    (out / "perf.md").write_text(text)
    print(text)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure", help="run the rounds, then the table")
    run.add_argument("--out", type=Path, help="a directory without a perf.json")
    run.add_argument("--rounds", type=int, default=4)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--cpu", type=int, default=2)
    run.add_argument("--gate", type=Path, default=GATE, help="exits 0 when the machine is quiet")
    run.add_argument("--smoke", action="store_true", help="bypass the gate; not a measurement")
    again = commands.add_parser("report", help="the table again, from a measured directory")
    again.add_argument("out", type=Path)
    one = commands.add_parser("row", help="one row in this process; `measure` starts it")
    one.add_argument("row", choices=ROWS)
    one.add_argument("--repeats", type=int, required=True)
    one.add_argument("--record", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "report":
        publish(args.out)
    elif args.command == "row":
        args.record.write_text(json.dumps(run_row(args.row, args.repeats)))
    elif args.rounds < 1 or args.repeats < 1:
        run.error("--rounds and --repeats are at least 1")
    elif args.smoke and args.out is None:
        run.error("--smoke needs an --out outside results/: a smoke run is not a measurement")
    else:
        args.out = args.out or ROOT / "results" / "perf" / datetime.date.today().isoformat()
        measure(args)


if __name__ == "__main__":
    main()
