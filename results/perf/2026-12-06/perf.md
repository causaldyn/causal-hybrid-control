# CHC performance table, 2026-12-06

`bench-ready.sh` at the start: exit 0; at the end: exit 1. 4 rounds, the rows' order alternating, each row a process of its own; a row's later calls run 3 times over. Core 2, one BLAS thread, JAX on the CPU in float32.

| | load | swap MiB | MemAvailable GiB | governor | max °C | uptime h |
|---|---|---|---|---|---|---|
| start | 0.29 | 0.0 | 33.4 | performance | 45.0 | 1.14 |
| end | 1.22 | 0.0 | 33.4 | performance | 83.0 | 1.54 |

Memory layout: not read (needs root). Placement: not read (needs root). Control kernel's spread over every process's start and end: 12.1 %. Over 5 %: the machine moved during the session, and every row carries it.

| row | work | first call ms | later calls ms | later calls range ms | calls | peak MiB |
|---|---|---|---|---|---|---|
| pricing | `run_multiseed(PricingTask(), [seed])`, seeds 0-11 | 3028 (2992 to 3067) | 650 | 633 to 733 | 132 | 555 |
| inventory | `run_multiseed(InventoryTask(), [seed])`, seeds 0-11 | 2662 (2654 to 2680) | 26.6 | 26 to 28.7 | 132 | 379 |
| support-shift | `run_multiseed(SupportShiftTask(), [seed])`, seeds 0-11 | 6185 (6159 to 6207) | 10.3 | 9.92 to 11.2 | 132 | 491 |
| model-uncertainty | `run_multiseed(ModelUncertaintyTask(), [seed])`, seeds 0-5 | 31603 (31349 to 31747) | 4317 | 4272 to 4386 | 60 | 826 |
| confounding-robust | `run_multiseed(ConfoundingRobustTask(), [seed])`, seeds 0-11 | 5592 (5578 to 5619) | 283 | 277 to 2128 | 132 | 668 |
| causal-dynamics | `run_multiseed(CausalDynamicsTask(), [seed])`, seeds 0-11 | 15770 (15632 to 15854) | 3424 | 3372 to 3471 | 132 | 1270 |
| delay-oscillation | `run_multiseed(DelayOscillationTask(), [seed])`, seed 0 | 1235 (1224 to 1240) | 405 | 398 to 412 | 12 | 420 |
| geos-6 | `forward_filter_geos`, 6 geos, state 46 | 119 (118 to 119) | 115 | 114 to 116 | 12 | 253 |
| geos-20 | `forward_filter_geos`, 20 geos, state 144 | 663 (661 to 669) | 662 | 657 to 666 | 12 | 289 |
| geos-50 | `forward_filter_geos`, 50 geos, state 354 | 7009 (6983 to 7121) | 6394 | 6363 to 6504 | 12 | 493 |

The first call is a process's first: a task's first seed, which pays JAX's compilation and the task's caches, or the filter's first run. Its median is over the rounds, with their range. The later calls are a task's later seeds, or the filter again, every repeat of every round: their median and range, and how many. The peak is the largest resident set of a row's processes.

Versions: {"python": "3.15.2", "causal-hybrid-control": "1.7.0", "jax": "0.12.1", "jaxlib": "0.12.1", "numpy": "2.5.5", "scipy": "1.18.1"}; BLAS scipy-openblas 0.3.34.237.2. Commit: {"commit": "edb66185013f1f1ab669f29b5b9df019afab8e7c", "dirty": false}. CPU: AMD Ryzen 7 5800HS with Radeon Graphics, kernel 7.3.7-300.fc45.x86_64.

`bench-ready` at the start:

```text
load                   0.29  ok
swap in use            0 MiB  ok
memory available       33.4 GiB  ok
page cache             11.2 GiB (a previous run's corpora; reclaim mid-run reads as noise)
uptime                 1.1 h
governor               performance
power state            epp performance, boost 1, platform profile performance, AC 1
THP                    always [madvise] never

READY
```
