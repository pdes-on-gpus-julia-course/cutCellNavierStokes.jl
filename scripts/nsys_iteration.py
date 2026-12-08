#!/usr/bin/env python3
"""Timeline of one pressure iteration from Nsight Systems reports of scripts/sbatch_nsys.sh.

    nsys export --type sqlite nsys_hide.0.nsys-rep      # writes nsys_hide.0.sqlite
    python3 scripts/nsys_iteration.py nsys_nohide.0.sqlite nsys_hide.0.sqlite

An iteration runs from the start of one flux_x_2d! kernel to the start of the next (of one
residual_fused_2d! kernel in a profile of the fused solver, which has no flux_x_2d!, or of
one pressure_iteration_2d! kernel, which also fuses the update; the update phase is then not
reported). Iterations
with an MPI collective (the dot products of every 10th iteration, the convergence check)
are left out. For each report the script prints medians over the remaining iterations, in
microseconds:

- the length of the iteration, the time in which some kernel runs, and the rest (idle);
- the time of each kernel;
- the pressure update phase, from the end of update_search_2d! to the start of the first kernel of the next iteration: the
  time before the first update_pressure_2d! kernel, from the first to the end of the last one
  (with hidden communication the boundary strips and the inner cells are separate kernels),
  and after it, when the GPU waits for the halo exchange and the pressure ghost kernels;
- the halo exchange on the host, from the first to the last MPI call of the iteration.
"""
import sqlite3
import sys
from collections import defaultdict
from statistics import median


def summarise(path):
    db = sqlite3.connect(path)
    kernels = [
        (start, end, name.split("(")[0].rstrip("_") + "!")
        for start, end, name in db.execute(
            "select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on k.shortName = s.id order by k.start"
        )
    ]
    collectives = [row[0] for row in db.execute("select start from MPI_COLLECTIVES_EVENTS")]
    mpi = db.execute(
        "select start, end from MPI_P2P_EVENTS union all "
        "select start, end from MPI_START_WAIT_EVENTS"
    ).fetchall()
    names = {k[2] for k in kernels}
    candidates = ("pressure_iteration_2d!", "flux_x_2d!", "residual_fused_2d!")
    first = next(n for n in candidates if n in names)
    # first launch of each run: the hidden update launches its kernel once per strip and
    # once for the inner cells
    flux = [
        k
        for i, k in enumerate(kernels)
        if k[2] == first and (i == 0 or kernels[i - 1][2] != first)
    ]

    length, busy, exchange = [], [], []
    before, update, after = [], [], []
    per_kernel = defaultdict(list)
    for (t0, _, _), (t1, _, _) in zip(flux, flux[1:]):
        if any(t0 <= c < t1 for c in collectives):
            continue
        inside = [k for k in kernels if t0 <= k[0] < t1]
        total = defaultdict(float)
        for start, end, name in inside:
            total[name] += (end - start) / 1e3
        for name, time in total.items():
            per_kernel[name].append(time)
        length.append((t1 - t0) / 1e3)
        busy.append(sum(total.values()))
        calls = [m for m in mpi if t0 <= m[0] < t1]
        if calls:
            exchange.append((max(m[1] for m in calls) - min(m[0] for m in calls)) / 1e3)
        searches = [k for k in inside if k[2] == "update_search_2d!"]
        updates = [k for k in inside if k[2] == "update_pressure_2d!"]
        if not searches or not updates:  # fused iteration: no separate update kernels
            continue
        search_end = max(k[1] for k in searches)
        before.append((updates[0][0] - search_end) / 1e3)
        update.append((max(k[1] for k in updates) - updates[0][0]) / 1e3)
        after.append((t1 - max(k[1] for k in updates)) / 1e3)

    print(f"{path}: {len(length)} iterations")
    print(f"  iteration {median(length):7.0f}   kernels {median(busy):.0f}, "
          f"idle {median(length) - median(busy):.0f}")
    for name, times in sorted(per_kernel.items(), key=lambda item: -median(item[1])):
        print(f"    {name:36s} {median(times):6.1f}")
    if before:
        print(f"  pressure update phase {median(before) + median(update) + median(after):.0f}: "
              f"before {median(before):.0f}, update_pressure_2d! kernels {median(update):.0f}, "
              f"after {median(after):.0f}")
    print(f"  halo exchange, first to last MPI call {median(exchange):.0f}")


for report in sys.argv[1:]:
    summarise(report)
