# [CPU threads](@id performance-cpu)

The Threads backend runs every kernel over the Julia threads of one process. The runs start Julia with `--threads=N,0`; without the `,0`, Julia adds an interactive thread that runs the main task, and every launch then has to wake the worker threads (see [Backends and MPI](@ref)). BLAS runs on one thread.

One process, bound to the 72 cores of one Grace CPU, runs the grid sweep of [One device](@ref performance-single), from 64 × 32 to 8192 × 4096 cells, with 1, 2, 4, …, 64 and 72 threads, and the memory copy at each thread count. The default solver runs at every thread count; the variants without the fused kernels only with all 72 threads.

*Figure (pending): The grid sweep of one Grace CPU at each thread count: `T_eff` against the grid size, the speedup over the threads for a few grids, and `T_eff` and the memory-copy throughput of the largest grid against the threads, `results/perf_cpu_threads.png`.*

!!! info "Results pending"
    The questions here: from which grid size the threads pay off, and at how many threads the memory bandwidth of the CPU saturates, next to the memory-copy throughput at the same thread count. To be written from the table "One Grace CPU: grid sweep at each thread count" in `docs/benchmarks/summary.md`.
