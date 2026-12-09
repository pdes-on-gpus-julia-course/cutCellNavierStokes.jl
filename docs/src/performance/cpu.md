# [CPU threads](@id performance-cpu)

The Threads backend runs every kernel over the Julia threads of one process. The runs start Julia with `--threads=N,0`; without the `,0`, Julia adds an interactive thread that runs the main task, and every launch then has to wake the worker threads (see [Backends and MPI](@ref)). BLAS runs on one thread.

One process, bound to the 72 cores of one Grace CPU, runs the grid sweep of [One device](@ref performance-single), from 64 × 32 to 8192 × 4096 cells, with 1, 2, 4, …, 64 and 72 threads, and the memory copy at each thread count. The default solver runs at every thread count; the variants without the fused kernels only with all 72 threads.

![The grid sweep of one Grace CPU at each thread count](../assets/results/perf_cpu_threads.png)

Left: `T_eff` against the grid size, one line per thread count. Middle: the speedup over one thread for a few grids. Right: `T_eff` and the memory-copy throughput of the largest grid against the threads.

## Large grids

`T_eff` of the default solver and the memory copy on 8192 × 4096 cells:

| Threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 72 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T_eff` [GB/s] | 9.8 | 19.0 | 37.0 | 66.5 | 111.8 | 158.8 | 167.8 | 162.9 |
| memory copy [GB/s] | 32 | 63 | 121 | 224 | 403 | 482 | 533 | 532 |
| `T_eff` / copy | 0.30 | 0.30 | 0.31 | 0.30 | 0.28 | 0.33 | 0.31 | 0.31 |

The speedup over one thread is 3.8 on 4 threads and 6.8 on 8, and then flattens: from 32 threads on, `T_eff` gains only 6 %, and the speedup ends at 17 with 64 threads (18 on 4096 × 4096 with 72 threads). The memory copy flattens in the same way and saturates at 64 threads, at 533 GB/s. At every thread count `T_eff` is about 30 % of the copy throughput at the same thread count, so the solver is limited by the memory bandwidth throughout, and the cores beyond 32 add little because the memory bandwidth is nearly used up.

## Small grids

On small grids more threads make the solver slower: the time per iteration is then the time to wake the threads for each kernel and to wait for all of them, and this grows with the number of threads. The best thread count grows with the grid:

| Grid | Best thread count | `T_eff` there | `T_eff` with 72 threads |
| :--- | :--- | :--- | :--- |
| 64 × 32 | 1 | 4.7 GB/s | 0.4 GB/s |
| 256 × 128 | 8 | 27 GB/s | 6 GB/s |
| 512 × 256 | 16 | 60 GB/s | 24 GB/s |
| 1024 × 512 | 32 | 108 GB/s | 77 GB/s |
| 2048 × 1024 and larger | 64 or 72 | 168 to 185 GB/s | 163 to 177 GB/s |

All threads pay off from about 2 million cells (2048 × 1024) on. Below, a run on all cores can be more than 10 times slower than with the right number of threads.
