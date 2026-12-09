# [One device](@id performance-single)

We first look at one GH200 and at one Grace CPU with all 72 threads. The GPU runs on grids from 64 × 32 to 16384 × 16384 cells, the CPU up to 8192 × 4096. The dotted lines show ``T_\mathrm{peak}``, the memory-copy throughput of each device.

![t_it and T_eff against the grid size, Grace CPU and GH200](../assets/results/perf_single_device.png)

## GPU vs. CPU

| Grid | GH200 ``t_\mathrm{it}`` | GH200 ``T_\mathrm{eff}`` | Grace CPU ``t_\mathrm{it}`` | Grace CPU ``T_\mathrm{eff}`` | GPU speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1024 × 512 | 0.033 ms | 887 GB/s | 0.38 ms | 77 GB/s | 11.6 |
| 4096 × 4096 | 0.552 ms | 1701 GB/s | 5.42 ms | 173 GB/s | 9.8 |
| 8192 × 4096 | 1.150 ms | 1634 GB/s | 11.5 ms | 163 GB/s | 10.0 |
| 16384 × 16384 | 10.16 ms | 1480 GB/s | – | – | – |

The memory copy reaches ``T_\mathrm{peak}`` = 3306 GB/s on the GH200 and 532 GB/s on the Grace CPU. (A triad kernel, two arrays read and one written, reaches 3653 GB/s on the GH200 in the same jobs, so the copy is a slightly low estimate of the peak.) On large grids, the solver reaches about half of this on the GPU and about a third on the CPU. The GPU is therefore about 10 times faster than the CPU. That is more than the ratio of the two peaks (6.2), because the GPU uses a larger share of its bandwidth.

**Why are both devices slow on small grids?** On small grids, an iteration takes about the same time whatever the size of the grid: 31 to 33 µs on the GPU and 0.28 to 0.31 ms on the CPU. This is the fixed cost of launching the kernels on the GPU, and of waking up the threads for every kernel on the CPU. The GPU reaches its full throughput only from about 2 million cells (2048 × 1024) on.

## Fused kernels

``t_\mathrm{it}`` of each variant divided by that of the default solver:

| Grid | Device | `sync` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 64 × 32 | GH200 | 1.78 | 1.23 | 1.35 | 3.15 |
| 4096 × 4096 | GH200 | 1.06 | 1.36 | 1.58 | 1.67 |
| 16384 × 16384 | GH200 | 1.03 | 1.28 | 1.37 | 1.38 |
| 64 × 32 | Grace CPU | | 1.74 | 2.32 | |
| 4096 × 4096 | Grace CPU | | 1.32 | 1.67 | |

The fused kernels pay off on every grid and on both devices, because they reduce the memory traffic. Without fusion, the solver writes the fluxes to memory and reads them back; the fused kernels instead compute them when they are needed. On large grids, this makes the GPU 1.4 to 1.6 times faster and the CPU 1.7 times.

Waiting after every kernel launch (`sync`) matters only on small grids, where a kernel takes less time than its launch. There, an iteration becomes 1.8 times slower; on large grids, it becomes only 3 to 6 % slower.

## [CPU threads](@id performance-cpu)

The CPU runs use the Threads backend, with one process on one Grace CPU and 1 to 72 threads. We start Julia with `--threads=N,0`, so that no interactive thread is added (see [Backends and MPI](@ref)).

![The grid sweep of one Grace CPU at each thread count](../assets/results/perf_cpu_threads.png)

Left: ``T_\mathrm{eff}`` against the grid size, one line per thread count. Middle: the speedup over one thread for a few grids. Right: ``T_\mathrm{eff}`` and the memory-copy throughput on the largest grid.

On the largest grid (8192 × 4096) we get:

| Threads | 1 | 4 | 16 | 32 | 64 | 72 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ``T_\mathrm{eff}`` [GB/s] | 9.8 | 37.0 | 111.8 | 158.8 | 167.8 | 162.9 |
| memory copy [GB/s] | 32 | 121 | 403 | 482 | 533 | 532 |

The speedup flattens from 32 threads on and ends at about 17, and the memory copy flattens in the same way. At every thread count, the solver reaches about 30 % of the copy throughput, so it is limited by the memory bandwidth. Once the bandwidth is used up, more cores do not help.

**Why do more threads make small grids slower?** On small grids, each kernel finishes so quickly that most of the time goes into waking up the threads and waiting for all of them. This cost grows with the number of threads, so the best thread count grows with the grid:

| Grid | Best thread count | ``T_\mathrm{eff}`` there | ``T_\mathrm{eff}`` with 72 threads |
| :--- | :--- | :--- | :--- |
| 64 × 32 | 1 | 4.7 GB/s | 0.4 GB/s |
| 256 × 128 | 8 | 27 GB/s | 6 GB/s |
| 512 × 256 | 16 | 60 GB/s | 24 GB/s |
| 1024 × 512 | 32 | 108 GB/s | 77 GB/s |
| 2048 × 1024 and larger | 64 or 72 | 168 to 185 GB/s | 163 to 177 GB/s |

All 72 threads pay off only from about 2 million cells on.
