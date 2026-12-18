# [One device](@id performance-single)

One GH200 on grids from 64 × 32 to 16384 × 16384, and one Grace CPU with 72 threads up to 8192 × 4096. Dotted lines: ``T_\mathrm{peak}``, the memory-copy throughput.

![t_it and T_eff against the grid size, Grace CPU and GH200](../assets/results/perf_single_device.png)

## GPU vs. CPU

| Grid | GH200 ``t_\mathrm{it}`` | GH200 ``T_\mathrm{eff}`` | Grace CPU ``t_\mathrm{it}`` | Grace CPU ``T_\mathrm{eff}`` | GPU speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1024 × 512 | 0.033 ms | 887 GB/s | 0.38 ms | 77 GB/s | 11.6 |
| 4096 × 4096 | 0.552 ms | 1701 GB/s | 5.42 ms | 173 GB/s | 9.8 |
| 8192 × 4096 | 1.150 ms | 1634 GB/s | 11.5 ms | 163 GB/s | 10.0 |
| 16384 × 16384 | 10.16 ms | 1480 GB/s | – | – | – |

``T_\mathrm{peak}`` is 3306 GB/s on the GH200 and 532 GB/s on the Grace CPU (a triad kernel reaches 3653 GB/s on the GH200, so the copy slightly underestimates the peak). On large grids the solver reaches about half of this on the GPU and a third on the CPU, so the GPU is about 10 times faster, more than the ratio of the peaks (6.2).

**Small grids.** Below a certain size an iteration takes a fixed time, 31 to 33 µs on the GPU and 0.28 to 0.31 ms on the CPU: the cost of kernel launches on the GPU and of waking threads on the CPU. The GPU reaches full throughput from about 2 million cells (2048 × 1024).

## Fused kernels

``t_\mathrm{it}`` of each variant divided by that of the default solver:

| Grid | Device | `sync` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 64 × 32 | GH200 | 1.78 | 1.23 | 1.35 | 3.15 |
| 4096 × 4096 | GH200 | 1.06 | 1.36 | 1.58 | 1.67 |
| 16384 × 16384 | GH200 | 1.03 | 1.28 | 1.37 | 1.38 |
| 64 × 32 | Grace CPU | | 1.74 | 2.32 | |
| 4096 × 4096 | Grace CPU | | 1.32 | 1.67 | |

Fusion pays off everywhere by computing the fluxes when needed instead of writing and re-reading them: on large grids the GPU is 1.4 to 1.6 times faster, the CPU 1.7 times.

Waiting after every kernel (`sync`) matters only on small grids, where a kernel is shorter than its launch: 1.8 times slower there, 3 to 6 % on large grids.

## [CPU threads](@id performance-cpu)

One process on one Grace CPU with 1 to 72 threads, started with `--threads=N,0` (see [Backends and MPI](@ref)).

![The grid sweep of one Grace CPU at each thread count](../assets/results/perf_cpu_threads.png)

Left: ``T_\mathrm{eff}`` per thread count. Middle: speedup over one thread. Right: ``T_\mathrm{eff}`` and memory copy on the largest grid (8192 × 4096):

| Threads | 1 | 4 | 16 | 32 | 64 | 72 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ``T_\mathrm{eff}`` [GB/s] | 9.8 | 37.0 | 111.8 | 158.8 | 167.8 | 162.9 |
| memory copy [GB/s] | 32 | 121 | 403 | 482 | 533 | 532 |

The speedup flattens from 32 threads and ends at about 17, as does the memory copy. The solver stays at about 30 % of the copy throughput: it is bandwidth-bound.

**Small grids.** Waking and joining the threads dominates and grows with their number, so the best thread count grows with the grid:

| Grid | Best thread count | ``T_\mathrm{eff}`` there | ``T_\mathrm{eff}`` with 72 threads |
| :--- | :--- | :--- | :--- |
| 64 × 32 | 1 | 4.7 GB/s | 0.4 GB/s |
| 256 × 128 | 8 | 27 GB/s | 6 GB/s |
| 512 × 256 | 16 | 60 GB/s | 24 GB/s |
| 1024 × 512 | 32 | 108 GB/s | 77 GB/s |
| 2048 × 1024 and larger | 64 or 72 | 168 to 185 GB/s | 163 to 177 GB/s |

All 72 threads pay off only from about 2 million cells on.

## [A laptop for comparison](@id performance-laptop)

An Apple M1 Pro (8 performance cores, Julia 1.12, Threads backend): medians of three runs of `scripts/benchmark.jl` with `--time=2`. A laptop is noisy, so take these as a rough guide (most runs agree within 10 %, some differ by up to 40 %). Raw data: `docs/benchmarks/laptop-sweep.txt`, `laptop-memcopy.txt`, `laptop-broadcast.txt`.

| Grid | Laptop, 8 threads | Grace CPU, 72 threads | GH200 | Grace / laptop | GH200 / laptop |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 256 × 128 | 0.23 ms | 0.29 ms | 0.031 ms | 0.8 | 7 |
| 1024 × 512 | 0.82 ms | 0.38 ms | 0.033 ms | 2.1 | 25 |
| 2048 × 1024 | 2.70 ms | 0.66 ms | 0.085 ms | 4.1 | 32 |
| 4096 × 2048 | 9.38 ms | 2.73 ms | 0.279 ms | 3.4 | 34 |

``t_\mathrm{it}`` of the default solver. On the largest grid the laptop reaches ``T_\mathrm{eff}`` = 50 GB/s, 39 % of its 129 GB/s memory copy; like the Grace CPU (33 %) it is bandwidth-bound, and Grace is faster by about the bandwidth ratio (532 / 129 = 4.1). On small grids the laptop wins, since waking 8 threads is cheaper than 72.

**Kernels against broadcasting.** The original serial broadcasting code is kept as a test reference (`test/broadcast_reference_2d.jl`); `scripts/benchmark_broadcast.jl` times it. On 2048 × 1024 on the laptop:

| Code | Threads | ``t_\mathrm{it}`` | Speedup |
| :--- | :--- | :--- | :--- |
| broadcasting | 1 | 8.04 ms | 1 |
| kernels, not fused (`no-fuse`) | 1 | 6.07 ms | 1.3 |
| kernels, not fused (`no-fuse`) | 8 | 3.36 ms | 2.4 |
| kernels, fused (default) | 8 | 2.70 ms | 3.0 |

Below 512 × 256 the broadcasts are fastest, having no launch cost (64 × 32: 0.01 ms, against 0.06 ms for kernels on one thread and 0.2 ms on eight). On one thread the fused iteration is slower than separate kernels on large grids (8.6 against 6.1 ms on 2048 × 1024) and pays off only from 4 threads; we have not looked into why.
