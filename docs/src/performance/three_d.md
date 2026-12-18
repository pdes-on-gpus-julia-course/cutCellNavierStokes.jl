# [3D solver](@id performance-3d)

Measured as in 2D (see [How we measure](@ref performance-methodology)), with ``A_\mathrm{eff} = 8 \cdot n_x n_y n_z \cdot 8~\mathrm{B}`` and ``T_\mathrm{peak}`` from the 2D memory copy (3306 GB/s on the GH200, 532 GB/s on the Grace CPU). Grids are ``n_x \times n_x/2 \times n_x/2`` or cubes; 256 × 256 × 256 has as many cells as 4096 × 4096.

## Results in brief

| Setup | Result |
| :--- | :--- |
| One GH200, 256 × 256 × 256 | 0.810 ms per iteration, ``T_\mathrm{eff}`` = 1325 GB/s (40 % of ``T_\mathrm{peak}``) |
| One Grace CPU, 256 × 256 × 256 | 8.05 ms per iteration, ``T_\mathrm{eff}`` = 133 GB/s (25 % of ``T_\mathrm{peak}``) |
| Weak scaling to 16 GPUs | efficiency 0.92 with 256 × 256 × 256 per GPU |
| Strong scaling, 512 × 256 × 256 on 16 GPUs | speedup 9.3 (efficiency 0.58) |

Per cell, a 3D iteration takes about 1.5 times as long as in 2D. It weak-scales better, and hiding the halo exchange pays off on every block size.

## One device

![t_it and T_eff of the 3D solver against the grid size, Grace CPU and GH200](../assets/results/perf_single_device_3d.png)

| Grid | GH200 ``t_\mathrm{it}`` | GH200 ``T_\mathrm{eff}`` | Grace CPU ``t_\mathrm{it}`` | Grace CPU ``T_\mathrm{eff}`` | GPU speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 128 × 64 × 64 | 0.048 ms | 700 GB/s | 0.49 ms | 68 GB/s | 10.3 |
| 256 × 128 × 128 | 0.224 ms | 1201 GB/s | 1.74 ms | 155 GB/s | 7.8 |
| 256 × 256 × 256 | 0.810 ms | 1325 GB/s | 8.05 ms | 133 GB/s | 9.9 |
| 512 × 256 × 256 | 1.614 ms | 1331 GB/s | – | – | – |
| 512 × 512 × 512 | 7.381 ms | 1164 GB/s | – | – | – |

The GH200 reaches at most 1331 GB/s, 40 % of ``T_\mathrm{peak}`` (51 % in 2D), dropping to 1164 GB/s on the largest grid as in 2D. The GPU is 8 to 10 times faster than the CPU.

**Compared with 2D.** 0.810 ms on 256 × 256 × 256 is 1.47 times the 0.552 ms on 4096 × 4096. A factor 1.14 is the larger ``A_\mathrm{eff}`` (8 instead of 7 arrays), the rest the lower throughput (1325 against 1701 GB/s), probably because z-neighbours are a whole x-y plane apart and miss the cache more often.

**Small grids.** The minimum iteration time is 33 to 34 µs on the GPU and 0.36 to 0.39 ms on the CPU (72 threads). The GPU reaches 90 % of its best throughput from about 4 million cells (256 × 128 × 128).

### Fused kernels

``t_\mathrm{it}`` of each variant divided by the default:

| Grid | Device | `sync` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 32 × 16 × 16 | GH200 | 1.82 | 1.13 | 1.29 | 2.94 |
| 256 × 256 × 256 | GH200 | 1.05 | 1.16 | 1.48 | 1.53 |
| 512 × 512 × 512 | GH200 | 1.00 | 1.08 | 1.29 | 1.30 |
| 32 × 16 × 16 | Grace CPU | | 1.62 | 2.31 | |
| 256 × 256 × 256 | Grace CPU | | 1.20 | 1.40 | |

Without any fusion, 256 × 256 × 256 takes 1.48 times as long on the GPU and 1.40 times on the CPU, about as in 2D. The fused iteration gains less than in 2D (16 % on the GPU against 28 to 36 %). `sync` again matters only on small grids.

## CPU threads

![The 3D grid sweep of one Grace CPU at each thread count](../assets/results/perf_cpu_threads_3d.png)

On 256 × 256 × 256 the CPU reaches 7.3 GB/s on one thread, 143 GB/s on 32 (speedup 20) and 133 GB/s on 72: 23 to 30 % of the memory copy, bandwidth-bound as in 2D. On small grids more threads again slow it down:

| Grid | Best thread count | ``T_\mathrm{eff}`` there | ``T_\mathrm{eff}`` with 72 threads |
| :--- | :--- | :--- | :--- |
| 32 × 16 × 16 | 4 | 9.4 GB/s | 1.5 GB/s |
| 64 × 32 × 32 | 16 | 35 GB/s | 11 GB/s |
| 128 × 64 × 64 | 32 | 99 GB/s | 68 GB/s |
| 256 × 128 × 128 | 72 | 155 GB/s | 155 GB/s |
| 256 × 256 × 256 | 32 | 143 GB/s | 133 GB/s |

## Weak scaling

Each GPU gets 256 × 256 × 256 cells, up to 1024 × 512 × 512 on 16 GPUs (4 × 2 × 2).

![Weak scaling of the 3D solver on GH200, 256 × 256 × 256 per GPU](../assets/results/perf_gpu-weak-3d.png)

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| layout | 1 × 1 × 1 | 2 × 1 × 1 | 2 × 2 × 1 | 2 × 2 × 2 | 4 × 2 × 2 |
| ``t_\mathrm{it}`` (efficiency) | 0.821 ms | 0.870 ms (0.94) | 0.872 ms (0.94) | 0.888 ms (0.92) | 0.890 ms (0.92) |

The efficiency drops to 0.94 with the second GPU and stays above 0.9, better than 2D at the same cells per GPU (0.80), although a 3D block exchanges far more halo cells (up to six 256 × 256 faces against four sides of 4096). The exchange stays hidden: `no-hide` costs only 5 % on 16 GPUs.

## Strong scaling

The 512 × 256 × 256 grid of the 3D videos on 1 to 16 GPUs.

![Strong scaling of the 3D solver on GH200, 512 × 256 × 256](../assets/results/perf_gpu-strong-3d.png)

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| block | 512 × 256 × 256 | 256 × 256 × 256 | 256 × 128 × 256 | 256 × 128 × 128 | 128 × 128 × 128 |
| ``t_\mathrm{it}`` | 1.608 ms | 0.869 ms | 0.461 ms | 0.260 ms | 0.172 ms |
| speedup (efficiency) | 1 | 1.85 (0.93) | 3.49 (0.87) | 6.19 (0.77) | 9.33 (0.58) |

With 34 million cells, between the two 2D strong-scaling grids, the efficiency on 16 GPUs (0.58) also lies between theirs (0.95 and 0.23). A 128 × 128 × 128 block alone would take about 0.11 ms (half of 256 × 128 × 128), so about a third of the 0.172 ms is exchange and synchronisation.

## What each optimisation is worth

``t_\mathrm{it}`` of each variant divided by the default (above 1: the optimisation helps):

| Block per GPU | `sync` | `no-hide` | `no-event` | `igg-halo` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 256 × 256 × 256 (weak, 16 GPUs) | 1.02 | 1.05 | 1.17 | 1.02 | 1.16 | 1.48 | 1.63 |
| 256 × 128 × 256 (strong, 4 GPUs) | 1.04 | 1.04 | 1.29 | 1.01 | 1.17 | 1.48 | 1.69 |
| 256 × 128 × 128 (strong, 8 GPUs) | 1.09 | 1.16 | 1.67 | 1.15 | 1.30 | 1.58 | 2.19 |
| 128 × 128 × 128 (strong, 16 GPUs) | 1.17 | 1.14 | 2.09 | 1.72 | 1.33 | 1.59 | 2.55 |

- **CUDA events** matter most, as in 2D: 17 % with 256 × 256 × 256 blocks, a factor of two with 128 × 128 × 128.
- **Hiding the exchange** helps on every block, by 4 to 16 % (in 2D it cost 10 % on the smallest blocks); a 3D block has relatively more halo to hide.
- **The direct halo exchange** makes no difference on large blocks; on 128 × 128 × 128, `update_halo!` (x, y, z in turn) is 1.7 times slower.
- **The fused kernels** help more on smaller blocks: 16 to 33 % for the fused iteration, 48 to 59 % for all fusion.
- With everything off (`none`), 16 GPUs take 2.6 times as long.
