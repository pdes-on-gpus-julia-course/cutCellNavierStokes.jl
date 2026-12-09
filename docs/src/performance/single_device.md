# [One device](@id performance-single)

One Grace CPU (all 72 cores, Julia started with `--threads=72,0`) and one GH200, on grids from 64 × 32 to 8192 × 4096 cells on the CPU and to 16384 × 16384 on the GPU. The dotted lines are the memory-copy throughput of each device, measured the same way.

![t_it and T_eff against the grid size, Grace CPU and GH200](../assets/results/perf_single_device.png)

## Peak throughput

The memory copy reaches `T_peak` = 3306 GB/s on the GH200 and 532 GB/s on the Grace CPU, both on the largest grid. On the CPU the copy is faster on the middle grids (924 GB/s on 4096 × 2048), whose arrays partly stay in the cache; `T_peak` is therefore taken on the largest grid, as on the GPU.

## The default solver

| Grid | GH200 `t_it` | GH200 `T_eff` | Grace CPU `t_it` | Grace CPU `T_eff` | GPU / CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1024 × 512 | 0.033 ms | 887 GB/s | 0.38 ms | 77 GB/s | 11.6 |
| 4096 × 4096 | 0.552 ms | 1701 GB/s (51 %) | 5.42 ms | 173 GB/s (33 %) | 9.8 |
| 8192 × 4096 | 1.150 ms | 1634 GB/s (49 %) | 11.5 ms | 163 GB/s (31 %) | 10.0 |
| 16384 × 16384 | 10.16 ms | 1480 GB/s (45 %) | | | |

The percentages are shares of `T_peak`. On the GPU `T_eff` is highest on 4096 × 4096 and drops by 13 % towards the largest grid, while the memory copy still gains; on the CPU it stays between 163 and 177 GB/s from 2048 × 1024 on. On the same grid the GH200 is about 10 times faster than the Grace CPU, a bit more than the ratio of the two `T_peak` (6.2), since the GPU reaches a larger share of its peak.

## Small grids

On small grids the time per iteration does not depend on the grid: up to 1024 × 512 cells (half a million) the GH200 takes 31 to 33 µs per iteration, and the Grace CPU, up to 512 × 256 cells, 0.28 to 0.31 ms. This is the time of the kernel launches (on the CPU, of waking the threads for each kernel), so it grows with the number of kernels per iteration: on the CPU 0.28 ms with the fused iteration, 0.48 ms with the pressure update in its own kernel (`no-fuse-update`) and 0.64 ms without fused kernels (`no-fuse`). The GPU only nears its full throughput from about 2 million cells (2048 × 1024) on.

## What each optimisation is worth

`t_it` of a variant relative to the default:

| Grid | Device | `sync` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 64 × 32 | GH200 | 1.78 | 1.23 | 1.35 | 3.15 |
| 4096 × 4096 | GH200 | 1.06 | 1.36 | 1.58 | 1.67 |
| 16384 × 16384 | GH200 | 1.03 | 1.28 | 1.37 | 1.38 |
| 64 × 32 | Grace CPU | | 1.74 | 2.32 | |
| 4096 × 4096 | Grace CPU | | 1.32 | 1.67 | |

- **Launching without waits** matters on small grids, where a kernel takes less time than its launch: waiting after every launch makes an iteration 1.8 times slower. On large grids the launch is hidden behind the running kernels anyway, and the gain shrinks to 3 to 6 %.
- **The fused kernels** pay off on every grid and on both devices, because they remove memory traffic: the fused residual kernel and the fused iteration together make the GPU 1.4 to 1.6 times faster on large grids, and the CPU 1.7 times. On small grids they also save launches.
- With **all optimisations off**, the GH200 is 3.2 times slower on small grids and 1.4 to 1.7 times on large ones.
