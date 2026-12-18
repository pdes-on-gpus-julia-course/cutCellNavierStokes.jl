# [Multi-GPU scaling](@id performance-gpu)

We run one MPI process per GH200, on 1 to 16 GPUs (up to 4 nodes). MPI is GPU-aware, so the halo values go directly from GPU to GPU.

## The optimisations

A pressure iteration updates the pressure, exchanges its halo, computes the residual and updates the search direction. The variant in brackets switches each optimisation off (see [How we measure](@ref performance-methodology)):

- **Launching without waits** (`sync`). ParallelStencil's `@parallel` waits for each kernel; we queue them and wait only before a halo exchange.
- **Hiding the halo exchange** (`no-hide`). Boundary cells are updated first, then the inner cells while the exchange runs.
- **CUDA events** (`no-event`). `@hide_communication` makes the CPU wait for all queued kernels; a CUDA event lets the GPU keep the order while the CPU keeps launching.
- **Direct halo exchange** (`igg-halo`). `update_halo!` exchanges x then y to fill the corners. Our stencil never reads corners, so all four sides go at once.
- **Fused residual kernel** (`no-fuse`). Instead of two kernels writing the fluxes and a third reading them back, one kernel computes them when needed, saving two arrays of traffic.
- **Fused iteration** (`no-fuse-update`). In most iterations one kernel computes residual, search direction and pressure update, writing the pressure into a second buffer so no cell reads an already updated neighbour.

## Weak scaling

Each GPU gets 4096 × 4096 cells (16384 × 16384 on 16 GPUs), and in a second series 8192 × 8192, where the exchange matters less. From 8 GPUs on, runs span several nodes.

![Weak scaling on GH200, 4096 × 4096 per GPU](../assets/results/perf_gpu-weak.png)

![Weak scaling on GH200, 8192 × 8192 per GPU](../assets/results/perf_gpu-weak-large.png)

``t_\mathrm{it}`` of the default solver, with the efficiency in brackets:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 4096 × 4096 per GPU | 0.542 ms | 0.575 ms (0.94) | 0.595 ms (0.91) | 0.626 ms (0.86) | 0.673 ms (0.80) |
| 8192 × 8192 per GPU | 2.365 ms | 2.602 ms (0.91) | 2.607 ms (0.91) | 2.594 ms (0.91) | 2.645 ms (0.89) |

With 4096 × 4096 per GPU the efficiency drops steadily to 0.80. With 8192 × 8192 it drops to 0.91 at two GPUs and then stays at about 0.9; the halo exchange seems not to cause this, since `no-hide` gives the same time on 2 GPUs.

## Strong scaling

A 16384 × 16384 grid, the largest fitting on one GH200, and a 4096 × 4096 grid (down to 1024 × 1024 per GPU) are split over 1 to 16 GPUs.

![Strong scaling on GH200, 16384 × 16384](../assets/results/perf_gpu-strong.png)

![Strong scaling on GH200, 4096 × 4096](../assets/results/perf_gpu-strong-small.png)

``t_\mathrm{it}`` of the default solver, the speedup and the efficiency:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 16384 × 16384 | 10.23 ms | 5.173 ms | 2.587 ms | 1.320 ms | 0.673 ms |
| speedup (efficiency) | 1 | 1.98 (0.99) | 3.95 (0.99) | 7.75 (0.97) | 15.2 (0.95) |
| 4096 × 4096 | 0.542 ms | 0.300 ms | 0.172 ms | 0.145 ms | 0.150 ms |
| speedup (efficiency) | 1 | 1.81 (0.90) | 3.15 (0.79) | 3.73 (0.47) | 3.60 (0.23) |

The large grid scales almost ideally (15.2 on 16 GPUs). The small grid gains little beyond 4 GPUs and nothing beyond 8: a 1024 × 1024 block alone takes well under 100 µs, so most of the 150 µs on 16 GPUs is exchange and synchronisation.

## What each optimisation is worth

``t_\mathrm{it}`` of each variant divided by the default (above 1: the optimisation helps):

| Block per GPU | `no-event` | `igg-halo` | `no-hide` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 8192 × 8192 (weak, 16 GPUs) | 1.04 | 0.99 | 0.99 | 1.37 | 1.42 |
| 4096 × 4096 (weak, 16 GPUs) | 1.20 | 0.98 | 1.03 | 1.39 | 1.62 |
| 2048 × 2048 (strong, 4 GPUs) | 1.79 | 1.15 | 1.15 | 1.74 | 2.39 |
| 1024 × 2048 (strong, 8 GPUs) | 1.98 | 1.51 | 1.07 | 1.53 | 2.29 |
| 1024 × 1024 (strong, 16 GPUs) | 1.91 | 2.05 | 0.90 | 1.22 | 2.11 |

The strong-scaling rows are from the 4096 × 4096 grid.

- **CUDA events** matter most: 20 % with 4096 × 4096 blocks, up to a factor of two with small blocks.
- **The direct halo exchange** makes no difference on large blocks; on small ones `update_halo!` is up to twice as slow.
- **Hiding the exchange** gains 3 % with 4096 × 4096 blocks, nothing with 8192 × 8192 and 15 % with 2048 × 2048. With 1024 × 1024 the solver is 10 % faster without it, probably because the extra boundary kernels cost more than they hide.
- **Launching without waits** (`sync`, not in the table) gains up to 6 % on large blocks and 9 to 17 % on small ones.
- **The fused kernels** help as on one device: on large blocks, 26 to 28 % for the fused iteration (`no-fuse-update`), 37 to 39 % for all fusion.

## What is left

- **The velocity halos** are exchanged only once per time step and still use `update_halo!`.
- **The 3D solver** has the same optimisations; see [3D solver](@ref performance-3d).
