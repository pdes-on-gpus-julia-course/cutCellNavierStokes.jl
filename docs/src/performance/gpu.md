# [Multi-GPU scaling](@id performance-gpu)

We run one MPI process per GH200, on 1 to 16 GPUs (up to 4 nodes). MPI is GPU-aware, so the halo values go directly from GPU to GPU.

## The optimisations

One pressure iteration updates the pressure, exchanges its halo with the neighbouring GPUs, computes the residual and updates the search direction. The solver speeds this up in the following ways; the variant in brackets switches each one off (see [How we measure](@ref performance-methodology)):

- **Launching without waits** (`sync`). ParallelStencil's `@parallel` waits until each kernel has finished. We queue the kernels instead and wait only before a halo exchange.
- **Hiding the halo exchange** (`no-hide`). We first update the cells near the block boundaries. The GPU then updates the inner cells while the halo exchange runs.
- **CUDA events** (`no-event`). `@hide_communication` makes the CPU wait until the GPU has finished all queued kernels. We use a CUDA event instead, so the GPU itself keeps the kernels in order and the CPU can keep launching.
- **Direct halo exchange** (`igg-halo`). `update_halo!` of ImplicitGlobalGrid exchanges first in x and then in y, so that the corner cells are filled too. Our stencil never reads the corners, so we exchange all four sides at once.
- **Fused residual kernel** (`no-fuse`). Without fusion, two kernels write the fluxes to memory and a third reads them back to compute the residual. The fused kernel computes the fluxes when it needs them, which saves writing and reading two arrays.
- **Fused iteration** (`no-fuse-update`). In most iterations, one kernel computes the residual, the search direction and the next pressure update. It writes the new pressure into a second buffer, so that no cell reads a value its neighbour has already updated.

## Weak scaling

Each GPU gets a block of 4096 × 4096 cells, so the global grid grows to 16384 × 16384 on 16 GPUs. We repeat this with 8192 × 8192 cells per GPU, where the exchange takes a smaller part of each iteration. With 8 or more GPUs, the run spans several nodes.

![Weak scaling on GH200, 4096 × 4096 per GPU](../assets/results/perf_gpu-weak.png)

![Weak scaling on GH200, 8192 × 8192 per GPU](../assets/results/perf_gpu-weak-large.png)

``t_\mathrm{it}`` of the default solver, with the efficiency in brackets:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 4096 × 4096 per GPU | 0.542 ms | 0.575 ms (0.94) | 0.595 ms (0.91) | 0.626 ms (0.86) | 0.673 ms (0.80) |
| 8192 × 8192 per GPU | 2.365 ms | 2.602 ms (0.91) | 2.607 ms (0.91) | 2.594 ms (0.91) | 2.645 ms (0.89) |

With 4096 × 4096 cells per GPU, the efficiency drops steadily, to 0.80 on 16 GPUs. With 8192 × 8192, it drops to 0.91 as soon as a second GPU is added and then stays at about 0.9. The halo exchange does not seem to cause this first drop: when we switch off hiding the exchange (`no-hide`), the time on 2 GPUs stays the same.

## Strong scaling

We split a grid of 16384 × 16384 cells, the largest that fits on one GH200, over 1 to 16 GPUs. We also split a smaller grid of 4096 × 4096 cells, down to blocks of 1024 × 1024 per GPU.

![Strong scaling on GH200, 16384 × 16384](../assets/results/perf_gpu-strong.png)

![Strong scaling on GH200, 4096 × 4096](../assets/results/perf_gpu-strong-small.png)

``t_\mathrm{it}`` of the default solver, the speedup and the efficiency:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 16384 × 16384 | 10.23 ms | 5.173 ms | 2.587 ms | 1.320 ms | 0.673 ms |
| speedup (efficiency) | 1 | 1.98 (0.99) | 3.95 (0.99) | 7.75 (0.97) | 15.2 (0.95) |
| 4096 × 4096 | 0.542 ms | 0.300 ms | 0.172 ms | 0.145 ms | 0.150 ms |
| speedup (efficiency) | 1 | 1.81 (0.90) | 3.15 (0.79) | 3.73 (0.47) | 3.60 (0.23) |

The large grid scales almost ideally: 16 GPUs are 15.2 times faster than one. The small grid gains little beyond 4 GPUs and nothing beyond 8, because each GPU has too little work. On one GPU, a 1024 × 1024 block would take well under 100 µs per iteration, so most of the 150 µs on 16 GPUs goes into the exchange and the synchronisation.

## What each optimisation is worth

How much slower an iteration gets when one optimisation is switched off (``t_\mathrm{it}`` of the variant divided by the default; above 1 means the optimisation helps):

| Block per GPU | `no-event` | `igg-halo` | `no-hide` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 8192 × 8192 (weak, 16 GPUs) | 1.04 | 0.99 | 0.99 | 1.37 | 1.42 |
| 4096 × 4096 (weak, 16 GPUs) | 1.20 | 0.98 | 1.03 | 1.39 | 1.62 |
| 2048 × 2048 (strong, 4 GPUs) | 1.79 | 1.15 | 1.15 | 1.74 | 2.39 |
| 1024 × 2048 (strong, 8 GPUs) | 1.98 | 1.51 | 1.07 | 1.53 | 2.29 |
| 1024 × 1024 (strong, 16 GPUs) | 1.91 | 2.05 | 0.90 | 1.22 | 2.11 |

The strong-scaling rows are from the 4096 × 4096 grid.

- **CUDA events** matter most. Without them, an iteration takes 20 % longer with 4096 × 4096 blocks and up to twice as long with small blocks.
- **The direct halo exchange** makes no difference with large blocks. With small blocks, `update_halo!` makes an iteration up to twice as slow.
- **Hiding the halo exchange** gains 3 % with 4096 × 4096 blocks, nothing with 8192 × 8192 and 15 % with 2048 × 2048. With 1024 × 1024 blocks, the solver is 10 % faster without it, probably because the extra boundary kernels then cost more than the exchange they hide.
- **Launching without waits** (`sync`, not in the table) gains up to 6 % on large blocks and 9 to 17 % on small ones.
- **The fused kernels** help as much as on one device. On large blocks, an iteration takes 26 to 28 % longer without the fused iteration (`no-fuse-update`) and 37 to 39 % longer without any fused kernel.

## What is left

- **The velocity halos** are exchanged only once per time step and still use `update_halo!`.
- **The 3D solver** has the same optimisations and switches, but the numbers on this page are of the 2D solver. `scripts/benchmark_daint.sh --3d` measures the 3D solver.
