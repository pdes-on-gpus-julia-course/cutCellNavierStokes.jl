# [GPU scaling](@id performance-gpu)

One MPI process per GH200, on 1 to 16 GPUs (up to 4 nodes), with GPU-aware MPI: halo values go from GPU to GPU without a copy through host memory.

## The optimisations

A pressure iteration on one block updates the pressure, exchanges the pressure halo with the neighbouring blocks, computes the residual of the continuity equation and updates the search direction; every 10 iterations two global dot products update the acceleration parameter. Each variant of the benchmarks (see [Methodology](@ref performance-methodology)) switches off one of the following.

- **Launching without waits** (`sync`). ParallelStencil's `@parallel` waits after every launch until the kernel has finished, and only then does the CPU launch the next one. The solver launches its kernels without waiting; they run in launch order on one stream, and the solver only waits before a halo exchange. On small grids, where a kernel takes less time than its launch, this removes most of the idle time of the GPU.
- **Hiding the halo exchange** (`no-hide`). The cells near the block boundaries (16 cells in x, 2 in y) are updated first, on their own high-priority streams. The halo exchange then runs while the GPU updates the inner cells. This needs blocks larger than 32 × 4 cells.
- **CUDA events** (`no-event`). ParallelStencil's `@hide_communication` starts by waiting on the CPU for all queued kernels, and only then launches the boundary strips and the inner cells. The solver records a CUDA event on the main stream instead, and the other streams wait for it on the GPU, so the CPU can launch the update before the previous kernel has finished (`update_pressure_hidden_2d!` in `src/steps_2d.jl`).
- **Direct halo exchange** (`igg-halo`). `update_halo!` of ImplicitGlobalGrid exchanges x and then y, each with its own pack kernel, wait, MPI calls and unpack, so that the corner ghost cells are filled too. No pressure stencil reads the corners, so the solver exchanges all four sides at once: one pack kernel, all eight `MPI_Irecv`/`MPI_Isend` calls, a single `MPI_Waitall` and one unpack kernel, on one of the high-priority streams (`src/halo_2d.jl`). This needs GPU-aware MPI (`IGG_CUDAAWARE_MPI=1`).
- **Fused residual kernel** (`no-fuse`). Without fusion, two kernels write the fluxes through the cell faces to memory and a third reads them again to form the residual. The fused kernel recomputes the four fluxes of each cell from the velocities, the pressure and the face fractions, and writes the residual directly: a few more operations per cell, but two arrays fewer written and read. `no-fuse` also switches off the fused iteration below.
- **Fused iteration** (`no-fuse-update`). In most iterations the residual, the search direction and the pressure update of the next iteration run in one kernel (`pressure_iteration_2d!` in `src/kernels_2d.jl`). It writes the new pressure into a second buffer, which is then swapped with the first, so that no cell reads a pressure value its neighbour has already updated. The iterations that check convergence or update the acceleration parameter need the residual or the dot products in between, and keep the separate kernels.

## Weak scaling

A block of 4096 × 4096 cells per GPU, so the grid grows from 4096 × 4096 on one GPU to 16384 × 16384 on 16; and the same with 8192 × 8192 cells per GPU, where the exchange is a smaller part of each iteration. From 8 GPUs on the processes are on more than one node.

![Weak scaling on GH200, 4096 × 4096 per GPU](../assets/results/perf_gpu-weak.png)

![Weak scaling on GH200, 8192 × 8192 per GPU](../assets/results/perf_gpu-weak-large.png)

`t_it` of the default solver and the weak-scaling efficiency:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 4096 × 4096 per GPU | 0.542 ms | 0.575 ms (0.94) | 0.595 ms (0.91) | 0.626 ms (0.86) | 0.673 ms (0.80) |
| 8192 × 8192 per GPU | 2.341 ms | 2.610 ms (0.90) | 2.571 ms (0.91) | 2.606 ms (0.90) | 2.602 ms (0.90) |

With 4096 × 4096 cells per GPU the efficiency falls steadily, to 0.80 on 16 GPUs. With 8192 × 8192 it drops to 0.90 at the first exchange, on 2 GPUs, and then stays there up to 16. The halo exchange alone does not explain this drop: without hiding it (`no-hide`) the time on 2 GPUs is the same, 2.57 ms.

`t_it(variant) / t_it(default)` on 16 GPUs:

| Block per GPU | `sync` | `no-hide` | `no-event` | `igg-halo` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4096 × 4096 | 1.00 | 1.03 | 1.20 | 0.98 | 1.26 | 1.39 | 1.62 |
| 8192 × 8192 | 1.02 | 1.00 | 1.05 | 1.00 | 1.28 | 1.37 | 1.42 |

!!! note "Two failed jobs"
    Two of the three jobs with 8192 × 8192 cells per GPU stopped in their runs on 2 GPUs, after one or two variants, with an illegal memory access on the GPU (reported when ImplicitGlobalGrid freed its halo buffers). In both, the failing process was on the node nid005669; the third job, on other nodes, ran through. The results with 8192 × 8192 per GPU on 4 to 16 GPUs therefore come from one job, and their spread is not known.

## Strong scaling

A grid of 16384 × 16384 cells, the largest that fits on one GH200 (its fields take about 36 GB), split into blocks from 16384 × 16384 on one GPU to 4096 × 4096 on 16; and a grid of 4096 × 4096 cells, down to blocks of 1024 × 1024, where the exchange and the launches weigh more.

![Strong scaling on GH200, 16384 × 16384](../assets/results/perf_gpu-strong.png)

![Strong scaling on GH200, 4096 × 4096](../assets/results/perf_gpu-strong-small.png)

`t_it` of the default solver, the speedup and the strong-scaling efficiency:

| GPUs | 1 | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 16384 × 16384 | 10.23 ms | 5.173 ms | 2.587 ms | 1.320 ms | 0.673 ms |
| speedup (efficiency) | 1 | 1.98 (0.99) | 3.95 (0.99) | 7.75 (0.97) | 15.2 (0.95) |
| 4096 × 4096 | 0.542 ms | 0.300 ms | 0.172 ms | 0.145 ms | 0.150 ms |
| speedup (efficiency) | 1 | 1.81 (0.90) | 3.15 (0.79) | 3.73 (0.47) | 3.60 (0.23) |

The large grid scales almost ideally: 16 GPUs are 15.2 times faster than one. On 16 GPUs its blocks are 4096 × 4096, the blocks of the weak scaling, and an iteration takes the same 0.673 ms. The small grid gains little beyond 4 GPUs and nothing beyond 8: one GPU needs 33 µs for an iteration on 1024 × 512 cells and 85 µs on 2048 × 1024, so with 1024 × 1024 cells per GPU most of the 150 µs on 16 GPUs go into the exchange and the synchronisation between the streams. The runs on 2 GPUs of the small grid vary by up to 16 % between the jobs, the others by at most 6 %.

`t_it(variant) / t_it(default)` of the small grid:

| GPUs | Block | `sync` | `no-hide` | `no-event` | `igg-halo` | `no-fuse-update` | `no-fuse` | `none` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 2048 × 4096 | 1.09 | 1.06 | 1.41 | 1.01 | 1.32 | 1.58 | 1.94 |
| 4 | 2048 × 2048 | 1.17 | 1.15 | 1.79 | 1.15 | 1.47 | 1.74 | 2.39 |
| 8 | 1024 × 2048 | 1.14 | 1.07 | 1.98 | 1.51 | 1.36 | 1.53 | 2.29 |
| 16 | 1024 × 1024 | 1.12 | 0.90 | 1.91 | 2.05 | 1.14 | 1.22 | 2.11 |

On the large grid the variants differ on 16 GPUs as in the weak scaling with the same blocks: `no-event` 1.22, `none` 1.63, the others within 3 % of the default apart from the fused kernels.

## What each optimisation is worth

- **CUDA events** are the most important of the optimisations around the exchange. Without them an iteration takes 20 % longer with blocks of 4096 × 4096, 3 to 5 % longer with 8192 × 8192, and up to twice as long with the small blocks of the 4096 × 4096 grid.
- **The direct halo exchange** brings nothing with blocks of 4096 × 4096 and larger (within about 2 % of `update_halo!`), but it does with small blocks: `update_halo!` makes the iteration 15 % slower with 2048 × 2048 cells per GPU, 51 % with 1024 × 2048 and twice as slow with 1024 × 1024.
- **Hiding the halo exchange** gains 2 to 4 % with blocks of 4096 × 4096, nothing with 8192 × 8192 and 15 % with 2048 × 2048. With blocks of 1024 × 1024 it does not pay: the iteration without hiding is 10 % faster, probably because the boundary strips and their streams then cost more than the exchange they hide.
- **Launching without waits** gains up to 6 % on large blocks and 9 to 17 % on the small blocks, where the kernels are short.
- **The fused kernels** are worth as much as on one device: without the fused iteration an iteration takes 26 to 28 % longer on large blocks, without any fused kernel 37 to 39 %.

## What is left

- **The velocity halos.** The direct and hidden exchange cover only the pressure, which is exchanged in every pressure iteration. The velocities, once per time step, still use `update_halo!`; this shows in `t_out`.
- **The 3D solver.** It exchanges its halos with `update_halo!` in every pressure iteration, without hiding them and without the fused kernel (`scripts/benchmark_3d.jl`).
