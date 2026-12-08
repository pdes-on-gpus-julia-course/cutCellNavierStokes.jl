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

A block of 4096 × 4096 cells per GPU, so the grid grows from 4096 × 4096 on one GPU to 16384 × 16384 on 16; and the same with 8192 × 8192 cells per GPU, where the exchange is a smaller part of each iteration.

*Figure (pending): Weak scaling on GH200, 4096 × 4096 per GPU, `results/perf_gpu-weak.png`.*

*Figure (pending): Weak scaling on GH200, 8192 × 8192 per GPU, `results/perf_gpu-weak-large.png`.*

!!! info "Results pending"
    To be written from the tables "Weak scaling on GH200" in `docs/benchmarks/summary.md`: the efficiency on 16 GPUs of the default solver, and what each optimisation is worth there (the table of `t_it(variant) / t_it(default)`).

## Strong scaling

A grid of 16384 × 16384 cells, the largest that fits on one GH200 (its fields take about 36 GB), split into blocks from 16384 × 16384 on one GPU to 4096 × 4096 on 16; and a grid of 4096 × 4096 cells, down to blocks of 1024 × 1024, where the exchange and the launches weigh more.

*Figure (pending): Strong scaling on GH200, 16384 × 16384, `results/perf_gpu-strong.png`.*

*Figure (pending): Strong scaling on GH200, 4096 × 4096, `results/perf_gpu-strong-small.png`.*

!!! info "Results pending"
    To be written from the tables "Strong scaling on GH200" in `docs/benchmarks/summary.md`.

## CPU against GPU

The default solver on Grace CPUs (one process with 72 threads per CPU) and on GH200 GPUs (one process per GPU), in weak scaling with 4096 × 4096 cells per device and in strong scaling of a 16384 × 16384 grid.

*Figure (pending): Grace CPUs against GH200 GPUs, `results/perf_cpu_vs_gpu.png`.*

!!! info "Results pending"
    The ratio of the CPU and GPU times per iteration, node against node.

## What is left

- **The velocity halos.** The direct and hidden exchange cover only the pressure, which is exchanged in every pressure iteration. The velocities, once per time step, still use `update_halo!`; this shows in `t_out`.
- **The 3D solver.** It exchanges its halos with `update_halo!` in every pressure iteration, without hiding them and without the fused kernel (`scripts/benchmark_3d.jl`).
