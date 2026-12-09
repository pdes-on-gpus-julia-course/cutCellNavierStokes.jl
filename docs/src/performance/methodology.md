# [Methodology](@id performance-methodology)

## What is measured

The timing follows the course "Solving PDEs in parallel on GPUs with Julia": the solver times itself, after a warm-up, with the device synchronised around the timed work (`src/timing.jl`). The first time step of every call of `navier_stokes_2d` is the warm-up. From the second step on, the device is synchronised before and after every pressure solve, and the wall time of the pressure iterations and of the whole time loop is added up. With several processes the totals are the maxima over the processes. The solver returns the result in `perf` (see [Usage](@ref)):

- `t_it = t_pressure / niter_timed`, the wall time of one pressure iteration, including the update of the acceleration parameter every `ndrel = 10` iterations with its two global dot products,
- `t_out = (t_loop − t_pressure) / nt_timed`, the time per time step outside the pressure iterations,
- `T_eff = A_eff / t_it`, the effective memory throughput of the pressure iteration, per device.

`A_eff` counts only the arrays a minimal implementation has to access: the pressure and the search direction are read and written, the right-hand side and the two face-fraction arrays are read,

```math
A_\mathrm{eff} = (2 \cdot 2 + 3) \cdot n_x n_y \cdot 8~\mathrm{B}
```

for the `nx × ny` cells of one device. The kernels access more than that, so `T_eff` is a lower bound of the real memory traffic. It is compared with `T_peak`, the throughput of a memory copy `B = A` written as a ParallelStencil kernel, `T_peak = 2 · nx ny · 8 B / t`, timed the same way as the solver (warm-up launches, then the mean over about one second of launches) on the largest grid (`scripts/benchmark_memcopy.jl`).

## Fixed iteration counts

The benchmarks run the solver with a fixed number of pressure iterations per step: `eps_tol = 0`, so that the convergence test never fires, and `nchck > niter`, so that the only check is the one at the first iteration. Every measurement is one call with one warm-up step and 10 timed steps. The number of iterations per step is chosen per grid and variant by a short calibration run, so that the timed iterations take about 5 s on one device and 10 s on several; it is a multiple of 10 and at least 100.

## Efficiencies

- **Weak scaling**: every process keeps the same amount of work. The efficiency is `t_it(1) / t_it(N)`, ideally 1.
- **Strong scaling**: the global grid is fixed. The speedup is `t_it(1) / t_it(N)`, ideally `N`, and the efficiency `t_it(1) / (N · t_it(N))`, ideally 1.

The reference `t_it(1)` is the 1-process time of the same variant of the solver (on the CPU, the 1-thread time on the same grid). With MPI, the layout of the processes is chosen by `MPI_Dims_create`: 1 × 1, 2 × 1, 2 × 2, 4 × 2 and 4 × 4 for 1, 2, 4, 8 and 16 processes.

## Variants of the solver

The optimisations of the 2D solver can be switched off one by one through keywords of `navier_stokes_2d`. The results are the same bit for bit in every variant (the tests check this), so the variants differ only in speed. The benchmarks compare the default with each optimisation switched off on its own, and with all of them off:

| Variant | Keyword | What changes |
| :--- | :--- | :--- |
| `default` | | all optimisations on |
| `sync` | `sync_kernels = true` | every kernel launch waits until the kernel has finished, instead of queueing the kernels on one stream |
| `no-hide` | `hide_comm = false` | the pressure halo is exchanged after the whole pressure update, instead of while the inner cells are updated |
| `no-event` | `event_wait = false` | the hidden update starts after the CPU has waited for the GPU (`@hide_communication`), instead of ordering the streams with CUDA events |
| `igg-halo` | `direct_halo = false` | the pressure halo is exchanged with `update_halo!` of ImplicitGlobalGrid, dimension by dimension, instead of all four sides at once |
| `no-fuse-update` | `fuse_update = false` | the pressure update runs in its own kernel, instead of in one kernel with the residual and the search direction of the iteration before |
| `no-fuse` | `fuse_kernels = false` | no fused kernel at all: the face fluxes are written to memory by two kernels and read again by the residual kernel, and the pressure update has its own kernel |
| `none` | all of the above | no optimisation |

Some switches have no effect in some settings. On one process there is no halo exchange, so only `sync`, `no-fuse-update` and `no-fuse` matter. The CPU runs use one process, and with the Threads backend kernels always wait for each other, so they compare only `default`, `no-fuse-update` and `no-fuse`. The [GPU scaling](@ref performance-gpu) page explains the optimisations.

## Repeats and noise

Timings on daint vary between jobs and nodes by a few percent. Every benchmark therefore runs in three separate jobs, and all variants of one job run back to back on the same nodes. The pages give the median over the jobs; the bars in the figures go from the fastest to the slowest job, and the tables in `docs/benchmarks/summary.md` give the spread. In the campaign shown here two of the three jobs of the weak scaling with 8192 × 8192 cells per GPU failed on 2 GPUs (see [GPU scaling](@ref performance-gpu)), so its results on 4 to 16 GPUs come from one job.

## Raw data

The raw data are in [docs/benchmarks](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks), one file per experiment, with the outputs of all jobs one after the other. Each job's part starts with `#` lines naming the command, the backend, the commit, the Slurm job, its nodes and the package versions, then a line `# columns: …`, then one line per measurement (times in seconds). The figures and tables are made from these files:

```
julia --project=. scripts/plot_benchmark.jl
```

All results use Julia 1.13 (uenv `julia/26.3:v1`), ParallelStencil 0.17, ImplicitGlobalGrid 0.18, CUDA.jl 6.5 and Cray MPICH, with GPU-aware MPI for the GPU runs.
