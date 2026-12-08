# Performance

Almost all of the run time goes into the pressure solve, so the benchmarks concentrate on the cost of one pressure iteration. This page follows the optimisations in the order we made them. Each step says what changed, which commit holds the code, how it was measured, and where the raw output is.

## Overview

| Step | Change | Code | Main result | Raw data |
| :--- | :--- | :--- | :--- | :--- |
| 1 | CPU baseline, array broadcasting | [`f22ed63`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/f22ed63) | reference for all later steps | [b0](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt) |
| 2 | ParallelStencil kernels, Threads backend | [`3a5f4e9`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/3a5f4e9) | 45 GB/s at 2048 × 1024 with 4 or 8 threads | [b1](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b1_threads_apple_m1_pro.txt) |
| 3 | CUDA backend, one GH200 | [`bebed0d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/bebed0d) | 10 × faster than 8 threads at 2048 × 1024; small grids limited by launch latency | [b3](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b3_cuda_daint_gh200.txt) |
| 4 | Several GPUs with MPI (ImplicitGlobalGrid) | [`1c4f9af`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/1c4f9af) | weak-scaling efficiency 0.83 on 16 GPUs | [b2](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b2_weak_scaling_daint_gh200.txt) |
| 5 | Halo exchange hidden behind the pressure update | [`344961d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/344961d) | 16 GPUs: 1.141 → 1.084 ms per iteration | [b4](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b4_hide_communication_daint_gh200.txt), [b5](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b5_nsys_pressure_iteration_daint_gh200.txt), [b8](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b8_stages_4096_daint_gh200.txt) |
| 6 | Kernels launched without waiting for each other | [`646902d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/646902d) | 1 GPU, small grids: 0.084 → 0.034 ms; 16 GPUs: 1.084 → 1.038 ms | [b7](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b7_cuda_sync_async_daint_gh200.txt), [b8](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b8_stages_4096_daint_gh200.txt), [b9](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b9_nsys_stages_daint_gh200.txt) |
| 7 | Hiding with larger blocks (8192 × 8192 per GPU) | [`646902d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/646902d) | efficiency on 16 GPUs 0.92 to 0.95; hiding saves 2 to 3 % | [b10](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b10_stages_8192_daint_gh200.txt), [b11](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b11_nsys_stages_8192_daint_gh200.txt) |
| 8 | No full GPU wait before the hidden update (CUDA events) | [`c2ea31f`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/c2ea31f) | 16 GPUs: 1.053 → 0.987 ms | [b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt), [b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt) |
| 9 | Direct halo exchange of the pressure | [`8090ed4`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/8090ed4), [`0b5bfc4`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/0b5bfc4) | exchange 171 → 56 µs; 16 GPUs: 0.987 → 0.942 ms, efficiency 0.83 → 0.94 | [b12](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b12_stages_4096_steps8_9_first_daint_gh200.txt), [b13](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b13_stages_8192_steps8_9_first_daint_gh200.txt), [b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt), [b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt) |
| 10 | Strong scaling, 16384 × 16384 on 1 to 16 GPUs | [`4ec87f0`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/4ec87f0) (solver as in step 6) | speedup 13.0 on 16 GPUs (efficiency 0.81), at least 0.95 up to 8 | [b18](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b18_strong_scaling_daint_gh200.txt) |

Steps 5 to 9 are compared in the same jobs on the same nodes (see [Comparing steps fairly](@ref)). Together, steps 5 and 6 make a pressure iteration on 16 GPUs 9 % faster (1.141 ms to 1.038 ms), and step 6 makes small grids on one GPU 2.5 times faster. Steps 8 and 9 take another 10 % off on 16 GPUs with 4096 × 4096 cells each (1.053 ms to 0.942 ms, measured in the same jobs), and raise the weak-scaling efficiency there from 0.83 to 0.94.

## What is measured

```
julia --project=. [--threads=N,0] scripts/benchmark.jl [nx ...]
```

The script times whole solver calls with a fixed number of pressure iterations and takes differences between runs, so the solver itself needs no timers. It reports:

- `t_it`, the wall time of one pressure iteration,
- `t_out`, the time per time step spent outside the pressure loop,
- `T_eff = A_eff / t_it`, the effective memory throughput of the pressure iteration.

`A_eff` counts only the arrays a minimal implementation would have to access: the pressure and the search direction are read and written, the right-hand side and the two face-fraction arrays are read, which gives `A_eff = (2·2 + 3) · nx · ny · 8` bytes. It is kept fixed across all versions of the code, so `T_eff` can be compared between them. The actual kernels access more arrays than that, so `T_eff` is lower than the real memory traffic.

Each call ends by copying the fields back to the host, so on a GPU the timings include all GPU work. The differences only make sense if they are much larger than the jitter of a whole call (up to a few hundred ms on the GPU, where a call has a fixed cost of about 2 s). The `fit` column of `scripts/benchmark.jl` checks this: it should be close to 1.

The raw outputs of all runs are in [docs/benchmarks](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks). The plots on this page are made from them:

```
julia --project=. scripts/plot_benchmark.jl
```

### Comparing steps fairly

Timings on daint vary between jobs and nodes by a few percent, which is as large as some of the gains below. So from step 5 on, every step is compared in one job:

- The current code can still run the way earlier steps did. `sync_kernels = true` (`--sync-kernels` in the benchmark scripts) waits for every kernel as before step 6, `hide_comm = false` (`--no-hide-comm`) exposes the halo exchange as before step 5, `event_wait = false` (`--no-event-wait`) waits for the whole GPU before the hidden update as before step 8, and `direct_halo = false` (`--igg-halo`) exchanges the pressure halo with ImplicitGlobalGrid as before step 9. `fuse_kernels = false` (`--no-fuse`) runs the flux and residual kernels of the pressure iteration separately, writing the face fluxes to memory, instead of the one fused residual kernel. The results are identical bit for bit in every mode; the tests check this.
- `scripts/sbatch_daint_stages.sh` runs the stages (combinations of these flags, listed in the script) back to back for each GPU count, in one job; `--stages` selects some of them. We submitted it three times, so the spread between jobs is visible too.
- We checked that the flags really reproduce the old code: in one job, commit [`1c4f9af`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/1c4f9af) (step 4) took 1.109 ms per iteration on 4 GPUs, and the current code with both flags 1.117 ms, a difference of 0.7 % ([b6](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b6_reproduction_check_daint_gh200.txt)).

Since step 6, every benchmark output starts with the commit, the Slurm job, its nodes and the package versions. All GPU results on this page use Julia 1.13.1 (uenv `julia/26.3:v1`), ParallelStencil 0.17.2, ImplicitGlobalGrid 0.18.0, CUDA.jl 6.5.1 and the CUDA 12.9 runtime.

## Step 1: CPU baseline

Code: [`f22ed63`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/f22ed63), raw data: [b0](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt).

The starting point is the first version of the solver, written with array broadcasting, on one core of an Apple M1 Pro (Julia 1.12.7, BLAS on one thread). It is kept as the reference solution in [test/broadcast_reference_2d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/test/broadcast_reference_2d.jl).

![CPU baseline on the Apple M1 Pro](assets/results/benchmark_cpu_baseline.png)

A time step outside the pressure loop costs about as much as 5 pressure iterations. With the default tolerance, each of the first 300 steps of the default case needs between 2 `nx` and 6 `nx` pressure iterations, so the pressure solve takes nearly all of the run time. Three consecutive runs of the script agreed within about 4 %.

## Step 2: CPU threads

Code: [`3a5f4e9`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/3a5f4e9), raw data: [b1](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b1_threads_apple_m1_pro.txt).

The same machine with the ParallelStencil kernels and the Threads backend. The baseline is the gray dashed line.

![Threads backend on the Apple M1 Pro with 1, 4 and 8 threads](assets/results/benchmark_threads.png)

The four series are `--threads=1`, `--threads=4,0`, `--threads=8,0` and plain `--threads=8`. The kernels give bit-identical results to the broadcasting version. Per grid point they are faster, 1.6 times on one core at 2048 × 1024, and the pressure iteration reaches about 45 GB/s there with 4 and with 8 threads. `t_out` drops from 41.3 ms to 6.4 ms with 8 threads.

On small grids the picture is different. Every kernel launch pays for the task scheduling of `Threads.@threads`, whatever the grid size: an empty threaded loop takes about 12 µs with 1 thread, 5 µs with 4 and 10 µs with 8 on this machine, and a pressure iteration launches 8 kernels. Below about 512 × 256 the launches dominate and one core is slower than the broadcasting baseline.

The last series shows why Julia should be started with `--threads=N,0`. With plain `--threads=8`, Julia 1.12 adds an interactive thread that runs the main task. Every launch then has to wake the worker threads and costs about 50 µs.

## Step 3: One GPU

Code: [`bebed0d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/bebed0d), raw data: [b3](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b3_cuda_daint_gh200.txt).

The CUDA backend on one Nvidia GH200 of daint (Julia 1.13.1), with the CPU baseline and the 8-thread run from above as gray dashed lines.

![CUDA backend on one GH200](assets/results/benchmark_gh200.png)

Up to 1024 × 512 a pressure iteration takes a nearly constant 0.12 to 0.14 ms. The GPU is not busy at these sizes; the time is the latency of the 8 kernel launches, each of them followed by a wait until the kernel has finished (step 6 removes these waits). Up to 256 × 128 the GPU is slower than 8 CPU threads, and up to 128 × 64 even slower than the single-core baseline.

At 2048 × 1024 the pressure iteration reaches 467 GB/s and is 10 times faster than 8 threads (0.25 ms against 2.63 ms). The throughput is still rising at that size: with a 4096 × 4096 block, the weak-scaling run below reaches about 1000 GB/s on one GPU.

Every call also has a fixed cost of about 2.3 s on the GPU, the same for all grid sizes, against at most 0.1 s on the CPU. We have not looked into where it comes from.

## Step 4: Weak scaling on several GPUs

Code: [`1c4f9af`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/1c4f9af), raw data: [b2](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b2_weak_scaling_daint_gh200.txt).

```
srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l] [--n2=N] [--nt2=N] [--out=FILE]
```

In a weak-scaling test every process gets a block of the same size, so the problem grows with the number of GPUs. Ideally the time per iteration stays constant. The efficiency is `t_it(1) / t_it(N)`, which is 1 in the ideal case.

Here each GPU has a 4096 × 4096 block, so the grid grows from 4096 × 4096 on one GH200 to 16384 × 16384 on 16.

![Weak scaling on GH200: time per pressure iteration and per time step](assets/results/weak_scaling_time.png)

![Weak scaling on GH200: efficiency and throughput per GPU](assets/results/weak_scaling_efficiency.png)

A pressure iteration costs 0.13 ms more on 4 GPUs (one node) than on one, and 0.18 to 0.19 ms more from 8 GPUs (2 and 4 nodes) on. From 8 to 16 GPUs it stays nearly flat, at an efficiency of 0.83.

`t_out` scales worse and not monotonically (3.89 ms on 8 GPUs against 3.35 ms on 16). This number comes from only 200 time steps and a single job, so it is less reliable than `t_it`.

In these runs every kernel is followed by a wait, and the halo exchange of the pressure waits for the whole pressure update. Steps 5 and 6 change these two things.

## Step 5: Hiding the halo exchange

Code: [`344961d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/344961d). Raw data: first measurement [b4](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b4_hide_communication_daint_gh200.txt) and [b5](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b5_nsys_pressure_iteration_daint_gh200.txt), repeated measurement [b8](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b8_stages_4096_daint_gh200.txt).

After every pressure update the processes exchange the pressure values along their block boundaries. Until now the GPU waited during this exchange. With `hide_comm = true` (the default) the cells near the block boundaries are updated first. The exchange then runs while the GPU updates the remaining inner cells (ParallelStencil's `@hide_communication`). The results are identical bit for bit.

The first measurement, on 4 GPUs in one job, gave 1.114 ms per iteration with the exchange exposed and 1.072 ms with it hidden. That gain is no larger than the spread between jobs, so we repeated it on 1 to 16 GPUs in three jobs (step 6 code, run with `--sync-kernels` so that only the exchange differs). Medians over the three jobs, block 4096 × 4096 per GPU; the spread between jobs is at most 2.5 %:

| GPUs | `t_it`, exchange exposed | `t_it`, exchange hidden | Change | Efficiency, exposed → hidden |
| :--- | :--- | :--- | :--- | :--- |
| 4 | 1.120 ms | 1.080 ms | −3.6 % | 0.83 → 0.86 |
| 8 | 1.116 ms | 1.072 ms | −3.9 % | 0.83 → 0.87 |
| 16 | 1.141 ms | 1.084 ms | −5.0 % | 0.81 → 0.86 |

(The efficiency is against the median 1-GPU time of the same stage, 0.927 and 0.935 ms. Hiding is never active on one GPU, so these two only differ by noise.)

Hiding helps consistently, but only by 4 to 5 %.

### Where the time goes

To see why the gain is small we recorded both variants with Nsight Systems (`scripts/sbatch_nsys.sh`). The table shows one pressure iteration on the first of four GPUs, as medians over 52 iterations; the other three agree within a few microseconds ([b5](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b5_nsys_pressure_iteration_daint_gh200.txt)).

| Time in µs | Exposed | Hidden |
| :--- | :--- | :--- |
| Whole iteration | 1135 | 1113 |
| Some kernel is running | 856 | 871 |
| GPU idle | 279 | 242 |
| From the end of the previous kernel to the first pressure-update kernel | 11 | 47 |
| Pressure-update kernels, first to last | 121 | 159 |
| From the last pressure-update kernel to the next kernel | 229 | 128 |
| Halo exchange on the host, first to last MPI call | 156 | 167 |

Three things stand out:

- **The exchange is longer than the kernel that should hide it.** Updating the inner cells takes about 120 µs, the exchange about 160 µs. Even when both start together, the GPU still waits for the exchange to finish. Step 7 tests larger blocks, where the update takes longer.
- **Splitting the update has a cost.** With hiding, the update is five kernels (four boundary strips and the inner cells) on separate streams. Setting this up takes about 35 µs longer before the first kernel starts, and the strips add about 40 µs.
- **Most of the idle time is elsewhere.** The six large kernels of an iteration take 850 µs. The GPU is idle for another 240 to 280 µs, and the wait after the pressure update is only part of it. The rest is the gaps between the other kernels: after each launch, ParallelStencil's `@parallel` waits until the kernel has finished, and only then does the CPU launch the next one. Step 6 removes these waits.

## Step 6: Launching kernels without waiting

Code: [`646902d`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/646902d). Raw data: one GPU [b7](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b7_cuda_sync_async_daint_gh200.txt), weak scaling [b8](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b8_stages_4096_daint_gh200.txt), Nsight [b9](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b9_nsys_stages_daint_gh200.txt).

Kernels queued on the same CUDA stream run in the order they were queued, so there is no need to wait for each one. The solver now launches kernels with `@parallel_async` and waits only where it must:

- before a halo exchange, because ImplicitGlobalGrid and `@hide_communication` work on streams of their own and would not wait for kernels still writing the fields (only with several processes);
- before the host reads a value, which CUDA.jl's copies and reductions already do by themselves.

With this, the CPU can queue the next kernels while the GPU is still busy, and the GPU goes from one kernel to the next without a gap. The results are identical bit for bit to the waiting version, on one GPU and on four in all layouts, with and without hiding (tests in `test/runtests.jl` and `test/test_mpi.jl`). `sync_kernels = true` brings back the old behaviour.

### One GPU

Both modes in one job, on grids from 64 × 32 to 2048 × 1024 ([b7](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b7_cuda_sync_async_daint_gh200.txt)). We fixed the iteration counts at 10 000 per run, so that every timed difference is several seconds (`--n2=10010 --nt2=5002`). With the default counts, which are sized for the CPU, the differences were too small on the GPU and some results came out negative.

![One GH200: waiting for every kernel against no waits](assets/results/benchmark_gh200_async.png)

| Grid | `t_it`, wait for every kernel | `t_it`, no waits | Speed-up |
| :--- | :--- | :--- | :--- |
| 64 × 32 to 256 × 128 | 0.084 ms | 0.034 ms | 2.5 × |
| 1024 × 512 | 0.106 ms | 0.054 ms | 2.0 × |
| 2048 × 1024 | 0.183 ms | 0.134 ms | 1.4 × |
| 4096 × 4096 (from b8) | 0.927 ms | 0.875 ms | 1.06 × |

On small grids the pressure iteration was pure waiting: 8 launches, each followed by a wait that costs about 6 µs. Without the waits the floor drops from 0.084 to 0.034 ms. On large grids the kernels themselves dominate, so the gain shrinks to 6 % at 4096 × 4096. `t_out` drops as well, from 0.31 to 0.22 ms on small grids.

The 0.084 ms of the waiting version are lower than the 0.12 ms measured in step 3 with the same code. The difference comes from the machine, not the code: in one job the old code itself took 0.109 ms ([b6](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b6_reproduction_check_daint_gh200.txt)), which shows how much timings of this latency-bound case vary between jobs and nodes.

### Several GPUs

All four combinations of the two optimisations in three jobs, block 4096 × 4096 per GPU ([b8](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b8_stages_4096_daint_gh200.txt)). The points are medians over the jobs, the bars go from the fastest to the slowest job. The two no-wait runs on one GPU execute identical code (hiding is off on one process) and differ by 1 %, which gives an idea of the noise.

![Weak scaling of the four stages, block 4096 × 4096 per GPU](assets/results/stages_4096.png)

| GPUs | Wait, exposed (step 4) | Wait, hidden (step 5) | No waits, exposed | No waits, hidden (step 6) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 0.927 ms | 0.935 ms | 0.875 ms | 0.885 ms |
| 4 | 1.120 ms | 1.080 ms | 1.080 ms | 1.035 ms |
| 8 | 1.116 ms | 1.072 ms | 1.069 ms | 1.059 ms |
| 16 | 1.141 ms | 1.084 ms | 1.101 ms | 1.038 ms |

The two optimisations add up: each one saves about 40 µs per iteration on 4 and 16 GPUs, and both together save 85 µs (4 GPUs) to 103 µs (16 GPUs), 7.6 to 9.0 %. On 8 GPUs the jobs disagree more, and the gain from hiding without waits is within the spread.

The weak-scaling efficiency of the final version is 0.84 to 0.86. That is lower than with waiting and hiding (0.86 to 0.87), even though every multi-GPU time is shorter. Without the waits, the 1-GPU time drops by about 50 µs as well, so the remaining cost of the exchange is a larger share of a shorter iteration.

### Where the time goes now

Nsight Systems, one pressure iteration on the first of 4 GPUs, medians over 52 iterations, all four stages with the same code ([b9](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b9_nsys_stages_daint_gh200.txt)):

| Time in µs | Wait, exposed | Wait, hidden | No waits, exposed | No waits, hidden |
| :--- | :--- | :--- | :--- | :--- |
| Whole iteration | 1151 | 1124 | 1079 | 1075 |
| Some kernel is running | 859 | 870 | 858 | 874 |
| GPU idle | 292 | 255 | 221 | 200 |
| Idle before the first pressure-update kernel | 11 | 47 | 1 | 50 |
| Idle after the last pressure-update kernel | 240 | 140 | 221 | 124 |
| Halo exchange on the host, first to last MPI call | 158 | 179 | 156 | 169 |

Without the waits, all of the idle time of the exposed version (221 µs) now falls after the pressure update. The gaps between the other kernels are gone. What remains is the halo exchange, about 160 µs of MPI calls for 4096 values per side, plus the ghost-value kernels after it. Hiding cuts this wait to 124 µs, but 50 µs are lost before the update, where the solver waits for the GPU to finish and `@hide_communication` then sets up its five kernels.

## Step 7: Larger blocks

Code: unchanged from step 6. Raw data: weak scaling [b10](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b10_stages_8192_daint_gh200.txt), Nsight [b11](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b11_nsys_stages_8192_daint_gh200.txt).

Step 5 found that the inner update of a 4096 × 4096 block (120 µs) is too short to hide the exchange (about 160 µs). The update grows with the area of the block, the exchange only with its edge. So we ran all four stages again with 8192 × 8192 cells per GPU, on 1, 4 and 16 GPUs, in three jobs ([b10](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b10_stages_8192_daint_gh200.txt)):

![Weak scaling of the four stages, block 8192 × 8192 per GPU](assets/results/stages_8192.png)

| GPUs | Wait, exposed | Wait, hidden | No waits, exposed | No waits, hidden |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 3.506 ms | 3.518 ms | 3.500 ms | 3.435 ms |
| 4 | 3.738 ms | 3.662 ms | 3.721 ms | 3.652 ms |
| 16 | 3.805 ms | 3.696 ms | 3.799 ms | 3.713 ms |
| Efficiency on 16 GPUs | 0.92 | 0.95 | 0.92 | 0.93 |

On one GPU hiding is never active, so the four 1-GPU values differ only by the launch mode and by noise. The two no-wait values run identical code and still differ by 2 %, so differences below about 2 % between stages are not significant.

- **Larger blocks scale much better.** The efficiency on 16 GPUs is 0.92 to 0.95, against 0.80 to 0.86 with 4096 × 4096. The extra cost of 16 GPUs over one grows only with the edge of the block (0.21 to 0.30 ms without hiding), while the iteration takes four times longer.
- **Now hiding works as intended.** It saves 76 µs per iteration on 4 GPUs and 109 µs on 16, twice as much as with the smaller block. The timeline shows why: the inner update now takes 480 µs, longer than the exchange, and the wait after the pressure update drops from 240 µs to 40 µs.
- **Removing the waits no longer matters.** The kernels are four times longer, so the gaps between them are a small share of the iteration. The differences between the waiting and the non-waiting versions are within the noise.

Nsight Systems, first of 4 GPUs, medians over 52 iterations ([b11](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b11_nsys_stages_8192_daint_gh200.txt)):

| Time in µs | Wait, exposed | Wait, hidden | No waits, exposed | No waits, hidden |
| :--- | :--- | :--- | :--- | :--- |
| Whole iteration | 3689 | 3551 | 3642 | 3501 |
| Some kernel is running | 3393 | 3398 | 3370 | 3394 |
| GPU idle | 295 | 153 | 272 | 107 |
| Idle before the first pressure-update kernel | 12 | 50 | 1 | 52 |
| Idle after the last pressure-update kernel | 239 | 40 | 278 | 29 |
| Halo exchange on the host, first to last MPI call | 161 | 198 | 216 | 315 |

The timeline gives the no-wait, hidden version a 50 µs lead over the waiting, hidden one, but the wall-clock times above do not confirm it (3.652 against 3.662 ms on 4 GPUs). The timeline records only one short run per stage, so we rely on the wall-clock medians.

## Step 8: No full GPU wait before the hidden update

Code: [`c2ea31f`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/c2ea31f). Raw data: weak scaling [b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt), Nsight [b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt).

Step 6 left 50 µs of idle GPU before every hidden pressure update. `@hide_communication` starts by waiting on the CPU for all queued kernels, and only then launches the boundary strips and the inner cells on its own streams. Waiting is necessary, as the update reads the search vector written by the kernel before it, but it does not need the CPU: a CUDA event recorded on the main stream can make the other streams wait on the GPU.

We wrote the overlap by hand (`update_pressure_hidden_2d!` in `src/steps_2d.jl`). It is the same split as `@hide_communication`, with the waits moved to the GPU:

1. Record an event on the main stream. The four boundary-strip streams and the inner stream wait for it.
2. Launch the strips and the inner cells. The CPU waits only for the strips, then exchanges the halo.
3. The main stream waits for the inner cells, with a second event.

The first version was slower, not faster: 1.086 and 1.055 ms on 4 GPUs against 1.031 and 1.038 ms with the old path, in the same job ([b17](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b17_step8_first_attempts_daint_gh200.txt): uncommitted earlier versions of `c2ea31f`, on main `e9a0e7a`). The timeline showed why. The gap before the update was gone (49 → 7 µs), but the halo exchange took 70 µs longer, because ImplicitGlobalGrid's packing kernel started only after the whole inner update had finished. CUDA.jl (since 6.3) orders every use of an array on a new stream after its last use on another one. `P` had last been used by the inner update, so the exchange waited for it. `@hide_communication` switches this off for the arrays of its block, after waiting for them on the CPU, which is part of the 50 µs. Our version switches it off for `P` and the search vector without that wait (the order is set by the events), and waits for streams with a blocking `cuStreamSynchronize`, as ParallelStencil does. (CUDA.jl's default wait polls and was slower.)

Nsight Systems, 4 GPUs, medians over the 4 processes ([b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt)):

| Time in µs, block 4096 × 4096 | No waits, hidden (step 6) | Events (step 8) |
| :--- | :--- | :--- |
| Whole iteration | 1075 | 1001 |
| GPU idle | 201 | 112 |
| Idle before the first pressure-update kernel | 56 | 2 |
| Idle after the last pressure-update kernel | 117 | 132 |
| Halo exchange on the host, first to last MPI call | 171 | 167 |

The idle time before the update is gone, and the inner update also gets faster (162 → 125 µs from the first to the last update kernel), since the CPU no longer launches it late. Wall-clock times, medians of three jobs ([b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt)):

| GPUs | 4096², step 6 | 4096², step 8 | 8192², step 6 | 8192², step 8 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 0.874 ms | 0.887 ms | 3.464 ms | 3.470 ms |
| 4 | 1.042 ms | 1.000 ms | 3.678 ms | 3.665 ms |
| 8 | 1.046 ms | 1.045 ms | | |
| 16 | 1.053 ms | 0.987 ms | 3.738 ms | 3.675 ms |

With 4096 × 4096 cells the iteration is 4 % faster on 4 GPUs and 6 % on 16; on 8 GPUs there is no change. With the larger block the gain is below the noise (about 2 %), as the 50 µs are a small part of a 3.7 ms iteration.

## Step 9: Direct halo exchange

Code: [`8090ed4`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/8090ed4), then [`0b5bfc4`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/0b5bfc4). Raw data: weak scaling [b12](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b12_stages_4096_steps8_9_first_daint_gh200.txt), [b13](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b13_stages_8192_steps8_9_first_daint_gh200.txt) (first version), [b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt), Nsight [b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt).

The exchange itself was now the largest cost on several GPUs: about 170 µs for 32 kB per side. ImplicitGlobalGrid exchanges x and then y, each with its own pack kernel, stream wait, MPI calls, MPI wait and unpack. It does this in order so that the corner ghost cells are filled too. No pressure stencil reads the corners, so the four sides can be exchanged at once (`src/halo_2d.jl`):

1. One kernel packs the four boundary rows and columns into send buffers.
2. One wait for that kernel, then all eight `MPI_Irecv`/`MPI_Isend` calls and a single `MPI_Waitall`.
3. One kernel unpacks into the ghost cells, only on sides with a neighbour.

The buffers live on the GPU, so this needs CUDA-aware MPI (`IGG_CUDAAWARE_MPI=1`, as for ImplicitGlobalGrid). Without it, and on one process, the solver uses `update_halo!`.

The exchange became three times faster: 170 → 56 µs on the CPU, with 4096 × 4096 cells per GPU. But at first, hiding it got slower than exposing it (978 against 958 µs per iteration; with 8192 × 8192, 3534 against 3484 µs). The pack and unpack kernels ran on the main stream, which has the default priority, so they queued behind the blocks of the inner update. ImplicitGlobalGrid avoids this with high-priority streams. Running the direct exchange on one of the high-priority streams of the boundary strips, which are idle by then, fixed it ([`0b5bfc4`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/0b5bfc4)).

Nsight Systems, 4 GPUs, medians over the 4 processes ([b14](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b14_nsys_stages_steps8_9_daint_gh200.txt)):

| Time in µs | Events (step 8) | Direct, exposed | Direct, hidden, main stream | Direct, hidden (step 9) |
| :--- | :--- | :--- | :--- | :--- |
| **4096 × 4096** | | | | |
| Whole iteration | 1001 | 958 | 978 | 903 |
| GPU idle | 112 | 98 | 88 | 8 |
| Idle after the last pressure-update kernel | 132 | 98 | 107 | 35 |
| Halo exchange on the host, first to last MPI call | 167 | 56 | 63 | 71 |
| **8192 × 8192** | | | | |
| Whole iteration | 3400 | 3484 | 3534 | 3421 |
| Idle after the last pressure-update kernel | 13 | 102 | 139 | 12 |
| Halo exchange on the host, first to last MPI call | 244 | 64 | 93 | 92 |

With 4096 × 4096 cells the GPU is now idle for only 8 µs per iteration. With 8192 × 8192 cells the exchange was already hidden after step 8, so a faster exchange no longer shows. (With overlapping kernels, the time in which some kernel runs is counted per kernel, so the idle time can come out slightly negative; these rows are left out.)

Wall-clock times, medians of three jobs, the earlier stages measured in the same jobs ([b15](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b15_stages_4096_steps8_9_daint_gh200.txt), [b16](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b16_stages_8192_steps8_9_daint_gh200.txt)):

![Weak scaling of steps 6 to 9, block 4096 × 4096 per GPU](assets/results/stages_4096_steps8_9.png)

| GPUs | No waits, exposed (step 6) | No waits, hidden (step 6) | Events (step 8) | Direct, exposed | Direct, hidden (step 9) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 0.885 ms | 0.874 ms | 0.887 ms | 0.879 ms | 0.882 ms |
| 4 | 1.076 ms | 1.042 ms | 1.000 ms | 0.996 ms | 1.000 ms |
| 8 | 1.122 ms | 1.046 ms | 1.045 ms | 1.043 ms | 0.992 ms |
| 16 | 1.105 ms | 1.053 ms | 0.987 ms | 0.965 ms | 0.942 ms |
| Efficiency on 16 GPUs | 0.80 | 0.83 | 0.90 | 0.91 | 0.94 |

![Weak scaling of steps 6 to 9, block 8192 × 8192 per GPU](assets/results/stages_8192_steps8_9.png)

| GPUs | No waits, exposed (step 6) | No waits, hidden (step 6) | Events (step 8) | Direct, exposed | Direct, hidden (step 9) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 3.473 ms | 3.464 ms | 3.470 ms | 3.447 ms | 3.457 ms |
| 4 | 3.716 ms | 3.678 ms | 3.665 ms | 3.627 ms | 3.642 ms |
| 16 | 3.779 ms | 3.738 ms | 3.675 ms | 3.669 ms | 3.710 ms |
| Efficiency on 16 GPUs | 0.92 | 0.93 | 0.94 | 0.94 | 0.93 |

- **4096 × 4096 per GPU:** the direct exchange takes another 4.6 % off on 16 GPUs (0.987 → 0.942 ms). Steps 8 and 9 together take 10.5 % off (1.053 → 0.942 ms), and the efficiency on 16 GPUs rises from 0.83 to 0.94, as high as with the four times larger block before.
- **8192 × 8192 per GPU:** all stages from step 8 on are within the noise of each other. The exchange is hidden behind the long inner update either way.
- **Hiding a fast exchange gains little.** Exposed, the direct exchange is at most 5 % slower than hidden (on 8 GPUs) and with 8192 × 8192 cells not slower at all, so hiding now matters mainly when the exchange is slow.

The first version of step 9 ([b12](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b12_stages_4096_steps8_9_first_daint_gh200.txt), [b13](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b13_stages_8192_steps8_9_first_daint_gh200.txt)) measured in other jobs gives the same picture for the other stages. Its hidden direct exchange was 0.995 ms on 16 GPUs with 4096 × 4096 cells, against 0.969 ms exposed.
## Step 10: Strong scaling

Code: [`4ec87f0`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/commit/4ec87f0), solver unchanged from step 6, raw data: [b18](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b18_strong_scaling_daint_gh200.txt).

```
srun -n N julia --project=. scripts/benchmark_scaling.jl --global [nxXny] [--n2=N] [--nt2=N] [--out=FILE]
```

In a strong-scaling test the global grid stays fixed, so each GPU gets a smaller block as GPUs are added. Ideally `t_it` drops in proportion to the number of GPUs `N`. The speedup is `t_it(1) / t_it(N)`, ideally `N`, and the efficiency is `t_it(1) / (N · t_it(N))`, ideally 1.

The grid is 16384 × 16384, the largest grid of the weak-scaling runs. Its fields take about 36 GB, so it still fits on one GH200. On 1, 2, 4, 8 and 16 GPUs the blocks are 16384 × 16384, 8192 × 16384, 8192 × 8192, 4096 × 8192 and 4096 × 4096. So the 16-GPU run has the same block and layout as the 16-GPU point of the weak-scaling runs and should agree with it. The iteration time shrinks about `N`-fold, so the benchmark raises the iteration counts with `N` (`n2 = 10 + 1000 N`, `nt2 = 2 + 200 N`) to keep the time differences at several seconds. All runs use the final solver (no waits, exchange hidden) and come from one job.

![Strong scaling on GH200: time per pressure iteration and per time step](assets/results/strong_scaling_time.png)

![Strong scaling on GH200: speedup, efficiency and throughput per GPU](assets/results/strong_scaling_efficiency.png)

| GPUs | Block per GPU | `t_it` | Speedup | Efficiency | `T_eff` per GPU | `t_out` | Speedup of `t_out` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 16384 × 16384 | 13.93 ms | 1.00 | 1.00 | 1079 GB/s | 25.05 ms | 1.00 |
| 2 | 8192 × 16384 | 7.08 ms | 1.97 | 0.98 | 1062 GB/s | 15.85 ms | 1.58 |
| 4 | 8192 × 8192 | 3.60 ms | 3.87 | 0.97 | 1044 GB/s | 8.64 ms | 2.90 |
| 8 | 4096 × 8192 | 1.82 ms | 7.63 | 0.95 | 1030 GB/s | 4.40 ms | 5.70 |
| 16 | 4096 × 4096 | 1.07 ms | 12.99 | 0.81 | 876 GB/s | 2.82 ms | 8.89 |

- **The pressure iteration scales almost ideally up to 8 GPUs.** Its efficiency stays at 0.95 or above, and each GPU keeps more than 1000 GB/s. Every multi-GPU run is only 80 to 120 µs slower than the ideal `t_it(1) / N`. With blocks of 4096 × 8192 or larger, the inner update takes long enough to hide most of the exchange (step 7), so only this small remainder is left over.
- **On 16 GPUs the efficiency drops to 0.81.** The iteration is 200 µs slower than the ideal 0.87 ms. The block is now 4096 × 4096, the size at which step 5 found the inner update (about 120 µs) too short to hide the exchange (about 160 µs). The exchange stays about the same size, the work per GPU keeps shrinking, so this remainder becomes a fifth of the iteration. Even smaller blocks per GPU would scale worse still.
- **The 16-GPU run agrees with weak scaling.** It has the same block and layout as the 16-GPU point of step 6, and takes 1.072 ms against 1.038 ms there. The 4-GPU run (3.60 ms) is likewise close to the 4-GPU point of step 7 with the same 8192 × 8192 block (3.65 ms). The two measurements come from different jobs, and these 1 to 3 % are within the spread between jobs.
- **The rest of the step scales worse.** `t_out` has an efficiency of only 0.79 on 2 GPUs and 0.56 on 16. Outside the pressure loop, the halo exchange of the velocities is never hidden, so its full cost is added to every step while the work per GPU shrinks. `t_out` also comes from only 200 to 3200 time steps in a single job, so it is less reliable than `t_it`.

As the pressure iteration dominates the run time, a whole 16384 × 16384 run is about 13 times faster on 16 GPUs than on one. Up to 8 GPUs, i.e. down to about 34 million cells per GPU, adding GPUs is almost free; below that, the halo exchange takes over.

## What is left

- **The velocity halos.** Steps 8 and 9 cover only the pressure in 2D, which is exchanged in every pressure iteration. The velocities (once per time step) and the 3D solver still use `update_halo!`.
- **Kernel fusion.** `flux_x!`, `flux_y!` and `residual!` read and write the same arrays one after the other. Fusing them would cut memory traffic in every pressure iteration, on one GPU and on many.
- **Block size.** With 8192 × 8192 cells a GPU holds about 9 GB of fields in its 96 GB, so even larger blocks are possible. They would scale still better, but each iteration would take longer, so they only pay off for problems that large.

## Reproducing the results

Every raw file in [docs/benchmarks](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks) names in its header the command, the code and the job that produced it. To run a step again, check out its commit, set the backend (see [Running on a cluster (daint)](@ref)) and submit the command from the repository root. Steps 4 to 9 can also be run with the current code, using the flags of [Comparing steps fairly](@ref).

| Step | Raw data | Command |
| :--- | :--- | :--- |
| 1 | b0 | `julia --project=. scripts/benchmark.jl` at commit `f22ed63` (Apple M1 Pro) |
| 2 | b1 | `julia --project=. --threads=N,0 scripts/benchmark.jl` at commit `3a5f4e9` (Apple M1 Pro) |
| 3 | b3 | `sbatch scripts/sbatch_daint.sh benchmark` at commit `bebed0d` |
| 4 | b2 | `sbatch scripts/sbatch_daint_weak.sh` at commit `1c4f9af` |
| 4 to 6, check | b6 | the old commits and the current code with `--sync-kernels --no-hide-comm`, in one job (script at the end of b6) |
| 6, one GPU | b7 | `sbatch scripts/sbatch_daint.sh benchmark-stages --n2=10010 --nt2=5002` |
| 4 to 6, several GPUs | b8 | `sbatch scripts/sbatch_daint_stages.sh`, three times |
| 4 to 6, timeline | b9 | `sbatch scripts/sbatch_nsys.sh <stage>` for the four stages, then `nsys export` and `scripts/nsys_iteration.py` |
| 7 | b10 | `sbatch scripts/sbatch_daint_stages.sh 8192x8192 --procs="1 4 16"`, three times |
| 7, timeline | b11 | `sbatch scripts/sbatch_nsys.sh <stage> 8192x8192` |
| 9, first version | b12, b13 | `sbatch scripts/sbatch_daint_stages.sh [8192x8192 --procs="1 4 16"] --stages="async-exposed async-hidden event-hidden direct-exposed direct-hidden"` at commit `893dcc1`, three times each |
| 8 and 9, timeline | b14 | `sbatch scripts/sbatch_nsys.sh <stage> [8192x8192]` at commits `893dcc1` and `0b5bfc4` (see the header) |
| 8 and 9 | b15, b16 | as b12, b13 at commit `0b5bfc4` |
| 8, first attempts | b17 | uncommitted code, 4 GPUs, see the header |
| 10 | b18 | `sbatch scripts/sbatch_daint_strong.sh` at commit `4ec87f0` |

Steps 6 and 7 were measured with commit `646902d`, except b7 (`d594498`, which adds `--n2` and `--nt2` to `scripts/benchmark.jl`) and b11 (`737cd6d`, which adds the block size to the profiling scripts). The solver code is the same in all three. The first measurement of step 5 (b4, b5) used commit `344961d`. Before step 10, `scripts/benchmark_scaling.jl` was called `scripts/benchmark_weak_scaling.jl`, which is the name the raw files of steps 4 to 9 give.
