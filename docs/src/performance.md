# Performance

Almost all of the run time goes into the pressure solve, so the benchmarks concentrate on the cost of one pressure iteration.

## What is measured

```
julia --project=. [--threads=N,0] scripts/benchmark.jl [nx ...]
```

The script times whole solver calls with a fixed number of pressure iterations and takes differences between runs, so the solver itself needs no timers. It reports:

- `t_it`, the wall time of one pressure iteration,
- `t_out`, the time per time step spent outside the pressure loop,
- `T_eff = A_eff / t_it`, the effective memory throughput of the pressure iteration.

`A_eff` counts only the arrays a minimal implementation would have to access: the pressure and the search direction are read and written, the right-hand side and the two face-fraction arrays are read, which gives `A_eff = (2·2 + 3) · nx · ny · 8` bytes. It is kept fixed across all versions of the code, so `T_eff` can be compared between them. The actual kernels access more arrays than that, so `T_eff` is lower than the real memory traffic.

On a GPU every kernel launch is synchronised and the fields are copied back to the host at the end of a call, so the timings include all GPU work.

The raw outputs of all runs are in [docs/benchmarks](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks). The plots on this page are made from them:

```
julia --project=. scripts/plot_benchmark.jl
```

## CPU baseline

The starting point is the first version of the solver, written with array broadcasting, on one core of an Apple M1 Pro (Julia 1.12.7, BLAS on one thread). It is kept as the reference solution in [test/broadcast_reference_2d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/test/broadcast_reference_2d.jl).

![CPU baseline on the Apple M1 Pro](assets/results/benchmark_cpu_baseline.png)

A time step outside the pressure loop costs about as much as 5 pressure iterations. With the default tolerance, each of the first 300 steps of the default case needs between 2 `nx` and 6 `nx` pressure iterations, so the pressure solve takes nearly all of the run time. Three consecutive runs of the script agreed within about 4 %.

## CPU threads

The same machine with the ParallelStencil kernels and the Threads backend. The baseline is the gray dashed line.

![Threads backend on the Apple M1 Pro with 1, 4 and 8 threads](assets/results/benchmark_threads.png)

The four series are `--threads=1`, `--threads=4,0`, `--threads=8,0` and plain `--threads=8`. The kernels give bit-identical results to the broadcasting version. Per grid point they are faster, 1.6 times on one core at 2048 × 1024, and the pressure iteration reaches about 45 GB/s there with 4 and with 8 threads. `t_out` drops from 41.3 ms to 6.4 ms with 8 threads.

On small grids the picture is different. Every kernel launch pays for the task scheduling of `Threads.@threads`, whatever the grid size: an empty threaded loop takes about 12 µs with 1 thread, 5 µs with 4 and 10 µs with 8 on this machine, and a pressure iteration launches 8 kernels. Below about 512 × 256 the launches dominate and one core is slower than the broadcasting baseline.

The last series shows why Julia should be started with `--threads=N,0`. With plain `--threads=8`, Julia 1.12 adds an interactive thread that runs the main task. Every launch then has to wake the worker threads and costs about 50 µs.

## One GPU

The CUDA backend on one Nvidia GH200 of daint (Julia 1.13.1), with the CPU baseline and the 8-thread run from above as gray dashed lines.

![CUDA backend on one GH200](assets/results/benchmark_gh200.png)

Up to 1024 × 512 a pressure iteration takes a nearly constant 0.12 to 0.14 ms. The GPU is not busy at these sizes; the time is the latency of the 8 kernel launches, each of them synchronised. Up to 256 × 128 the GPU is slower than 8 CPU threads, and up to 128 × 64 even slower than the single-core baseline.

At 2048 × 1024 the pressure iteration reaches 467 GB/s and is 10 times faster than 8 threads (0.25 ms against 2.63 ms). The throughput is still rising at that size: with a 4096 × 4096 block, the weak-scaling run below reaches about 1000 GB/s on one GPU.

Every call also has a fixed cost of about 2.3 s on the GPU, the same for all grid sizes, against at most 0.1 s on the CPU. We have not looked into where it comes from.

## Weak scaling on several GPUs

```
srun -n N julia --project=. scripts/benchmark_weak_scaling.jl [nx_lXny_l] [--n2=N] [--nt2=N] [--out=FILE]
```

In a weak-scaling test every process gets a block of the same size, so the problem grows with the number of GPUs. Ideally the time per iteration stays constant. The efficiency is `t_it(1) / t_it(N)`, which is 1 in the ideal case.

Here each GPU has a 4096 × 4096 block, so the grid grows from 4096 × 4096 on one GH200 to 16384 × 16384 on 16.

![Weak scaling on GH200: time per pressure iteration and per time step](assets/results/weak_scaling_time.png)

![Weak scaling on GH200: efficiency and throughput per GPU](assets/results/weak_scaling_efficiency.png)

A pressure iteration costs 0.13 ms more on 4 GPUs (one node) than on one, and 0.18 to 0.19 ms more from 8 GPUs (2 and 4 nodes) on. From 8 to 16 GPUs it stays nearly flat, at an efficiency of 0.83.

We have not profiled where the extra time goes. The most likely cause is the halo exchange of the pressure after every update, which waits for the whole update and then blocks the GPU, together with the global reductions of the convergence check and the dot products. Hiding the exchange behind the inner part of the update (ParallelStencil's `@hide_communication`) would address the first part.

`t_out` scales worse and not monotonically (3.89 ms on 8 GPUs against 3.35 ms on 16). This number comes from only 200 time steps and a single job, so it is less reliable than `t_it`.
