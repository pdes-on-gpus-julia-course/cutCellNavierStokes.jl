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

These runs were made before the halo exchange could be hidden (see the next section), so the exchange waits for the whole pressure update.

`t_out` scales worse and not monotonically (3.89 ms on 8 GPUs against 3.35 ms on 16). This number comes from only 200 time steps and a single job, so it is less reliable than `t_it`.

## Hiding the halo exchange

After every pressure update the processes exchange the pressure values along their block boundaries. In the runs above the GPU waits during this exchange. With `hide_comm = true`, now the default, the cells near the block boundaries are updated first, and the exchange then runs while the GPU updates the remaining inner cells (ParallelStencil's `@hide_communication`). The results are identical bit for bit.

On 4 GH200 with a 4096 × 4096 block each, in one job ([raw times](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b4_hide_communication_daint_gh200.txt)):

| Run | `t_it` | Efficiency against 1 GPU |
| :--- | :--- | :--- |
| 1 GPU | 0.931 ms | |
| 4 GPUs, exchange exposed (`--no-hide-comm`) | 1.114 ms | 0.84 |
| 4 GPUs, exchange hidden | 1.072 ms | 0.87 |

Hiding makes the pressure iteration 4 % faster. That is a small gain, and no larger than the spread between jobs: the same exposed configuration took 1.061 ms in the weak-scaling job above.

### Where the time goes

To see why the gain is small we recorded both variants with Nsight Systems (`scripts/sbatch_nsys.sh`). The table shows one pressure iteration on the first of the four GPUs, as medians over 52 iterations; the other three agree within a few microseconds ([all values](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/b5_nsys_pressure_iteration_daint_gh200.txt)).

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

- **The exchange is longer than the kernel that should hide it.** Updating the inner cells takes about 120 µs, the exchange about 160 µs. Even when both start together, the GPU still waits for the exchange to finish.
- **Splitting the update has a cost.** With hiding, the update is five kernels (four boundary strips and the inner cells) on separate streams. Setting this up takes about 35 µs longer before the first kernel starts, and the strips add about 40 µs.
- **Most of the idle time is elsewhere.** The six large kernels of an iteration take 850 µs. The GPU is idle for another 240 to 280 µs, of which the wait after the pressure update is only a part. The rest is the gaps between the other kernel launches, each of which is synchronised.

In total the wait after the update drops by 100 µs, but 75 µs of that is spent earlier in the same phase, which leaves about 25 µs per iteration, as in the first row.

We expect hiding to pay off more with a larger block per GPU, where the inner update lasts longer than the exchange. We have not measured that, nor the runs on 8 and 16 GPUs with hiding.
