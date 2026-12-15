# Performance

Almost all of the run time goes into the pressure solve, so we benchmark one pressure iteration, mostly of the 2D solver. All runs are on CSCS daint, which has four GH200 per node. Each GH200 pairs a 72-core Grace CPU with an H100 GPU (96 GB of HBM3).

- [One device](@ref performance-single): one GH200 and one Grace CPU across grid sizes, and the CPU with 1 to 72 threads; a laptop for comparison
- [Multi-GPU scaling](@ref performance-gpu): weak and strong scaling on up to 16 GPUs, and what each optimisation is worth
- [3D solver](@ref performance-3d): the same measurements for the 3D solver

## Results in brief

| Setup | Result |
| :--- | :--- |
| One GH200, 4096 × 4096 | 0.552 ms per iteration, ``T_\mathrm{eff}`` = 1701 GB/s (51 % of ``T_\mathrm{peak}``) |
| One Grace CPU, 4096 × 4096 | 5.42 ms per iteration, ``T_\mathrm{eff}`` = 173 GB/s (33 % of ``T_\mathrm{peak}``) |
| Weak scaling to 16 GPUs | efficiency 0.80 with 4096 × 4096 per GPU, 0.89 with 8192 × 8192 |
| Strong scaling, 16384 × 16384 on 16 GPUs | speedup 15.2 (efficiency 0.95) |
| Strong scaling, 4096 × 4096 on 16 GPUs | speedup 3.6 (efficiency 0.23) |

The fused kernels make an iteration 1.4 to 1.7 times faster on both devices. In the halo exchange, the most important optimisation is the use of CUDA events.

The 3D solver reaches 1325 GB/s on one GH200 (256 × 256 × 256, 40 % of ``T_\mathrm{peak}``), a weak-scaling efficiency of 0.92 on 16 GPUs and a strong-scaling speedup of 9.3 on 16 GPUs for the 512 × 256 × 256 grid of the 3D videos; see [3D solver](@ref performance-3d).

## [How we measure](@id performance-methodology)

As in the course, the solver times itself and returns the timings in `perf` (see [Usage](@ref)). The first time step is an untimed warm-up. After that, we synchronise the device before and after every pressure solve and add up the time. With several processes, the slowest one counts. The main result is ``t_\mathrm{it}``, the time of one pressure iteration. From it we compute the effective memory throughput ([Räss et al., 2022](@ref references-method))

```math
T_\mathrm{eff} = \frac{A_\mathrm{eff}}{t_\mathrm{it}}, \qquad A_\mathrm{eff} = 7 \cdot n_x n_y \cdot 8~\mathrm{B}.
```

(For the 3D solver ``A_\mathrm{eff} = 8 \cdot n_x n_y n_z \cdot 8~\mathrm{B}``, with a third face-fraction array.)

``A_\mathrm{eff}`` counts only the arrays that a minimal implementation must access. The pressure and the search direction are read and written; the right-hand side and the two face-fraction arrays are only read. The kernels actually move more data, so ``T_\mathrm{eff}`` is a lower bound. We compare it with ``T_\mathrm{peak}``, the throughput of a simple memory copy on the largest grid.

We switch off the convergence check and run a fixed number of iterations, so that one measurement takes about 10 s in the scaling runs and at least 2 s in the grid sweeps. Timings on daint vary by a few percent between jobs, so every benchmark runs in three separate jobs. We report the median; the error bars span the fastest and the slowest job.

For scaling, the ideal efficiency is 1 in both cases:

- **Weak scaling** (same work per GPU): efficiency ``E = t_\mathrm{it}(1) / t_\mathrm{it}(N)``.
- **Strong scaling** (same global grid): speedup ``S = t_\mathrm{it}(1) / t_\mathrm{it}(N)`` and efficiency ``E = S / N``.

### Variants of the solver

Every optimisation can be switched off with a keyword of `navier_stokes_2d` and `navier_stokes_3d`. The results stay the same bit for bit (the tests check this); only the speed changes. We compare the default solver with the following variants:

| Variant | Keyword | Switches off |
| :--- | :--- | :--- |
| `sync` | `sync_kernels = true` | launching kernels without waiting |
| `no-hide` | `hide_comm = false` | hiding the halo exchange |
| `no-event` | `event_wait = false` | CUDA events (uses `@hide_communication` instead) |
| `igg-halo` | `direct_halo = false` | the direct halo exchange (uses `update_halo!` instead) |
| `no-fuse-update` | `fuse_update = false` | the fused iteration |
| `no-fuse` | `fuse_kernels = false` | all fused kernels |
| `none` | all of the above | all optimisations |

[Multi-GPU scaling](@ref performance-gpu) explains each optimisation. On one device there is no halo exchange, so only `sync` and the fused kernels matter. On the CPU, every kernel waits for the previous one anyway, so there we compare only the fused kernels.

## Running the benchmarks

`scripts/benchmark_daint.sh` submits all benchmarks on daint with one command; [Running on a cluster (daint)](@ref daint-benchmarks) lists its options. It writes the raw data to [`docs/benchmarks`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks), and all tables, including the spread between jobs, to [`summary.md`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/summary.md). The numbers on these pages are from commit `90bcf5b`, run on 8 and 9 December 2026; the solver, the tests and the benchmark scripts are unchanged from that commit in `main` (`328d027`). `scripts/plot_slides.jl` draws the figures of the presentation from the same raw data. `scripts/benchmark_daint.sh --3d` runs the same campaign for the 3D solver, with its own experiments (`cpu-sweep-3d`, `gpu-sweep-3d`, `gpu-weak-3d`, `gpu-strong-3d`) and tables in `summary.md`. The numbers on the [3D solver](@ref performance-3d) page are from commit `ddf1609`, run on 9 and 10 December 2026; the solver is unchanged from that commit.
