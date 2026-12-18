# Performance

The pressure solve takes almost all the run time, so we benchmark one pressure iteration, mostly of the 2D solver. All runs are on CSCS daint: four GH200 per node, each a 72-core Grace CPU with an H100 GPU (96 GB HBM3).

- [One device](@ref performance-single): one GH200 and one Grace CPU (1 to 72 threads) across grid sizes; a laptop for comparison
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

The 3D solver reaches 1325 GB/s on one GH200 (256 × 256 × 256, 40 % of ``T_\mathrm{peak}``), weak-scaling efficiency 0.92 and strong-scaling speedup 9.3 on 16 GPUs (512 × 256 × 256, the grid of the 3D videos); see [3D solver](@ref performance-3d).

## [How we measure](@id performance-methodology)

The solver times itself and returns `perf` (see [Usage](@ref)). After an untimed warm-up step, the device is synchronised around every pressure solve and the times are summed; with several processes the slowest counts. From ``t_\mathrm{it}``, the time per pressure iteration, we compute the effective memory throughput ([Räss et al., 2022](@ref references-method))

```math
T_\mathrm{eff} = \frac{A_\mathrm{eff}}{t_\mathrm{it}}, \qquad A_\mathrm{eff} = 7 \cdot n_x n_y \cdot 8~\mathrm{B}.
```

(For the 3D solver ``A_\mathrm{eff} = 8 \cdot n_x n_y n_z \cdot 8~\mathrm{B}``, with a third face-fraction array.)

``A_\mathrm{eff}`` counts only what a minimal implementation must access: pressure and search direction are read and written, the right-hand side and the two face fractions only read. The kernels move more, so ``T_\mathrm{eff}`` is a lower bound. ``T_\mathrm{peak}`` is the throughput of a simple memory copy on the largest grid.

The convergence check is off and the iteration count fixed, so a measurement takes about 10 s in scaling runs and at least 2 s in grid sweeps. Since timings vary by a few percent between jobs, each benchmark runs in three jobs; we report the median, with error bars from fastest to slowest. Ideal scaling efficiency is 1:

- **Weak scaling** (same work per GPU): efficiency ``E = t_\mathrm{it}(1) / t_\mathrm{it}(N)``.
- **Strong scaling** (same global grid): speedup ``S = t_\mathrm{it}(1) / t_\mathrm{it}(N)`` and efficiency ``E = S / N``.

### Variants of the solver

Each optimisation has a keyword of `navier_stokes_2d` and `navier_stokes_3d` to switch it off; the results stay bit for bit the same (tested). The variants:

| Variant | Keyword | Switches off |
| :--- | :--- | :--- |
| `sync` | `sync_kernels = true` | launching kernels without waiting |
| `no-hide` | `hide_comm = false` | hiding the halo exchange |
| `no-event` | `event_wait = false` | CUDA events (uses `@hide_communication` instead) |
| `igg-halo` | `direct_halo = false` | the direct halo exchange (uses `update_halo!` instead) |
| `no-fuse-update` | `fuse_update = false` | the fused iteration |
| `no-fuse` | `fuse_kernels = false` | all fused kernels |
| `none` | all of the above | all optimisations |

[Multi-GPU scaling](@ref performance-gpu) explains each. On one device only `sync` and the fused kernels matter; on the CPU kernels wait for each other anyway, so only fusion is compared.

## Running the benchmarks

`scripts/benchmark_daint.sh` (with `--3d` for the 3D solver) submits all benchmarks; [Running on a cluster (daint)](@ref daint-benchmarks) lists its options. Raw data go to [`docs/benchmarks`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/benchmarks), all tables with the spread between jobs to [`summary.md`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/summary.md). `scripts/plot_slides.jl` draws the presentation figures from the same data.

The 2D numbers were measured on 8 and 9 December 2026, the [3D](@ref performance-3d) ones on 9 and 10 December 2026. The time loop and pressure solver have not changed since.
