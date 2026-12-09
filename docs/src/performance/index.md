# Performance

Almost all of the run time of the solver goes into the pressure solve, so the benchmarks measure the cost of one pressure iteration of the 2D solver, `t_it`, and its effective memory throughput `T_eff`. They run on the GH200 nodes of CSCS daint. Each node has four GH200 superchips, each a 72-core Grace CPU next to an H100 GPU with 96 GB of HBM3.

| Page | What it shows |
| :--- | :--- |
| [Methodology](@ref performance-methodology) | how the solver times itself, `T_eff` and `T_peak`, efficiencies, the variants of the solver, repeats and raw data |
| [One device](@ref performance-single) | one Grace CPU and one GH200 against the grid size, next to the memory-copy throughput |
| [CPU threads](@ref performance-cpu) | the grid sweep of one Grace CPU at 1 to 72 threads, next to the memory-copy throughput |
| [GPU scaling](@ref performance-gpu) | strong and weak scaling on up to 16 GH200, with and without each optimisation of the solver |

The numbers on these pages come from the run of `scripts/benchmark_daint.sh` at commit `90bcf5b` on 8 and 9 December 2026. The weak scaling with 8192 × 8192 cells per GPU was run again, at the same commit, on 9 December. Its tables are in [`docs/benchmarks/summary.md`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/summary.md).

## In brief

| | Result |
| :--- | :--- |
| One GH200, 4096 × 4096 | `t_it` = 0.552 ms, `T_eff` = 1701 GB/s (51 % of `T_peak` = 3306 GB/s) |
| One Grace CPU, 4096 × 4096 | `t_it` = 5.42 ms, `T_eff` = 173 GB/s (33 % of `T_peak` = 532 GB/s) |
| Weak scaling, 16 GH200, 4096 × 4096 each | efficiency 0.80 |
| Weak scaling, 16 GH200, 8192 × 8192 each | efficiency 0.89 |
| Strong scaling, 16384 × 16384 on 16 GH200 | speedup 15.2, efficiency 0.95 |
| Strong scaling, 4096 × 4096 on 16 GH200 | speedup 3.6, efficiency 0.23 (3.7 on 8 GH200) |

The fused kernels make an iteration 1.4 to 1.7 times faster on both devices. Of the optimisations around the halo exchange, the CUDA events matter most (20 % with blocks of 4096 × 4096); the direct exchange and launching without waits pay off mainly with small blocks.

## Running all benchmarks

One command on a daint login node, from the repository root, submits the whole campaign:

```
scripts/benchmark_daint.sh
```

It runs the CPU benchmarks with the Threads backend and then the GPU benchmarks with the CUDA backend, each of them three times in separate jobs, and finally merges the raw data into `docs/benchmarks/`, plots the figures into `results/` and writes the tables to `docs/benchmarks/summary.md`. `scripts/benchmark_daint.sh --quick` runs a short version on one node, to test the pipeline. [Running on a cluster (daint)](@ref daint-benchmarks) lists the jobs and options.

The 3D solver is not part of this campaign; `scripts/sbatch_daint_bench_3d.sh` benchmarks it on its own.
