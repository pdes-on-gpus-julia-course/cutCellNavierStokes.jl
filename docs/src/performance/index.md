# Performance

Almost all of the run time of the solver goes into the pressure solve, so the benchmarks measure the cost of one pressure iteration of the 2D solver, `t_it`, and its effective memory throughput `T_eff`. They run on the GH200 nodes of CSCS daint. Each node has four GH200 superchips, each a 72-core Grace CPU next to an H100 GPU with 96 GB of HBM3.

| Page | What it shows |
| :--- | :--- |
| [Methodology](@ref performance-methodology) | how the solver times itself, `T_eff` and `T_peak`, efficiencies, the variants of the solver, repeats and raw data |
| [One device](@ref performance-single) | one Grace CPU and one GH200 against the grid size, next to the memory-copy throughput |
| [CPU scaling](@ref performance-cpu) | strong and weak scaling over the threads of one Grace CPU, and over up to 16 Grace CPUs with MPI |
| [GPU scaling](@ref performance-gpu) | strong and weak scaling on up to 16 GH200, with and without each optimisation of the solver, and CPU against GPU |

!!! info "Results pending"
    The numbers on these pages come from the next run of `scripts/benchmark_daint.sh`. Its tables are written to [`docs/benchmarks/summary.md`](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/docs/benchmarks/summary.md). The figures are named in the text until `results/perf_*.png` exist, since Documenter stops at missing images.

## In brief

| | Result |
| :--- | :--- |
| One GH200, 4096 × 4096 | `t_it` = …, `T_eff` = … (… % of `T_peak`) |
| One Grace CPU, 4096 × 4096 | `t_it` = …, `T_eff` = … (… % of `T_peak`) |
| Weak scaling, 16 GH200, 4096 × 4096 each | efficiency … |
| Strong scaling, 16384 × 16384 on 16 GH200 | speedup …, efficiency … |
| Strong scaling, 4096 × 4096 on 16 GH200 | speedup …, efficiency … |

## Running all benchmarks

One command on a daint login node, from the repository root, submits the whole campaign:

```
scripts/benchmark_daint.sh
```

It runs the CPU benchmarks with the Threads backend and then the GPU benchmarks with the CUDA backend, each of them three times in separate jobs, and finally merges the raw data into `docs/benchmarks/`, plots the figures into `results/` and writes the tables to `docs/benchmarks/summary.md`. `scripts/benchmark_daint.sh --quick` runs a short version on one node, to test the pipeline. [Running on a cluster (daint)](@ref daint-benchmarks) lists the jobs and options.

The 3D solver is not part of this campaign; `scripts/sbatch_daint_bench_3d.sh` benchmarks it on its own.
