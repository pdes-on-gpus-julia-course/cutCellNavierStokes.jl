# [One device](@id performance-single)

One Grace CPU (all 72 cores, Julia started with `--threads=72,0`) and one GH200, on grids from 64 × 32 to 8192 × 4096 cells on the CPU and to 16384 × 16384 on the GPU. The dotted lines are the memory-copy throughput of each device, measured the same way.

*Figure (pending): t_it and T_eff against the grid size, Grace CPU and GH200, `results/perf_single_device.png`.*

!!! info "Results pending"
    To be written from the tables "One device" in `docs/benchmarks/summary.md`: `T_peak` of both devices, the largest `T_eff` and its share of `T_peak`, the grid size from which the GPU is no longer limited by the launch latency, the gain of the fused kernel and of launching without waits on small and on large grids.
