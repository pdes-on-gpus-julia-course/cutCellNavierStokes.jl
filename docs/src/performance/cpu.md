# [CPU scaling](@id performance-cpu)

The Threads backend runs every kernel over the Julia threads of one process. The runs start Julia with `--threads=N,0`; without the `,0`, Julia adds an interactive thread that runs the main task, and every launch then has to wake the worker threads (see [Backends and MPI](@ref)). BLAS runs on one thread.

## Threads of one Grace CPU

One process, bound to the 72 cores of one Grace CPU, with 1 to 72 threads:

- **strong scaling**: a fixed grid of 4096 × 4096 cells,
- **weak scaling**: a band of 4096 × 512 cells per thread, so the grid grows from 4096 × 512 on one thread to 4096 × 36864 on 72.

*Figure (pending): Strong and weak scaling over the threads of one Grace CPU, `results/perf_cpu_threads.png`.*

!!! info "Results pending"
    The question here is where the memory bandwidth of the CPU saturates: `T_eff` against the number of threads, next to the memory-copy throughput of all cores.

## Several Grace CPUs with MPI

One MPI process per Grace CPU, each with 72 threads, on 1 to 16 CPUs (up to 4 nodes). Weak scaling with a block of 4096 × 4096 cells per process, strong scaling of a 16384 × 16384 grid. The variants compare the direct halo exchange with `update_halo!` and the fused with the separate kernels.

*Figure (pending): Weak scaling on Grace CPUs, `results/perf_cpu-weak.png`.*

*Figure (pending): Strong scaling on Grace CPUs, `results/perf_cpu-strong.png`.*

!!! info "Results pending"
    To be written from the tables "Weak/Strong scaling on Grace CPUs" in `docs/benchmarks/summary.md`.
