<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=ffffff&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
  <source media="(prefers-color-scheme: light)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
  <img alt="cutCellNavierStokes.jl: Accelerated Fluids Simulations for Everyone" src="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
</picture>

[![CI](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml)
[![Format](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml)
![super cool project](https://img.shields.io/badge/super_cool_project-8A2BE2)

Final project repository for cut cell Navier-Stokes simulation.

## What it does

`CutCellNavierStokes.jl` solves the 2D incompressible Navier-Stokes equations for the flow past rigid bodies in a channel. The flow starts from rest and is driven by a pressure drop between inlet and outlet. Time stepping uses Chorin's projection method (explicit viscous step, first-order upwind advection, pressure projection). The bodies are described by a potential (level-set function, fluid where `potential(x, y) > 0`) and represented on a regular staggered Cartesian grid with the variational cut-cell approach of Batty et al. (2007). The full problem description is in [task.pdf](task.pdf).

## Results

Velocity magnitude, vorticity and pressure for the default setup (20 × 10 channel, cylinder radius 1 at (−5, 0.05), η = 10⁻³, 256 × 128 cells, 5000 time steps). The slightly off-centre cylinder triggers a von Kármán vortex street.

![Flow past a cylinder: velocity magnitude, vorticity and pressure](results/navier_stokes_2d.gif)

The full-quality video is in [results/navier_stokes_2d.mp4](results/navier_stokes_2d.mp4).

### Other bodies

The same setup with a 1 × 2 rectangle (left) and a triangle with its tip pointing upstream, vertices (−6, 0.05), (−4, 1.05), (−4, −0.95) (right), both centred at y = 0.05:

| Rectangle | Triangle |
| :---: | :---: |
| ![Flow past a rectangle: velocity magnitude, vorticity and pressure](results/navier_stokes_2d_rectangle.gif) | ![Flow past a triangle: velocity magnitude, vorticity and pressure](results/navier_stokes_2d_triangle.gif) |
| [full-quality video](results/navier_stokes_2d_rectangle.mp4) | [full-quality video](results/navier_stokes_2d_triangle.mp4) |

All videos are generated with `julia --project=. scripts/generate_videos.jl`.

## Usage

```julia
using Pkg; Pkg.activate("."); Pkg.instantiate()
using CutCellNavierStokes

navier_stokes_2d()                                 # default cylinder case, writes results/navier_stokes_2d.mp4
navier_stokes_2d(; potential = no_body(), eta = 1.0, f = 0.1,   # plane Poiseuille flow without visualisation
                 nx = 64, ny = 32, nt = 4200, do_vis = false)
# several bodies
navier_stokes_2d(; potential = body_union(rectangle(-5.0, 1.5, 1.0, 1.5), ellipse(-3.0, -1.5, 1.2, 0.5)))
```

### Backend

The solver runs its stencils as [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) kernels on either the CPU (`Threads`, the default) or an Nvidia GPU (`CUDA`). The backend is a package preference, fixed when the package is precompiled:

```julia
using CutCellNavierStokes
CutCellNavierStokes.set_backend("CUDA")      # or "Threads"; restart Julia afterwards
CutCellNavierStokes.backend_info()           # backend of the running session
```

`set_backend` writes `LocalPreferences.toml` (not committed) next to the active `Project.toml`; writing that file by hand (`[CutCellNavierStokes]` / `backend = "CUDA"`) does the same. On the CPU start Julia with the number of threads to use and without an interactive thread, e.g. `julia --project=. --threads=8,0`: with plain `--threads=8`, Julia 1.12 runs the main task on an additional interactive thread, which makes every kernel launch several times more expensive (see Performance). With the Threads backend the package sets BLAS to one thread when it is loaded (`BLAS.set_num_threads(1)`, for the whole Julia session): with the 8 default OpenBLAS threads next to the kernel threads, the default case ran 2 (one Julia thread) to 17 (four) times slower on the M1 Pro. Whatever the backend, `navier_stokes_2d` returns plain host `Array`s.

Predefined potentials: `cylinder(xi, yi, ri)`, `ellipse(xi, yi, a, b)`, `rectangle(xi, yi, wx, wy)`, `triangle(x1, y1, x2, y2, x3, y3)`, `no_body()`, combined with `body_union`, `body_intersection` and `complement`. Any function `(x, y) -> phi` works as a potential and can be supplied by the user. Grid points with the potential < 0 are counted as a rigid body, points with potential > 0 are counted as fluid.
All physics and numerics parameters are keyword arguments, see the docstring of `navier_stokes_2d`. The function returns the final fields `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)`.

### Several processes and GPUs (MPI)

The same script runs on several MPI processes, one device each (CPU threads or one GPU), with [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) exchanging the ghost layers between them:

```
mpiexecjl -n 4 julia --project=. script.jl      # locally (MPI.install_mpiexecjl() installs mpiexecjl)
srun -n 4 julia --project=. script.jl           # on a cluster
```

`nx` and `ny` stay the global grid size. It is split into `dimx × dimy` equal blocks, one per process: the keywords `dimx` and `dimy` set the layout, by default (`0`) it is chosen by `MPI_Dims_create` (e.g. 2 × 2 for 4 processes), and `nx`, `ny` must be divisible by it. Process 0 prints the log, writes the animation and returns the global fields; the other processes return `nothing`. With one GPU visible per process (Slurm's `--gpus-per-task=1`) each process uses that GPU; if a process sees several, it takes the one of its node-local rank.

## Tests

```julia
using Pkg; Pkg.test()
```

The test suite runs small cases without visualisation (about 50 s on the CPU, most of it the kernel launch overhead described under Performance) on the selected backend and is run by GitHub Actions (Threads backend) on every push and pull request. `Pkg.test` runs Julia with `--check-bounds=yes`, which overrides the `@inbounds` of the kernels, so an out-of-bounds index in a kernel makes the tests fail:

- **Interface:** array sizes of the returned fields, no files written without visualisation.
- **Cut-cell face fractions:** values in [0, 1], closed walls, and the closed face length along each grid line equals the chord of the circle.
- **Potentials:** sign convention of the predefined bodies and combinators, exact face fractions of a rectangle, and mass conservation around two combined bodies.
- **Fluid at rest:** without forcing the velocity and pressure stay exactly zero.
- **Plane Poiseuille flow (no cylinder):** start-up `Vx = f t` on the centreline, and the analytical steady state: parabolic profile with `Vmax = f * ly^2 / (8η)`, zero cross flow, linear pressure.
- **Flow past the cylinder:** divergence-free fluid flux, zero velocity on walls and covered faces, the same flow rate through every cross-section, and mirror symmetry for a centred cylinder.
- **Reference tests:** compared to a previous run
- **MPI (4 processes):** [test/test_mpi.jl](test/test_mpi.jl), started by the suite with `mpiexec -n 4`, solves cases with bodies crossing the process boundaries and touching the walls, inlet and outlet, on the layouts 2 × 2, 4 × 1 and 1 × 4, and compares the gathered fields with the serial broadcasting reference to a relative 10⁻¹⁰ (the global sums of the dot products add up the processes' partial sums in another order). Also the stored reference fields, the default layout, the error for grids that cannot be split, and one animation written by process 0. Only run with the MPI library of MPI.jl (MPICH_jll); with a system MPI, as on daint, run it by hand with `srun -n 4 julia --project=. test/test_mpi.jl`.
- **Kernels vs broadcasting reference:** the kernel solver against the previous array-broadcasting solver, kept in [test/broadcast_reference.jl](test/broadcast_reference.jl), for non-default parameters, bodies touching the walls, inlet and outlet, odd and tiny grids (down to 2 × 1) and a fixed number of pressure iterations. On the CPU the fields must agree exactly; on a GPU to a relative 10⁻¹⁰ (reductions in a different order, possibly fused multiply-adds), where the divergence is measured against max|V| / h, the scale of the velocity differences it is made of.

## Performance

```
julia --project=. [--threads=N,0] scripts/benchmark.jl [nx ...]
```

The script times whole solver calls with a fixed number of pressure iterations (`eps_tol = 0`) and takes differences between runs, so the solver needs no internal timers. `t_it` is the wall time of one pressure iteration, `t_out` the time per time step spent outside the pressure loop. `T_eff = A_eff / t_it` is the effective memory throughput of the pressure iteration, with `A_eff = (2·2 + 3) · nx · ny · 8 B` (P and DP read and written; right-hand side, `omega_x` and `omega_y` read). `A_eff` is the minimum an iteration has to access and is kept fixed for all later versions; both versions below access more arrays than that. The header of the output names the backend, the thread count and, for CUDA, the device. On a GPU every kernel launch synchronises and the fields are copied back to the host at the end of a call, so the timed calls include all GPU work.

All plots of this section are made from the raw outputs in [docs/benchmarks](docs/benchmarks), which also list the numbers; the script prints them as tables:

```
julia --project=. scripts/plot_benchmark.jl                                  # all plots below, into results/
julia --project=. scripts/plot_benchmark.jl FILE... --out=PNG [--title=TEXT] # other outputs of the benchmarks
```

FILE is the output of `scripts/benchmark.jl` (one series per run, several runs in one file are fine) or the raw times of `scripts/benchmark_weak_scaling.jl --out=FILE` (two plots, `PNG` with the suffixes `_time` and `_efficiency`).

CPU baseline: the previous array-broadcasting solver (now [test/broadcast_reference.jl](test/broadcast_reference.jl)), one core, BLAS set to one thread; Julia 1.12.7, Apple M1 Pro, raw output in [docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt](docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt):

![CPU baseline on the Apple M1 Pro: t_it, T_eff and t_out against the grid size](results/benchmark_cpu_baseline.png)

A time step outside the pressure loop costs about as much as 5 pressure iterations. With the default tolerance the first 300 steps of the default case need 2 `nx` to 6 `nx` pressure iterations each (at `nx` = 128 and 256), so the pressure solve takes nearly all of the run time. Three consecutive runs of the script agreed within about 4 %.

ParallelStencil kernels, Threads backend, same machine, BLAS on one thread, raw output in [docs/benchmarks/b1_threads_apple_m1_pro.txt](docs/benchmarks/b1_threads_apple_m1_pro.txt), with the baseline as the gray dashed reference:

![Threads backend on the Apple M1 Pro with 1, 4 and 8 threads, against the broadcasting baseline: t_it, T_eff and t_out against the grid size](results/benchmark_threads.png)

The series are `--threads=1`, `--threads=4,0`, `--threads=8,0` and `--threads=8` (8 threads + 1 interactive). The kernels give bit-identical results to the broadcasting version. Per grid point they are faster (1.6 times on one core at 2048 × 1024), but every kernel launch pays the task scheduling of `Threads.@threads`, whatever the grid size: an empty threaded loop takes about 12 µs with 1 thread, 5 µs with 4 and 10 µs with 8 on this machine, and a pressure iteration has 8 launches. Below about 512 × 256 the launches dominate and one core is slower than the broadcasting baseline. With `--threads=8` Julia 1.12 adds an interactive thread that runs the main task; every launch then has to wake the worker threads and costs about 50 µs, which `--threads=N,0` avoids. The pressure iteration reaches about 45 GB/s at 2048 × 1024 with 4 and with 8 threads. `t_out` (right panel) is 6.4 ms at 2048 × 1024 with 8 threads, against 41.3 ms for the baseline.

GPU: CUDA backend, one Nvidia GH200 on daint, Julia 1.13.1, `sbatch scripts/sbatch_daint.sh benchmark` (see below), raw output in [docs/benchmarks/b3_cuda_daint_gh200.txt](docs/benchmarks/b3_cuda_daint_gh200.txt), with the CPU baseline and the 8-thread run (`--threads=8,0`) on the M1 Pro as gray dashed references:

![CUDA backend on one GH200 against the broadcasting baseline and 8 threads on the Apple M1 Pro: t_it, T_eff and t_out against the grid size](results/benchmark_gh200.png)

Up to 1024 × 512 a pressure iteration takes a nearly constant 0.12–0.14 ms and a step outside the loop 0.36–0.37 ms: the GPU is not busy, and the time is the latency of the kernel launches (8 per pressure iteration, each synchronised) and of the reductions returned to the host. Below 256 × 128 the 8 CPU threads, and below that the single-core baseline, are faster. At 2048 × 1024 the pressure iteration reaches 467 GB/s, 10 times faster than 8 threads (0.25 ms against 2.63 ms), and `t_out` is 0.88 ms against 6.4 ms. The throughput is still rising there; with a 4096 × 4096 block the weak-scaling run below reaches about 1000 GB/s on one GPU. The setup cost per call is about 2.3 s for all sizes, against at most 0.1 s on the CPU.

### Weak scaling (MPI, one GPU per process)

```
srun -n N julia --project=. scripts/benchmark_weak_scaling.jl [nx_lXny_l] [--n2=N] [--nt2=N] [--out=FILE]
```

Every process gets the same block of cells (default 4096 × 4096), the global grid is the block times the layout from `MPI_Dims_create`. `t_it` and `t_out` are measured with the same differences of whole calls as above (with more iterations and steps, `--n2` and `--nt2`, so that the differences are seconds), each call between two MPI barriers and timed as the slowest process. `T_eff` is per GPU, from `A_eff` of one block. The weak-scaling efficiency is `t_it(1) / t_it(N)` (ideal: 1); with `--out=FILE` the script appends its result to FILE and prints the efficiency against a 1-process line of the same block in it. `julia --project=. scripts/plot_benchmark.jl weak_scaling.<jobid>.txt --out=results/weak_scaling.png` plots such a file.

GH200 on daint, block 4096 × 4096 per GPU (global grid 4096 × 4096 on 1 GPU up to 16384 × 16384 on 16), communication not hidden, `sbatch scripts/sbatch_daint_weak.sh`, raw times in [docs/benchmarks/b2_weak_scaling_daint_gh200.txt](docs/benchmarks/b2_weak_scaling_daint_gh200.txt):

![Weak scaling on GH200: t_it per pressure iteration and t_out per time step against the number of GPUs](results/weak_scaling_time.png)

![Weak scaling on GH200: efficiencies t(1)/t(N) and T_eff per GPU against the number of GPUs](results/weak_scaling_efficiency.png)

A pressure iteration costs 0.13 ms more on 4 GPUs (one node) than on one, and 0.18–0.19 ms more from 8 GPUs (2 and 4 nodes) on; from 8 to 16 GPUs it stays nearly flat (0.83). Not profiled yet, the extra time is most likely the halo exchange of P after every pressure update, which waits for the whole update and then blocks the GPU, plus the global maximum and sums of the convergence check and the dot products. Hiding the P halo exchange behind the inner part of the update (ParallelStencil's `@hide_communication`) targets the first part. `t_out` (velocity halo exchange and the global reductions of the time step, once per step) scales worse and not monotonically, 3.89 ms on 8 GPUs against 3.35 ms on 16; it comes from only 200 steps per difference, and a single job was run.

## Running on daint

The same tests and benchmark run on one GH200 of CSCS daint with the CUDA backend. Once, in the repository on daint (from a uenv session, `uenv start --view=juliaup julia/26.3:v1`):

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using CutCellNavierStokes; CutCellNavierStokes.set_backend("CUDA")'
```

Then, from the repository root, one job each (output in `cutcell.<jobid>.o`, whose first lines name the backend and the device):

```
sbatch scripts/sbatch_daint.sh test
sbatch scripts/sbatch_daint.sh benchmark [nx ...]
```

`CutCellNavierStokes.set_backend("Threads")` switches back to the CPU.

The weak-scaling benchmark runs on 1, 4, 8 and 16 GPUs (up to 4 nodes, one MPI process per GPU) in one job, with CUDA-aware MPI (`MPICH_GPU_SUPPORT_ENABLED=1`, `IGG_CUDAAWARE_MPI=1`); MPI.jl uses the Cray MPICH of the uenv:

```
sbatch scripts/sbatch_daint_weak.sh [nx_lXny_l] [--n2=N] [--nt2=N]
```

The results are in `cutcell.<jobid>.o`, the raw times in `weak_scaling.<jobid>.txt`.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
