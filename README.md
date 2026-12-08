<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=ffffff&amp;animation=fadeIn&amp;fontAlignY=45">
  <source media="(prefers-color-scheme: light)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=45">
  <img alt="cutCellNavierStokes.jl" src="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=45">
</picture>

[![CI](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml)
[![Format](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml)
[![Docs](https://img.shields.io/badge/docs-dev-0077b6.svg)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/)
![super cool project](https://img.shields.io/badge/super_cool_project-8A2BE2)

`CutCellNavierStokes.jl` simulates incompressible flow past rigid bodies in a 2D channel or a 3D duct. It runs on CPU threads, on one Nvidia GPU, or on many GPUs with MPI, from the same code.

![Flow past a cylinder: velocity magnitude, vorticity and pressure](results/navier_stokes_2d.gif)

![Flow past a gear in 3D: streamtubes seeded on a slice](results/navier_stokes_3d_gear.gif)

The fluid starts at rest and is driven by a pressure drop between inlet and outlet. Time stepping uses Chorin's projection method. Bodies are described by a function `potential(x, y)` (or `potential(x, y, z)` in 3D) that is positive in the fluid, and are represented on a regular staggered grid with the variational cut-cell approach of Batty et al. (2007). In 3D the solver writes VTK files for ParaView; the gear above is a run on 16 GPUs. The full problem description is in [task.pdf](task.pdf).

**[Read the documentation](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/)**

## Quick start

The package is not registered. Clone the repository, then:

```julia
using Pkg; Pkg.activate("."); Pkg.instantiate()
using CutCellNavierStokes

navier_stokes_2d(; outfile = "cylinder.mp4")          # default cylinder case, writes an animation
navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0))   # another body
navier_stokes_3d(; potential = ball(-5.0, 0.05, 0.05, 1.0))        # 3D, VTK frames in results/navier_stokes_3d
```

To run on a GPU, select the backend once and restart Julia:

```julia
CutCellNavierStokes.set_backend("CUDA")
```

To run on several processes, each with its own GPU or CPU threads:

```
mpiexecjl -n 4 julia --project=. script.jl
```

## Documentation

- [Usage](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/usage/): keywords, returned fields, defining bodies
- [Backends and MPI](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/backends/): CPU threads, GPU, several processes
- [Method](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/method/): equations and numerical scheme
- [Examples](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/examples/): other bodies, 3D ball and gear, comparison with an exact solution
- [Performance](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/): benchmarks on CPU and GPU, weak and strong scaling on up to 16 GPUs
- [Running on a cluster (daint)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/daint/): setup, job scripts, making the 3D videos
- [Development](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/development/): tests, formatting, building the documentation

## Performance in brief

The benchmarks are for the 2D solver. On one Nvidia GH200 the pressure iteration reaches 878 GB/s at 2048 × 1024, 20 times faster than 8 threads of an Apple M1 Pro (0.134 ms against 2.63 ms). On 16 GPUs with a 4096 × 4096 block each, a pressure iteration takes 0.94 ms, at a weak-scaling efficiency of 0.94. With the grid fixed at 16384 × 16384 instead, 16 GPUs make the pressure iteration 13 times faster than one (13.9 ms against 1.07 ms, measured before steps 8 and 9), a strong-scaling efficiency of 0.81; up to 8 GPUs the efficiency stays at 0.95 or above. The [performance page](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/) explains each optimisation step, with the commit, the job and the raw data of every number.

![Weak scaling of the optimisation stages on GH200](results/stages_4096_steps8_9.png)

## Milestones

Open points, roughly in order of priority:

- [ ] Fuse the pressure kernels; compare `T_eff` with the peak throughput of the GH200
- [ ] High-resolution showcase run on 16 GPUs
- [ ] Grid-convergence study, with and without a body
- [ ] Repeat the scaling runs; add strong scaling
- [ ] Hand-tuned CUDA kernels with shared memory
- [x] 3D version
- [ ] Benchmarks and weak scaling of the 3D solver

## Use of AI tools

AI tools were used for the documentation, the scripts and the benchmarking, as a tutor for code review and refinement, and for commenting the source code.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
