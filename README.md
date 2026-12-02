<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=ffffff&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
  <source media="(prefers-color-scheme: light)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
  <img alt="cutCellNavierStokes.jl: Accelerated Fluids Simulations for Everyone" src="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=38&amp;desc=Accelerated%20Fluids%20Simulations%20for%20Everyone&amp;descSize=20&amp;descAlignY=60">
</picture>

[![CI](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml)
[![Format](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml)
[![Docs](https://img.shields.io/badge/docs-dev-0077b6.svg)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/)
![super cool project](https://img.shields.io/badge/super_cool_project-8A2BE2)

`CutCellNavierStokes.jl` simulates 2D incompressible flow past rigid bodies in a channel. It runs on CPU threads, on one Nvidia GPU, or on many GPUs with MPI, from the same code.

![Flow past a cylinder: velocity magnitude, vorticity and pressure](results/navier_stokes_2d.gif)

The fluid starts at rest and is driven by a pressure drop between inlet and outlet. Time stepping uses Chorin's projection method. Bodies are described by a function `potential(x, y)` that is positive in the fluid, and are represented on a regular staggered grid with the variational cut-cell approach of Batty et al. (2007). The full problem description is in [task.pdf](task.pdf).

**[Read the documentation](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/)**

## Quick start

The package is not registered. Clone the repository, then:

```julia
using Pkg; Pkg.activate("."); Pkg.instantiate()
using CutCellNavierStokes

navier_stokes_2d(; outfile = "cylinder.mp4")          # default cylinder case, writes an animation
navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0))   # another body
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
- [Examples](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/examples/): other bodies, comparison with an exact solution
- [Performance](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/): benchmarks on CPU and GPU, weak scaling on up to 16 GPUs
- [Running on daint](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/daint/): setup and job scripts
- [Development](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/development/): tests, formatting, building the documentation

## Performance in brief

On one Nvidia GH200 the pressure iteration reaches 467 GB/s at 2048 × 1024, 10 times faster than 8 threads of an Apple M1 Pro. With a 4096 × 4096 block per GPU, the weak-scaling efficiency on 16 GPUs is 0.83.

![Weak scaling on GH200: efficiency and throughput per GPU](results/weak_scaling_efficiency.png)

## Milestones

Open points, roughly in order of priority:

- [ ] Hide the halo exchange behind the pressure update; profile one iteration with Nsight
- [ ] Fuse the pressure kernels; compare `T_eff` with the peak throughput of the GH200
- [ ] High-resolution showcase run on 16 GPUs
- [ ] Grid-convergence study, with and without a body
- [ ] Repeat the scaling runs; add strong scaling
- [ ] Hand-tuned CUDA kernels with shared memory
- [ ] 3D version?

## Use of AI tools

AI tools were used for the documentation, the scripts and the benchmarking, and as a tutor for code review and refinement.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
