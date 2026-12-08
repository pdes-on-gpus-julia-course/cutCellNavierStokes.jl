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

<table>
  <tr>
    <th>Cylinder</th>
    <th>Rectangle</th>
    <th>Triangle</th>
  </tr>
  <tr>
    <td><img alt="Flow past a cylinder" src="results/navier_stokes_2d.gif"></td>
    <td><img alt="Flow past a rectangle" src="results/navier_stokes_2d_rectangle.gif"></td>
    <td><img alt="Flow past a triangle" src="results/navier_stokes_2d_triangle.gif"></td>
  </tr>
</table>

The same solver with three bodies. In each column, from top to bottom: velocity magnitude, vorticity and pressure.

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
- [Performance](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/): benchmarks on one Grace CPU and one GH200, weak and strong scaling on up to 16 CPUs and 16 GPUs
- [Running on a cluster (daint)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/daint/): setup, job scripts, making the 3D videos
- [Development](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/development/): tests, formatting, building the documentation

## Performance in brief

The benchmarks are being remeasured with the solver's own timer. `scripts/benchmark_daint.sh` runs all of them on daint with one command: one Grace CPU and one GH200 against the grid size, strong and weak scaling over the threads of a Grace CPU, and strong and weak scaling on up to 16 Grace CPUs and 16 GH200 GPUs, with every optimisation of the solver switched off in turn. The [performance pages](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/) explain the method and the results.

## Milestones

Open points, roughly in order of priority:

- [x] Fuse the pressure kernels; compare `T_eff` with the peak throughput of the GH200
- [x] Repeat the scaling runs; add strong scaling
- [x] 3D version
- [x] Benchmark of the 3D solver
- [ ] The 2D optimisations in the 3D solver, then its weak scaling
- [ ] High-resolution showcase run on 16 GPUs
- [ ] Grid-convergence study, with and without a body
- [ ] Hand-tuned CUDA kernels with shared memory

## Use of AI tools

AI tools were used for the documentation, the scripts, the tests, the benchmarking, for commenting the source code, for porting the level-set functions from the SDF dataset to julia and for small refactors of the source code. AI tools were used as a tutor when writing the source code and for debugging.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
