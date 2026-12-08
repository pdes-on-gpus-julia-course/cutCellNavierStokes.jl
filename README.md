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
- [Performance](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/): benchmarks on CPU and GPU, weak and strong scaling on up to 16 GPUs
- [Running on a cluster (daint)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/daint/): setup, job scripts, making the 3D videos
- [Development](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/development/): tests, formatting, building the documentation

## Performance in brief

The 2D solver reaches an effective throughput of 1.73 TB/s on one Nvidia GH200 at 4096 × 4096, 48 % of the memory-copy peak of 3.6 TB/s, with the whole pressure iteration in one kernel. On 16 GPUs with a 4096 × 4096 block each, a pressure iteration takes 0.63 ms, a weak-scaling efficiency of 0.87; the code path of the first MPI version takes 1.09 ms in the same runs. With the grid fixed at 16384 × 16384, 16 GPUs make the pressure iteration 16 times faster than one (10.05 ms against 0.625 ms). The 3D solver on a 512 × 256 × 256 grid takes 0.29 s per time step on 8 GPUs, only 4.4 times less than on one, since it does not yet use the 2D optimisations. The [performance page](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/performance/) explains each optimisation step, with the commit, the job and the raw data of every number.

![Weak scaling of the optimisation stages on GH200](results/slides_weak.png)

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

AI tools were used for the documentation, the scripts and the benchmarking, as a tutor for code review and refinement, and for commenting the source code.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
