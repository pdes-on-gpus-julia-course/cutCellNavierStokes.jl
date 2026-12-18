<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=ffffff&amp;animation=fadeIn&amp;fontAlignY=45">
  <source media="(prefers-color-scheme: light)" srcset="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=45">
  <img alt="cutCellNavierStokes.jl" src="https://capsule-render.vercel.app/api?type=venom&amp;color=0:0077b6%2C50:00b4d8%2C100:2ec4b6&amp;height=200&amp;section=header&amp;text=cutCellNavierStokes.jl&amp;fontSize=60&amp;fontColor=03045e&amp;animation=fadeIn&amp;fontAlignY=45">
</picture>

[![CI](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/CI.yml)
[![Format](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/actions/workflows/Format.yml)
[![Docs stable](https://img.shields.io/badge/docs-stable-0077b6.svg)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/)
[![Docs dev](https://img.shields.io/badge/docs-dev-0077b6.svg)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/)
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

<table>
  <tr>
    <th>Array of cylinders</th>
    <th>Two cylinders side by side</th>
    <th>Nozzle</th>
  </tr>
  <tr>
    <td><img alt="Flow through a staggered array of cylinders" src="results/navier_stokes_2d_array.gif"></td>
    <td><img alt="Flow past two cylinders side by side" src="results/navier_stokes_2d_side_by_side.gif"></td>
    <td><img alt="Flow through a nozzle" src="results/navier_stokes_2d_nozzle.gif"></td>
  </tr>
</table>

The same solver with different bodies; several bodies and combined shapes take one line each (see the [2D gallery](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/dev/examples/#gallery-2d)). In each column, from top to bottom: velocity magnitude, vorticity and pressure. The cylinder, rectangle, triangle and the two cylinders side by side show the fully developed vortex street at a Reynolds number of about 200; the array and the nozzle show the flow starting from rest.

![Flow past a gear in 3D: streamtubes seeded on a slice](results/navier_stokes_3d_gear.gif)

The fluid starts at rest and is driven by a pressure drop between inlet and outlet. Time stepping uses Chorin's projection method (Chorin, 1968), and the pressure equation is solved with the accelerated pseudo-transient method (Räss et al., 2022). Bodies are described by a function `potential(x, y)` (or `potential(x, y, z)` in 3D) that is positive in the fluid, and are represented on a regular staggered grid with the variational cut-cell approach of Batty et al. (2007). The gear, Mike and TIE fighter bodies are Julia ports of Shadertoy shaders from the SDF explorer dataset (Takikawa et al., 2022). In 3D the solver writes VTK files for ParaView; the gear above is a multi-GPU run on daint.

**[Read the documentation](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/)**

## Quick start

The package is not registered. Clone the repository, then:

```julia
using Pkg; Pkg.activate("."); Pkg.instantiate()
using CutCellNavierStokes

navier_stokes_2d(; outfile = "cylinder.mp4")          # default cylinder case, writes an animation
navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0))   # another body
navier_stokes_2d(; potential = body_union(cylinder(-5.0, 1.25, 0.7), cylinder(-5.0, -1.15, 0.7)))   # two bodies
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

- [Usage](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/usage/): keywords, returned fields, defining bodies
- [Backends and MPI](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/backends/): CPU threads, GPU, several processes
- [Method](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/method/): equations and numerical scheme
- [Onset of vortex shedding](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/shedding/): the critical Reynolds number of the cylinder wake, compared with the open-flow value of Williamson (1996)
- [Flow checks](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/flow_checks/): four known flow effects, from a cylinder near a wall to Darcy's law in a porous medium
- [Examples](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/examples/): a gallery of 2D bodies and constellations, the 3D bodies, comparison with an exact solution
- [Performance](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/performance/): benchmarks of the 2D and the 3D solver on one Grace CPU (1 to 72 threads) and one GH200, weak and strong scaling on up to 16 GPUs, and a laptop for comparison
- [Running on a cluster (daint)](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/daint/): setup, job scripts, making the 3D videos
- [Development](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/development/): tests, formatting, building the documentation
- [References](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/references/): all sources, with what each is used for

## Performance in brief

Measured on CSCS daint (GH200 nodes) with the solver's own timer, for one pressure iteration:

| | Result |
| :--- | :--- |
| One GH200, 4096 × 4096 | `t_it` = 0.552 ms, `T_eff` = 1701 GB/s (51 % of the memory-copy throughput) |
| One Grace CPU (72 threads), 4096 × 4096 | `t_it` = 5.42 ms, `T_eff` = 173 GB/s (33 % of the memory-copy throughput) |
| Weak scaling, 16 GH200, 4096 × 4096 / 8192 × 8192 each | efficiency 0.80 / 0.89 |
| Strong scaling, 16384 × 16384 on 16 GH200 | speedup 15.2, efficiency 0.95 |
| 3D: one GH200, 256 × 256 × 256 | `t_it` = 0.810 ms, `T_eff` = 1325 GB/s (40 % of the memory-copy throughput) |
| 3D: weak scaling, 16 GH200, 256 × 256 × 256 each | efficiency 0.92 |
| 3D: strong scaling, 512 × 256 × 256 on 16 GH200 | speedup 9.3, efficiency 0.58 |

`scripts/benchmark_daint.sh` runs all benchmarks on daint with one command. The [performance pages](https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl/stable/performance/) explain the method and show all results, including what each optimisation of the solver is worth.

## References

Numerical method:

- A. J. Chorin (1968). Numerical solution of the Navier-Stokes equations. *Mathematics of Computation* 22, 745–762. [doi:10.1090/S0025-5718-1968-0242392-2](https://doi.org/10.1090/S0025-5718-1968-0242392-2). Projection method for each time step.
- C. Batty, F. Bertails, R. Bridson (2007). A fast variational framework for accurate solid-fluid coupling. *ACM Transactions on Graphics* 26(3), 100. [doi:10.1145/1276377.1276502](https://doi.org/10.1145/1276377.1276502). Variational cut cells.
- L. Räss, I. Utkin, T. Duretz, S. Omlin, Y. Y. Podladchikov (2022). Assessing the robustness and scalability of the accelerated pseudo-transient method. *Geoscientific Model Development* 15, 5757–5786. [doi:10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022). Pressure solver and the effective memory throughput `T_eff`.

Onset of vortex shedding:

- C. H. K. Williamson (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics* 28, 477–539. [doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401). Critical Reynolds number of a cylinder in open flow.

Flow checks:

- P. W. Bearman, M. M. Zdravkovich (1978). Flow around a circular cylinder near a plane boundary. *Journal of Fluid Mechanics* 89, 33–47. [doi:10.1017/S002211207800244X](https://doi.org/10.1017/S002211207800244X). Cylinder near a wall.
- M. M. Zdravkovich (1987). The effects of interference between circular cylinders in cross flow. *Journal of Fluids and Structures* 1, 239–261. [doi:10.1016/S0889-9746(87)90355-0](https://doi.org/10.1016/S0889-9746(87)90355-0). Cylinders in tandem.
- D. Sumner (2010). Two circular cylinders in cross-flow: A review. *Journal of Fluids and Structures* 26, 849–899. [doi:10.1016/j.jfluidstructs.2010.07.001](https://doi.org/10.1016/j.jfluidstructs.2010.07.001). Review of two cylinders, including low Reynolds numbers.
- R. M. Fearn, T. Mullin, K. A. Cliffe (1990). Nonlinear flow phenomena in a symmetric sudden expansion. *Journal of Fluid Mechanics* 211, 595–608. [doi:10.1017/S0022112090001707](https://doi.org/10.1017/S0022112090001707). Symmetry breaking of a jet.
- S. Whitaker (1996). The Forchheimer equation: A theoretical development. *Transport in Porous Media* 25, 27–61. [doi:10.1007/BF00141261](https://doi.org/10.1007/BF00141261). Darcy's law and its correction.

Body shapes (`gear`, `monster` and `tie_fighter` in `src/potentials_3d.jl`):

- T. Takikawa, A. Glassner, M. McGuire (2022). A dataset and explorer for 3D signed distance functions. *Journal of Computer Graphics Techniques* 11(2), 1–29. [jcgt.org/published/0011/02/01](https://jcgt.org/published/0011/02/01/). Dataset: [tovacinni.github.io/sdf-explorer](https://tovacinni.github.io/sdf-explorer/).
- P. Malin (2013). Shader of a gear. Shadertoy, [shadertoy.com/view/Msl3Rn](https://www.shadertoy.com/view/Msl3Rn). Ported in `gear`.
- I. Quilez (2013). Shader of Mike from *Monsters, Inc.* (Pixar). Shadertoy, [shadertoy.com/view/MsXGWr](https://www.shadertoy.com/view/MsXGWr). Ported in `monster`.
- Nimitz (2015). *Fancy ties*, shader of a TIE fighter. Shadertoy, [shadertoy.com/view/ltfGDs](https://www.shadertoy.com/view/ltfGDs). Ported in `tie_fighter`.

The shaders are released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); the versions in the dataset, from which the ports start, contain changes by NVIDIA under the same license.

Software:

- S. Omlin, L. Räss (2024). High-performance xPU stencil computations in Julia. *Proceedings of the JuliaCon Conferences* 6(64), 138. [doi:10.21105/jcon.00138](https://doi.org/10.21105/jcon.00138). [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl), the kernels on CPU and GPU.
- S. Omlin, L. Räss, I. Utkin (2024). Distributed parallelization of xPU stencil computations in Julia. *Proceedings of the JuliaCon Conferences* 6(65), 137. [doi:10.21105/jcon.00137](https://doi.org/10.21105/jcon.00137). [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl), the distribution over MPI processes.

## Use of AI tools

AI tools were used for the documentation, the scripts, the tests, the benchmarking, for commenting the source code, for porting the level-set functions from the SDF dataset to julia and for small refactors of the source code. AI tools were used as a tutor when writing the source code and for debugging.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
