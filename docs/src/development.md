# Development

## Layout of the code

| File | Content |
| :--- | :--- |
| `src/navier_stokes_2d.jl`, `src/navier_stokes_3d.jl` | the entry point and the time loop |
| `src/steps_2d.jl`, `src/steps_3d.jl` | the stages of a time step: diffusion, advection, pressure solve, projection |
| `src/kernels_2d.jl`, `src/kernels_3d.jl` | the stencil kernels launched by the stages |
| `src/fields_2d.jl`, `src/fields_3d.jl` | the grid and the arrays |
| `src/cut_cells_2d.jl`, `src/cut_cells_3d.jl` | face fractions and the preconditioner |
| `src/potentials_2d.jl`, `src/potentials_3d.jl` | the predefined bodies; the combinators in `potentials_2d.jl` serve both |
| `src/history_2d.jl` | flow rate and probe velocities recorded during a run |
| `src/visualisation_2d.jl`, `src/visualisation_3d.jl` | figure and animation (2D), VTK files for ParaView (3D) |
| `src/halo_2d.jl`, `src/halo_3d.jl` | direct halo exchange of the pressure |
| `src/hide_comm.jl` | hidden halo exchange of the pressure on the GPU, shared by 2D and 3D |
| `src/parallel.jl` | domain decomposition, global reductions, gathering the fields |
| `src/backend.jl` | backend selection and kernel launch |

Dimension-specific functions end in `_2d` or `_3d`; the time-step stages share names and dispatch on `Fields2D` or `Fields3D`.

## Tests

```julia
using Pkg; Pkg.test()
```

The suite runs small cases on the selected backend. Each solve ends with full garbage collections (ImplicitGlobalGrid frees its halo buffers), which dominate the run time. With parallel GC it takes about five minutes on a CPU, half of it in the four-process MPI test; without, more than twice as long:

```
JULIA_NUM_GC_THREADS=4 julia --project=. -e 'using Pkg; Pkg.test()'
```

GitHub Actions runs it this way with the Threads backend on every push and pull request. `Pkg.test` uses `--check-bounds=yes`, so an out-of-bounds index in a kernel fails the tests instead of corrupting memory.

What is tested:

- **Interface.** Sizes of the returned arrays; no files are written without visualisation.
- **Face fractions.** Values lie in [0, 1], the walls are closed, and along each grid line the closed length equals the chord of the circle.
- **Potentials.** Sign convention of all shapes and combinations, exact face fractions of a rectangle, mass conservation around two combined bodies.
- **Fluid at rest.** Without a driving force, velocity and pressure stay exactly zero.
- **Poiseuille flow.** The start-up `Vx = f t` on the centreline, and the analytical steady state.
- **Flow past a cylinder.** Mass conservation in every cell, zero velocity on walls and covered faces, the same flow rate through every cross-section, and mirror symmetry for a centred cylinder.
- **Stored reference.** The fields of a fixed case must match a previous run.
- **Kernels against broadcasting.** The kernels must reproduce the original broadcasting solver, also for bodies touching the boundaries and grids down to 2 × 1: exactly on the CPU, to a relative 10⁻¹⁰ on a GPU.
- **3D solver.** The same checks for [`navier_stokes_3d`](@ref), plus the sign and symmetry of the 3D bodies for every axis, y–z symmetry for a cube, the VTK output, three stored reference cases (`test/reference/3d`) and identical bits with every performance switch.
- **MPI.** On four processes (layouts 2 × 2, 4 × 1, 1 × 4, bodies crossing the boundaries) the gathered fields must match the serial run to a relative 10⁻¹⁰. In 3D the reference cases must match to the same accuracy on layouts splitting every direction in two and in four (`LAYOUTS_3D` in `test/test_mpi.jl`).

On a GPU and under MPI, sums are taken in a different order and a GPU may fuse multiply–add, so results agree to rounding, not bit for bit.

## Formatting

The code uses [JuliaFormatter](https://github.com/domluna/JuliaFormatter.jl)'s default style, checked by GitHub Actions. Format before committing:

```julia
using JuliaFormatter; format(".")
```

## Building this documentation

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` afterwards. The build runs the code on the [Examples](@ref) page, which takes a minute or two. Images come from `results/` and are copied in by `docs/make.jl`.

Every push to `main` deploys to the `gh-pages` branch. Pull requests from this repository get a preview under `previews/PR<number>/`; those from forks are built but not published.

## Visual identity

The colours follow the README banner. Styling is in `docs/src/assets/brand.css`, the logo (and favicon) in `docs/src/assets/logo.svg`. Sidebar section colours are matched by position in `pages` in `docs/make.jl`, so a new section needs a line in `brand.css`.
