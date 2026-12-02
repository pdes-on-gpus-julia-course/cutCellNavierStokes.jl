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
| `src/visualisation_2d.jl`, `src/visualisation_3d.jl` | figure and animation (2D), VTK files for ParaView (3D) |
| `src/parallel.jl` | domain decomposition, global reductions, gathering the fields |
| `src/backend.jl` | backend selection and kernel launch |

Functions specific to one dimension carry the suffix `_2d` or `_3d`; the stages of the time step have the same name in both and dispatch on `Fields2D` or `Fields3D`.

## Tests

```julia
using Pkg; Pkg.test()
```

The suite runs small cases on the selected backend and takes about a minute on a CPU. GitHub Actions runs it with the Threads backend on every push and pull request.

`Pkg.test` starts Julia with `--check-bounds=yes`, which overrides the `@inbounds` in the kernels. An out-of-bounds index in a kernel therefore fails the tests instead of silently corrupting memory.

What is tested:

- **Interface.** Sizes of the returned arrays; no files are written without visualisation.
- **Face fractions.** Values lie in [0, 1], the walls are closed, and along each grid line the closed length equals the chord of the circle.
- **Potentials.** Sign convention of all shapes and combinations, exact face fractions of a rectangle, mass conservation around two combined bodies.
- **Fluid at rest.** Without a driving force, velocity and pressure stay exactly zero.
- **Poiseuille flow.** The start-up `Vx = f t` on the centreline, and the analytical steady state.
- **Flow past a cylinder.** Mass conservation in every cell, zero velocity on walls and covered faces, the same flow rate through every cross-section, and mirror symmetry for a centred cylinder.
- **Stored reference.** The fields of a fixed case must match a previous run.
- **Kernels against broadcasting.** The kernel solver must reproduce the original broadcasting solver, also for bodies touching the boundaries and for odd and tiny grids (down to 2 × 1). On the CPU the fields must agree exactly, on a GPU to a relative 10⁻¹⁰.
- **MPI.** On four processes, with the layouts 2 × 2, 4 × 1 and 1 × 4 and bodies crossing the process boundaries, the gathered fields must match the serial run to a relative 10⁻¹⁰.

On a GPU and under MPI, sums are added up in a different order, and a GPU may fuse a multiplication and an addition into one operation. The results then agree to rounding and not bit for bit.

## Formatting

The code is formatted with [JuliaFormatter](https://github.com/domluna/JuliaFormatter.jl) in its default style, and a GitHub Actions job checks this. Format before committing:

```julia
using JuliaFormatter; format(".")
```

## Building this documentation

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The pages are written to `docs/build`; open `docs/build/index.html` in a browser. The build runs the code on the [Examples](@ref) page, which takes a minute or two.

The pages are Markdown files in `docs/src`. The images come from `results/` and are copied in by `docs/make.jl`, so a new plot or animation only has to be added there.

On GitHub, every push to `main` rebuilds and publishes the documentation. A pull request from a branch of this repository gets a preview under `previews/PR<number>/`; pull requests from forks are built but not published.

The built pages are pushed to the `gh-pages` branch. For the site to appear, GitHub Pages has to be switched on once in the repository settings (Settings → Pages → Deploy from a branch → `gh-pages`, `/ (root)`).
