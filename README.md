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

Predefined potentials: `cylinder(xi, yi, ri)`, `ellipse(xi, yi, a, b)`, `rectangle(xi, yi, wx, wy)`, `triangle(x1, y1, x2, y2, x3, y3)`, `no_body()`, combined with `body_union`, `body_intersection` and `complement`. Any function `(x, y) -> phi` works as a potential and can be supplied by the user. Grid points with the potential < 0 are counted as a rigid body, points with potential > 0 are counted as fluid.
All physics and numerics parameters are keyword arguments, see the docstring of `navier_stokes_2d`. The function returns the final fields `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)`.

## Tests

```julia
using Pkg; Pkg.test()
```

The test suite runs small cases without visualisation (about 10 s) and is run by GitHub Actions on every push and pull request:

- **Interface:** array sizes of the returned fields, no files written without visualisation.
- **Cut-cell face fractions:** values in [0, 1], closed walls, and the closed face length along each grid line equals the chord of the circle.
- **Potentials:** sign convention of the predefined bodies and combinators, exact face fractions of a rectangle, and mass conservation around two combined bodies.
- **Fluid at rest:** without forcing the velocity and pressure stay exactly zero.
- **Plane Poiseuille flow (no cylinder):** start-up `Vx = f t` on the centreline, and the analytical steady state: parabolic profile with `Vmax = f * ly^2 / (8η)`, zero cross flow, linear pressure.
- **Flow past the cylinder:** divergence-free fluid flux, zero velocity on walls and covered faces, the same flow rate through every cross-section, and mirror symmetry for a centred cylinder.
- **Reference tests:** compared to a previous run

## Performance

```
julia --project=. scripts/benchmark.jl [nx ...]
```

The script times whole solver calls with a fixed number of pressure iterations (`eps_tol = 0`) and takes differences between runs, so the solver needs no internal timers. `t_it` is the wall time of one pressure iteration, `t_out` the time per time step spent outside the pressure loop. `T_eff = A_eff / t_it` is the effective memory throughput of the pressure iteration, with `A_eff = (2·2 + 3) · nx · ny · 8 B` (P and DP read and written; right-hand side, `omega_x` and `omega_y` read). `A_eff` is the minimum an iteration has to access and is kept fixed for all later versions; the broadcasting version accesses more arrays than that.

CPU baseline (array broadcasting on one core, BLAS set to one thread; Julia 1.12.7, Apple M1 Pro), raw output in [docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt](docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt):

| nx × ny | t_it [ms] | T_eff [GB/s] | t_out [ms] |
| :--- | ---: | ---: | ---: |
| 64 × 32 | 0.0134 | 8.5 | 0.054 |
| 128 × 64 | 0.0374 | 12.3 | 0.18 |
| 256 × 128 | 0.129 | 14.2 | 0.69 |
| 512 × 256 | 0.529 | 13.9 | 2.8 |
| 1024 × 512 | 2.12 | 13.8 | 11.4 |
| 2048 × 1024 | 8.52 | 13.8 | 45.3 |

A time step outside the pressure loop costs about as much as 5 pressure iterations. With the default tolerance the first 300 steps of the default case need 2 `nx` to 6 `nx` pressure iterations each (at `nx` = 128 and 256), so the pressure solve takes nearly all of the run time. Three consecutive runs of the script agreed within about 3 %.

![Footer](https://capsule-render.vercel.app/api?type=venom&color=0:2ec4b6,50:00b4d8,100:0077b6&height=120&section=footer)
