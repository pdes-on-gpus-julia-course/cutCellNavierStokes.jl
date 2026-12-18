# Usage

There are two entry points, [`navier_stokes_2d`](@ref) for a channel and [`navier_stokes_3d`](@ref) for a duct. Every keyword has a default, so `navier_stokes_2d()` runs the cylinder case from the home page. This page covers 2D; [3D](@ref usage-3d) lists the differences.

## The setup

The channel is `[-lx/2, lx/2] × [-ly/2, ly/2]` with solid walls at bottom and top. The fluid has unit density and viscosity `eta`, starts at rest and is driven by the pressure drop `f * lx` from inlet to outlet.

```julia
navier_stokes_2d(; lx = 20.0, ly = 10.0, eta = 1e-3, f = 1.0)   # the defaults
```

No inflow velocity is prescribed, so the flow speed, and with it the Reynolds number, is a result of the run, not an input.

## Resolution and run length

`nx` and `ny` are the numbers of cells and `nt` the number of time steps. The solver picks the step size from the stability limits, so the simulated time is returned, not set.

```julia
navier_stokes_2d(; nx = 512, ny = 256, nt = 10_000)
```

The iterative pressure solve stops when the largest mass-conservation error falls below `eps_tol`, or silently after `niter` iterations. Check that the returned `theta` is of the order of `eps_tol`, and raise `niter` if not. The [docstring](@ref navier_stokes_2d) lists the remaining numerical keywords.

## Output

With `do_vis = true` (the default) the solver records a frame every `nvis` steps and writes an animation to `outfile` (default `results/navier_stokes_2d.mp4`). `vis_start` skips frames before a given step, and `vort_range` sets the vorticity colour scale (``\pm 10`` by default; ``\pm 2`` suits a mean velocity of about 1). `verbose = true` prints one line per step.

For parameter studies, turn both off and use the returned fields:

```julia
r = navier_stokes_2d(; nx = 128, ny = 64, nt = 500, do_vis = false, verbose = false)
```

`r` is a named tuple:

| Field | Size | Meaning |
| :--- | :--- | :--- |
| `Vx` | `(nx+1, ny)` | x-velocity on the vertical cell faces |
| `Vy` | `(nx, ny+1)` | y-velocity on the horizontal cell faces |
| `P` | `(nx, ny)` | pressure in the cell centres |
| `theta` | `(nx, ny)` | divergence of the fluid flux, a measure of the mass-conservation error |
| `omega_x`, `omega_y` | as `Vx`, `Vy` | fraction of each face that is open to the fluid |
| `xc`, `yc` | `nx`, `ny` | coordinates of the cell centres |
| `xv`, `yv` | `nx+1`, `ny+1` | coordinates of the cell corners (the grid lines) |
| `t` | scalar | simulated time |
| `history` | see below | time series at the probes, `nothing` without probes |
| `perf` | named tuple | timings after the first (warm-up) step: `t_it` (wall time per pressure iteration), `T_eff` (effective memory throughput per device), `t_out` (time per step outside the pressure iterations), and the counts and totals behind them; see [Performance](@ref) |

The arrays are host `Array`s, also after a GPU run.

## Time series

To follow the flow over time, pass a list of points as `probes`:

```julia
r = navier_stokes_2d(; probes = [(-2.0, 0.05), (1.0, 0.05)], do_vis = false)
h = r.history
```

`h.t` is the time after every step and `h.Q` the flow rate through the inlet. `h.Vx` and `h.Vy` hold the velocity at the centre of the cell containing each probe, one row per step and one column per probe. [Onset of vortex shedding](@ref) uses this to detect an oscillating wake.

## Bodies

A body is a function `potential(x, y)`, positive in the fluid and zero or negative in the solid. Only the sign matters; it need not be a distance. Predefined shapes:

| Function | Body |
| :--- | :--- |
| [`cylinder(xi, yi, ri)`](@ref cylinder) | circle with centre `(xi, yi)` and radius `ri` |
| [`ellipse(xi, yi, a, b)`](@ref ellipse) | axis-aligned ellipse with semi-axes `a` and `b` |
| [`rectangle(xi, yi, wx, wy)`](@ref rectangle) | axis-aligned rectangle of width `wx` and height `wy` |
| [`triangle(x1, y1, x2, y2, x3, y3)`](@ref triangle) | triangle through three points |
| [`no_body()`](@ref no_body) | empty channel |

and three ways to combine them:

| Function | Result |
| :--- | :--- |
| [`body_union(a, b, ...)`](@ref body_union) | solid where any of the bodies is solid |
| [`body_intersection(a, b, ...)`](@ref body_intersection) | solid only where all of them overlap |
| [`complement(a)`](@ref complement) | fluid and solid swapped |

For example:

```julia
bodies = body_union(rectangle(-5.0, 1.5, 1.0, 1.5), ellipse(-3.0, -1.5, 1.2, 0.5))
navier_stokes_2d(; potential = bodies)
```

### Your own shapes

Any function of `x` and `y` works, for example a ramp on the lower wall:

```julia
ramp(x, y) = y - (-4.0 + 0.1 * (x + 10.0))   # fluid above the line
navier_stokes_2d(; potential = ramp)
```

The solver samples the potential at nine points along each cell face, so a feature thinner than about an eighth of a cell can be missed, and anything thinner than a cell is seen only coarsely. Refine until the body is a few cells thick. The cut cells block flow through a body but only approximate no-slip on its surface; see [Method](@ref).

## [3D](@id usage-3d)

[`navier_stokes_3d`](@ref) solves the same problem in the duct `[-lx/2, lx/2] × [-ly/2, ly/2] × [-lz/2, lz/2]` (default 20 × 10 × 10) with solid walls in y and z. The keywords gain a third dimension (`lz`, `nz`, `dimz`). Defaults: a 128 × 64 × 64 grid and an off-centre ball of radius 1:

```julia
navier_stokes_3d(; potential = ball(-5.0, 0.05, 0.05, 1.0))                    # the default
navier_stokes_3d(; potential = gear(-5.0, 0.05, 0.05, 3.0; axis = :x), nt = 1000)
```

- **Bodies** are functions `potential(x, y, z)`. [`ball`](@ref), [`gear`](@ref), [`monster`](@ref) and [`tie_fighter`](@ref) are predefined (the last three are Shadertoy ports, see [References](@ref references-shapes)); [`body_union`](@ref), [`body_intersection`](@ref), [`complement`](@ref) and [`no_body`](@ref) also work.
- **Output**: every `nvis` steps (default 100, from `vis_start` on) a VTK frame goes to `outdir` (default `results/navier_stokes_3d`) with the pressure `P`, the cell-centred velocity `V` and the potential `phi`. Open `navier_stokes_3d.pvd` in ParaView; the body is the contour `phi = 0`. [Running on a cluster (daint)](@ref) shows how to make a video.
- **Returned fields**: `Vx`, `Vy`, `Vz`, `P`, `theta`, `omega_x`, `omega_y`, `omega_z`, the coordinates, `t` and `perf`; no time series. The performance switches (`hide_comm`, `event_wait`, `direct_halo`, `fuse_kernels`, `fuse_update`, `sync_kernels`) are those of 2D.

The default 3D grid has 16 times as many cells as the 2D one; use a GPU for anything beyond a test.
