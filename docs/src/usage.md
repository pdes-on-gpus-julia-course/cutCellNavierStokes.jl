# Usage

The package has two entry points, [`navier_stokes_2d`](@ref) for a channel and [`navier_stokes_3d`](@ref) for a duct. Everything is set through keyword arguments, and every keyword has a default, so `navier_stokes_2d()` runs the cylinder case from the home page. Most of this page is about the 2D solver; [3D](@ref usage-3d) at the end lists what is different in 3D.

## The setup

The channel is the rectangle `[-lx/2, lx/2] × [-ly/2, ly/2]` with solid walls at the bottom and top. The fluid has unit density and viscosity `eta`. It starts at rest and is driven from left to right by the pressure drop `f * lx` between the inlet and the outlet, so `f` is the mean pressure gradient.

```julia
navier_stokes_2d(; lx = 20.0, ly = 10.0, eta = 1e-3, f = 1.0)   # the defaults
```

No inflow velocity is prescribed. The fluid starts at rest and speeds up under the pressure drop, so the flow speed, and with it the Reynolds number, is a result of the run and not an input.

## Resolution and run length

`nx` and `ny` are the number of cells in each direction, and `nt` is the number of time steps. The size of a time step is chosen by the solver from the stability limits, so the simulated time is returned rather than set.

```julia
navier_stokes_2d(; nx = 512, ny = 256, nt = 10_000)
```

The pressure solve in every time step is iterative. It stops when the largest mass-conservation error in any cell falls below `eps_tol`, or after `niter` iterations. If it reaches `niter` without converging, the solver carries on with the last iterate and prints no warning. To check a run, look at the returned `theta`, which should be of the order of `eps_tol`, and raise `niter` if it is not. The [docstring](@ref navier_stokes_2d) lists the remaining numerical keywords.

## Output

With `do_vis = true` (the default) the solver records a frame every `nvis` time steps and writes an animation to `outfile`, by default `results/navier_stokes_2d.mp4`. `vis_start` leaves out the frames before a time step, for example the start of the flow from rest, and `vort_range` sets the colour scale of the vorticity (``\pm 10`` by default, ``\pm 2`` suits a flow with a mean velocity of about 1). With `verbose = true` it prints one line per time step.

For parameter studies or post-processing, turn both off and work with the returned fields:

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
| `perf` | named tuple | timings of the time loop after the first (warm-up) step: `t_it`, the wall time per pressure iteration, `T_eff`, the effective memory throughput per device, `t_out`, the time per step outside the pressure iterations, and the counts and totals they come from; see [Performance](@ref) |

The arrays are ordinary `Array`s on the host, also when the solver ran on a GPU.

## Time series

The fields are only returned at the end of a run. To follow the flow over time, pass a list of points as `probes`:

```julia
r = navier_stokes_2d(; probes = [(-2.0, 0.05), (1.0, 0.05)], do_vis = false)
h = r.history
```

`h.t` is the time after every step and `h.Q` the flow rate through the inlet. `h.Vx` and `h.Vy` hold the velocity at the probes, one row per time step and one column per probe. The velocity is taken in the centre of the cell that contains the point. [Onset of vortex shedding](@ref) uses this to tell whether the wake oscillates.

## Bodies

A body is a function `potential(x, y)` with a sign convention: positive in the fluid, zero or negative in the solid. Only the sign matters, so the function does not have to be a distance.

The package provides the common shapes:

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

For example, two separate obstacles:

```julia
bodies = body_union(rectangle(-5.0, 1.5, 1.0, 1.5), ellipse(-3.0, -1.5, 1.2, 0.5))
navier_stokes_2d(; potential = bodies)
```

### Your own shapes

Any function of `x` and `y` works. For example, making everything below a sloped line solid turns the lower wall into a ramp:

```julia
ramp(x, y) = y - (-4.0 + 0.1 * (x + 10.0))   # fluid above the line
navier_stokes_2d(; potential = ramp)
```

One limit to keep in mind: the solver finds the surface by sampling the potential at nine points along each cell face. A feature thinner than about an eighth of a cell, such as a thin plate, can slip between the samples and be missed. Anything thinner than a cell is seen, but only coarsely. Refine the grid until the body is a few cells thick.

The cut cells stop fluid from passing through a body, but they only approximate the no-slip condition on its surface. [Method](@ref) explains what that means for the accuracy.

## [3D](@id usage-3d)

[`navier_stokes_3d`](@ref) solves the same problem in the duct `[-lx/2, lx/2] × [-ly/2, ly/2] × [-lz/2, lz/2]` (default 20 × 10 × 10), with solid walls on the four sides in y and z. Its keywords follow the 2D ones, with a third dimension added (`lz`, `nz`, `dimz`). The defaults are a 128 × 64 × 64 grid and a ball of radius 1 slightly off the centreline:

```julia
navier_stokes_3d(; potential = ball(-5.0, 0.05, 0.05, 1.0))                    # the default
navier_stokes_3d(; potential = gear(-5.0, 0.05, 0.05, 1.25; axis = :x), nt = 1000)
```

The differences to 2D:

- **Bodies** are functions `potential(x, y, z)` with the same sign convention. [`ball`](@ref), [`gear`](@ref), [`monster`](@ref) and [`tie_fighter`](@ref) are predefined; the last three are ports of Shadertoy shaders, listed under [References](@ref references-shapes). [`body_union`](@ref), [`body_intersection`](@ref), [`complement`](@ref) and [`no_body`](@ref) work in 3D as well.
- **Output** is not an animation. Every `nvis` steps (default 100, from step `vis_start` on) a frame of VTK files is written to `outdir` (default `results/navier_stokes_3d`), with the pressure `P`, the cell-centred velocity `V` and the potential `phi`. Open `navier_stokes_3d.pvd` in ParaView; the body is the contour `phi = 0`. [Running on a cluster (daint)](@ref) shows how to make a video from it.
- **Returned fields** are `Vx`, `Vy`, `Vz`, `P`, `theta`, the face fractions `omega_x`, `omega_y`, `omega_z`, the coordinates, `t` and `perf`. There is no time series. The performance switches (`hide_comm`, `event_wait`, `direct_halo`, `fuse_kernels`, `fuse_update`, `sync_kernels`) are those of 2D.

A 3D run is much more expensive than a 2D one: the default grid has 64 times as many cells as the default 2D grid. For anything beyond a test, run it on a GPU.
