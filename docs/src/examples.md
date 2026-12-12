# Examples

The 3D gear, Mike and TIE fighter are Julia ports of Shadertoy shaders from the [SDF explorer dataset](https://tovacinni.github.io/sdf-explorer/) (Takikawa et al., 2022); the originals are listed under [References](#References) at the end of this page.

## Flow past different bodies

All three cases use the default channel (20 × 10, ``\eta = 10^{-3}``, 256 × 128 cells, 5000 time steps). Each body is centred at ``y = 0.05``, slightly off the centreline. A perfectly centred body would keep the flow symmetric for a long time; the small offset lets the vortex shedding start early.

```julia
navier_stokes_2d(; potential = cylinder(-5.0, 0.05, 1.0))
```

![Flow past a cylinder](assets/results/navier_stokes_2d.gif)

```julia
navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0))
```

![Flow past a rectangle](assets/results/navier_stokes_2d_rectangle.gif)

```julia
navier_stokes_2d(; potential = triangle(-6.0, 0.05, -4.0, 1.05, -4.0, -0.95))
```

![Flow past a triangle](assets/results/navier_stokes_2d_triangle.gif)

The script that produced them is [scripts/generate_videos_2d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_2d.jl).

## Flow past a ball in 3D

[`navier_stokes_3d`](@ref) solves the same problem in a duct of 20 × 10 × 10. Its default body is a ball of radius 1, again placed slightly off the centreline:

```julia
navier_stokes_3d(; potential = ball(-5.0, 0.05, 0.05, 1.0))
```

![Flow past a ball in 3D](assets/results/navier_stokes_3d_ball.gif)

This animation is a high-fidelity run on 8 GPUs of daint (512 × 256 × 256 cells, 10000 time steps, a frame every 80), rendered in ParaView. It shows the speed on a diagonal slice through the duct and streamtubes started just upstream of the ball, which wind up in its wake. [High-fidelity 3D videos](@ref) describes the jobs.

## Flow past a gear in 3D

A body that is not smooth: a gear (port of the shader by P. Malin, 2013) with its teeth and holes facing the flow, at the same place as the ball,

```julia
navier_stokes_3d(; potential = gear(-5.0, 0.05, 0.05, 3.0; axis = :x))
```

![Flow past a gear in 3D](assets/results/navier_stokes_3d_gear.gif)

This animation comes from the same kind of run as the ball (8 GPUs, 512 × 256 × 256 cells, 10000 time steps, a frame every 80) and is rendered with the same ParaView state.

## Flow past a Mike Wazowski (Pixar) in 3D

A body with fine features (horns, fingers, toes and an open mouth): a monster (port of the shader by Inigo Quilez, 2013) standing upright along y and facing the inflow, at the same place as the ball,

```julia
navier_stokes_3d(; potential = monster(-5.0, 0.05, 0.05, 4.0))
```

Resolving its fingers needs a fine grid: at `s = 1.5` they are about 0.06 thick.

![Flow past a monster in 3D](assets/results/navier_stokes_3d_mike.gif)

## Flow past a TIE fighter in 3D

A body with thin plates: a TIE fighter (port of the shader *Fancy ties* by Nimitz, 2015) flying into the inflow, with its hexagonal wings upright along y and edge-on to the flow, at the same place as the ball,

```julia
navier_stokes_3d(; potential = tie_fighter(-5.0, 0.05, 0.05, 3.5))
```

Its wing plates are about 0.1 thick at `s = 3.5`, so they need the fine grid of the video runs.

![Flow past TIE fighter in 3D](assets/results/navier_stokes_3d_tie.gif)

[Reproducing the example videos](@ref) lists the commands behind every animation on this page.


## Checking against an exact solution

Without a body, the flow in the channel has a known steady state, plane Poiseuille flow. The velocity profile is a parabola,

```math
V_x(y) = \frac{f}{2\eta}\left(\frac{l_y^2}{4} - y^2\right),
```

with no cross flow and a pressure that falls linearly along the channel.

To reach the steady state quickly we use a large viscosity and a coarse grid. The code below is run when this page is built, so the plot shows what the current version of the solver produces.

```@example poiseuille
using CutCellNavierStokes, CairoMakie

ly, eta, f = 10.0, 1.0, 0.1
r = navier_stokes_2d(;
    potential = no_body(), ly, eta, f,
    nx = 64, ny = 32, nt = 4200,
    do_vis = false, verbose = false,
)

exact(y) = f / (2eta) * (ly^2 / 4 - y^2)
Vx_mid = r.Vx[(end+1)÷2, :]      # profile across the middle of the channel

fig = Figure(; size = (640, 380))
ax = Axis(fig[1, 1]; xlabel = "y", ylabel = "Vx")
lines!(ax, -ly/2 .. ly/2, exact; color = :black, label = "exact")
scatter!(ax, r.yc, Vx_mid; label = "solver, 32 cells")
axislegend(ax; position = :cb)
fig
```

The largest deviation from the parabola, relative to its peak:

```@example poiseuille
maximum(abs, Vx_mid .- exact.(r.yc)) / exact(0.0)
```

That is about 0.1 % of the peak velocity, on a grid with only 32 cells across the channel.

## Looking at the cut cells

The returned face fractions show how a body is seen by the solver. Here are two overlapping shapes on a coarse grid, with the fraction of each vertical face that is open to the fluid:

```@example cutcells
using CutCellNavierStokes, CairoMakie

body = body_union(cylinder(-1.0, 0.0, 2.0), rectangle(1.5, 0.0, 4.0, 1.5))
r = navier_stokes_2d(; potential = body, nx = 64, ny = 32, nt = 1, do_vis = false, verbose = false)

fig = Figure(; size = (640, 360))
ax = Axis(fig[1, 1]; aspect = DataAspect(), xlabel = "x", ylabel = "y", limits = (-5, 5, -3, 3))
hm = heatmap!(ax, r.xv, r.yc, r.omega_x; colormap = :blues)
Colorbar(fig[1, 2], hm; label = "open fraction of the face")
fig
```

Faces in the fluid have the value 1, faces inside the body 0. The faces cut by the surface take the values in between, and these are what let a smooth shape be represented on a grid that does not follow it.

## References

The bodies [`gear`](@ref), [`monster`](@ref) and [`tie_fighter`](@ref) are Julia ports of Shadertoy shaders, from the versions in the SDF explorer dataset:

- T. Takikawa, A. Glassner, M. McGuire (2022). A dataset and explorer for 3D signed distance functions. *Journal of Computer Graphics Techniques* 11(2), 1–29. [jcgt.org/published/0011/02/01](https://jcgt.org/published/0011/02/01/). Dataset and explorer: [tovacinni.github.io/sdf-explorer](https://tovacinni.github.io/sdf-explorer/)
- P. Malin (2013). Shader of a gear. Shadertoy, [shadertoy.com/view/Msl3Rn](https://www.shadertoy.com/view/Msl3Rn).
- I. Quilez (2013). Shader of Mike from *Monsters, Inc.* (Pixar). Shadertoy, [shadertoy.com/view/MsXGWr](https://www.shadertoy.com/view/MsXGWr).
- Nimitz (2015). *Fancy ties*, shader of a TIE fighter. Shadertoy, [shadertoy.com/view/ltfGDs](https://www.shadertoy.com/view/ltfGDs).

The shaders are released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); the versions in the dataset contain changes by NVIDIA under the same license. [References](@ref references) lists all sources of the package.
