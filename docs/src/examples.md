# Examples

## [2D gallery](@id gallery-2d)

All 2D examples use the default channel (20 × 10, walls at the bottom and top, 256 × 128 cells). Each animation shows, from top to bottom, the velocity magnitude, the vorticity and the pressure. The examples come in two kinds:

- **Developed flow.** Most examples run at the settings of [Onset of vortex shedding](@ref): viscosity ``\eta = 0.01`` and pressure gradient ``f = 0.015``, which gives a mean velocity of about 1 and ``Re \approx 200`` for the cylinder. The flow starts from rest and has settled after 120 to 300 time units. The runs take 30000 time steps, and `vis_start` leaves all but the last 3000 out of the animation: the last 45 to 80 time units, about six shedding periods of the fully developed wake. `vort_range` narrows the colour scale of the vorticity, since this flow is slower.

  ```julia
  developed = (; eta = 0.01, f = 0.015, nt = 30000, vis_start = 27001, nvis = 12, vort_range = 2.0)
  ```

- **Start-up.** The array and the nozzle have a steady flow at these settings, which would make a still animation. They run instead at the default settings (``\eta = 10^{-3}``, ``f = 1``, 5000 time steps), and the animation shows how the flow develops from rest.

| Example | Body | Built with | Animation |
| :--- | :--- | :--- | :--- |
| [Cylinder](@ref gallery-cylinder) | one cylinder | [`cylinder`](@ref) | developed flow |
| [Rectangle](@ref gallery-rectangle) | one rectangle | [`rectangle`](@ref) | developed flow |
| [Triangle](@ref gallery-triangle) | one triangle | [`triangle`](@ref) | developed flow |
| [Two cylinders in tandem](@ref gallery-tandem) | two cylinders behind each other | [`body_union`](@ref) | developed flow |
| [Two cylinders side by side](@ref gallery-side) | two cylinders next to each other | [`body_union`](@ref) | developed flow |
| [Array of cylinders](@ref gallery-array) | eight cylinders in staggered columns | [`body_union`](@ref) | start-up |
| [Half-cylinder](@ref gallery-half) | a cylinder cut in half | [`body_intersection`](@ref) | developed flow |
| [Nozzle](@ref gallery-nozzle) | two blocks on the walls | [`body_union`](@ref) | start-up |
| [Tilted ellipse](@ref gallery-ellipse) | an ellipse at 25° to the flow | a potential written by hand | developed flow |

Single bodies are centred at ``y = 0.05``, slightly off the centreline, and the other cases are slightly asymmetric as well. A perfectly symmetric setup would keep the flow symmetric for a long time; the small offset lets the vortex shedding start early.

All animations come from [scripts/generate_videos_2d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_2d.jl); `julia --project=. scripts/generate_videos_2d.jl array` runs one of them. On one thread of a laptop (Apple M1 Pro) a developed-flow case takes 40 to 65 minutes; a start-up case takes 10 to 45 minutes with 8 threads. [Flow checks](@ref) compares some of these flows with known results.

### [Cylinder](@id gallery-cylinder)

The default case: a cylinder of radius 1.

```julia
navier_stokes_2d(; potential = cylinder(-5.0, 0.05, 1.0), developed...)
```

![Flow past a cylinder](assets/results/navier_stokes_2d.gif)

Vortices of alternating sign detach from the top and the bottom of the cylinder and form a vortex street. The mean velocity is ``U = Q / l_y = 1.15``, so ``Re = U D / \eta = 230``, and a vortex pair leaves every 9.1 time units: the Strouhal number ``St = D / (T U) = 0.19`` is the value expected for a cylinder at this Reynolds number. [Onset of vortex shedding](@ref) looks at when the shedding starts.

### [Rectangle](@id gallery-rectangle)

A rectangle 1 wide and 2 high, with its long side facing the flow.

```julia
navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0), developed...)
```

![Flow past a rectangle](assets/results/navier_stokes_2d_rectangle.gif)

The flow separates at the two upstream corners, so the wake is wider than the body.

### [Triangle](@id gallery-triangle)

A triangle given by its three corners, with the tip pointing upstream.

```julia
navier_stokes_2d(; potential = triangle(-6.0, 0.05, -4.0, 1.05, -4.0, -0.95), developed...)
```

![Flow past a triangle](assets/results/navier_stokes_2d_triangle.gif)

The flow follows the two inclined sides and separates at the corners of the flat back.

### [Two cylinders in tandem](@id gallery-tandem)

[`body_union`](@ref) joins any number of bodies into one potential. Here two cylinders of radius 0.7 sit behind each other, 4 apart.

```julia
navier_stokes_2d(;
    potential = body_union(cylinder(-6.5, 0.05, 0.7), cylinder(-2.5, 0.05, 0.7)),
    developed...,
)
```

![Flow past two cylinders in tandem](assets/results/navier_stokes_2d_tandem.gif)

The rear cylinder sits in the wake of the front one: the shear layers of the first cylinder reach the second, and one common vortex street forms behind the pair. How this depends on the distance between the cylinders is one of the [Flow checks](@ref).

### [Two cylinders side by side](@id gallery-side)

The same two cylinders next to each other, with a gap of 1 between them.

```julia
navier_stokes_2d(;
    potential = body_union(cylinder(-5.0, 1.25, 0.7), cylinder(-5.0, -1.15, 0.7)),
    developed...,
)
```

![Flow past two cylinders side by side](assets/results/navier_stokes_2d_side_by_side.gif)

The flow squeezes through the gap as a jet between the two wakes. Each cylinder sheds its own vortices, and the two streets merge into one further downstream.

### [Array of cylinders](@id gallery-array)

Eight cylinders of radius 0.45 in three staggered columns, as in a bank of tubes. The generators are splatted into `body_union`.

```julia
navier_stokes_2d(;
    potential = body_union(
        (cylinder(-7.0, y, 0.45) for y in (-2.4, 0.05, 2.5))...,
        (cylinder(-5.0, y, 0.45) for y in (-1.2, 1.3))...,
        (cylinder(-3.0, y, 0.45) for y in (-2.4, 0.05, 2.5))...,
    ),
)
```

![Flow through a staggered array of cylinders](assets/results/navier_stokes_2d_array.gif)

The animation shows the start-up at the default settings. The flow weaves between the columns. Each cylinder has its own thin wake, and behind the last column they merge into one wide, irregular wake. At the developed-flow settings the cylinders are too small to shed (``Re \approx 40`` each), and the flow becomes steady.

### [Half-cylinder](@id gallery-half)

[`body_intersection`](@ref) keeps what two bodies have in common. A cylinder of radius 1.2 and a rectangle that covers its upstream half give a half-cylinder with a flat back.

```julia
navier_stokes_2d(;
    potential = body_intersection(
        cylinder(-5.0, 0.05, 1.2),
        rectangle(-6.2, 0.05, 2.4, 2.4),
    ),
    developed...,
)
```

![Flow past a half-cylinder](assets/results/navier_stokes_2d_half_cylinder.gif)

The flow stays attached on the round front and separates at the two sharp edges of the back, which gives strong, regular shedding.

### [Nozzle](@id gallery-nozzle)

Bodies may touch the walls. Two blocks, one on each wall, leave an opening of 3 in a channel of height 10.

```julia
navier_stokes_2d(;
    potential = body_union(
        rectangle(-5.0, 3.3, 1.0, 3.5),
        rectangle(-5.0, -3.2, 1.0, 3.5),
    ),
)
```

![Flow through a nozzle](assets/results/navier_stokes_2d_nozzle.gif)

This is a flow through an opening instead of past a body, and the animation shows its start-up at the default settings: a jet leaves the nozzle, bends towards one wall, and slow vortices turn in the dead water behind the two blocks. Almost the whole pressure drop falls across the opening. The jet bends to one side although the nozzle is symmetric. This is a known instability, and [Flow checks](@ref) finds the Reynolds number where it starts.

### [Tilted ellipse](@id gallery-ellipse)

`potential` can be any function `(x, y) -> phi` that is positive in the fluid and negative in the body. The predefined [`ellipse`](@ref) is aligned with the axes; five lines give one turned by an angle:

```julia
function tilted_ellipse(xi, yi, a, b, theta)
    c, s = cos(theta), sin(theta)
    function potential(x, y)
        u = (x - xi) * c + (y - yi) * s
        v = -(x - xi) * s + (y - yi) * c
        return (u / a)^2 + (v / b)^2 - 1
    end
    return potential
end

navier_stokes_2d(; potential = tilted_ellipse(-5.0, 0.05, 1.5, 0.35, -deg2rad(25)), developed...)
```

![Flow past a tilted ellipse](assets/results/navier_stokes_2d_tilted_ellipse.gif)

The ellipse is 0.7 thick, about 9 cells, and nowhere aligned with the grid; the cut cells follow its outline. The wake is asymmetric.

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
