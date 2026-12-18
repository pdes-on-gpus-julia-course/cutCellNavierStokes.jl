# Examples

## [2D gallery](@id gallery-2d)

All 2D examples use the default channel (20 × 10, 256 × 128 cells). Animations show, top to bottom, velocity magnitude, vorticity and pressure. There are two kinds:

- **Developed flow.** Most examples use the settings of [Onset of vortex shedding](@ref), ``\eta = 0.01`` and ``f = 0.015``: a mean velocity of about 1 and ``Re \approx 200`` for the cylinder. The flow settles after 120 to 300 time units; of the 30000 steps, the animation shows the last 3000 (45 to 80 time units, about six shedding periods). `vort_range` narrows the vorticity scale for this slower flow.

  ```julia
  developed = (; eta = 0.01, f = 0.015, nt = 30000, vis_start = 27001, nvis = 12, vort_range = 2.0)
  ```

- **Start-up.** The array and the nozzle are steady at these settings, so they run at the defaults (``\eta = 10^{-3}``, ``f = 1``, 5000 steps) and show the flow developing from rest.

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

All cases are slightly asymmetric (single bodies sit at ``y = 0.05``) so that shedding starts early.

The animations come from [scripts/generate_videos_2d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_2d.jl) (e.g. `julia --project=. scripts/generate_videos_2d.jl array`). On an Apple M1 Pro a developed-flow case takes 40 to 65 minutes on one thread, a start-up case 10 to 45 minutes on 8. [Flow checks](@ref) compares some of these flows with known results.

### [Cylinder](@id gallery-cylinder)

The default case: a cylinder of radius 1.

```julia
navier_stokes_2d(; potential = cylinder(-5.0, 0.05, 1.0), developed...)
```

![Flow past a cylinder](assets/results/navier_stokes_2d.gif)

Alternating vortices form a vortex street. With ``U = Q / l_y = 1.15``, ``Re = U D / \eta = 230``; a pair leaves every 9.1 time units, giving the expected Strouhal number ``St = D / (T U) = 0.19``.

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

The front cylinder's shear layers reach the rear one, and one common street forms behind the pair. The dependence on spacing is one of the [Flow checks](@ref).

### [Two cylinders side by side](@id gallery-side)

The same two cylinders next to each other, with a gap of 1 between them.

```julia
navier_stokes_2d(;
    potential = body_union(cylinder(-5.0, 1.25, 0.7), cylinder(-5.0, -1.15, 0.7)),
    developed...,
)
```

![Flow past two cylinders side by side](assets/results/navier_stokes_2d_side_by_side.gif)

A jet squeezes through the gap; the two streets merge downstream.

### [Array of cylinders](@id gallery-array)

Eight cylinders of radius 0.45 in three staggered columns, like a tube bank.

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

The flow weaves between the columns, and the thin wakes merge into one wide, irregular wake. At the developed-flow settings the cylinders are too small to shed (``Re \approx 40`` each).

### [Half-cylinder](@id gallery-half)

[`body_intersection`](@ref) of a cylinder of radius 1.2 and a rectangle covering its upstream half gives a half-cylinder with a flat back.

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

The flow separates at the sharp back edges, giving strong, regular shedding.

### [Nozzle](@id gallery-nozzle)

Bodies may touch the walls: two blocks leave an opening of 3 in the channel of height 10.

```julia
navier_stokes_2d(;
    potential = body_union(
        rectangle(-5.0, 3.3, 1.0, 3.5),
        rectangle(-5.0, -3.2, 1.0, 3.5),
    ),
)
```

![Flow through a nozzle](assets/results/navier_stokes_2d_nozzle.gif)

A jet leaves the nozzle and bends towards one wall, a known instability of symmetric nozzles ([Flow checks](@ref) finds where it starts); slow vortices turn behind the blocks. Almost the whole pressure drop falls across the opening.

### [Tilted ellipse](@id gallery-ellipse)

The predefined [`ellipse`](@ref) is axis-aligned; a hand-written potential turns it:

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

The ellipse is 0.7 thick (about 9 cells) and nowhere aligned with the grid. The wake is asymmetric.

## Flow past a ball in 3D

[`navier_stokes_3d`](@ref) uses a 20 × 10 × 10 duct; the default body is an off-centre ball of radius 1:

```julia
navier_stokes_3d(; potential = ball(-5.0, 0.05, 0.05, 1.0))
```

![Flow past a ball in 3D](assets/results/navier_stokes_3d_ball.gif)

A run on 8 GPUs of daint (512 × 256 × 256 cells, 10000 steps, a frame every 80), rendered in ParaView: speed on a diagonal slice and streamtubes winding up in the wake. [High-fidelity 3D videos](@ref) describes the jobs.

## Flow past a gear in 3D

A non-smooth body at the same place: a gear (shader by P. Malin, 2013) with teeth and holes facing the flow.

```julia
navier_stokes_3d(; potential = gear(-5.0, 0.05, 0.05, 3.0; axis = :x))
```

![Flow past a gear in 3D](assets/results/navier_stokes_3d_gear.gif)

## Flow past a Mike Wazowski (Pixar) in 3D

A body with fine features (horns, fingers, toes, open mouth): Mike (shader by Inigo Quilez, 2013), upright along y and facing the inflow.

```julia
navier_stokes_3d(; potential = monster(-5.0, 0.05, 0.05, 4.0))
```

At `s = 4` the fingers are about 0.16 thick, one cell of the default grid, so they need a fine grid.

![Flow past a monster in 3D](assets/results/navier_stokes_3d_mike.gif)

## Flow past a TIE fighter in 3D

A body with thin plates: a TIE fighter (shader *Fancy ties* by Nimitz, 2015), wings upright along y and edge-on to the flow.

```julia
navier_stokes_3d(; potential = tie_fighter(-5.0, 0.05, 0.05, 3.5))
```

The wings are about 0.1 thick at `s = 3.5` and need the fine grid of the video runs.

![Flow past a TIE fighter in 3D](assets/results/navier_stokes_3d_tie.gif)

[Reproducing the example videos](@ref) lists the commands for every animation here.

## Checking against an exact solution

Without a body the steady state is plane Poiseuille flow,

```math
V_x(y) = \frac{f}{2\eta}\left(\frac{l_y^2}{4} - y^2\right),
```

with no cross flow and a linear pressure. A large viscosity and coarse grid reach it quickly; the code runs when the docs are built.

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

The largest deviation, relative to the peak:

```@example poiseuille
maximum(abs, Vx_mid .- exact.(r.yc)) / exact(0.0)
```

About 0.1 %, with only 32 cells across the channel.

## Looking at the cut cells

The returned face fractions show how the solver sees a body; here the open fraction of each vertical face for two overlapping shapes:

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

Faces in the fluid are 1, inside the body 0, and cut faces in between.

## References

[`gear`](@ref), [`monster`](@ref) and [`tie_fighter`](@ref) are Julia ports of Shadertoy shaders from the SDF explorer dataset:

- T. Takikawa, A. Glassner, M. McGuire (2022). A dataset and explorer for 3D signed distance functions. *Journal of Computer Graphics Techniques* 11(2), 1–29. [jcgt.org/published/0011/02/01](https://jcgt.org/published/0011/02/01/). Dataset and explorer: [tovacinni.github.io/sdf-explorer](https://tovacinni.github.io/sdf-explorer/)
- P. Malin (2013). Shader of a gear. Shadertoy, [shadertoy.com/view/Msl3Rn](https://www.shadertoy.com/view/Msl3Rn).
- I. Quilez (2013). Shader of Mike from *Monsters, Inc.* (Pixar). Shadertoy, [shadertoy.com/view/MsXGWr](https://www.shadertoy.com/view/MsXGWr).
- Nimitz (2015). *Fancy ties*, shader of a TIE fighter. Shadertoy, [shadertoy.com/view/ltfGDs](https://www.shadertoy.com/view/ltfGDs).

The shaders are released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); the versions in the dataset contain changes by NVIDIA under the same license. [References](@ref references) lists all sources.
