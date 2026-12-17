# Generates the 2D result videos shown in the README and the documentation (default
# resolution).
#
#     julia --project=. scripts/generate_videos_2d.jl [case ...]
#
# The cases are the keys of CASES below: cylinder, rectangle, triangle (one body), tandem,
# side_by_side, array (several bodies), half_cylinder, nozzle (combined shapes) and
# tilted_ellipse (a potential written by hand). Without arguments all cases are run, one
# after the other.
#
# Most cases run at the settings of the shedding study (docs/src/shedding.md): viscosity
# 0.01 and pressure gradient f = 0.015, a Reynolds number of about 200, for 30000 time
# steps. The flow from rest has settled after about a third of the run, and the video shows
# only the last 3000 steps: the fully developed, periodic shedding. The array and the nozzle
# have a steady flow at these settings, so their videos show instead the start of the flow
# from rest at the default settings (5000 steps).
using CutCellNavierStokes

# A potential written by hand: an ellipse with the half-axes a and b, turned by the angle
# theta (radians, counter-clockwise) around its centre (xi, yi). Any function (x, y) -> phi
# that is positive in the fluid can be passed as `potential`.
function tilted_ellipse(xi, yi, a, b, theta)
    c, s = cos(theta), sin(theta)
    function potential(x, y)
        u = (x - xi) * c + (y - yi) * s
        v = -(x - xi) * s + (y - yi) * c
        return (u / a)^2 + (v / b)^2 - 1
    end
    return potential
end

# the settled flow: frames from step 27001 on; the vorticity of this slower flow is smaller
const SETTLED =
    (; eta = 0.01, f = 0.015, nt = 30000, vis_start = 27001, nvis = 12, vort_range = 2.0)
# the start of the flow from rest at the default settings
const STARTUP = (; nt = 5000)

# Single bodies sit slightly off the centreline (y = 0.05) to trigger vortex shedding; the
# other cases are slightly asymmetric for the same reason.
const CASES = Dict(
    "cylinder" => (cylinder(-5.0, 0.05, 1.0), "navier_stokes_2d.mp4", SETTLED),
    "rectangle" =>
        (rectangle(-5.0, 0.05, 1.0, 2.0), "navier_stokes_2d_rectangle.mp4", SETTLED),
    "triangle" => (
        triangle(-6.0, 0.05, -4.0, 1.05, -4.0, -0.95),
        "navier_stokes_2d_triangle.mp4",
        SETTLED,
    ),
    # two cylinders behind each other
    "tandem" => (
        body_union(cylinder(-6.5, 0.05, 0.7), cylinder(-2.5, 0.05, 0.7)),
        "navier_stokes_2d_tandem.mp4",
        SETTLED,
    ),
    # two cylinders next to each other, with a gap of 1
    "side_by_side" => (
        body_union(cylinder(-5.0, 1.25, 0.7), cylinder(-5.0, -1.15, 0.7)),
        "navier_stokes_2d_side_by_side.mp4",
        SETTLED,
    ),
    # eight small cylinders in three staggered columns
    "array" => (
        body_union(
            (cylinder(-7.0, y, 0.45) for y in (-2.4, 0.05, 2.5))...,
            (cylinder(-5.0, y, 0.45) for y in (-1.2, 1.3))...,
            (cylinder(-3.0, y, 0.45) for y in (-2.4, 0.05, 2.5))...,
        ),
        "navier_stokes_2d_array.mp4",
        STARTUP,
    ),
    # the upstream half of a cylinder
    "half_cylinder" => (
        body_intersection(cylinder(-5.0, 0.05, 1.2), rectangle(-6.2, 0.05, 2.4, 2.4)),
        "navier_stokes_2d_half_cylinder.mp4",
        SETTLED,
    ),
    # two blocks on the walls, with an opening of 3 between them
    "nozzle" => (
        body_union(rectangle(-5.0, 3.3, 1.0, 3.5), rectangle(-5.0, -3.2, 1.0, 3.5)),
        "navier_stokes_2d_nozzle.mp4",
        STARTUP,
    ),
    # an ellipse at 25 degrees to the flow
    "tilted_ellipse" => (
        tilted_ellipse(-5.0, 0.05, 1.5, 0.35, -deg2rad(25)),
        "navier_stokes_2d_tilted_ellipse.mp4",
        SETTLED,
    ),
)

for name in (isempty(ARGS) ? sort(collect(keys(CASES))) : ARGS)
    haskey(CASES, name) || error(
        "unknown case \"$name\", use some of $(join(sort(collect(keys(CASES))), ", "))",
    )
    potential, file, settings = CASES[name]
    outfile = joinpath(@__DIR__, "..", "results", file)
    println("running $name -> $outfile")
    navier_stokes_2d(; potential, verbose = false, outfile, settings...)
end
