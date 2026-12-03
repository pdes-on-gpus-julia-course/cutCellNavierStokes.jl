# Generates the result videos shown in the README and the documentation (5000 time steps each, default resolution).
#
#     julia --project=. scripts/generate_videos_2d.jl [cylinder] [rectangle] [triangle]
#
# Without arguments all cases are run, one after the other.
using CutCellNavierStokes

# bodies slightly off the centreline (y = 0.05) to trigger vortex shedding, centred at x = -5
const CASES = Dict(
    "cylinder" => (cylinder(-5.0, 0.05, 1.0), "navier_stokes_2d.mp4"),
    "rectangle" => (rectangle(-5.0, 0.05, 1.0, 2.0), "navier_stokes_2d_rectangle.mp4"),
    "triangle" => (
        triangle(-6.0, 0.05, -4.0, 1.05, -4.0, -0.95),
        "navier_stokes_2d_triangle.mp4",
    ),
)

for name in (isempty(ARGS) ? sort(collect(keys(CASES))) : ARGS)
    potential, file = CASES[name]
    outfile = joinpath(@__DIR__, "..", "results", file)
    println("running $name -> $outfile")
    navier_stokes_2d(; potential, nt = 5000, verbose = false, outfile)
end
