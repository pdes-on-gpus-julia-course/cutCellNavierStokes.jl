# Flow past the Mandelbrot set: a body that is not a shape but the result of an iteration,
# on a grid fine enough to resolve its small bulbs. Meant for a GPU.
#
#     julia --project=. scripts/mandelbrot_2d.jl [--nx=1024] [--nt=N] [--scale=3] [--test]
#
# Options:
#   --nx=N    cells in x (default 1024), with ny = nx / 2
#   --nt=N    time steps (default 30000 · nx / 256, the simulated time of the gallery runs)
#   --scale=S length of one unit of the complex plane (default 3): the set is 2.5 S long
#             and 2.2 S high, in a channel of 20 × 10
#   --test    200 steps without a video, then an estimate of the time of the full run
#             (the full run prints nothing until it has finished)
#
# The settings are those of the developed-flow videos of the gallery (viscosity 0.01,
# pressure gradient 0.015). The video shows the last tenth of the run in 250 frames and is
# written to results/navier_stokes_2d_mandelbrot.mp4. A GIF for the documentation:
#
#     ffmpeg -i results/navier_stokes_2d_mandelbrot.mp4 \
#         -vf "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse" \
#         results/navier_stokes_2d_mandelbrot.gif
using CutCellNavierStokes

# The Mandelbrot set as a body: the point c belongs to the set if z -> z^2 + c stays bounded.
# (xi, yi) is the middle of the set on its axis and `scale` the length of one unit of the
# complex plane; the antenna points upstream. Only the sign of the potential matters. Filaments thinner than a cell
# are not seen by the grid, so a small `maxiter` is enough.
function mandelbrot(xi, yi, scale; maxiter = 50)
    function potential(x, y)
        c = complex((x - xi) / scale - 0.75, (y - yi) / scale)
        z = zero(c)
        for _ = 1:maxiter
            z = z^2 + c
            abs2(z) > 4 && return 1.0   # escaped: fluid
        end
        return -1.0                     # still bounded: solid
    end
    return potential
end

function option(name, default)
    for a in ARGS
        startswith(a, "--$name=") && return parse(typeof(default), split(a, '=')[2])
    end
    return default
end

nx = option("nx", 1024)
ny = nx ÷ 2
nt = option("nt", 30000 * nx ÷ 256)
test = "--test" in ARGS

scale = option("scale", 3.0)

# the set is symmetric about its axis, so it sits slightly off the centreline (y = 0.05)
# to let the shedding start
setup = (; potential = mandelbrot(-4.0, 0.05, scale), nx, ny, eta = 0.01, f = 0.015)

println("backend: ", CutCellNavierStokes.backend_info())
if test
    r = navier_stokes_2d(; setup..., nt = 200, do_vis = false, verbose = false)
    t_step = r.perf.t_loop / r.perf.nt_timed
    println("$nx × $ny: $(round(1000 * t_step; digits = 1)) ms per time step")
    println("estimate for $nt steps: $(round(t_step * nt / 3600; digits = 1)) h")
else
    nframes = 250
    nvis = max(1, nt ÷ 10 ÷ nframes)
    outfile = joinpath(@__DIR__, "..", "results", "navier_stokes_2d_mandelbrot.mp4")
    println("running $nt steps on $nx × $ny -> $outfile")
    r = navier_stokes_2d(;
        setup...,
        nt,
        nvis,
        vis_start = nt - nvis * nframes + 1,
        vort_range = 2.0,
        verbose = false,
        outfile,
    )
    println("done, simulated time $(round(r.t; digits = 1))")
end
