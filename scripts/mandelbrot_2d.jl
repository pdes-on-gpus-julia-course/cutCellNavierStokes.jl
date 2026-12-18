# Flow past the Mandelbrot set, on a grid fine enough to resolve its small bulbs. Meant for
# a GPU.
#
#     julia --project=. scripts/mandelbrot_2d.jl [--nx=1024] [--nt=N] [--scale=3] [--test]
#
#   --nx=N     cells in x (default 1024), ny = nx / 2
#   --nt=N     time steps (default 30000 · nx / 256, the simulated time of the gallery runs)
#   --scale=S  length of one unit of the complex plane (default 3)
#   --test     200 steps without video, then an estimate of the full run time (the full run
#              prints nothing until it has finished)
#
# Writes results/navier_stokes_2d_mandelbrot.mp4 (last tenth of the run); for a GIF see
# docs/src/daint.md.
using CutCellNavierStokes

# The Mandelbrot set as a body: c is solid if z -> z^2 + c stays bounded. (xi, yi) is the
# middle of the set on its axis, the antenna points upstream. Filaments thinner than a cell
# are not resolved anyway, so a small `maxiter` is enough.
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
