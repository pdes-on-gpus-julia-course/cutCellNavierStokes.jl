# One run of the vortex-shedding study (docs/src/shedding.md): flow past the default
# cylinder at the viscosity `eta`, with the flow rate and the velocity at two probes in the
# wake recorded after every time step.
#
#     julia --project=. scripts/shedding_onset.jl eta [--f=F] [--nx=N] [--nt=N] [--nsave=N] [--out=FILE]
#
# The grid is nx × nx/2 cells. Every `nsave`-th step is written to FILE (default
# docs/shedding/eta<eta>_nx<nx>.txt) as the columns t, Q, Vx1, Vy1, Vx2, Vy2, after a
# header with the parameters. scripts/plot_shedding_onset.jl evaluates these files.
using CutCellNavierStokes
using Printf

function option(name, default)
    for arg in ARGS
        startswith(arg, "--$name=") && return split(arg, '='; limit = 2)[2]
    end
    return default
end

isempty(ARGS) &&
    error("usage: shedding_onset.jl eta [--f=F] [--nx=N] [--nt=N] [--out=FILE]")
const eta = parse(Float64, ARGS[1])
const f = parse(Float64, option("f", "0.015"))
const nx = parse(Int, option("nx", "256"))
const nt = parse(Int, option("nt", "30000"))
const nsave = parse(Int, option("nsave", "10"))
const out =
    option("out", joinpath(@__DIR__, "..", "docs", "shedding", "eta$(ARGS[1])_nx$(nx).txt"))

# cylinder of diameter 2 at (-5, 0.05); probes 3 and 6 behind its centre, on its axis
const D, xi, yi = 2.0, -5.0, 0.05
const probes = [(xi + 3.0, yi), (xi + 6.0, yi)]

println(
    "shedding_onset: eta = $eta, f = $f, $nx x $(nx ÷ 2), nt = $nt, backend: ",
    CutCellNavierStokes.backend_info(),
)
wtime = @elapsed r = navier_stokes_2d(;
    eta,
    f,
    nx,
    ny = nx ÷ 2,
    nt,
    potential = cylinder(xi, yi, D / 2),
    probes,
    do_vis = false,
    verbose = false,
)
if r !== nothing
    h = r.history
    U = h.Q[end] / 10.0
    @printf(
        "t = %.1f, mean velocity %.4f, Re = U D / eta = %.1f, %.0f s\n",
        r.t,
        U,
        U * D / eta,
        wtime
    )
    mkpath(dirname(out))
    open(out, "w") do io
        println(io, "# scripts/shedding_onset.jl, ", CutCellNavierStokes.backend_info())
        println(
            io,
            "# eta = $eta, f = $f, nx = $nx, ny = $(nx ÷ 2), nt = $nt, D = $D, ly = 10.0",
        )
        println(io, "# probes (x, y): ", join(probes, ", "), ", every $nsave-th time step")
        println(io, "# t Q Vx1 Vy1 Vx2 Vy2")
        for it = nsave:nsave:nt
            @printf(
                io,
                "%.5f %.6f %.6f %.6e %.6f %.6e\n",
                h.t[it],
                h.Q[it],
                h.Vx[it, 1],
                h.Vy[it, 1],
                h.Vx[it, 2],
                h.Vy[it, 2]
            )
        end
    end
    println("written to ", out)
end
