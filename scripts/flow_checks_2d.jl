# Runs of the flow checks (docs/src/flow_checks.md): known flow effects that the 2D solver
# should reproduce.
#
#     julia --project=. scripts/flow_checks_2d.jl case [case ...]
#
# The cases are the keys of CASES below:
#
# - wall_gap_0.25D, wall_gap_0.75D: a cylinder close to the lower wall, at a gap of a quarter
#   and three quarters of its diameter;
# - tandem_2D, tandem_5D: two cylinders behind each other, two and five diameters apart;
# - expansion_eta<eta>: the jet through a nozzle (opening 3 in the channel of height 10) at
#   ten viscosities;
# - porous_f<f>: slow flow through 32 cylinders at random positions, at seven pressure
#   gradients.
#
# `all` runs all of them, one after the other. Every run writes every 10th time step to
# docs/flow_checks/<case>.txt as the columns t, Q, Vx1, Vy1, Vx2, Vy2, ... (one pair per
# probe), after a header with the parameters. Except for the porous runs it also saves the
# last time step as a still, results/flow_check_<case>.png: the vorticity, or the speed for
# the jet. scripts/plot_flow_checks.jl evaluates the files.
using CutCellNavierStokes
using CairoMakie
using Printf
using Random

const NSAVE = 10

# two blocks on the walls with an opening of 3 between them, as in the 2D gallery
const nozzle = body_union(rectangle(-5.0, 3.3, 1.0, 3.5), rectangle(-5.0, -3.2, 1.0, 3.5))

# 32 cylinders of radius 0.4 at random positions, with gaps of at least 0.35 between them
function porous()
    rng = MersenneTwister(1)
    c = Tuple{Float64,Float64}[]
    while length(c) < 32
        p = (-7 + 14 * rand(rng), -4.3 + 8.6 * rand(rng))
        all(q -> hypot(p[1] - q[1], p[2] - q[2]) > 1.15, c) && push!(c, p)
    end
    return body_union((cylinder(x, y, 0.4) for (x, y) in c)...)
end

# the settings of the shedding study (docs/src/shedding.md): Re about 200 for a cylinder of
# diameter 2, and long enough for the start-up of the flow to be over
const SHEDDING = (; eta = 0.01, f = 0.015, nt = 60000)

# viscosity and number of time steps of the jet runs: at the larger viscosities the time
# step is limited by the viscosity (dx^2 / (4.1 eta)), and the jet leaves the axis slowly
# close to the threshold, so these runs take more steps to reach t = 400
const EXPANSION = (
    (0.1, 30000),
    (0.15, 30000),
    (0.2, 30000),
    (0.25, 30000),
    (0.3, 30000),
    (0.4, 110000),
    (0.5, 135000),
    (0.6, 165000),
    (0.8, 215000),
    (1.0, 30000),
)

# name => (potential, solver keywords, probes, field of the still)
const CASES = Dict(
    # the lower wall is at y = -5; probes 3 diameters behind the cylinder, at its height
    "wall_gap_0.25D" =>
        (cylinder(-5.0, -3.5, 1.0), SHEDDING, [(1.0, -3.5)], :vorticity),
    "wall_gap_0.75D" =>
        (cylinder(-5.0, -2.5, 1.0), SHEDDING, [(1.0, -2.5)], :vorticity),
    # diameter 1.4; probes 3 diameters behind each cylinder
    "tandem_2D" => (
        body_union(cylinder(-6.5, 0.05, 0.7), cylinder(-3.7, 0.05, 0.7)),
        SHEDDING,
        [(-6.5 + 4.2, 0.05), (-3.7 + 4.2, 0.05)],
        :vorticity,
    ),
    "tandem_5D" => (
        body_union(cylinder(-7.0, 0.05, 0.7), cylinder(0.0, 0.05, 0.7)),
        SHEDDING,
        [(-7.0 + 4.2, 0.05), (0.0 + 4.2, 0.05)],
        :vorticity,
    ),
    # probes above and below the axis, 5 behind the nozzle
    (
        "expansion_eta$eta" =>
            (nozzle, (; eta, f = 1.0, nt), [(0.0, 2.5), (0.0, -2.5)], :speed) for
        (eta, nt) in EXPANSION
    )...,
    (
        "porous_f$f" => (porous(), (; eta = 0.1, f, nt = 10000), [(8.0, 0.0)], nothing)
        for f in (0.00625, 0.025, 0.1, 0.4, 1.6, 6.4, 25.6)
    )...,
)

function save_still(file, r, potential, field)
    dx, dy = r.xc[2] - r.xc[1], r.yc[2] - r.yc[1]
    fig = Figure(size = (640, 340))
    ax = Axis(fig[1, 1]; aspect = DataAspect())
    if field === :vorticity
        # vorticity in the interior vertices, as in the animations
        w =
            diff(r.Vy[:, 2:(end-1)]; dims = 1) ./ dx .-
            diff(r.Vx[2:(end-1), :]; dims = 2) ./ dy
        hm = heatmap!(
            ax,
            r.xv[2:(end-1)],
            r.yv[2:(end-1)],
            w;
            colormap = :vik,
            colorrange = (-2, 2),
        )
        label = "Ωz"
    else
        # speed in the cell centres
        Vc = hypot.(
            (r.Vx[1:(end-1), :] .+ r.Vx[2:end, :]) ./ 2,
            (r.Vy[:, 1:(end-1)] .+ r.Vy[:, 2:end]) ./ 2,
        )
        hm = heatmap!(ax, r.xc, r.yc, Vc; colormap = :turbo)
        label = "|V|"
    end
    contour!(
        ax,
        r.xc,
        r.yc,
        potential.(r.xc, r.yc');
        levels = [0.0],
        color = :white,
        linewidth = 2,
    )
    Colorbar(fig[1, 2], hm; label)
    resize_to_layout!(fig)
    mkpath(dirname(file))
    save(file, fig)
    return
end

function run_case(name)
    haskey(CASES, name) || error(
        "unknown case \"$name\", use all or some of $(join(sort(collect(keys(CASES))), ", "))",
    )
    potential, kw, probes, field = CASES[name]
    println("flow check $name: ", kw, ", backend: ", CutCellNavierStokes.backend_info())
    wtime = @elapsed r =
        navier_stokes_2d(; potential, probes, do_vis = false, verbose = false, kw...)
    r === nothing && return
    h = r.history
    @printf(
        "t = %.1f, Q = %.4f, Q / eta = %.1f, %.0f s\n",
        r.t,
        h.Q[end],
        h.Q[end] / kw.eta,
        wtime
    )

    root = joinpath(@__DIR__, "..")
    out = joinpath(root, "docs", "flow_checks", "$name.txt")
    mkpath(dirname(out))
    open(out, "w") do io
        println(io, "# scripts/flow_checks_2d.jl, ", CutCellNavierStokes.backend_info())
        println(
            io,
            "# case = $name, eta = $(kw.eta), f = $(kw.f), nt = $(kw.nt), ly = 10.0",
        )
        println(io, "# probes (x, y): ", join(probes, ", "), ", every $NSAVE-th time step")
        println(io, "# t Q ", join(("Vx$k Vy$k" for k in eachindex(probes)), " "))
        for it = NSAVE:NSAVE:length(h.t)
            @printf(io, "%.5f %.6f", h.t[it], h.Q[it])
            for k in eachindex(probes)
                @printf(io, " %.6e %.6e", h.Vx[it, k], h.Vy[it, k])
            end
            println(io)
        end
    end
    field === nothing ||
        save_still(joinpath(root, "results", "flow_check_$name.png"), r, potential, field)
    return
end

isempty(ARGS) && error("usage: flow_checks_2d.jl all | case [case ...]")
for name in (ARGS == ["all"] ? sort(collect(keys(CASES))) : ARGS)
    run_case(name)
end
