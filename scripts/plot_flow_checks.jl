# Evaluates the runs of the flow checks (docs/src/flow_checks.md), written by
# scripts/flow_checks_2d.jl into docs/flow_checks:
#
#     julia --project=. scripts/plot_flow_checks.jl
#
# Prints a table with, for every run, the Reynolds number, whether the flow rate has
# settled, and the measure of its check (amplitude, asymmetry or resistance), all over the
# last quarter of the run. Writes results/flow_checks.png with four panels:
#
# - wall gap: cross-stream velocity 3 diameters behind the cylinder, near the wall and, as a
#   reference, in the middle of the channel (docs/shedding/eta0.01_nx256.txt, same settings);
# - tandem: cross-stream velocity 3 diameters behind each cylinder;
# - expansion: how far the jet has left the axis, against its Reynolds number Q / eta;
# - porous: the resistance f / (eta Q) against the Reynolds number of the cylinders.
using CairoMakie
using Printf
using Statistics

const DIR = joinpath(@__DIR__, "..", "docs", "flow_checks")
const LY = 10.0
const D_POROUS = 0.8
const OPENING = 3.0   # opening of the nozzle

function read_run(file)
    header = join(filter(startswith("#"), readlines(file)), " ")
    param(name) = match(Regex("\\b$name = ([^,\\s]+)"), header)[1]
    data =
        reduce(
            hcat,
            [parse.(Float64, split(l)) for l in eachline(file) if !startswith(l, "#")],
        )'
    return (;
        case = param("case"),
        eta = parse(Float64, param("eta")),
        f = parse(Float64, param("f")),
        t = data[:, 1],
        Q = data[:, 2],
        Vx = data[:, 3:2:end],
        Vy = data[:, 4:2:end],
    )
end

last_quarter(r) = (3length(r.t)÷4):length(r.t)
# relative change of the flow rate over the last quarter of the run
drift(r) = abs(r.Q[end] - r.Q[3length(r.t)÷4]) / r.Q[end]
# half the peak-to-peak range of a signal over the last quarter
amplitude(r, v) = (extrema(v[last_quarter(r)]) |> e -> (e[2] - e[1]) / 2)

runs = Dict(
    r.case => r for r in read_run.(filter(endswith(".txt"), readdir(DIR; join = true)))
)
get_runs(prefix) = sort([r for (k, r) in runs if startswith(k, prefix)]; by = r -> r.case)

# the free cylinder of the shedding study, same settings, probe 3 diameters behind
function free_cylinder()
    file = joinpath(@__DIR__, "..", "docs", "shedding", "eta0.01_nx256.txt")
    data =
        reduce(
            hcat,
            [parse.(Float64, split(l)) for l in eachline(file) if !startswith(l, "#")],
        )'
    return (;
        case = "free",
        eta = 0.01,
        f = 0.015,
        t = data[:, 1],
        Q = data[:, 2],
        Vx = data[:, 5:5],
        Vy = data[:, 6:6],
    )
end

println("| case | Re | drift of Q | measure |")
println("| :--- | ---: | ---: | :--- |")
for r in sort(collect(values(runs)); by = r -> r.case)
    Qm = mean(r.Q[last_quarter(r)])
    if startswith(r.case, "expansion")
        Re = Qm / r.eta
        asym = mean(r.Vx[last_quarter(r), 1] .- r.Vx[last_quarter(r), 2]) / (Qm / OPENING)
        measure = @sprintf("asymmetry %.3f", asym)
    elseif startswith(r.case, "porous")
        Re = Qm / LY * D_POROUS / r.eta
        measure = @sprintf("f / (eta Q) = %.4f", r.f / (r.eta * Qm))
    else
        D = startswith(r.case, "wall") ? 2.0 : 1.4
        Re = Qm / LY * D / r.eta
        measure = join(
            (@sprintf("amplitude %.3f", amplitude(r, r.Vy[:, k])) for k in axes(r.Vy, 2)),
            ", ",
        )
    end
    @printf("| %s | %.3g | %.1e | %s |\n", r.case, Re, drift(r), measure)
end

fig = Figure(size = (1100, 760), fontsize = 15)
colors = Makie.wong_colors()

# wall gap: the last 100 time units
ax = Axis(
    fig[1, 1];
    title = "cylinder near a wall",
    xlabel = "time before the end of the run",
    ylabel = "Vy, 3 D behind the cylinder",
)
for (r, label, c) in (
    (free_cylinder(), "middle of the channel", colors[1]),
    (runs["wall_gap_0.75D"], "gap 0.75 D", colors[2]),
    (runs["wall_gap_0.25D"], "gap 0.25 D", colors[3]),
)
    keep = r.t .>= r.t[end] - 100
    lines!(ax, r.t[keep] .- r.t[end], r.Vy[keep, 1]; label, color = c)
end
Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false)

# tandem: the last 100 time units
ax = Axis(
    fig[1, 2];
    title = "two cylinders in tandem",
    xlabel = "time before the end of the run",
    ylabel = "Vy, 3 D behind a cylinder",
)
for (r, k, label, c, ls) in (
    (runs["tandem_5D"], 1, "5 D apart, front", colors[1], :dash),
    (runs["tandem_5D"], 2, "5 D apart, rear", colors[1], :solid),
    (runs["tandem_2D"], 2, "2 D apart, rear", colors[2], :solid),
)
    keep = r.t .>= r.t[end] - 100
    lines!(ax, r.t[keep] .- r.t[end], r.Vy[keep, k]; label, color = c, linestyle = ls)
end
Legend(fig[2, 2], ax; orientation = :horizontal, framevisible = false)

# expansion: asymmetry of the jet
ax = Axis(
    fig[3, 1];
    title = "jet behind a nozzle",
    xlabel = "Re = Q / η",
    ylabel = "asymmetry ΔVx / U_jet",
    xscale = log10,
    xticks = [10, 20, 50, 100, 200],
)
ex = sort(get_runs("expansion"); by = r -> r.eta)
Re = [mean(r.Q[last_quarter(r)]) / r.eta for r in ex]
asym = [
    abs(mean(r.Vx[last_quarter(r), 1] .- r.Vx[last_quarter(r), 2])) /
    (mean(r.Q[last_quarter(r)]) / OPENING) for r in ex
]
scatterlines!(ax, Re, asym; color = colors[1], markersize = 12)
ylims!(ax, -0.05, nothing)

# porous: resistance
ax = Axis(
    fig[3, 2];
    title = "porous medium",
    xlabel = "Re = U D / η of the cylinders",
    ylabel = "resistance f / (η Q)",
    xscale = log10,
)
po = sort(get_runs("porous"); by = r -> r.f)
Qm = [mean(r.Q[last_quarter(r)]) for r in po]
Re = Qm ./ LY .* D_POROUS ./ [r.eta for r in po]
res = [r.f / (r.eta * q) for (r, q) in zip(po, Qm)]
scatterlines!(ax, Re, res; color = colors[1], markersize = 12)
hlines!(ax, [res[1]]; color = :gray, linestyle = :dash)
text!(
    ax,
    Re[1],
    res[1];
    text = "Darcy",
    align = (:left, :bottom),
    color = :gray,
    offset = (0, 4),
)
ylims!(ax, 0, nothing)

out = joinpath(@__DIR__, "..", "results", "flow_checks.png")
save(out, fig; px_per_unit = 2)
println("wrote $out")
