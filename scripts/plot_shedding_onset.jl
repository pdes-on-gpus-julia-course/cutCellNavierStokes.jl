# Evaluates the runs of the vortex-shedding study (docs/src/shedding.md), written by
# scripts/shedding_onset.jl:
#
#     julia --project=. scripts/plot_shedding_onset.jl [FILE...]
#
# Without arguments all files in docs/shedding are read. For every run the script takes the
# cross-stream velocity at the second probe and computes
#
# - the amplitude A(t) of its oscillation: half the range of the signal in windows of
#   WINDOW time units, after removing a straight line fitted in each window;
# - the growth rate sigma: slope of log A over the windows after T_SETTLED, when the mean
#   flow no longer changes, in which A_MIN < A < A_MAX (above the noise left by the
#   tolerance of the pressure solver, below the saturated oscillation). Runs without at
#   least four such windows get no growth rate: their wake is steady or already shedding;
# - the Reynolds number Re = U D / eta with the mean velocity U = Q / ly, averaged over the
#   same windows (over the last windows if there is no fit);
# - for runs that shed at the end, the amplitude and the Strouhal number St = D / (T U)
#   with the period T, over the last T_END time units.
#
# The critical Reynolds number of a resolution is where sigma changes sign, interpolated
# linearly between the two runs next to it. The table is printed, and the figures
# shedding_probe.png and shedding_onset.png are written to results/.
using CairoMakie
using Printf

const WINDOW = 25.0
const T_SETTLED = 250.0
const A_MIN, A_MAX = 2e-7, 3e-2
const A_SHEDDING = 1e-2
const T_END = 100.0

function read_run(file)
    header = filter(startswith("#"), readlines(file))
    param(name) =
        parse(Float64, match(Regex("\\b$name = ([0-9.eE+-]+)"), join(header, " "))[1])
    data = [parse.(Float64, split(l)) for l in eachline(file) if !startswith(l, "#")]
    col(k) = [row[k] for row in data]
    return (;
        eta = param("eta"),
        nx = Int(param("nx")),
        D = param("D"),
        ly = param("ly"),
        t = col(1),
        Q = col(2),
        Vy = col(6),
    )
end

mean(x) = sum(x) / length(x)

# slope and intercept of the least-squares line through (x, y)
function fit_line(x, y)
    xm, ym = mean(x), mean(y)
    slope = sum((x .- xm) .* (y .- ym)) / sum(abs2, x .- xm)
    return slope, ym - slope * xm
end

# oscillation amplitude in consecutive windows: (centre time, amplitude, mean Reynolds number)
function envelope(run)
    (; t, Q, Vy, eta, D, ly) = run
    tw, A, Re = Float64[], Float64[], Float64[]
    for t0 = 0.0:WINDOW:(t[end]-WINDOW)
        w = findall(x -> t0 <= x < t0 + WINDOW, t)
        length(w) < 10 && continue
        slope, offset = fit_line(t[w], Vy[w])
        osc = Vy[w] .- (offset .+ slope .* t[w])
        push!(tw, t0 + WINDOW / 2)
        push!(A, (maximum(osc) - minimum(osc)) / 2)
        push!(Re, mean(Q[w]) / ly * D / eta)
    end
    return tw, A, Re
end

function analyse(run)
    (; t, Q, Vy, eta, D, ly) = run
    tw, A, Re = envelope(run)
    w = findall(k -> tw[k] > T_SETTLED && A_MIN < A[k] < A_MAX, eachindex(tw))
    sigma, Re_fit = NaN, mean(Re[(end-2):end])
    # at least four windows, and an oscillation that rises well above the noise of the solver
    if length(w) >= 4 && maximum(A[w]) > 10 * A_MIN
        sigma, _ = fit_line(tw[w], log.(A[w]))
        Re_fit = mean(Re[w])
    end
    A_end = mean(A[(end-2):end])
    U_end = mean(Q[t .> t[end]-T_END]) / ly
    St = NaN
    if A_end > A_SHEDDING
        k = findall(t .> t[end] - T_END)
        s = Vy[k] .- mean(Vy[k])
        up = [t[k[i]] for i = 2:length(k) if s[i-1] < 0 <= s[i]]
        St = D / ((up[end] - up[1]) / (length(up) - 1) * U_end)
    end
    return (; run.nx, eta, Re = Re_fit, Re_end = U_end * D / eta, sigma, A_end, St, tw, A)
end

# Reynolds number at which sigma changes sign, between the two runs next to the change
function critical_Re(results)
    r = sort(filter(x -> !isnan(x.sigma), results); by = x -> x.Re)
    for k = 2:length(r)
        if r[k-1].sigma < 0 <= r[k].sigma
            a, b = r[k-1], r[k]
            return a.Re - a.sigma * (b.Re - a.Re) / (b.sigma - a.sigma)
        end
    end
    return NaN
end

files = filter(a -> !startswith(a, "--"), ARGS)
if isempty(files)
    dir = joinpath(@__DIR__, "..", "docs", "shedding")
    files = joinpath.(dir, filter(endswith(".txt"), readdir(dir)))
end
runs = read_run.(files)
results = sort(analyse.(runs); by = r -> (r.nx, r.Re))
resolutions = sort(unique(r.nx for r in results))

println("  nx     eta      Re   sigma     A_end     St")
for r in results
    @printf(
        "%4d  %6.4f  %6.1f  %s  %.2e  %s\n",
        r.nx,
        r.eta,
        r.Re,
        isnan(r.sigma) ? "      -" : @sprintf("%+.4f", r.sigma),
        r.A_end,
        isnan(r.St) ? "    -" : @sprintf("%.3f", r.St)
    )
end
Re_c = Dict(nx => critical_Re(filter(r -> r.nx == nx, results)) for nx in resolutions)
for nx in resolutions
    @printf("nx = %4d: Re_c = %.1f\n", nx, Re_c[nx])
end

outdir = joinpath(@__DIR__, "..", "results")
colors = Makie.wong_colors()

# figure 1: the probe signal just below and just above the threshold, and the amplitude of
# all runs, at the reference resolution
nx_ref = 256 in resolutions ? 256 : resolutions[end]
ref = filter(r -> r.nx == nx_ref, results)
if !isempty(ref)
    fig = Figure(; size = (1000, 620))
    decaying = filter(r -> r.sigma < 0, ref)
    growing = filter(r -> r.sigma > 0, ref)
    shown =
        vcat(isempty(decaying) ? [] : [decaying[end]], isempty(growing) ? [] : [growing[1]])
    for (k, r) in enumerate(shown)
        run = runs[findfirst(x -> x.nx == r.nx && x.eta == r.eta, runs)]
        axk = Axis(
            fig[k, 1];
            xlabel = k == length(shown) ? "t" : "",
            ylabel = "Vy at the probe",
            title = @sprintf(
                "Re = %.0f: the oscillation %s",
                r.Re,
                r.sigma < 0 ? "dies out" : "grows"
            ),
        )
        lines!(axk, run.t, run.Vy; color = colors[k], linewidth = 1)
        r.sigma < 0 && ylims!(axk, -2e-3, 2e-3)
    end
    axA = Axis(
        fig[1:2, 2];
        yscale = log10,
        xlabel = "t",
        ylabel = "oscillation amplitude A",
        title = "$(nx_ref) × $(nx_ref ÷ 2) cells",
    )
    for (k, r) in enumerate(ref)
        keep = r.A .> 1e-9
        lines!(
            axA,
            r.tw[keep],
            r.A[keep];
            color = k,
            colorrange = (1, length(ref)),
            colormap = :viridis,
            label = @sprintf("Re = %.0f", r.Re_end),
        )
    end
    vlines!(axA, T_SETTLED; color = :gray, linestyle = :dash)
    Legend(fig[1:2, 3], axA)
    save(joinpath(outdir, "shedding_probe.png"), fig)
end

# figure 2: growth rate and final amplitude against the Reynolds number
fig = Figure(; size = (1400, 420))
ax1 = Axis(
    fig[1, 1];
    xlabel = "Re = U D / η",
    ylabel = "growth rate σ",
    title = "Growth rate of the oscillation",
)
ax2 = Axis(
    fig[1, 2];
    xlabel = "Re = U D / η",
    ylabel = "amplitude of Vy at the probe",
    title = "Amplitude at the end of the run",
)
hlines!(ax1, 0; color = :gray)
for (k, nx) in enumerate(resolutions)
    rs = filter(r -> r.nx == nx, results)
    fitted = filter(r -> !isnan(r.sigma), rs)
    label = "$nx × $(nx ÷ 2)"
    scatterlines!(
        ax1,
        [r.Re for r in fitted],
        [r.sigma for r in fitted];
        color = colors[k],
        label,
    )
    isnan(Re_c[nx]) || scatter!(
        ax1,
        [Re_c[nx]],
        [0.0];
        color = colors[k],
        marker = :star5,
        markersize = 18,
    )
    scatterlines!(
        ax2,
        [r.Re_end for r in rs],
        [r.A_end for r in rs];
        color = colors[k],
        label,
    )
end
axislegend(ax1; position = :rb)
axislegend(ax2; position = :lt)

# critical Reynolds number against the cell size (the channel is 20 long)
ax3 = Axis(
    fig[1, 3];
    xlabel = "cell size Δx",
    ylabel = "critical Reynolds number",
    title = "Threshold against resolution",
)
found = filter(nx -> !isnan(Re_c[nx]), resolutions)
lines!(ax3, [20 / nx for nx in found], [Re_c[nx] for nx in found]; color = :gray)
for (k, nx) in enumerate(resolutions)
    isnan(Re_c[nx]) ||
        scatter!(ax3, [20 / nx], [Re_c[nx]]; color = colors[k], markersize = 14)
end
xlims!(ax3, 0, nothing)
save(joinpath(outdir, "shedding_onset.png"), fig)
println("figures written to ", outdir)
