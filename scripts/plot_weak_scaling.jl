# Plots the results of the weak-scaling benchmark (scripts/benchmark_weak_scaling.jl) into
# results/weak_scaling_time.png and results/weak_scaling_efficiency.png.
#
#     julia --project=. scripts/plot_weak_scaling.jl [FILE] [--label=TEXT]
#
# FILE holds the raw times written with `--out=FILE` (e.g. weak_scaling.<jobid>.txt of
# scripts/sbatch_daint_weak.sh), one line per run: procs dimx dimy nx_l ny_l t_it t_out
# (seconds); lines starting with `#` are skipped. It defaults to the committed daint result
# docs/benchmarks/b2_weak_scaling_daint_gh200.txt. All runs must have the same block, and
# the file needs a 1-process run as the reference of the efficiencies
# t_it(1) / t_it(N) and t_out(1) / t_out(N). `--label` sets the hardware part of the titles.
using CairoMakie
using Printf

include("benchmark_common.jl")

function parse_args(args)
    file = joinpath(@__DIR__, "..", "docs", "benchmarks", "b2_weak_scaling_daint_gh200.txt")
    label = "GH200 on daint"
    for arg in args
        if startswith(arg, "--label=")
            label = arg[9:end]
        else
            file = arg
        end
    end
    return file, label
end

function read_runs(file)
    runs = []
    for line in readlines(file)
        l = strip(line)
        (isempty(l) || startswith(l, "#")) && continue
        f = split(l)
        length(f) == 7 || error("$file: expected 7 columns, got \"$l\"")
        procs, dimx, dimy, nx_l, ny_l = parse.(Int, f[1:5])
        t_it, t_out = parse.(Float64, f[6:7])
        push!(runs, (; procs, dimx, dimy, nx_l, ny_l, t_it, t_out))
    end
    isempty(runs) && error("$file: no runs")
    length(unique((r.nx_l, r.ny_l) for r in runs)) == 1 ||
        error("$file: runs with different blocks")
    return sort(runs; by = r -> r.procs)
end

const file, label = parse_args(ARGS)
const runs = read_runs(file)
const ref = runs[findfirst(r -> r.procs == 1, runs)]
const nx_l, ny_l = ref.nx_l, ref.ny_l

procs = [r.procs for r in runs]
t_it = [1e3 * r.t_it for r in runs]
t_out = [1e3 * r.t_out for r in runs]
eff_it = [ref.t_it / r.t_it for r in runs]
eff_out = [ref.t_out / r.t_out for r in runs]
T_eff = [a_eff(nx_l, ny_l) / r.t_it for r in runs]

println("weak scaling from $file, block $(nx_l)x$(ny_l) per process")
@printf(
    "%6s %6s %10s %15s %11s %9s %9s\n",
    "procs",
    "layout",
    "t_it [ms]",
    "T_eff [GB/s]/GPU",
    "t_out [ms]",
    "eff_it",
    "eff_out"
)
for (i, r) in enumerate(runs)
    @printf(
        "%6d %6s %10.4f %15.2f %11.4f %9.3f %9.3f\n",
        r.procs,
        "$(r.dimx)x$(r.dimy)",
        t_it[i],
        T_eff[i],
        t_out[i],
        eff_it[i],
        eff_out[i]
    )
end

# x axis: number of processes (log2), labelled with the layout of the first run of each count
const xs = unique(procs)
const xlabels = [
    "$n\n($(runs[findfirst(r -> r.procs == n, runs)].dimx) × " *
    "$(runs[findfirst(r -> r.procs == n, runs)].dimy))" for n in xs
]
const title = "$label, block $nx_l × $ny_l per GPU"
const xlim = (xs[1] / 1.4, xs[end] * 1.4)

function gpu_axis(pos; ylabel, title)
    return Axis(
        pos;
        xscale = log2,
        xticks = (xs, xlabels),
        xlabel = "GPUs (layout)",
        ylabel,
        title,
        limits = (xlim, nothing),
    )
end

function series!(ax, y; label, color, marker = :circle)
    scatterlines!(ax, procs, y; label, color, marker, markersize = 12, linewidth = 2)
end

ideal!(ax, y) = hlines!(ax, y; color = :gray, linestyle = :dash, label = "ideal")

outdir = joinpath(@__DIR__, "..", "results")
mkpath(outdir)

# times per pressure iteration and per time step outside the pressure iterations
fig = Figure(size = (1000, 420))
Label(fig[0, 1:2], "Weak scaling, $title"; fontsize = 18, font = :bold)
ax1 = gpu_axis(fig[1, 1]; ylabel = "t_it [ms]", title = "per pressure iteration")
ideal!(ax1, t_it[1])
series!(ax1, t_it; label = "measured", color = Makie.wong_colors()[1])
ylims!(ax1, 0, 1.15 * maximum(t_it))
axislegend(ax1; position = :rb)
ax2 = gpu_axis(
    fig[1, 2];
    ylabel = "t_out [ms]",
    title = "per time step, outside the iterations",
)
ideal!(ax2, t_out[1])
series!(ax2, t_out; label = "measured", color = Makie.wong_colors()[2], marker = :rect)
ylims!(ax2, 0, 1.15 * maximum(t_out))
axislegend(ax2; position = :rb)
f_time = joinpath(outdir, "weak_scaling_time.png")
save(f_time, fig)

# efficiencies and effective memory throughput per GPU
fig = Figure(size = (1000, 420))
Label(fig[0, 1:2], "Weak scaling, $title"; fontsize = 18, font = :bold)
ax1 = gpu_axis(fig[1, 1]; ylabel = "t(1) / t(N)", title = "weak-scaling efficiency")
ideal!(ax1, 1.0)
series!(ax1, eff_it; label = "t_it", color = Makie.wong_colors()[1])
series!(ax1, eff_out; label = "t_out", color = Makie.wong_colors()[2], marker = :rect)
ylims!(ax1, 0, 1.1)
axislegend(ax1; position = :lb)
ax2 = gpu_axis(
    fig[1, 2];
    ylabel = "T_eff [GB/s] per GPU",
    title = "effective memory throughput",
)
ideal!(ax2, T_eff[1])
series!(ax2, T_eff; label = "measured", color = Makie.wong_colors()[3], marker = :diamond)
ylims!(ax2, 0, 1.15 * maximum(T_eff))
axislegend(ax2; position = :rb)
f_eff = joinpath(outdir, "weak_scaling_efficiency.png")
save(f_eff, fig)

println("wrote ", normpath(f_time))
println("wrote ", normpath(f_eff))
