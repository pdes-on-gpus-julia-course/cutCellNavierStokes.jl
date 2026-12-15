# Figures for the presentation slides, from the raw data in docs/benchmarks:
#
#     julia --project=. scripts/plot_slides.jl
#
# writes results/slides_one_gpu.png (gpu-sweep, gpu-memcopy), slides_weak.png and
# slides_weak_first.png (gpu-weak), slides_weak_8192.png (gpu-weak-large),
# slides_strong.png (gpu-strong), slides_3d.png (gpu-sweep-3d, gpu-weak-3d),
# slides_cpu.png (laptop-broadcast, laptop-sweep) and slides_cpu_gpu.png (laptop-sweep,
# cpu-sweep, gpu-sweep), and prints the numbers shown in the figures. All values are medians
# over the jobs. The laptop files are runs on an Apple M1 Pro (8 performance cores), see
# docs/src/performance/single_device.md.
using CairoMakie
using Printf

const BENCHDIR = joinpath(@__DIR__, "..", "docs", "benchmarks")
const RESULTS = joinpath(@__DIR__, "..", "results")
const COLORS = Makie.wong_colors()

# the stages of the slides: variant of the benchmarks, label, colour, marker
const STAGES = [
    ("none", "no optimisation", COLORS[5], :circle),
    ("no-fuse", "no waits, event waits + direct exchange", COLORS[3], :utriangle),
    ("no-fuse-update", "+ fused residual kernel", COLORS[6], :diamond),
    ("default", "+ whole iteration in one kernel", COLORS[4], :dtriangle),
]
# on one GPU there is no exchange
const ONE_GPU_LABELS = Dict(
    "none" => "wait for every kernel",
    "no-fuse" => "no waits",
    "no-fuse-update" => "+ fused residual kernel",
    "default" => "+ whole iteration in one kernel",
)

const SLIDE_THEME = Theme(
    fontsize = 20,
    Axis = (
        xlabelsize = 22,
        ylabelsize = 22,
        xticklabelsize = 19,
        yticklabelsize = 19,
        xgridcolor = RGBAf(0, 0, 0, 0.08),
        ygridcolor = RGBAf(0, 0, 0, 0.08),
    ),
    Legend = (labelsize = 20, framevisible = false),
)

# ---------------------------------------------------------------- data

median_(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n+1)÷2] : (y[n÷2] + y[n÷2+1]) / 2)
a_eff(nx, ny) = (2 * 2 + 3) * nx * ny * 8 / 1e9

# median t_it [ms] over the jobs by (variant, procs, nx_l, ny_l); columns: job variant
# procs dimx dimy threads nx_l ny_l niter nt_timed t_it t_out
function read_solver(name)
    runs = Dict{Tuple{String,Int,Int,Int},Vector{Float64}}()
    for line in readlines(joinpath(BENCHDIR, name))
        (isempty(strip(line)) || startswith(line, "#")) && continue
        f = split(line)
        key = (String(f[2]), parse(Int, f[3]), parse(Int, f[7]), parse(Int, f[8]))
        push!(get!(runs, key, Float64[]), 1e3 * parse(Float64, f[11]))
    end
    return Dict(k => median_(v) for (k, v) in runs)
end

# median t_it [ms] over the jobs by the columns `keys` (names of the line "# columns: ...")
function read_medians(name, keys...)
    runs = Dict{Any,Vector{Float64}}()
    cols = String[]
    for line in readlines(joinpath(BENCHDIR, name))
        isempty(strip(line)) && continue
        if startswith(line, "# columns:")
            cols = split(line)[3:end]
            continue
        end
        startswith(line, "#") && continue
        f = split(line)
        val(c) = (x = f[findfirst(==(c), cols)]; c == "variant" ? String(x) : parse(Int, x))
        push!(get!(runs, val.(keys), Float64[]), 1e3 * parse(Float64, val_t(f, cols)))
    end
    return Dict(k => median_(v) for (k, v) in runs)
end
val_t(f, cols) = f[findfirst(==("t_it"), cols)]
a_eff(nx, ny, nz) = (2 * 2 + 1 + 3) * nx * ny * nz * 8 / 1e9

# median copy throughput [GB/s] on the largest grid; columns: job threads nx ny t_copy
# t_triad
function read_tpeak()
    T = Dict{Tuple{Int,Int},Vector{Float64}}()
    for line in readlines(joinpath(BENCHDIR, "gpu-memcopy.txt"))
        (isempty(strip(line)) || startswith(line, "#")) && continue
        f = split(line)
        nx, ny = parse(Int, f[3]), parse(Int, f[4])
        push!(get!(T, (nx, ny), Float64[]), 2 * nx * ny * 8 / parse(Float64, f[5]) / 1e9)
    end
    g = argmax(k -> k[1] * k[2], collect(keys(T)))
    return median_(T[g])
end

# ---------------------------------------------------------------- helpers

function slide_series!(ax, x, y; label = nothing, color, marker = :circle)
    scatterlines!(ax, x, y; label, color, marker, markersize = 15, linewidth = 3.5)
end

function slide_save(file, fig)
    mkpath(dirname(file))
    save(file, fig; px_per_unit = 2)
    println("wrote ", normpath(file))
end

# move labels apart to at least `sep`, keeping their mean position
function spread(y, sep)
    out = Float64.(y)
    o = sortperm(y)
    for i = 2:length(o)
        out[o[i]] = max(out[o[i]], out[o[i-1]] + sep)
    end
    return out .- (sum(out) - sum(y)) / length(y)
end

# values at the last point of each series, to the right of the data
function end_labels!(ax, x, ys, texts, colors; sep, logy = false)
    pos = logy ? exp.(spread(log.(ys), sep)) : spread(ys, sep)
    for (p, t, c) in zip(pos, texts, colors)
        text!(
            ax,
            x,
            p;
            text = t,
            color = c,
            align = (:left, :center),
            offset = (12, 0),
            font = :bold,
            fontsize = 22,
        )
    end
end

# vertical line between two values with their ratio next to it
function ratio_mark!(ax, x, lo, hi; logy = false)
    lines!(ax, [x, x], [lo, hi]; color = :black, linewidth = 2.5)
    text!(
        ax,
        x,
        logy ? sqrt(lo * hi) : (lo + hi) / 2;
        text = @sprintf("%.1f×", hi / lo),
        align = (:left, :center),
        offset = (10, 0),
        font = :bold,
        fontsize = 26,
    )
end

# ---------------------------------------------------------------- one GPU

function fig_one_gpu()
    data = read_solver("gpu-sweep.txt")
    T_peak = read_tpeak()
    grids = sort(unique((k[3], k[4]) for k in keys(data) if k[4] * 2 == k[3]))
    xs = [nx * ny for (nx, ny) in grids]

    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    ticks = (xs[1:2:end], ["$nx\n× $ny" for (nx, ny) in grids[1:2:end]])
    axes = [
        Axis(
            fig[1, i];
            xscale = log2,
            yscale,
            xticks = ticks,
            xlabel = "grid nx × ny",
            ylabel,
            limits = ((xs[1] / 1.5, xs[end] * 1.5), nothing),
        ) for (i, (ylabel, yscale)) in enumerate([
            ("time per pressure iteration [ms]", log10),
            ("effective throughput T_eff [GB/s]", identity),
        ])
    ]
    for (v, _, color, marker) in STAGES
        t = [data[(v, 1, g...)] for g in grids]
        slide_series!(axes[1], xs, t; label = ONE_GPU_LABELS[v], color, marker)
        slide_series!(
            axes[2],
            xs,
            [a_eff(g...) / (1e-3 * data[(v, 1, g...)]) for g in grids];
            color,
            marker,
        )
    end
    ylims!(axes[2], 0, 1.12 * T_peak)
    axes[1].yticks = ([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    axislegend(axes[1]; position = :lt)

    hlines!(axes[2], T_peak; color = :black, linestyle = :dash, linewidth = 3)
    text!(
        axes[2],
        xs[1],
        T_peak;
        text = @sprintf("memory-copy peak %.1f TB/s", T_peak / 1e3),
        align = (:left, :bottom),
        offset = (6, 6),
        fontsize = 21,
    )

    # the default solver at 4096 x 4096, drawn at its number of cells
    g = (4096, 4096)
    te = a_eff(g...) / (1e-3 * data[("default", 1, g...)])
    color = STAGES[end][3]
    scatter!(
        axes[2],
        [g[1] * g[2]],
        [te];
        marker = :star5,
        markersize = 26,
        color,
        strokecolor = :black,
        strokewidth = 1.5,
    )
    text!(
        axes[2],
        g[1] * g[2],
        te;
        text = @sprintf(
            "4096×4096: %.1f TB/s\n%.0f %% of peak",
            te / 1e3,
            100 * te / T_peak
        ),
        align = (:right, :bottom),
        offset = (40, 16),
        color,
        font = :bold,
        fontsize = 24,
    )
    # gain of removing the waits on the smallest grid
    g1 = grids[1]
    ratio_mark!(
        axes[1],
        xs[1],
        data[("no-fuse", 1, g1...)],
        data[("none", 1, g1...)];
        logy = true,
    )
    slide_save(joinpath(RESULTS, "slides_one_gpu.png"), fig)

    @printf("slides_one_gpu: T_peak = %.0f GB/s (copy, largest grid)\n", T_peak)
    @printf(
        "%13s %9s %9s %9s %9s  %s\n",
        "grid",
        "none",
        "no-fuse",
        "no-f-upd",
        "default",
        "T_eff default, share of peak"
    )
    for g in sort(unique((k[3], k[4]) for k in keys(data)); by = prod)
        t = [data[(v, 1, g...)] for (v, _, _, _) in STAGES]
        te = a_eff(g...) / (1e-3 * t[end])
        @printf(
            "%13s %9.4f %9.4f %9.4f %9.4f  %.0f GB/s, %.1f %%\n",
            "$(g[1])×$(g[2])",
            t...,
            te,
            100 * te / T_peak
        )
    end
end

# ---------------------------------------------------------------- weak scaling

function fig_weak(name, block, out; stages = STAGES, gain = true)
    data = read_solver(name)
    procs = sort(unique(k[2] for k in keys(data)))

    fig = Figure(size = (1100, 580), figure_padding = (10, 45, 10, 10))
    axes = [
        Axis(
            fig[1, i];
            xscale = log2,
            xticks = procs,
            xlabel = "GPUs",
            ylabel,
            limits = ((0.8, 16 * 2.3), ylim),
        ) for (i, (ylabel, ylim)) in enumerate([
            ("weak-scaling efficiency t(1) / t(N)", (0.5, 1.05)),
            ("time per pressure iteration [ms]", (0, nothing)),
        ])
    ]
    println("$out: median t_it [ms] and efficiency, block $block × $block per GPU")
    last_eff, last_t, cols = Float64[], Float64[], []
    for (v, label, color, marker) in stages
        t = [data[(v, p, block, block)] for p in procs]
        eff = t[1] ./ t
        for i in eachindex(procs)
            @printf("  %-16s %3d %9.4f %7.3f\n", v, procs[i], t[i], eff[i])
        end
        slide_series!(axes[1], procs, eff; label, color, marker)
        slide_series!(axes[2], procs, t; color, marker)
        push!(last_eff, eff[end])
        push!(last_t, t[end])
        push!(cols, color)
    end
    end_labels!(
        axes[1],
        16,
        last_eff,
        [@sprintf("%.2f", e) for e in last_eff],
        cols;
        sep = 0.045,
    )
    end_labels!(
        axes[2],
        16,
        last_t,
        [@sprintf("%.2f", t) for t in last_t],
        cols;
        sep = 0.065 * maximum(last_t),
    )
    hlines!(axes[1], 1.0; color = :gray, linestyle = :dash, linewidth = 2)
    ylims!(axes[2], 0, 1.15 * maximum(last_t))
    if gain && length(stages) > 1
        # gain from the first to the last stage on 16 GPUs, right of the end labels
        xlims!(axes[2], 0.8, 16 * 4.4)
        ratio_mark!(axes[2], 16 * 2.2, last_t[end], last_t[1])
    end
    length(stages) > 1 &&
        Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, nbanks = 2)
    slide_save(joinpath(RESULTS, out), fig)
end

# ---------------------------------------------------------------- strong scaling

function fig_strong()
    fig_3d()
    fig_cpu()
    fig_cpu_gpu()
    data = read_solver("gpu-strong.txt")
    procs = sort(unique(k[2] for k in keys(data)))
    block = Dict(k[2] => (k[3], k[4]) for k in keys(data))

    fig = Figure(size = (1100, 580), figure_padding = (10, 45, 10, 10))
    ax1 = Axis(
        fig[1, 1];
        xscale = log2,
        yscale = log2,
        xticks = procs,
        yticks = procs,
        xlabel = "GPUs",
        ylabel = "speedup t(1) / t(N)",
        limits = ((0.8, 16 * 2.3), (0.8, 24)),
    )
    ax2 = Axis(
        fig[1, 2];
        xscale = log2,
        xticks = (procs, ["$n\n$(block[n][1])\n× $(block[n][2])" for n in procs]),
        xticklabelsize = 17,
        xlabel = "GPUs (block per GPU)",
        ylabel = "strong-scaling efficiency",
        limits = ((0.8, 16 * 2.3), (0.5, 1.05)),
    )
    lines!(
        ax1,
        procs,
        Float64.(procs);
        color = :gray,
        linestyle = :dash,
        linewidth = 3,
        label = "ideal",
    )
    hlines!(ax2, 1.0; color = :gray, linestyle = :dash, linewidth = 2)

    println("slides_strong: median t_it [ms], speedup and efficiency, 16384 × 16384")
    sp16, cols = Float64[], []
    for (v, label, color, marker) in STAGES
        t = [data[(v, p, block[p]...)] for p in procs]
        sp = t[1] ./ t
        for i in eachindex(procs)
            @printf(
                "  %-16s %3d %9.4f %7.2f %7.3f\n",
                v,
                procs[i],
                t[i],
                sp[i],
                sp[i] / procs[i]
            )
        end
        slide_series!(ax1, procs, sp; label, color, marker)
        slide_series!(ax2, procs, sp ./ procs; color, marker)
        push!(sp16, sp[end])
        push!(cols, color)
    end
    end_labels!(
        ax1,
        16,
        sp16,
        [@sprintf("%.1f×", s) for s in sp16],
        cols;
        sep = 0.17,
        logy = true,
    )
    Legend(fig[2, 1:2], ax1; orientation = :horizontal, nbanks = 2)
    slide_save(joinpath(RESULTS, "slides_strong.png"), fig)
end

# ---------------------------------------------------------------- laptop and CPUs

const LAPTOP_GRIDS = [(nx, nx ÷ 2) for nx in (64, 128, 256, 512, 1024, 2048)]

function sweep_axes(fig, grids; every = 1)
    xs = [nx * ny for (nx, ny) in grids]
    shown = reverse(length(grids):(-every):1)
    ticks = (xs[shown], ["$nx\n× $ny" for (nx, ny) in grids[shown]])
    axes = [
        Axis(
            fig[1, i];
            xscale = log2,
            yscale,
            xticks = ticks,
            xlabel = "grid nx × ny",
            ylabel,
            limits = ((xs[1] / 1.5, xs[end] * 1.5), nothing),
        ) for (i, (ylabel, yscale)) in enumerate([
            ("time per pressure iteration [ms]", log10),
            ("effective throughput T_eff [GB/s]", identity),
        ])
    ]
    return xs, axes
end

# broadcasting against the kernels on the laptop
function fig_cpu()
    bc = read_medians("laptop-broadcast.txt", "nx_l", "ny_l")
    kern = read_medians("laptop-sweep.txt", "variant", "threads", "nx_l", "ny_l")
    grids = LAPTOP_GRIDS
    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    xs, axes = sweep_axes(fig, grids)
    series = [
        ("broadcasting, 1 core", [bc[g] for g in grids], :gray60, :rect),
        (
            "kernels, 1 thread",
            [kern[("no-fuse", 1, g...)] for g in grids],
            COLORS[5],
            :circle,
        ),
        (
            "kernels, 8 threads",
            [kern[("no-fuse", 8, g...)] for g in grids],
            COLORS[3],
            :utriangle,
        ),
        (
            "+ fused kernels, 8 threads",
            [kern[("default", 8, g...)] for g in grids],
            COLORS[4],
            :dtriangle,
        ),
    ]
    println("slides_cpu: median t_it [ms] on the laptop (Apple M1 Pro)")
    for (label, t, color, marker) in series
        slide_series!(axes[1], xs, t; label, color, marker)
        slide_series!(
            axes[2],
            xs,
            [a_eff(g...) / (1e-3 * ti) for (g, ti) in zip(grids, t)];
            color,
            marker,
        )
        println("  ", rpad(label, 28), join((@sprintf("%9.4f", ti) for ti in t)))
    end
    axes[1].yticks = ([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    axislegend(axes[1]; position = :lt)
    xlims!(axes[1], xs[1] / 1.5, xs[end] * 9)
    ratio_mark!(axes[1], xs[end] * 1.5, series[end][2][end], series[1][2][end]; logy = true)
    slide_save(joinpath(RESULTS, "slides_cpu.png"), fig)
end

# the default solver on the laptop, on one Grace CPU and on one GH200
function fig_cpu_gpu()
    laptop = read_medians("laptop-sweep.txt", "variant", "threads", "nx_l", "ny_l")
    grace = read_medians("cpu-sweep.txt", "variant", "threads", "nx_l", "ny_l")
    gpu = read_medians("gpu-sweep.txt", "variant", "nx_l", "ny_l")
    grids = [(nx, nx ÷ 2) for nx in (64, 128, 256, 512, 1024, 2048, 4096, 8192)]
    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    xs, axes = sweep_axes(fig, grids; every = 2)
    series = [
        (
            "laptop (M1 Pro), 8 threads",
            Dict(
                g => laptop[("default", 8, g...)] for
                g in grids if haskey(laptop, ("default", 8, g...))
            ),
            :gray50,
            :rect,
        ),
        (
            "Grace CPU, 72 threads",
            Dict(g => grace[("default", 72, g...)] for g in grids),
            COLORS[6],
            :diamond,
        ),
        (
            "GH200 GPU",
            Dict(g => gpu[("default", g...)] for g in grids),
            COLORS[4],
            :dtriangle,
        ),
    ]
    println("slides_cpu_gpu: median t_it [ms] of the default solver")
    for (label, t, color, marker) in series
        gs = [g for g in grids if haskey(t, g)]
        x = [g[1] * g[2] for g in gs]
        slide_series!(axes[1], x, [t[g] for g in gs]; label, color, marker)
        slide_series!(axes[2], x, [a_eff(g...) / (1e-3 * t[g]) for g in gs]; color, marker)
        println(
            "  ",
            rpad(label, 32),
            join((@sprintf("%9.4f", get(t, g, NaN)) for g in grids)),
        )
    end
    axes[1].yticks = ([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    axislegend(axes[1]; position = :lt)
    g = grids[end]
    xlims!(axes[1], xs[1] / 1.5, xs[end] * 16)
    ratio_mark!(axes[1], xs[end] * 1.5, series[3][2][g], series[2][2][g]; logy = true)
    slide_save(joinpath(RESULTS, "slides_cpu_gpu.png"), fig)
end

# ---------------------------------------------------------------- 3D

# the stages on one GPU (left) and in weak scaling with 256^3 cells per GPU (right)
function fig_3d()
    sweep = read_medians("gpu-sweep-3d.txt", "variant", "nx_l", "ny_l", "nz_l")
    weak = read_medians("gpu-weak-3d.txt", "variant", "procs")
    T_peak = read_tpeak()
    grids = sort(unique(k[2:4] for k in keys(sweep)); by = prod)
    xs = [prod(g) for g in grids]
    procs = sort(unique(k[2] for k in keys(weak)))

    fig = Figure(size = (1100, 580), figure_padding = (10, 45, 10, 10))
    ax1 = Axis(
        fig[1, 1];
        xscale = log2,
        xticks = (xs[1:2:end], ["$(g[1])\n× $(g[2])\n× $(g[3])" for g in grids[1:2:end]]),
        xticklabelsize = 17,
        xlabel = "grid nx × ny × nz, one GPU",
        ylabel = "effective throughput T_eff [GB/s]",
        limits = ((xs[1] / 1.5, xs[end] * 1.5), (0, 1.12 * T_peak)),
    )
    ax2 = Axis(
        fig[1, 2];
        xscale = log2,
        xticks = procs,
        xlabel = "GPUs, 256 × 256 × 256 cells each",
        ylabel = "time per pressure iteration [ms]",
        limits = ((0.8, 16 * 4.4), (0, nothing)),
    )
    println("slides_3d: T_eff [GB/s] on one GPU; t_it [ms] and efficiency, 256^3 per GPU")
    last_t, effs, cols = Float64[], Float64[], []
    for (v, label, color, marker) in STAGES
        te = [a_eff(g...) / (1e-3 * sweep[(v, g...)]) for g in grids]
        t = [weak[(v, p)] for p in procs]
        slide_series!(ax1, xs, te; label, color, marker)
        slide_series!(ax2, procs, t; color, marker)
        push!(last_t, t[end])
        push!(effs, t[1] / t[end])
        push!(cols, color)
        @printf(
            "  %-16s T_eff max %5.0f (%.0f %%)",
            v,
            maximum(te),
            100 * maximum(te) / T_peak
        )
        println(
            join((@sprintf("%8.4f", ti) for ti in t)),
            @sprintf("  eff %.2f", effs[end]),
        )
    end
    hlines!(ax1, T_peak; color = :black, linestyle = :dash, linewidth = 3)
    text!(
        ax1,
        xs[1],
        T_peak;
        text = @sprintf("memory-copy peak %.1f TB/s", T_peak / 1e3),
        align = (:left, :bottom),
        offset = (6, 6),
        fontsize = 21,
    )
    end_labels!(
        ax2,
        16,
        last_t,
        [@sprintf("%.2f", t) for t in last_t],
        cols;
        sep = 0.065 * maximum(last_t),
    )
    ylims!(ax2, 0, 1.15 * maximum(last_t))
    ratio_mark!(ax2, 16 * 2.2, last_t[end], last_t[1])
    Legend(fig[2, 1:2], ax1; orientation = :horizontal, nbanks = 2)
    slide_save(joinpath(RESULTS, "slides_3d.png"), fig)
end

# ---------------------------------------------------------------- main

set_theme!(SLIDE_THEME)
fig_one_gpu()
fig_weak("gpu-weak.txt", 4096, "slides_weak.png")
fig_weak("gpu-weak.txt", 4096, "slides_weak_first.png"; stages = STAGES[1:1])
fig_weak("gpu-weak-large.txt", 8192, "slides_weak_8192.png"; gain = false)
fig_strong()
fig_3d()
fig_cpu()
fig_cpu_gpu()
