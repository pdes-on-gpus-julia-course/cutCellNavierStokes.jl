# Figures for presentation slides, from the raw benchmark outputs in docs/benchmarks:
#
#     julia --project=. scripts/plot_slides.jl
#
# writes results/slides_cpu_gpu.png (b0, b1, b28), slides_one_gpu.png (b28, b29, b21),
# slides_weak.png (b30), slides_strong.png (b18, b22, b27), slides_cpu.png (b0, b1),
# slides_weak_8192.png (b10, b16) and slides_weak_first.png (b30), and prints the numbers
# shown in the figures. Uses the readers of scripts/plot_benchmark.jl.
using CairoMakie
using Printf

include("plot_benchmark.jl")

# colours of the series, the same in all figures
const C_CPU = [colorant"gray65", colorant"gray35"]
const C_WAIT = COLORS[5]
const C_NOWAIT = COLORS[1]
const C_DIRECT = COLORS[3]
const C_FUSED = COLORS[6]
const C_UPDATE = COLORS[4]
const C_OLD = colorant"gray45"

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

# ---------------------------------------------------------------- helpers

function slide_series!(ax, x, y; label = nothing, color, marker = :circle, style = :solid)
    scatterlines!(
        ax,
        x,
        y;
        label,
        color,
        marker,
        markersize = 15,
        linewidth = 3.5,
        linestyle = style,
    )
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

# labels with the values at the last point of each series, to the right of the axis data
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

# vertical line between two values of one x with their ratio next to it, "13×"
function ratio_mark!(ax, x, lo, hi; logy = false, side = :left, digits = 0, suffix = "")
    lines!(ax, [x, x], [lo, hi]; color = :black, linewidth = 2.5)
    text!(
        ax,
        x,
        logy ? sqrt(lo * hi) : (lo + hi) / 2;
        text = Printf.format(Printf.Format("%.$(digits)f×"), hi / lo) * suffix,
        align = (side, :center),
        offset = (side == :left ? 10 : -10, 0),
        font = :bold,
        fontsize = 26,
    )
end

# 4096x2048 -> "4096×2048"
grid_label(nx, ny) = "$nx×$ny"
tick_label(nx, ny) = "$nx\n× $ny"

# rows of a run by (nx, ny)
rows_by_grid(r) = Dict((x.nx, x.ny) => x for x in r.rows)

# the run of `runs` whose label contains `s`, or nothing
find_run(runs, s) =
    (i = findfirst(r -> occursin(s, r.label), runs); i === nothing ? nothing : runs[i])

# ---------------------------------------------------------------- data

function load_gpu_stages()
    sweep = read_benchmark(joinpath(BENCHDIR, "b28_cuda_four_stages_daint_gh200.txt"))
    long = read_benchmark(joinpath(BENCHDIR, "b29_cuda_four_stages_long_daint_gh200.txt"))
    stages = Dict{String,Any}()
    for (key, s) in (
        "wait" => "wait for every kernel",
        "nowait" => "no waits",
        "fused" => "fused kernels",
        "update" => "fused iteration",
    )
        # "no waits" also matches the fused labels, so exclude them there
        fused(r) = occursin("fused", r.label)
        pick(runs) = findfirst(
            r -> occursin(s, r.label) && (key in ("wait", "nowait")) != fused(r),
            runs,
        )
        i, j = pick(sweep), pick(long)
        i === nothing && continue
        rows = rows_by_grid(sweep[i])
        # the longer differences of b29 replace b28 where both have the grid
        j === nothing || merge!(rows, rows_by_grid(long[j]))
        stages[key] = (; rows, long = j === nothing ? Dict() : rows_by_grid(long[j]))
    end
    return stages
end

function half_grids(rows...)
    g = unique(k for r in rows for k in keys(r) if k[2] * 2 == k[1])
    return sort(g; by = k -> k[1])
end

function read_tpeak()
    for l in readlines(joinpath(BENCHDIR, "b21_memcopy_daint_gh200.txt"))
        m = match(r"^T_peak.*: ([0-9.]+) GB/s", l)
        m !== nothing && return parse(Float64, m[1])
    end
    error("b21: no T_peak line")
end

# ---------------------------------------------------------------- figure 1

function fig_cpu_gpu()
    b0 = read_benchmark(joinpath(BENCHDIR, "b0_cpu_baseline_apple_m1_pro.txt"))
    b1 = read_benchmark(joinpath(BENCHDIR, "b1_threads_apple_m1_pro.txt"))
    cpu1 = b0[1]
    cpu8 = only(filter(r -> r.label == "8 threads", b1))
    gpu = load_gpu_stages()["wait"].rows
    grids = half_grids(gpu, rows_by_grid(cpu1), rows_by_grid(cpu8))
    xs = [nx * ny for (nx, ny) in grids]

    series = [
        ("M1 Pro CPU, 1 core", rows_by_grid(cpu1), C_CPU[1], :rect, :dash),
        ("M1 Pro CPU, 8 threads", rows_by_grid(cpu8), C_CPU[2], :diamond, :dash),
        ("GH200 GPU", gpu, C_WAIT, :circle, :solid),
    ]

    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    ticks = (xs[1:2:end], [tick_label(g...) for g in grids[1:2:end]])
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
    for (label, rows, color, marker, style) in series
        g = [k for k in grids if haskey(rows, k)]
        x = [k[1] * k[2] for k in g]
        slide_series!(axes[1], x, [rows[k].t_it for k in g]; label, color, marker, style)
        slide_series!(axes[2], x, [rows[k].T_eff for k in g]; color, marker, style)
    end
    ylims!(axes[2], 0, nothing)
    axes[1].yticks = ([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    axislegend(axes[1]; position = :lt)

    # GPU speed-up over the 8-thread CPU at 2048 x 1024
    g = (2048, 1024)
    c8, tg = rows_by_grid(cpu8)[g].t_it, gpu[g].t_it
    c1 = rows_by_grid(cpu1)[g].t_it
    x = g[1] * g[2]
    ratio_mark!(axes[1], x, tg, c8; logy = true)
    println("slides_cpu_gpu: GPU (wait, unfused) vs CPU at 2048x1024")
    @printf("  t_it [ms]: 1 core %.4f, 8 threads %.4f, GPU %.4f\n", c1, c8, tg)
    @printf("  GPU / 8 threads %.2f, GPU / 1 core %.2f\n", c8 / tg, c1 / tg)
    slide_save(joinpath(RESULTS, "slides_cpu_gpu.png"), fig)
end

# ---------------------------------------------------------------- figure 2

function fig_one_gpu()
    st = load_gpu_stages()
    T_peak = read_tpeak()
    names = [
        ("wait", "wait for every kernel", C_WAIT, :circle),
        ("nowait", "no waits", C_NOWAIT, :rect),
        ("fused", "+ fused residual kernel", C_FUSED, :diamond),
        ("update", "+ whole iteration in one kernel", C_UPDATE, :utriangle),
    ]
    names = filter(n -> haskey(st, n[1]), names)
    grids = half_grids((st[n[1]].rows for n in names)...)
    xs = [nx * ny for (nx, ny) in grids]

    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    ticks = (xs[1:2:end], [tick_label(g...) for g in grids[1:2:end]])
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
    for (key, label, color, marker) in names
        rows = st[key].rows
        g = [k for k in grids if haskey(rows, k)]
        x = [k[1] * k[2] for k in g]
        slide_series!(axes[1], x, [rows[k].t_it for k in g]; label, color, marker)
        slide_series!(axes[2], x, [rows[k].T_eff for k in g]; color, marker)
    end
    ylims!(axes[2], 0, 1.12 * T_peak)
    axes[1].yticks = ([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    axislegend(axes[1]; position = :lt)

    # memory-copy peak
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

    # final throughput as a percentage of the peak at the largest grid
    println("slides_one_gpu: T_peak = $T_peak GB/s (b21)")
    println("  T_eff of the last stage / T_peak at the largest ny = nx/2 grids")
    last_stage = names[end][1]
    for g in grids[max(1, end-2):end]
        haskey(st[last_stage].rows, g) || continue
        @printf(
            "  %s: %.1f GB/s = %.1f %%\n",
            grid_label(g...),
            st[last_stage].rows[g].T_eff,
            100 * st[last_stage].rows[g].T_eff / T_peak,
        )
    end
    # the best measured point: the last stage on a square grid of the long runs (b29),
    # drawn as an extra marker at its number of cells, with its share of the peak
    long = st[last_stage].long
    if !isempty(long)
        g = argmax(k -> long[k].T_eff, collect(keys(long)))
        te = long[g].T_eff
        scatter!(
            axes[2],
            [g[1] * g[2]],
            [te];
            marker = :star5,
            markersize = 26,
            color = names[end][3],
            strokecolor = :black,
            strokewidth = 1.5,
        )
        text!(
            axes[2],
            g[1] * g[2],
            te;
            text = @sprintf(
                "%s: %.1f TB/s\n%.0f %% of peak",
                grid_label(g...),
                te / 1e3,
                100 * te / T_peak
            ),
            align = (:right, :bottom),
            offset = (40, 16),
            color = names[end][3],
            font = :bold,
            fontsize = 24,
        )
    end
    # gain of removing the waits on the smallest grid, where the launches dominate
    if haskey(st, "wait") && haskey(st, "nowait")
        g = grids[1]
        ratio_mark!(
            axes[1],
            g[1] * g[2],
            st["nowait"].rows[g].t_it,
            st["wait"].rows[g].t_it;
            logy = true,
            digits = 1,
        )
    end
    slide_save(joinpath(RESULTS, "slides_one_gpu.png"), fig)

    # times and speed-ups per size
    keys4 = [n[1] for n in names]
    function table(grids, get)
        @printf("%11s", "grid")
        foreach(k -> @printf(" %9s", "t_" * k), keys4)
        foreach(
            i -> @printf(" %9s", keys4[i-1][1:2] * "->" * keys4[i][1:2]),
            2:length(keys4),
        )
        println("   T_eff/T_peak of the last")
        for g in grids
            all(k -> haskey(get(k), g), keys4) || continue
            t = [get(k)[g].t_it for k in keys4]
            @printf("%11s", grid_label(g...))
            foreach(x -> @printf(" %9.4f", x), t)
            foreach(i -> @printf(" %9.2f", t[i-1] / t[i]), 2:length(t))
            te = get(keys4[end])[g].T_eff
            @printf("   %.1f GB/s = %.1f %%\n", te, 100 * te / T_peak)
        end
    end
    println("grids with ny = nx / 2 (b28)")
    table(grids, k -> st[k].rows)
    println("square grids (b29, long differences)")
    sq = sort(unique(k for (_, v) in st for k in keys(v.long)); by = k -> k[1] * k[2])
    table(sq, k -> st[k].long)
end

# ---------------------------------------------------------------- figure 3

# t_it [ms] per process count, median over the jobs of a stage
function stage_medians(rows, stage, procs)
    sr = filter(r -> r.stage == stage, rows)
    return Dict(
        p => 1e3 * median_([r.t_it for r in sr if r.procs == p]) for
        p in procs if any(r -> r.procs == p, sr)
    )
end

function fig_weak()
    # all stages from the jobs with long differences
    b30 = read_stages(joinpath(BENCHDIR, "b30_stages_4096_long_daint_gh200.txt"))
    procs = [1, 4, 8, 16]
    series = [
        (
            "wait for every kernel, exchange exposed",
            stage_medians(b30, "sync-exposed", procs),
            C_WAIT,
            :circle,
        ),
        (
            "no waits, exchange hidden",
            stage_medians(b30, "async-hidden", procs),
            C_NOWAIT,
            :rect,
        ),
        (
            "event waits + direct exchange",
            stage_medians(b30, "direct-hidden", procs),
            C_DIRECT,
            :utriangle,
        ),
        (
            "+ fused residual kernel",
            stage_medians(b30, "fused-hidden", procs),
            C_FUSED,
            :diamond,
        ),
        (
            "+ whole iteration in one kernel",
            stage_medians(b30, "update-hidden", procs),
            C_UPDATE,
            :dtriangle,
        ),
    ]
    series = filter(s -> haskey(s[2], 1) && length(s[2]) > 1, series)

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
    println("slides_weak: median over the jobs of t_it [ms] and efficiency")
    @printf("%-38s %5s %10s %8s\n", "series", "procs", "t_it [ms]", "eff")
    last_eff, last_t = Float64[], Float64[]
    for (label, med, color, marker) in series
        p = sort(collect(keys(med)))
        t = [med[k] for k in p]
        eff = t[1] ./ t
        for i in eachindex(p)
            @printf("%-38s %5d %10.4f %8.3f\n", label, p[i], t[i], eff[i])
        end
        slide_series!(axes[1], p, eff; label, color, marker)
        slide_series!(axes[2], p, t; color, marker)
        p[end] == 16 && (push!(last_eff, eff[end]); push!(last_t, t[end]))
    end
    cols = [s[3] for s in series if haskey(s[2], 16)]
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
        sep = 0.07,
    )
    hlines!(axes[1], 1.0; color = :gray, linestyle = :dash, linewidth = 2)
    ylims!(axes[2], 0, 1.15 * maximum(last_t))
    # gain from the first to the last stage on 16 GPUs, right of the end labels
    xlims!(axes[2], 0.8, 16 * 4.4)
    ratio_mark!(axes[2], 16 * 2.2, last_t[end], last_t[1]; digits = 1)
    Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, nbanks = 2)
    slide_save(joinpath(RESULTS, "slides_weak.png"), fig)
end

# ---------------------------------------------------------------- figure 4

function fig_strong()
    b18 = read_scaling(joinpath(BENCHDIR, "b18_strong_scaling_daint_gh200.txt"))
    b22 = read_stages(joinpath(BENCHDIR, "b22_strong_scaling_final_daint_gh200.txt"))
    b27 = read_stages(
        joinpath(BENCHDIR, "b27_strong_scaling_fused_iteration_daint_gh200.txt"),
    )
    pick(stage, job) = filter(r -> r.stage == stage && r.job == job, b22)
    pick27(stage) = filter(r -> r.stage == stage, b27)
    series = [
        ("no waits, exchange hidden", b18, C_OLD, :circle),
        (
            "event waits + direct exchange",
            pick("direct-hidden", "5562847"),
            C_DIRECT,
            :utriangle,
        ),
        ("+ fused residual kernel", pick27("fused-hidden"), C_FUSED, :diamond),
        ("+ whole iteration in one kernel", pick27("update-hidden"), C_UPDATE, :dtriangle),
    ]
    series = filter(s -> any(r -> r.procs == 1, s[2]), series)
    procs = [1, 2, 4, 8, 16]
    blocks = Dict(
        n => (r = first(filter(r -> r.procs == n, b18)); "$n\n$(r.nx_l)\n× $(r.ny_l)")
        for n in procs
    )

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
        xticks = (procs, [blocks[n] for n in procs]),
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

    sp16, eff16, cols = Float64[], Float64[], []
    for (label, rows, color, marker) in series
        p = sort(unique(r.procs for r in rows))
        t = [median_([r.t_it for r in rows if r.procs == n]) for n in p]
        sp = t[1] ./ t
        eff = sp ./ p
        println("$label (global grid 16384x16384, relative to its own 1-GPU time)")
        @printf(
            "%6s %10s %9s %9s %18s\n",
            "procs",
            "t_it [ms]",
            "speedup",
            "eff",
            "T_eff [GB/s]/GPU"
        )
        for (i, n) in enumerate(p)
            r = first(filter(r -> r.procs == n, rows))
            @printf(
                "%6d %10.4f %9.2f %9.3f %18.1f\n",
                n,
                1e3 * t[i],
                sp[i],
                eff[i],
                a_eff(r.nx_l, r.ny_l) / t[i]
            )
        end
        slide_series!(ax1, p, sp; label, color, marker)
        slide_series!(ax2, p, eff; color, marker)
        if p[end] == 16
            push!(sp16, sp[end])
            push!(eff16, eff[end])
            push!(cols, color)
        end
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

# ---------------------------------------------------------------- figure 5

# Threads backend on the Apple M1 Pro: broadcasting baseline and the kernels on 1, 4, 8 threads
function fig_cpu()
    b0 = read_benchmark(joinpath(BENCHDIR, "b0_cpu_baseline_apple_m1_pro.txt"))
    b1 = read_benchmark(joinpath(BENCHDIR, "b1_threads_apple_m1_pro.txt"))
    pick(l) = rows_by_grid(only(filter(r -> r.label == l, b1)))
    series = [
        ("broadcasting, 1 core", rows_by_grid(b0[1]), C_CPU[1], :rect, :dash),
        ("kernels, 1 thread", pick("1 thread"), C_WAIT, :circle, :solid),
        ("kernels, 4 threads", pick("4 threads"), C_NOWAIT, :utriangle, :solid),
        ("kernels, 8 threads", pick("8 threads"), C_FUSED, :diamond, :solid),
    ]
    grids = half_grids((s[2] for s in series)...)
    xs = [nx * ny for (nx, ny) in grids]

    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    ticks = (xs, [tick_label(g...) for g in grids])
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
    for (label, rows, color, marker, style) in series
        g = [k for k in grids if haskey(rows, k)]
        x = [k[1] * k[2] for k in g]
        slide_series!(axes[1], x, [rows[k].t_it for k in g]; label, color, marker, style)
        slide_series!(axes[2], x, [rows[k].T_eff for k in g]; color, marker, style)
    end
    ylims!(axes[2], 0, nothing)
    axes[1].yticks = ([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    axislegend(axes[1]; position = :lt)

    # gain of the kernels on 8 threads over the baseline on the largest grid
    g = grids[end]
    lo, hi = series[4][2][g].t_it, series[1][2][g].t_it
    ratio_mark!(axes[1], g[1] * g[2], lo, hi; logy = true, side = :right, digits = 1)
    println("slides_cpu: t_it [ms] and T_eff [GB/s] at $(grid_label(g...))")
    for (label, rows, _, _, _) in series
        @printf("  %-22s %8.4f %8.1f\n", label, rows[g].t_it, rows[g].T_eff)
    end
    slide_save(joinpath(RESULTS, "slides_cpu.png"), fig)
end

# ---------------------------------------------------------------- figure 6

# weak scaling with the larger block, 8192 x 8192 per GPU
function fig_weak_8192()
    b10 = read_stages(joinpath(BENCHDIR, "b10_stages_8192_daint_gh200.txt"))
    b16 = read_stages(joinpath(BENCHDIR, "b16_stages_8192_steps8_9_daint_gh200.txt"))
    procs = [1, 4, 16]
    series = [
        (
            "wait for every kernel, exchange exposed",
            stage_medians(b10, "sync-exposed", procs),
            C_WAIT,
            :circle,
        ),
        (
            "no waits, exchange hidden",
            stage_medians(b16, "async-hidden", procs),
            C_NOWAIT,
            :rect,
        ),
        (
            "event waits + direct exchange",
            stage_medians(b16, "direct-hidden", procs),
            C_DIRECT,
            :utriangle,
        ),
    ]
    series = filter(s -> haskey(s[2], 1) && length(s[2]) > 1, series)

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
    println("slides_weak_8192: median over the jobs of t_it [ms] and efficiency")
    last_eff, last_t = Float64[], Float64[]
    for (label, med, color, marker) in series
        p = sort(collect(keys(med)))
        t = [med[k] for k in p]
        eff = t[1] ./ t
        for i in eachindex(p)
            @printf("%-40s %5d %10.4f %8.3f\n", label, p[i], t[i], eff[i])
        end
        slide_series!(axes[1], p, eff; label, color, marker)
        slide_series!(axes[2], p, t; color, marker)
        push!(last_eff, eff[end])
        push!(last_t, t[end])
    end
    cols = [s[3] for s in series]
    end_labels!(
        axes[1],
        16,
        last_eff,
        [@sprintf("%.2f", e) for e in last_eff],
        cols;
        sep = 0.045,
    )
    end_labels!(axes[2], 16, last_t, [@sprintf("%.2f", t) for t in last_t], cols; sep = 0.3)
    hlines!(axes[1], 1.0; color = :gray, linestyle = :dash, linewidth = 2)
    ylims!(axes[2], 0, 1.15 * maximum(last_t))
    Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, nbanks = 2)
    slide_save(joinpath(RESULTS, "slides_weak_8192.png"), fig)
end

# ---------------------------------------------------------------- figure 7

# first weak scaling with ImplicitGlobalGrid, before any optimisation (step 4)
function fig_weak_first()
    # the code path of step 4 (waits, exchange exposed), from the long differences of b30
    b30 = read_stages(joinpath(BENCHDIR, "b30_stages_4096_long_daint_gh200.txt"))
    p = [1, 4, 8, 16]
    med = stage_medians(b30, "sync-exposed", p)
    t = [med[n] for n in p]
    eff = t[1] ./ t

    fig = Figure(size = (1100, 500), figure_padding = (10, 45, 10, 10))
    axes = [
        Axis(
            fig[1, i];
            xscale = log2,
            xticks = p,
            xlabel = "GPUs",
            ylabel,
            limits = ((0.8, 16 * 2.3), ylim),
        ) for (i, (ylabel, ylim)) in enumerate([
            ("weak-scaling efficiency t(1) / t(N)", (0.5, 1.05)),
            ("time per pressure iteration [ms]", (0, 1.15 * maximum(t))),
        ])
    ]
    slide_series!(axes[1], p, eff; color = C_WAIT)
    slide_series!(axes[2], p, t; color = C_WAIT)
    end_labels!(
        axes[1],
        p[end],
        [eff[end]],
        [@sprintf("%.2f", eff[end])],
        [C_WAIT];
        sep = 0,
    )
    end_labels!(axes[2], p[end], [t[end]], [@sprintf("%.2f", t[end])], [C_WAIT]; sep = 0)
    hlines!(axes[1], 1.0; color = :gray, linestyle = :dash, linewidth = 2)
    println("slides_weak_first: t_it [ms] and efficiency (b30, sync-exposed)")
    for i in eachindex(p)
        @printf("%5d %10.4f %8.3f\n", p[i], t[i], eff[i])
    end
    slide_save(joinpath(RESULTS, "slides_weak_first.png"), fig)
end

# ---------------------------------------------------------------- main

function slides_main()
    set_theme!(SLIDE_THEME)
    which = isempty(ARGS) ? ["1", "2", "3", "4", "5", "6", "7"] : ARGS
    "1" in which && fig_cpu_gpu()
    "2" in which && fig_one_gpu()
    "3" in which && fig_weak()
    "4" in which && fig_strong()
    "5" in which && fig_cpu()
    "6" in which && fig_weak_8192()
    "7" in which && fig_weak_first()
end

slides_main()
