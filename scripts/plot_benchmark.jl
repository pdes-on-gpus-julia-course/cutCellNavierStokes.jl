# Figures and tables of the 2D benchmarks, from the raw data of scripts/benchmark_daint.sh:
#
#     julia --project=. scripts/plot_benchmark.jl [--data=DIR] [--results=DIR] [--summary=FILE]
#
# reads the experiments in DIR (default docs/benchmarks), as <experiment>.txt (the merged
# file of all jobs) or <experiment>.<jobid>.txt (the raw file of one job, as in
# <rundir>/data), and writes to --results (default results/)
#
#     perf_single_device.png     t_it and T_eff against the grid size, CPU and GPU, with
#                                the memory-copy throughput (cpu-/gpu-sweep, -memcopy)
#     perf_cpu_threads.png       strong and weak scaling over the threads of one Grace CPU
#                                (cpu-threads-strong, cpu-threads-weak, cpu-memcopy)
#     perf_<experiment>.png      t_it and efficiency against the number of processes, one
#                                series per variant (cpu-weak, cpu-strong, gpu-weak,
#                                gpu-weak-large, gpu-strong, gpu-strong-small)
#     perf_cpu_vs_gpu.png        Grace CPUs against GH200, default variant
#
# and the tables of all numbers, in Markdown, to --summary (default
# docs/benchmarks/summary.md). Missing experiments are skipped.
#
# Every number is the median over the jobs (repeats) that measured it; the bars in the
# figures go from the fastest to the slowest job. Efficiencies use the median 1-process (or
# 1-thread) time of the same variant: weak scaling t(1) / t(N), strong scaling
# t(1) / (N t(N)), speedup t(1) / t(N). T_eff = A_eff / t_it with A_eff = (2*2 + 3) * cells
# * 8 B per device (process); T_peak is the memory-copy throughput of the largest grid.
using CairoMakie
using Printf

include("benchmark_common.jl")

const ROOT = joinpath(@__DIR__, "..")
const COLORS = Makie.wong_colors()
const MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :star5, :xcross, :cross]
const C_CPU, C_GPU = COLORS[6], COLORS[1]
const CPU_NAME, GPU_NAME = "Grace CPU", "GH200"

const SCALING = [
    ("cpu-weak", :weak, "Weak scaling on Grace CPUs, one MPI process per CPU"),
    ("cpu-strong", :strong, "Strong scaling on Grace CPUs, one MPI process per CPU"),
    ("gpu-weak", :weak, "Weak scaling on GH200"),
    ("gpu-weak-large", :weak, "Weak scaling on GH200, large blocks"),
    ("gpu-strong", :strong, "Strong scaling on GH200"),
    ("gpu-strong-small", :strong, "Strong scaling on GH200, small grid"),
]

# one colour per variant; `none` in gray (the palette has 7 colours for 8 variants)
function variant_color(v)
    v == "none" && return colorant"gray45"
    i = something(findfirst(==(v), VARIANT_ORDER), 1)
    return COLORS[mod1(i, length(COLORS))]
end
variant_marker(v) = MARKERS[something(findfirst(==(v), VARIANT_ORDER), 1)]
by_variant_order(vs) =
    sort(unique(vs); by = v -> something(findfirst(==(v), VARIANT_ORDER), 99))

# ---------------------------------------------------------------- data

# raw files of `exp` in `dir`: the merged file, or else the files of the single jobs
function experiment_files(dir, exp)
    isdir(dir) || return String[]
    merged = joinpath(dir, "$exp.txt")
    isfile(merged) && return [merged]
    re = Regex("^" * replace(exp, "-" => "\\-") * "\\.[^.]+\\.txt\$")
    return [joinpath(dir, f) for f in sort(readdir(dir)) if occursin(re, f)]
end

load(dir, exp) = (f = experiment_files(dir, exp); isempty(f) ? nothing : read_records(f...))

function median_(x)
    y = sort(collect(x))
    n = length(y)
    return isodd(n) ? y[(n+1)÷2] : (y[n÷2] + y[n÷2+1]) / 2
end

# median, minimum and maximum of field `f` over rows, grouped by `key(row)`; sorted by key
function summarise(rows, key, f = :t_it)
    groups = Dict{Any,Vector{Float64}}()
    for r in rows
        push!(get!(groups, key(r), Float64[]), getfield(r, f))
    end
    return sort(
        [
            (; key = k, med = median_(v), lo = minimum(v), hi = maximum(v), n = length(v))
            for (k, v) in groups
        ];
        by = s -> s.key,
    )
end

njobs(rows) = length(unique(r.job for r in rows))
cells(r) = r.nx_l * r.ny_l
teff(r) = a_eff(r.nx_l, r.ny_l) / r.t_it
spread(s) = (s.hi - s.lo) / s.med

# memory-copy throughput (GB/s) of the largest grid, median over the jobs
function t_peak(memcopy)
    memcopy === nothing && return nothing
    big = maximum(r -> r.nx * r.ny, memcopy)
    rows = filter(r -> r.nx * r.ny == big, memcopy)
    return median_(2 * r.nx * r.ny * 8 / r.t_copy / 1e9 for r in rows)
end

# ---------------------------------------------------------------- figure helpers

function series!(ax, x, y; label, color, marker = :circle, linestyle = :solid)
    scatterlines!(ax, x, y; label, color, marker, markersize = 11, linewidth = 2, linestyle)
end

function save_figure(file, fig)
    save(file, fig; px_per_unit = 2)
    println("wrote ", file)
end

function title_label!(fig, text, ncols)
    Label(fig[0, 1:ncols], text; fontsize = 18, font = :bold)
end

# ---------------------------------------------------------------- single device

function plot_single_device(file, sweeps, memcopies)
    fig = Figure(size = (1150, 500))
    title_label!(fig, "One device: pressure iteration against the grid size", 2)
    ax_t = Axis(
        fig[1, 1];
        xscale = log10,
        yscale = log10,
        xlabel = "cells",
        ylabel = "t_it [ms]",
        title = "time per pressure iteration",
    )
    ax_T = Axis(
        fig[1, 2];
        xscale = log10,
        yscale = log10,
        xlabel = "cells",
        ylabel = "T_eff [GB/s]",
        title = "effective memory throughput",
    )
    for (device, rows) in sweeps
        rows === nothing && continue
        linestyle = device == CPU_NAME ? :dash : :solid
        threads = only(unique(r.threads for r in rows))
        name = device == CPU_NAME ? "$device ($threads threads)" : device
        for v in by_variant_order(r.variant for r in rows)
            vr = filter(r -> r.variant == v, rows)
            st = summarise(vr, cells)
            x = [s.key for s in st]
            label = "$name, $(VARIANT_LABELS[v])"
            color, marker = variant_color(v), variant_marker(v)
            rangebars!(ax_t, x, 1e3 .* [s.lo for s in st], 1e3 .* [s.hi for s in st]; color)
            series!(ax_t, x, 1e3 .* [s.med for s in st]; label, color, marker, linestyle)
            series!(
                ax_T,
                x,
                [a_eff_cells(s.key) / s.med for s in st];
                label,
                color,
                marker,
                linestyle,
            )
        end
    end
    for (device, mc) in memcopies
        mc === nothing && continue
        st = summarise(mc, r -> r.nx * r.ny, :t_copy)
        lines!(
            ax_T,
            [s.key for s in st],
            [2 * s.key * 8 / s.med / 1e9 for s in st];
            color = device == CPU_NAME ? :gray60 : :gray30,
            linestyle = :dot,
            linewidth = 2.5,
            label = "$device, memory copy",
        )
    end
    Legend(fig[2, 1:2], ax_T; orientation = :horizontal, nbanks = 3, framevisible = false)
    save_figure(file, fig)
end

a_eff_cells(n) = (2 * 2 + 3) * n * sizeof(Float64) / 1e9

# ---------------------------------------------------------------- threads of one CPU

function plot_cpu_threads(file, strong, weak, peak)
    fig = Figure(size = (1400, 470))
    title_label!(fig, "One Grace CPU: scaling over its threads", 3)
    xs = sort(unique(r.threads for r in vcat(something(strong, []), something(weak, []))))
    xticks = (xs, string.(xs))
    ax_s = Axis(
        fig[1, 1];
        xscale = log2,
        yscale = log2,
        xticks,
        yticks = xticks,
        xlabel = "threads",
        ylabel = "t_it(1) / t_it(N)",
        title = "strong scaling: speedup",
    )
    ax_w = Axis(
        fig[1, 2];
        xscale = log2,
        xticks,
        xlabel = "threads",
        ylabel = "t_it(1) / t_it(N)",
        title = "weak scaling: efficiency",
    )
    ax_T = Axis(
        fig[1, 3];
        xscale = log2,
        xticks,
        xlabel = "threads",
        ylabel = "T_eff [GB/s]",
        title = "effective memory throughput",
    )
    for (rows, ax, kind, color) in
        ((strong, ax_s, :strong, C_CPU), (weak, ax_w, :weak, COLORS[2]))
        rows === nothing && continue
        st = summarise(rows, r -> r.threads)
        ref = only(s.med for s in st if s.key == 1)
        x = [s.key for s in st]
        grid =
            kind == :strong ? "$(rows[1].nx_l) × $(rows[1].ny_l)" :
            "$(rows[1].nx_l) × $(rows[1].ny_l ÷ rows[1].threads) per thread"
        label = "$kind, $grid"
        series!(ax, x, [ref / s.med for s in st]; label, color)
        n = Dict(r.threads => cells(r) for r in rows)
        series!(ax_T, x, [a_eff_cells(n[s.key]) / s.med for s in st]; label, color)
    end
    lines!(ax_s, xs, xs; color = :gray, linestyle = :dash, label = "ideal")
    hlines!(ax_w, 1.0; color = :gray, linestyle = :dash)
    ylims!(ax_w, 0, 1.1)
    peak === nothing || hlines!(
        ax_T,
        peak;
        color = :gray30,
        linestyle = :dot,
        label = "memory copy, all cores",
    )
    Legend(fig[2, 1:3], ax_T; orientation = :horizontal, framevisible = false)
    save_figure(file, fig)
end

# ---------------------------------------------------------------- processes

layout_tick(rows, n) =
    (r = rows[findfirst(r -> r.procs == n, rows)]; "$n\n($(r.dimx) × $(r.dimy))")

function scaling_subtitle(rows, kind)
    r = rows[1]
    kind == :weak && return "block $(r.nx_l) × $(r.ny_l) per process"
    return "global grid $(r.dimx * r.nx_l) × $(r.dimy * r.ny_l)"
end

# efficiency of the summaries `st` (by procs) against their 1-process median
efficiency(st, kind) = (
    ref = only(s.med for s in st if s.key == 1);
    [kind == :weak ? ref / s.med : ref / (s.key * s.med) for s in st]
)

function plot_scaling(file, rows, kind, title)
    xs = sort(unique(r.procs for r in rows))
    device = rows[1].threads > 1 ? "Grace CPUs (processes)" : "GPUs"
    fig = Figure(size = (1150, 520))
    title_label!(fig, "$title, $(scaling_subtitle(rows, kind)), $(njobs(rows)) job(s)", 2)
    xticks = (xs, [layout_tick(rows, n) for n in xs])
    lim = ((xs[1] / 1.4, xs[end] * 1.4), nothing)
    ax_t = Axis(
        fig[1, 1];
        xscale = log2,
        yscale = kind == :strong ? log10 : identity,
        xticks,
        limits = lim,
        xlabel = device,
        ylabel = "t_it [ms]",
        title = "time per pressure iteration",
    )
    ax_e = Axis(
        fig[1, 2];
        xscale = log2,
        xticks,
        limits = lim,
        xlabel = device,
        ylabel = kind == :weak ? "t_it(1) / t_it(N)" : "t_it(1) / (N t_it(N))",
        title = "$kind-scaling efficiency",
    )
    for v in by_variant_order(r.variant for r in rows)
        st = summarise(filter(r -> r.variant == v, rows), r -> r.procs)
        any(s -> s.key == 1, st) || continue
        x = [s.key for s in st]
        color, marker, label = variant_color(v), variant_marker(v), VARIANT_LABELS[v]
        rangebars!(
            ax_t,
            x,
            1e3 .* [s.lo for s in st],
            1e3 .* [s.hi for s in st];
            color,
            whiskerwidth = 8,
        )
        series!(ax_t, x, 1e3 .* [s.med for s in st]; label, color, marker)
        series!(ax_e, x, efficiency(st, kind); label, color, marker)
        if kind == :strong && v == "default"
            ref = 1e3 * only(s.med for s in st if s.key == 1)
            lines!(ax_t, xs, ref ./ xs; color = :gray, linestyle = :dash, label = "ideal")
        end
    end
    kind == :weak && ylims!(ax_t, 0, nothing)
    hlines!(ax_e, 1.0; color = :gray, linestyle = :dash)
    ylims!(ax_e, 0, 1.15)
    Legend(fig[2, 1:2], ax_t; orientation = :horizontal, nbanks = 3, framevisible = false)
    save_figure(file, fig)
end

function plot_cpu_vs_gpu(file, data)
    pairs_ = [
        (:weak, data["cpu-weak"], data["gpu-weak"]),
        (:strong, data["cpu-strong"], data["gpu-strong"]),
    ]
    fig = Figure(size = (1150, 480))
    title_label!(
        fig,
        "Grace CPUs against GH200 GPUs, one MPI process per device, default solver",
        2,
    )
    for (i, (kind, cpu, gpu)) in enumerate(pairs_)
        ax = Axis(
            fig[1, i];
            xscale = log2,
            yscale = log10,
            xlabel = "devices",
            ylabel = "t_it [ms]",
            title = "$kind scaling",
        )
        nseries = 0
        for (rows, name, color) in ((cpu, CPU_NAME, C_CPU), (gpu, GPU_NAME, C_GPU))
            rows === nothing && continue
            st = summarise(filter(r -> r.variant == "default", rows), r -> r.procs)
            isempty(st) && continue
            nseries += 1
            series!(
                ax,
                [s.key for s in st],
                1e3 .* [s.med for s in st];
                label = "$name, $(scaling_subtitle(rows, kind))",
                color,
            )
        end
        if nseries == 0
            text!(
                ax,
                0.5,
                0.5;
                text = "no data",
                space = :relative,
                align = (:center, :center),
            )
        else
            axislegend(ax; position = kind == :weak ? :rc : :rt, framevisible = false)
        end
    end
    save_figure(file, fig)
end

# ---------------------------------------------------------------- tables

fmt_ms(t) =
    t >= 1e-2 ? @sprintf("%.2f", 1e3t) :
    t >= 1e-3 ? @sprintf("%.3f", 1e3t) : @sprintf("%.4f", 1e3t)

function table(io, header, rows)
    println(io, "| ", join(header, " | "), " |")
    println(io, "| ", join(fill(":---", length(header)), " | "), " |")
    foreach(r -> println(io, "| ", join(r, " | "), " |"), rows)
    println(io)
end

function summary_sweep(io, device, rows, memcopy)
    rows === nothing && return
    vs = by_variant_order(r.variant for r in rows)
    println(
        io,
        "### $device: grid sweep ($(njobs(rows)) job(s), $(only(unique(r.threads for r in rows))) thread(s))\n",
    )
    println(io, "`t_it` in ms, `T_eff` in GB/s, medians over the jobs.\n")
    grids = sort(unique((r.nx_l, r.ny_l) for r in rows); by = g -> (g[1] * g[2], g[1]))
    out = map(grids) do (nx, ny)
        cellsv = Any["$nx × $ny"]
        for v in vs
            rr = filter(r -> r.variant == v && (r.nx_l, r.ny_l) == (nx, ny), rows)
            if isempty(rr)
                push!(cellsv, "", "")
            else
                t = median_(r.t_it for r in rr)
                push!(cellsv, fmt_ms(t), @sprintf("%.0f", a_eff(nx, ny) / t))
            end
        end
        cellsv
    end
    table(io, vcat(["grid"], [["`t_it` $v", "`T_eff` $v"] for v in vs]...), out)
    if memcopy !== nothing
        st = summarise(memcopy, r -> (r.nx * r.ny, r.nx, r.ny), :t_copy)
        println(io, "Memory copy `B = A`, `T = 2 · cells · 8 B / t`:\n")
        table(
            io,
            ["grid", "copy [GB/s]"],
            [
                [
                    "$(s.key[2]) × $(s.key[3])",
                    @sprintf("%.0f", 2 * s.key[1] * 8 / s.med / 1e9),
                ] for s in st
            ],
        )
        @printf(io, "`T_peak` (largest grid): %.0f GB/s\n\n", t_peak(memcopy))
    end
end

function summary_threads(io, kind, rows)
    rows === nothing && return
    println(io, "### One Grace CPU, $kind scaling over threads ($(njobs(rows)) job(s))\n")
    st = summarise(rows, r -> r.threads)
    ref = only(s.med for s in st if s.key == 1)
    n = Dict(r.threads => (r.nx_l, r.ny_l) for r in rows)
    out = map(st) do s
        g = n[s.key]
        e = ref / s.med  # weak: efficiency, strong: speedup
        [
            s.key,
            "$(g[1]) × $(g[2])",
            fmt_ms(s.med),
            @sprintf("%.1f %%", 100spread(s)),
            @sprintf("%.2f", e),
            @sprintf("%.0f", a_eff(g...) / s.med),
        ]
    end
    table(
        io,
        [
            "threads",
            "grid",
            "`t_it` [ms]",
            "spread",
            kind == :weak ? "efficiency" : "speedup",
            "`T_eff` [GB/s]",
        ],
        out,
    )
end

function summary_scaling(io, title, rows, kind)
    rows === nothing && return
    println(io, "### $title, $(scaling_subtitle(rows, kind)) ($(njobs(rows)) job(s))\n")
    vs = by_variant_order(r.variant for r in rows)
    xs = sort(unique(r.procs for r in rows))
    sts = Dict(v => summarise(filter(r -> r.variant == v, rows), r -> r.procs) for v in vs)
    effs = Dict(v => efficiency(sts[v], kind) for v in vs)
    println(
        io,
        "`t_it` in ms (median over the jobs) and $kind-scaling efficiency in parentheses; spread = (slowest − fastest) / median, largest over the variants.\n",
    )
    out = map(xs) do n
        r = rows[findfirst(r -> r.procs == n, rows)]
        row = Any[n, "$(r.dimx) × $(r.dimy)", "$(r.nx_l) × $(r.ny_l)"]
        sp = 0.0
        for v in vs
            i = findfirst(s -> s.key == n, sts[v])
            if i === nothing
                push!(row, "")
            else
                s = sts[v][i]
                sp = max(sp, spread(s))
                push!(row, @sprintf("%s (%.2f)", fmt_ms(s.med), effs[v][i]))
            end
        end
        push!(row, @sprintf("%.1f %%", 100sp))
    end
    table(io, vcat(["procs", "layout", "block"], vs, ["spread"]), out)
    if "default" in vs && length(vs) > 1
        println(
            io,
            "Time of each variant relative to the default, `t_it(variant) / t_it(default)`:\n",
        )
        d = Dict(s.key => s.med for s in sts["default"])
        out = map(xs) do n
            rel = map(filter(!=("default"), vs)) do v
                i = findfirst(s -> s.key == n, sts[v])
                i === nothing ? "" : @sprintf("%.3f", sts[v][i].med / d[n])
            end
            Any[n; rel]
        end
        table(io, vcat(["procs"], filter(!=("default"), vs)), out)
    end
end

# ---------------------------------------------------------------- main

function main(args)
    check_options(args, (), ("data", "results", "summary"))
    dir = option(args, "data", String, joinpath(ROOT, "docs", "benchmarks"))
    results = option(args, "results", String, joinpath(ROOT, "results"))
    summary = option(args, "summary", String, joinpath(dir, "summary.md"))
    mkpath(results)
    names = [
        "cpu-memcopy",
        "cpu-sweep",
        "cpu-threads-strong",
        "cpu-threads-weak",
        "gpu-memcopy",
        "gpu-sweep",
        first.(SCALING)...,
    ]
    data = Dict(n => load(dir, n) for n in names)
    all(isnothing, values(data)) && error("no benchmark data in $dir")
    for n in names
        d = data[n]
        println(
            rpad(n, 18),
            d === nothing ? "no data" : "$(length(d)) measurements, $(njobs(d)) job(s)",
        )
    end

    sweeps = [(CPU_NAME, data["cpu-sweep"]), (GPU_NAME, data["gpu-sweep"])]
    memcopies = [(CPU_NAME, data["cpu-memcopy"]), (GPU_NAME, data["gpu-memcopy"])]
    any(!isnothing ∘ last, sweeps) &&
        plot_single_device(joinpath(results, "perf_single_device.png"), sweeps, memcopies)
    (data["cpu-threads-strong"] !== nothing || data["cpu-threads-weak"] !== nothing) &&
        plot_cpu_threads(
            joinpath(results, "perf_cpu_threads.png"),
            data["cpu-threads-strong"],
            data["cpu-threads-weak"],
            t_peak(data["cpu-memcopy"]),
        )
    for (exp, kind, title) in SCALING
        data[exp] === nothing ||
            plot_scaling(joinpath(results, "perf_$exp.png"), data[exp], kind, title)
    end
    any(e -> data[e] !== nothing, ("cpu-weak", "gpu-weak", "cpu-strong", "gpu-strong")) &&
        plot_cpu_vs_gpu(joinpath(results, "perf_cpu_vs_gpu.png"), data)

    open(summary, "w") do io
        println(io, "# Benchmark tables\n")
        println(
            io,
            "Written by `scripts/plot_benchmark.jl` from the raw data in this directory.\n",
        )
        println(io, "## One device\n")
        summary_sweep(io, CPU_NAME, data["cpu-sweep"], data["cpu-memcopy"])
        summary_sweep(io, GPU_NAME, data["gpu-sweep"], data["gpu-memcopy"])
        println(io, "## Threads of one CPU\n")
        summary_threads(io, :strong, data["cpu-threads-strong"])
        summary_threads(io, :weak, data["cpu-threads-weak"])
        println(io, "## Processes\n")
        for (exp, kind, title) in SCALING
            summary_scaling(io, title, data[exp], kind)
        end
    end
    println("wrote ", summary)
end

main(ARGS)
