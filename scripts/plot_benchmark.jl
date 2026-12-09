# Figures and tables of the benchmarks of the 2D and the 3D solver, from the raw data of
# scripts/benchmark_daint.sh:
#
#     julia --project=. scripts/plot_benchmark.jl [--data=DIR] [--results=DIR] [--summary=FILE]
#
# reads the experiments in DIR (default docs/benchmarks), as <experiment>.txt (the merged
# file of all jobs) or <experiment>.<jobid>.txt (the raw file of one job, as in
# <rundir>/data), and writes to --results (default results/)
#
#     perf_single_device.png     t_it and T_eff against the grid size, CPU (all its cores)
#                                and GPU, with the memory-copy throughput (cpu-/gpu-sweep,
#                                cpu-/gpu-memcopy)
#     perf_cpu_threads.png       the grid sweep of one Grace CPU at each thread count:
#                                T_eff against the grid size, speedup and T_eff against
#                                the threads (cpu-sweep, cpu-memcopy)
#     perf_<experiment>.png      t_it and efficiency against the number of processes, one
#                                series per variant (gpu-weak, gpu-weak-large, gpu-strong,
#                                gpu-strong-small)
#
# the same of the 3D solver with names ending in _3d (perf_single_device_3d.png, ...) from
# the experiments cpu-sweep-3d, gpu-sweep-3d, gpu-weak-3d and gpu-strong-3d, with the
# memory copy of the 2D experiments (it does not depend on the solver), and the tables of
# all numbers, in Markdown, to --summary (default docs/benchmarks/summary.md), those of
# the 3D solver after those of the 2D solver. Missing experiments are skipped.
#
# Every number is the median over the jobs (repeats) that measured it; the bars in the
# figures go from the fastest to the slowest job. Efficiencies use the median 1-process (or
# 1-thread) time of the same variant: weak scaling t(1) / t(N), strong scaling
# t(1) / (N t(N)), speedup t(1) / t(N). T_eff = A_eff / t_it with A_eff = (2*2 + 3) * cells
# * 8 B per device (process), in 3D (2*2 + 1 + 3) * cells * 8 B; T_peak is the memory-copy
# throughput of the largest grid. The CPU data hold several thread counts: the comparison
# with the GPU uses the largest.
using CairoMakie
using Printf

include("benchmark_common.jl")

const ROOT = joinpath(@__DIR__, "..")
const COLORS = Makie.wong_colors()
const MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :star5, :xcross, :cross]
const C_CPU = COLORS[6]
const CPU_NAME, GPU_NAME = "Grace CPU", "GH200"

const SCALING = [
    ("gpu-weak", :weak, "Weak scaling on GH200"),
    ("gpu-weak-large", :weak, "Weak scaling on GH200, large blocks"),
    ("gpu-strong", :strong, "Strong scaling on GH200"),
    ("gpu-strong-small", :strong, "Strong scaling on GH200, small grid"),
]
const SCALING_3D = [
    ("gpu-weak-3d", :weak, "3D solver: weak scaling on GH200"),
    ("gpu-strong-3d", :strong, "3D solver: strong scaling on GH200"),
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
# block per process and process layout of a row: two entries in 2D, three in 3D
block(r) = haskey(r, :nz_l) ? (r.nx_l, r.ny_l, r.nz_l) : (r.nx_l, r.ny_l)
layout(r) = haskey(r, :dimz) ? (r.dimx, r.dimy, r.dimz) : (r.dimx, r.dimy)
cells(r) = prod(block(r))
spread(s) = (s.hi - s.lo) / s.med

# the rows of the largest thread count (all rows on the GPU)
function at_max_threads(rows)
    rows === nothing && return nothing
    n = maximum(r -> r.threads, rows)
    return filter(r -> r.threads == n, rows)
end

# memory-copy throughput (GB/s) of the largest grid, median over the jobs; with the largest
# thread count
function t_peak(memcopy)
    memcopy === nothing && return nothing
    memcopy = at_max_threads(memcopy)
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

# the grids of `rows`, by cells
grids(rows) = sort(unique(block(r) for r in rows); by = g -> (prod(g), g[1]))

# A_eff in GB of a block with `n` cells, of the solver of `rows` (2D or 3D)
a_eff_cells(rows, n) = length(block(rows[1])) == 2 ? a_eff(n, 1) : a_eff(n, 1, 1)

grid_label(g) = join(g, " × ")

# `prefix` goes before the titles: "" for the 2D solver, "3D solver, " for the 3D solver
function plot_single_device(file, sweeps, memcopies; prefix = "")
    fig = Figure(size = (1150, 500))
    title = "$(prefix)one device: pressure iteration against the grid size"
    title_label!(fig, uppercasefirst(title), 2)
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
                [a_eff_cells(rows, s.key) / s.med for s in st];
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

# ---------------------------------------------------------------- threads of one CPU

# a few grids spread over the sweep (by cells), the largest included
function spread_grids(rows, n = 4)
    gs = grids(rows)
    idx = unique(round.(Int, range(1, length(gs); length = min(n, length(gs)))))
    return gs[idx]
end

function plot_cpu_threads(file, sweep, memcopy; prefix = "")
    rows = filter(r -> r.variant == "default", sweep)
    threads = sort(unique(r.threads for r in rows))
    tcolor(n) = cgrad(:viridis)[(findfirst(==(n), threads)-1)/max(1, length(threads)-1)]
    fig = Figure(size = (1450, 520))
    title_label!(
        fig,
        uppercasefirst(
            "$(prefix)one Grace CPU: grid sweep at each thread count, $(njobs(rows)) job(s)",
        ),
        3,
    )
    xticks = (threads, string.(threads))
    ax_g = Axis(
        fig[1, 1];
        xscale = log10,
        yscale = log10,
        xlabel = "cells",
        ylabel = "T_eff [GB/s]",
        title = "effective memory throughput",
    )
    ax_s = Axis(
        fig[1, 2];
        xscale = log2,
        yscale = log2,
        xticks,
        yticks = xticks,
        xlabel = "threads",
        ylabel = "t_it(1) / t_it(N)",
        title = "speedup",
    )
    ax_T = Axis(
        fig[1, 3];
        xscale = log2,
        xticks,
        xlabel = "threads",
        ylabel = "T [GB/s]",
        title = "largest grid: T_eff and memory copy",
    )
    for n in threads
        st = summarise(filter(r -> r.threads == n, rows), cells)
        series!(
            ax_g,
            [s.key for s in st],
            [a_eff_cells(rows, s.key) / s.med for s in st];
            label = "$n",
            color = tcolor(n),
        )
    end
    Legend(fig[2, 1], ax_g, "threads"; orientation = :horizontal, framevisible = false)
    for (k, g) in enumerate(spread_grids(rows))
        st = summarise(filter(r -> block(r) == g, rows), r -> r.threads)
        any(s -> s.key == 1, st) || continue
        ref = only(s.med for s in st if s.key == 1)
        series!(
            ax_s,
            [s.key for s in st],
            [ref / s.med for s in st];
            label = grid_label(g),
            color = COLORS[k],
            marker = MARKERS[k],
        )
    end
    lines!(ax_s, threads, threads; color = :gray, linestyle = :dash, label = "ideal")
    Legend(fig[2, 2], ax_s; orientation = :horizontal, framevisible = false)
    big = last(spread_grids(rows))
    st = summarise(filter(r -> block(r) == big, rows), r -> r.threads)
    series!(
        ax_T,
        [s.key for s in st],
        [a_eff(big...) / s.med for s in st];
        label = "T_eff, $(grid_label(big))",
        color = C_CPU,
    )
    if memcopy !== nothing
        mbig = maximum(r -> r.nx * r.ny, memcopy)
        mrows = filter(r -> r.nx * r.ny == mbig, memcopy)
        st = summarise(mrows, r -> r.threads, :t_copy)
        series!(
            ax_T,
            [s.key for s in st],
            [2 * mbig * 8 / s.med / 1e9 for s in st];
            label = "memory copy, $(mrows[1].nx) × $(mrows[1].ny)",
            color = :gray30,
            linestyle = :dot,
        )
    end
    ylims!(ax_T, 0, nothing)
    Legend(fig[2, 3], ax_T; orientation = :horizontal, framevisible = false)
    save_figure(file, fig)
end

# ---------------------------------------------------------------- processes

layout_tick(rows, n) =
    (r = rows[findfirst(r -> r.procs == n, rows)]; "$n\n($(grid_label(layout(r))))")

function scaling_subtitle(rows, kind)
    r = rows[1]
    kind == :weak && return "block $(grid_label(block(r))) per process"
    return "global grid $(grid_label(layout(r) .* block(r)))"
end

# efficiency of the summaries `st` (by procs) against their 1-process median
efficiency(st, kind) = (
    ref = only(s.med for s in st if s.key == 1);
    [kind == :weak ? ref / s.med : ref / (s.key * s.med) for s in st]
)

function plot_scaling(file, rows, kind, title)
    xs = sort(unique(r.procs for r in rows))
    device = "GPUs"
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
    out = map(grids(rows)) do g
        cellsv = Any[grid_label(g)]
        for v in vs
            rr = filter(r -> r.variant == v && block(r) == g, rows)
            if isempty(rr)
                push!(cellsv, "", "")
            else
                t = median_(r.t_it for r in rr)
                push!(cellsv, fmt_ms(t), @sprintf("%.0f", a_eff(g...) / t))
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

function summary_threads(io, sweep, memcopy)
    sweep === nothing && return
    rows = filter(r -> r.variant == "default", sweep)
    threads = sort(unique(r.threads for r in rows))
    println(
        io,
        "### One Grace CPU: grid sweep at each thread count ($(njobs(rows)) job(s))\n",
    )
    println(io, "`T_eff` in GB/s of the default solver, medians over the jobs.\n")
    out = map(grids(rows)) do g
        Any[
            grid_label(g)
            map(threads) do n
                rr = filter(r -> r.threads == n && block(r) == g, rows)
                isempty(rr) ? "" :
                @sprintf("%.1f", a_eff(g...) / median_(r.t_it for r in rr))
            end
        ]
    end
    if memcopy !== nothing
        mbig = maximum(r -> r.nx * r.ny, memcopy)
        mrows = filter(r -> r.nx * r.ny == mbig, memcopy)
        push!(
            out,
            Any[
                "memory copy, $(mrows[1].nx) × $(mrows[1].ny)"
                map(threads) do n
                    rr = filter(r -> r.threads == n, mrows)
                    isempty(rr) ? "" :
                    @sprintf("%.1f", 2 * mbig * 8 / median_(r.t_copy for r in rr) / 1e9)
                end
            ],
        )
    end
    table(io, vcat(["grid \\ threads"], string.(threads)), out)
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
        row = Any[n, grid_label(layout(r)), grid_label(block(r))]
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
    names = ["cpu-memcopy", "cpu-sweep", "gpu-memcopy", "gpu-sweep", first.(SCALING)...]
    names_3d = ["cpu-sweep-3d", "gpu-sweep-3d", first.(SCALING_3D)...]
    data = Dict(n => load(dir, n) for n in [names; names_3d])
    all(isnothing, values(data)) && error("no benchmark data in $dir")
    for n in [names; names_3d]
        d = data[n]
        println(
            rpad(n, 18),
            d === nothing ? "no data" : "$(length(d)) measurements, $(njobs(d)) job(s)",
        )
    end

    # 2D figures, then those of the 3D solver, with the memory copy of the 2D experiments
    memcopies =
        [(CPU_NAME, at_max_threads(data["cpu-memcopy"])), (GPU_NAME, data["gpu-memcopy"])]
    for (suffix, prefix, scaling) in (("", "", SCALING), ("-3d", "3D solver, ", SCALING_3D))
        png(name) = joinpath(results, "perf_$name$(replace(suffix, '-' => '_')).png")
        cpu, gpu = data["cpu-sweep$suffix"], data["gpu-sweep$suffix"]
        # the CPU with all its cores (the largest thread count)
        sweeps = [(CPU_NAME, at_max_threads(cpu)), (GPU_NAME, gpu)]
        any(!isnothing ∘ last, sweeps) &&
            plot_single_device(png("single_device"), sweeps, memcopies; prefix)
        cpu === nothing ||
            plot_cpu_threads(png("cpu_threads"), cpu, data["cpu-memcopy"]; prefix)
        for (exp, kind, title) in scaling
            data[exp] === nothing ||
                plot_scaling(joinpath(results, "perf_$exp.png"), data[exp], kind, title)
        end
    end

    open(summary, "w") do io
        println(io, "# Benchmark tables\n")
        println(
            io,
            "Written by `scripts/plot_benchmark.jl` from the raw data in this directory.\n",
        )
        println(io, "## One device\n")
        summary_sweep(
            io,
            CPU_NAME,
            at_max_threads(data["cpu-sweep"]),
            at_max_threads(data["cpu-memcopy"]),
        )
        summary_sweep(io, GPU_NAME, data["gpu-sweep"], data["gpu-memcopy"])
        println(io, "## Threads of one CPU\n")
        summary_threads(io, data["cpu-sweep"], data["cpu-memcopy"])
        println(io, "## GPU scaling\n")
        for (exp, kind, title) in SCALING
            summary_scaling(io, title, data[exp], kind)
        end
        all(n -> data[n] === nothing, names_3d) && return
        # the 3D solver; the memory copy is in the tables of the 2D solver
        println(io, "## 3D solver: one device\n")
        summary_sweep(io, CPU_NAME, at_max_threads(data["cpu-sweep-3d"]), nothing)
        summary_sweep(io, GPU_NAME, data["gpu-sweep-3d"], nothing)
        println(io, "## 3D solver: threads of one CPU\n")
        summary_threads(io, data["cpu-sweep-3d"], nothing)
        println(io, "## 3D solver: GPU scaling\n")
        for (exp, kind, title) in SCALING_3D
            summary_scaling(io, title, data[exp], kind)
        end
    end
    println("wrote ", summary)
end

main(ARGS)
