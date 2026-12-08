# Plots the benchmark results shown in the documentation, from the raw output of the benchmarks:
#
#     julia --project=. scripts/plot_benchmark.jl
#     julia --project=. scripts/plot_benchmark.jl FILE... --out=PNG [--title=TEXT] [--strong]
#
# Without arguments the committed results in docs/benchmarks are plotted into results/:
# benchmark_cpu_baseline.png (b0), benchmark_threads.png (b1, with the baseline as a
# reference), benchmark_gh200.png (b28, with the baseline and the 8-thread run of b1 as
# references), weak_scaling_time.png and weak_scaling_efficiency.png (b2),
# benchmark_gh200_async.png (b7), stages_4096.png (b8), stages_8192.png (b10),
# stages_4096_steps8_9.png (b15), stages_8192_steps8_9.png (b16), stages_4096_long.png (b30) and
# strong_scaling_time.png and strong_scaling_efficiency.png (b18).
#
# With arguments the FILEs are plotted into PNG. Two kinds of files are recognised:
#
# - the output of scripts/benchmark.jl (one device), e.g. cutcell.<jobid>.o of
#   `sbatch scripts/sbatch_daint.sh benchmark`; several runs may follow each other in one
#   file. Every run becomes one series, labelled from its header (backend, thread count),
#   in one figure with t_it, T_eff and t_out against the grid size.
# - the raw times of scripts/benchmark_scaling.jl written with `--out=FILE`, e.g.
#   weak_scaling.<jobid>.txt of scripts/sbatch_daint_weak.sh: one line per run,
#   procs dimx dimy nx_l ny_l t_it t_out (seconds), `#` lines are comments. All runs must
#   have the same block, and a 1-process run is the reference of the weak-scaling
#   efficiencies t_it(1) / t_it(N) and t_out(1) / t_out(N). Two figures are written,
#   PNG with the suffixes _time and _efficiency.
# - with `--strong`, the same raw times of a strong-scaling run
#   (`scripts/benchmark_scaling.jl --global`, e.g. strong_scaling.<jobid>.txt of
#   scripts/sbatch_daint_strong.sh): all runs must have the same global grid
#   dimx * nx_l by dimy * ny_l, and a 1-process run is the reference of the speedup
#   t(1) / t(N) and the efficiency t(1) / (N t(N)). Again two figures, _time and
#   _efficiency.
#
# `--title` sets the hardware part of the titles; by default it is taken from the output of
# scripts/benchmark.jl, and left out for weak and strong scaling (the raw times do not
# name it).
using CairoMakie
using Printf

include("benchmark_common.jl")

const ROOT = joinpath(@__DIR__, "..")
const BENCHDIR = joinpath(ROOT, "docs", "benchmarks")
const RESULTS = joinpath(ROOT, "results")
const COLORS = Makie.wong_colors()
const MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :star5, :xcross]

# ---------------------------------------------------------------- shared helpers

function series!(ax, x, y; label, color, marker = :circle, linestyle = :solid)
    scatterlines!(ax, x, y; label, color, marker, markersize = 12, linewidth = 2, linestyle)
end

ideal!(ax, y) = hlines!(ax, y; color = :gray, linestyle = :dash, label = "ideal")

function save_figure(file, fig)
    mkpath(dirname(file))
    save(file, fig)
    println("wrote ", normpath(file))
end

numeric_fields(line) = (f = split(line); (f, all(s -> tryparse(Float64, s) !== nothing, f)))

# a raw-times file of the weak-scaling benchmark: every non-comment line has 7 numbers
function is_weak_scaling_file(file)
    lines = [strip(l) for l in readlines(file)]
    lines = [l for l in lines if !isempty(l) && !startswith(l, "#")]
    return !isempty(lines) && all(lines) do l
        f, isnum = numeric_fields(l)
        length(f) == 7 && isnum
    end
end

# ---------------------------------------------------------------- scripts/benchmark.jl

# label part of the kernel launch mode
function kernel_label(sync, fuse, update = false)
    !sync && fuse && update && return ", no waits, fused iteration"
    sync && !fuse && return ", wait for every kernel"
    !sync && !fuse && return ", no waits"
    !sync && fuse && return ", no waits, fused kernels"
    return ", wait for every kernel, fused kernels"
end

# runs in the output of scripts/benchmark.jl: label, hardware and rows (nx, ny, t_it [ms],
# T_eff [GB/s], t_out [ms])
function read_benchmark(file)
    runs = []
    run = nothing
    in_table = false
    for line in readlines(file)
        l = strip(line)
        if startswith(l, "CutCellNavierStokes") && occursin("baseline", l)
            run = (; label = Ref("broadcasting baseline, 1 core"), hw = Ref(""), rows = [])
            push!(runs, run)
            in_table = false
        elseif startswith(l, "CutCellNavierStokes") && occursin("benchmark", l)
            run = (; label = Ref(""), hw = Ref(""), rows = [])
            push!(runs, run)
            in_table = false
        elseif run === nothing
            continue
        elseif startswith(l, "backend:")
            run.label[] = strip(l[9:end])
            if occursin("device:", l)
                # e.g. "CUDA, device: NVIDIA GH200 120GB, 1 MPI processes"
                backend, device = strip.(split(run.label[], ", device:"; limit = 2))
                run.label[] = backend
                run.hw[] = replace(device, r",\s*\d+ MPI process(es)?$" => "")
            end
        elseif startswith(l, "Julia threads:") && startswith(run.label[], "Threads")
            m = match(r"Julia threads: (\d+) \(\+ (\d+) interactive\)", l)
            if m !== nothing
                n, k = m.captures
                run.label[] =
                    "$n thread" *
                    (n == "1" ? "" : "s") *
                    (k == "0" ? "" : " + $k interactive")
            end
        elseif (m = match(r"^sync_kernels = (true|false)", l)) !== nothing
            sync = m[1] == "true"
            fuse = match(r"fuse_kernels = (true|false)", l)
            fuse = fuse !== nothing && fuse[1] == "true"  # old files: unfused
            update = match(r"fuse_update = (true|false)", l)
            update = update !== nothing && update[1] == "true"  # old files: no
            run.label[] *= kernel_label(sync, fuse, update)
        elseif startswith(l, "Julia ") && isempty(run.hw[])
            parts = split(l, ", ")
            length(parts) >= 3 && (run.hw[] = parts[2])
        elseif startswith(l, "nx") && occursin("t_it", l)
            in_table = true
        elseif in_table
            f, isnum = numeric_fields(l)
            if length(f) == 10 && isnum
                v = parse.(Float64, f)
                push!(
                    run.rows,
                    (;
                        nx = Int(v[1]),
                        ny = Int(v[2]),
                        t_it = v[5],
                        T_eff = v[6],
                        t_out = v[7],
                    ),
                )
            else
                in_table = false
            end
        end
    end
    runs = [
        (; label = r.label[], hw = r.hw[], rows = r.rows) for r in runs if !isempty(r.rows)
    ]
    isempty(runs) && error("$file: no results of scripts/benchmark.jl found")
    return runs
end

function print_benchmark(file, runs)
    for r in runs
        println("$(r.label) ($(r.hw)) from $file")
        @printf(
            "%11s %10s %12s %11s\n",
            "nx x ny",
            "t_it [ms]",
            "T_eff [GB/s]",
            "t_out [ms]"
        )
        for x in r.rows
            @printf(
                "%11s %10.4f %12.2f %11.4f\n",
                "$(x.nx)x$(x.ny)",
                x.t_it,
                x.T_eff,
                x.t_out
            )
        end
    end
end

# t_it, T_eff and t_out against the grid size, one series per run; `reference` runs are
# drawn gray and dashed, each with its own marker
function plot_benchmark(outfile, runs; title, reference = [])
    sizes = sort(
        unique((x.nx, x.ny) for r in vcat(runs, reference) for x in r.rows);
        by = s -> s[1] * s[2],
    )
    xs = [nx * ny for (nx, ny) in sizes]
    xlabels = ["$nx\n× $ny" for (nx, ny) in sizes]
    xlim = (xs[1] / 1.6, xs[end] * 1.6)

    fig = Figure(size = (1300, 470))
    Label(fig[0, 1:3], title; fontsize = 18, font = :bold)
    axes = [
        Axis(
            fig[1, i];
            xscale = log2,
            xticks = (xs, xlabels),
            xlabel = "grid nx × ny",
            ylabel,
            yscale,
            title = t,
            limits = (xlim, nothing),
        ) for (i, (ylabel, yscale, t)) in enumerate([
            ("t_it [ms]", log10, "time per pressure iteration"),
            ("T_eff [GB/s]", identity, "effective memory throughput"),
            ("t_out [ms]", log10, "time per step, outside the iterations"),
        ])
    ]
    fields = (:t_it, :T_eff, :t_out)
    for (i, r) in enumerate(reference), (ax, f) in zip(axes, fields)
        series!(
            ax,
            [x.nx * x.ny for x in r.rows],
            [getfield(x, f) for x in r.rows];
            label = r.label,
            color = :gray,
            marker = MARKERS[mod1(i, length(MARKERS))],
            linestyle = :dash,
        )
    end
    for (i, r) in enumerate(runs), (ax, f) in zip(axes, fields)
        series!(
            ax,
            [x.nx * x.ny for x in r.rows],
            [getfield(x, f) for x in r.rows];
            label = r.label,
            color = COLORS[mod1(i, length(COLORS))],
            marker = MARKERS[mod1(i, length(MARKERS))],
        )
    end
    ylims!(axes[2], 0, nothing)
    Legend(fig[2, 1:3], axes[1]; orientation = :horizontal, framevisible = false)
    save_figure(outfile, fig)
end

# hardware named in the runs, for the default title
function benchmark_title(runs, title)
    title !== nothing && return title
    hw = unique(filter(!isempty, [r.hw for r in runs]))
    return isempty(hw) ? "Benchmark" : join(hw, ", ")
end

# ---------------------------------------------------------------- weak scaling

# raw times of scripts/benchmark_scaling.jl, weak or strong scaling
function read_scaling(file)
    runs = []
    for line in readlines(file)
        l = strip(line)
        (isempty(l) || startswith(l, "#")) && continue
        f = split(l)
        procs, dimx, dimy, nx_l, ny_l = parse.(Int, f[1:5])
        t_it, t_out = parse.(Float64, f[6:7])
        push!(runs, (; procs, dimx, dimy, nx_l, ny_l, t_it, t_out))
    end
    return runs
end

function plot_weak_scaling(outbase, runs; title)
    length(unique((r.nx_l, r.ny_l) for r in runs)) == 1 ||
        error("runs with different blocks")
    runs = sort(runs; by = r -> r.procs)
    i1 = findfirst(r -> r.procs == 1, runs)
    i1 === nothing && error("no 1-process run, the reference of the efficiencies")
    ref = runs[i1]
    nx_l, ny_l = ref.nx_l, ref.ny_l

    procs = [r.procs for r in runs]
    t_it = [1e3 * r.t_it for r in runs]
    t_out = [1e3 * r.t_out for r in runs]
    eff_it = [ref.t_it / r.t_it for r in runs]
    eff_out = [ref.t_out / r.t_out for r in runs]
    T_eff = [a_eff(nx_l, ny_l) / r.t_it for r in runs]

    println("weak scaling, block $(nx_l)x$(ny_l) per process")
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

    # x axis: number of processes (log2), labelled with the layout of the first run of each
    xs = unique(procs)
    first_run(n) = runs[findfirst(r -> r.procs == n, runs)]
    xlabels = ["$n\n($(first_run(n).dimx) × $(first_run(n).dimy))" for n in xs]
    xlim = (xs[1] / 1.4, xs[end] * 1.4)
    head =
        "Weak scaling, " *
        (title === nothing ? "" : "$title, ") *
        "block $nx_l × $ny_l per GPU"
    gpu_axis(pos; ylabel, title) = Axis(
        pos;
        xscale = log2,
        xticks = (xs, xlabels),
        xlabel = "GPUs (layout)",
        ylabel,
        title,
        limits = (xlim, nothing),
    )

    # times per pressure iteration and per time step outside the pressure iterations
    fig = Figure(size = (1000, 420))
    Label(fig[0, 1:2], head; fontsize = 18, font = :bold)
    ax1 = gpu_axis(fig[1, 1]; ylabel = "t_it [ms]", title = "per pressure iteration")
    ideal!(ax1, t_it[1])
    series!(ax1, procs, t_it; label = "measured", color = COLORS[1])
    ylims!(ax1, 0, 1.15 * maximum(t_it))
    axislegend(ax1; position = :rb)
    ax2 = gpu_axis(
        fig[1, 2];
        ylabel = "t_out [ms]",
        title = "per time step, outside the iterations",
    )
    ideal!(ax2, t_out[1])
    series!(ax2, procs, t_out; label = "measured", color = COLORS[2], marker = :rect)
    ylims!(ax2, 0, 1.15 * maximum(t_out))
    axislegend(ax2; position = :rb)
    save_figure(outbase * "_time.png", fig)

    # efficiencies and effective memory throughput per GPU
    fig = Figure(size = (1000, 420))
    Label(fig[0, 1:2], head; fontsize = 18, font = :bold)
    ax1 = gpu_axis(fig[1, 1]; ylabel = "t(1) / t(N)", title = "weak-scaling efficiency")
    ideal!(ax1, 1.0)
    series!(ax1, procs, eff_it; label = "t_it", color = COLORS[1])
    series!(ax1, procs, eff_out; label = "t_out", color = COLORS[2], marker = :rect)
    ylims!(ax1, 0, 1.1)
    axislegend(ax1; position = :lb)
    ax2 = gpu_axis(
        fig[1, 2];
        ylabel = "T_eff [GB/s] per GPU",
        title = "effective memory throughput",
    )
    ideal!(ax2, T_eff[1])
    series!(ax2, procs, T_eff; label = "measured", color = COLORS[3], marker = :diamond)
    ylims!(ax2, 0, 1.15 * maximum(T_eff))
    axislegend(ax2; position = :rb)
    save_figure(outbase * "_efficiency.png", fig)
end

# ---------------------------------------------------------------- strong scaling

function plot_strong_scaling(outbase, runs; title)
    grids = unique((r.dimx * r.nx_l, r.dimy * r.ny_l) for r in runs)
    length(grids) == 1 || error("runs with different global grids: $grids")
    nx, ny = only(grids)
    runs = sort(runs; by = r -> r.procs)
    i1 = findfirst(r -> r.procs == 1, runs)
    i1 === nothing && error("no 1-process run, the reference of the speedups")
    ref = runs[i1]

    procs = [r.procs for r in runs]
    t_it = [1e3 * r.t_it for r in runs]
    t_out = [1e3 * r.t_out for r in runs]
    sp_it = [ref.t_it / r.t_it for r in runs]
    sp_out = [ref.t_out / r.t_out for r in runs]
    eff_it = sp_it ./ procs
    eff_out = sp_out ./ procs
    T_eff = [a_eff(r.nx_l, r.ny_l) / r.t_it for r in runs]

    println("strong scaling, global grid $(nx)x$(ny)")
    @printf(
        "%6s %6s %11s %10s %15s %11s %8s %8s %8s %8s\n",
        "procs",
        "layout",
        "block",
        "t_it [ms]",
        "T_eff [GB/s]/GPU",
        "t_out [ms]",
        "sp_it",
        "eff_it",
        "sp_out",
        "eff_out"
    )
    for (i, r) in enumerate(runs)
        @printf(
            "%6d %6s %11s %10.4f %15.2f %11.4f %8.2f %8.3f %8.2f %8.3f\n",
            r.procs,
            "$(r.dimx)x$(r.dimy)",
            "$(r.nx_l)x$(r.ny_l)",
            t_it[i],
            T_eff[i],
            t_out[i],
            sp_it[i],
            eff_it[i],
            sp_out[i],
            eff_out[i]
        )
    end

    # x axis: number of processes (log2), labelled with the block of the first run of each
    xs = unique(procs)
    first_run(n) = runs[findfirst(r -> r.procs == n, runs)]
    xlabels = ["$n\n$(first_run(n).nx_l)\n× $(first_run(n).ny_l)" for n in xs]
    xlim = (xs[1] / 1.4, xs[end] * 1.4)
    head =
        "Strong scaling, " * (title === nothing ? "" : "$title, ") * "global grid $nx × $ny"
    gpu_axis(pos; ylabel, title, yscale = identity) = Axis(
        pos;
        xscale = log2,
        yscale,
        xticks = (xs, xlabels),
        xlabel = "GPUs (block per GPU)",
        ylabel,
        title,
        limits = (xlim, nothing),
    )
    ideal_line!(ax, y) =
        lines!(ax, xs, y; color = :gray, linestyle = :dash, label = "ideal")

    # times per pressure iteration and per time step outside the pressure iterations
    fig = Figure(size = (1000, 470))
    Label(fig[0, 1:2], head; fontsize = 18, font = :bold)
    ax1 = gpu_axis(
        fig[1, 1];
        ylabel = "t_it [ms]",
        title = "per pressure iteration",
        yscale = log10,
    )
    ideal_line!(ax1, t_it[i1] ./ xs)
    series!(ax1, procs, t_it; label = "measured", color = COLORS[1])
    axislegend(ax1; position = :lb)
    ax2 = gpu_axis(
        fig[1, 2];
        ylabel = "t_out [ms]",
        title = "per time step, outside the iterations",
        yscale = log10,
    )
    ideal_line!(ax2, t_out[i1] ./ xs)
    series!(ax2, procs, t_out; label = "measured", color = COLORS[2], marker = :rect)
    axislegend(ax2; position = :lb)
    save_figure(outbase * "_time.png", fig)

    # speedup, efficiency and effective memory throughput per GPU
    fig = Figure(size = (1400, 470))
    Label(fig[0, 1:3], head; fontsize = 18, font = :bold)
    ax1 = gpu_axis(fig[1, 1]; ylabel = "t(1) / t(N)", title = "speedup", yscale = log2)
    ax1.yticks = xs
    ideal_line!(ax1, Float64.(xs))
    series!(ax1, procs, sp_it; label = "t_it", color = COLORS[1])
    series!(ax1, procs, sp_out; label = "t_out", color = COLORS[2], marker = :rect)
    axislegend(ax1; position = :lt)
    ax2 =
        gpu_axis(fig[1, 2]; ylabel = "t(1) / (N t(N))", title = "strong-scaling efficiency")
    ideal!(ax2, 1.0)
    series!(ax2, procs, eff_it; label = "t_it", color = COLORS[1])
    series!(ax2, procs, eff_out; label = "t_out", color = COLORS[2], marker = :rect)
    ylims!(ax2, 0, 1.1 * max(1.0, maximum(eff_it), maximum(eff_out)))
    axislegend(ax2; position = :lb)
    ax3 = gpu_axis(
        fig[1, 3];
        ylabel = "T_eff [GB/s] per GPU",
        title = "effective memory throughput",
    )
    ideal!(ax3, T_eff[i1])
    series!(ax3, procs, T_eff; label = "measured", color = COLORS[3], marker = :diamond)
    ylims!(ax3, 0, 1.15 * maximum(T_eff))
    axislegend(ax3; position = :lb)
    save_figure(outbase * "_efficiency.png", fig)
end

# ---------------------------------------------------------------- optimisation stages

# in the order of the optimisation steps (scripts/sbatch_daint_stages.sh)
const STAGES = [
    "sync-exposed",
    "sync-hidden",
    "async-exposed",
    "async-hidden",
    "event-hidden",
    "direct-exposed",
    "direct-hidden",
    "fused-hidden",
    "update-hidden",
]
const STAGE_LABELS = Dict(
    "sync-exposed" => "wait for every kernel, exchange exposed",
    "sync-hidden" => "wait for every kernel, exchange hidden",
    "async-exposed" => "no waits, exchange exposed",
    "async-hidden" => "no waits, exchange hidden",
    "event-hidden" => "no waits, hidden, events (step 8)",
    "direct-exposed" => "direct exchange, exposed (step 9)",
    "direct-hidden" => "direct exchange, hidden (step 9)",
    "fused-hidden" => "fused kernels (step 10)",
    "update-hidden" => "fused iteration (step 12)",
)

# raw times of scripts/sbatch_daint_stages.sh collected in one file, one line per run:
# stage job procs dimx dimy nx_l ny_l t_it t_out (seconds)
function read_stages(file)
    rows = []
    for line in readlines(file)
        l = strip(line)
        (isempty(l) || startswith(l, "#")) && continue
        f = split(l)
        procs, dimx, dimy, nx_l, ny_l = parse.(Int, f[3:7])
        t_it, t_out = parse.(Float64, f[8:9])
        push!(
            rows,
            (; stage = f[1], job = f[2], procs, dimx, dimy, nx_l, ny_l, t_it, t_out),
        )
    end
    return rows
end

median_(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n+1)÷2] : (y[n÷2] + y[n÷2+1]) / 2)

# t_it and its weak-scaling efficiency per stage: median over the jobs, bars from the
# fastest to the slowest job
function plot_stages(outfile, rows; title)
    nx_l, ny_l = only(unique((r.nx_l, r.ny_l) for r in rows))
    xs = sort(unique(r.procs for r in rows))
    layout(n) =
        (r = rows[findfirst(r -> r.procs == n, rows)]; "$n\n($(r.dimx) × $(r.dimy))")
    njobs = length(unique(r.job for r in rows))
    fig = Figure(size = (1100, 470))
    Label(
        fig[0, 1:2],
        "$title, block $nx_l × $ny_l per GPU, $njobs job(s)";
        fontsize = 18,
        font = :bold,
    )
    ax = [
        Axis(
            fig[1, i];
            xscale = log2,
            xticks = (xs, layout.(xs)),
            xlabel = "GPUs (layout)",
            ylabel,
            title = t,
            limits = ((xs[1] / 1.4, xs[end] * 1.4), nothing),
        ) for (i, (ylabel, t)) in enumerate([
            ("t_it [ms]", "time per pressure iteration"),
            ("t_it(1) / t_it(N)", "weak-scaling efficiency"),
        ])
    ]
    println("stages, block $(nx_l)x$(ny_l), median (min, max) over $njobs job(s)")
    @printf("%-15s %6s %24s %8s\n", "stage", "procs", "t_it [ms]", "eff")
    for (k, stage) in enumerate(STAGES)
        sr = filter(r -> r.stage == stage, rows)
        isempty(sr) && continue
        ref = median_([r.t_it for r in sr if r.procs == 1])
        n, med, lo, hi, eff = Int[], Float64[], Float64[], Float64[], Float64[]
        for p in xs
            t = [1e3 * r.t_it for r in sr if r.procs == p]
            isempty(t) && continue
            push!(n, p)
            push!(med, median_(t))
            push!(lo, minimum(t))
            push!(hi, maximum(t))
            push!(eff, 1e3 * ref / med[end])
            @printf(
                "%-15s %6d %10.4f (%.4f, %.4f) %8.3f\n",
                stage,
                p,
                med[end],
                lo[end],
                hi[end],
                eff[end]
            )
        end
        color, marker = COLORS[mod1(k, length(COLORS))], MARKERS[mod1(k, length(MARKERS))]
        rangebars!(ax[1], n, lo, hi; color, whiskerwidth = 8)
        series!(ax[1], n, med; label = STAGE_LABELS[stage], color, marker)
        series!(ax[2], n, eff; label = STAGE_LABELS[stage], color, marker)
    end
    ylims!(ax[1], 0, nothing)
    hlines!(ax[2], 1.0; color = :gray, linestyle = :dash)
    ylims!(ax[2], 0, 1.1)
    Legend(fig[2, 1:2], ax[1]; orientation = :horizontal, nbanks = 2, framevisible = false)
    save_figure(outfile, fig)
end

# ---------------------------------------------------------------- main

function main(args)
    files, out, title, strong = String[], nothing, nothing, false
    for arg in args
        if arg == "--strong"
            strong = true
        elseif startswith(arg, "--out=")
            out = arg[7:end]
        elseif startswith(arg, "--title=")
            title = arg[9:end]
        else
            push!(files, arg)
        end
    end

    if isempty(files)
        out === nothing && title === nothing && !strong ||
            error("--out and --title need FILEs, see the header of this script")
        b0 = read_benchmark(joinpath(BENCHDIR, "b0_cpu_baseline_apple_m1_pro.txt"))
        b1 = read_benchmark(joinpath(BENCHDIR, "b1_threads_apple_m1_pro.txt"))
        print_benchmark("b0", b0)
        print_benchmark("b1", b1)
        plot_benchmark(
            joinpath(RESULTS, "benchmark_cpu_baseline.png"),
            b0;
            title = "CPU baseline, " * benchmark_title(b0, nothing),
        )
        plot_benchmark(
            joinpath(RESULTS, "benchmark_threads.png"),
            b1;
            reference = b0,
            title = "Threads backend, " * benchmark_title(b1, nothing),
        )
        # step 3 (waits for every kernel) from the long differences of b28; b3 itself had
        # differences too short for the GPU
        b3 = read_benchmark(joinpath(BENCHDIR, "b28_cuda_four_stages_daint_gh200.txt"))[1:1]
        print_benchmark("b28", b3)
        # references on the CPU: the baseline and the fastest Threads run at large grids
        m1(r) = (; r..., label = r.label * " (" * r.hw * ")")
        threads8 = only(filter(r -> r.label == "8 threads", b1))
        plot_benchmark(
            joinpath(RESULTS, "benchmark_gh200.png"),
            b3;
            reference = m1.([b0[1], threads8]),
            title = "CUDA backend, " * benchmark_title(b3, nothing),
        )
        b2 = read_scaling(joinpath(BENCHDIR, "b2_weak_scaling_daint_gh200.txt"))
        plot_weak_scaling(joinpath(RESULTS, "weak_scaling"), b2; title = "GH200 on daint")
        # optimisation stages (b7, b8, b10, b15, b16, b30)
        for (b, png) in (
            ("b8_stages_4096_daint_gh200.txt", "stages_4096.png"),
            ("b10_stages_8192_daint_gh200.txt", "stages_8192.png"),
            ("b15_stages_4096_steps8_9_daint_gh200.txt", "stages_4096_steps8_9.png"),
            ("b16_stages_8192_steps8_9_daint_gh200.txt", "stages_8192_steps8_9.png"),
            ("b30_stages_4096_long_daint_gh200.txt", "stages_4096_long.png"),
        )
            f = joinpath(BENCHDIR, b)
            isfile(f) && plot_stages(
                joinpath(RESULTS, png),
                read_stages(f);
                title = "GH200 on daint",
            )
        end
        f = joinpath(BENCHDIR, "b18_strong_scaling_daint_gh200.txt")
        isfile(f) && plot_strong_scaling(
            joinpath(RESULTS, "strong_scaling"),
            read_scaling(f);
            title = "GH200 on daint",
        )
        f = joinpath(BENCHDIR, "b7_cuda_sync_async_daint_gh200.txt")
        if isfile(f)
            b7 = read_benchmark(f)
            print_benchmark("b7", b7)
            plot_benchmark(
                joinpath(RESULTS, "benchmark_gh200_async.png"),
                b7;
                title = "CUDA backend, kernel launches, " * benchmark_title(b7, nothing),
            )
        end
        return
    end

    out === nothing && error("--out=PNG is needed with FILEs")
    weak = is_weak_scaling_file.(files)
    all(weak) ||
        !any(weak) ||
        error("cannot mix weak-scaling raw times and benchmark output")
    strong &&
        !all(weak) &&
        error("--strong needs raw times of scripts/benchmark_scaling.jl")
    if strong
        runs = reduce(vcat, read_scaling.(files))
        plot_strong_scaling(replace(out, r"\.png$" => ""), runs; title)
    elseif all(weak)
        runs = reduce(vcat, read_scaling.(files))
        plot_weak_scaling(replace(out, r"\.png$" => ""), runs; title)
    else
        runs = []
        for f in files
            r = read_benchmark(f)
            print_benchmark(f, r)
            append!(runs, r)
        end
        plot_benchmark(out, runs; title = benchmark_title(runs, title))
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
