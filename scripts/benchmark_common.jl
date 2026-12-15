# Definitions shared by the benchmark scripts: scripts/benchmark.jl (one device),
# scripts/benchmark_scaling.jl (MPI processes, one device each), both for the 2D and (with
# `--3d`) the 3D solver, scripts/benchmark_memcopy.jl, scripts/benchmark_broadcast.jl,
# scripts/profile_nsys.jl and scripts/plot_benchmark.jl.
#
# The solver times itself, as in the course "Solving PDEs in parallel on GPUs with Julia"
# (src/timing.jl): the first time step is a warm-up, from then on the device is synchronised
# before and after every pressure solve. `navier_stokes_2d` and `navier_stokes_3d` return
# the result in `perf`:
#
#     t_it  = t_pressure / niter_timed            time per pressure iteration
#     T_eff = A_eff / t_it                        effective memory throughput, per device
#     t_out = (t_loop - t_pressure) / nt_timed    time per step outside the pressure loop
#
# The benchmarks run with a fixed number of pressure iterations per step: eps_tol = 0 (the
# convergence test never fires) and nchck > niter (the only check is the one at iter = 1).
#
# The plot script includes this file without loading the package, so everything above the
# line "needs the package" below must work without it.

# Effective memory access of one pressure iteration in GB, the FIXED DEFINITION of
# `a_eff_2d` in src/timing.jl: (2*2 + 3) * nx * ny * 8 B. Written out here because the plot
# script includes this file without loading the package.
a_eff(nx, ny) = (2 * 2 + 3) * nx * ny * sizeof(Float64) / 1e9

# the same for the 3D solver, the FIXED DEFINITION of `a_eff_3d`: (2*2 + 1 + 3) * nx * ny *
# nz * 8 B (the pressure and the search direction read and written, the right-hand side and
# the three face fractions read)
a_eff(nx, ny, nz) = (2 * 2 + 1 + 3) * nx * ny * nz * sizeof(Float64) / 1e9

# ------------------------------------------------------------------------- variants

# Variants of the solvers that the benchmarks compare, as keywords of navier_stokes_2d and
# navier_stokes_3d: the default, each optimisation switched off on its own, and all of them
# off. The results are the same bit for bit in every variant (test/test_2d.jl,
# test/test_3d.jl, test/test_mpi.jl). On one process and with the
# Threads backend some switches have no effect (see `docs/src/performance/gpu.md`).
const DEFAULT_FLAGS = (;
    sync_kernels = false,
    hide_comm = true,
    event_wait = true,
    direct_halo = true,
    fuse_kernels = true,
    fuse_update = true,
)
const VARIANTS = Dict(
    "default" => DEFAULT_FLAGS,
    "sync" => merge(DEFAULT_FLAGS, (; sync_kernels = true)),
    "no-hide" => merge(DEFAULT_FLAGS, (; hide_comm = false)),
    "no-event" => merge(DEFAULT_FLAGS, (; event_wait = false)),
    "igg-halo" => merge(DEFAULT_FLAGS, (; direct_halo = false)),
    # without fuse_kernels the solver also runs the update in its own kernel
    "no-fuse" => merge(DEFAULT_FLAGS, (; fuse_kernels = false, fuse_update = false)),
    "no-fuse-update" => merge(DEFAULT_FLAGS, (; fuse_update = false)),
    "none" => (;
        sync_kernels = true,
        hide_comm = false,
        event_wait = false,
        direct_halo = false,
        fuse_kernels = false,
        fuse_update = false,
    ),
)
const VARIANT_ORDER = [
    "default",
    "sync",
    "no-hide",
    "no-event",
    "igg-halo",
    "no-fuse-update",
    "no-fuse",
    "none",
]
const VARIANT_LABELS = Dict(
    "default" => "default (all optimisations)",
    "sync" => "wait after every kernel",
    "no-hide" => "halo exchange not hidden",
    "no-event" => "CPU waits before the hidden update",
    "igg-halo" => "halo exchange with update_halo!",
    "no-fuse-update" => "pressure update in its own kernel",
    "no-fuse" => "no fused kernels",
    "none" => "no optimisation",
)

# the variants of the option --variants=a,b,c in args (default: "default")
function parse_variants(args)
    names = split(option(args, "variants", String, "default"), ',')
    for v in names
        haskey(VARIANTS, v) ||
            error("unknown variant \"$v\", use some of $(join(VARIANT_ORDER, ","))")
    end
    return String.(names)
end

# ------------------------------------------------------------------------- arguments

function parse_size(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) in (1, 2) && !any(isnothing, parts) ||
        error("cannot read the grid size \"$arg\", expected nx or nxXny, e.g. 512x256")
    nx = parts[1]
    ny = length(parts) == 1 ? div(nx, 2) : parts[2]
    nx >= 2 && ny >= 1 || error("grid size \"$arg\": need nx >= 2 and ny >= 1")
    return nx, ny
end

# 3D grid size: `nx` (then ny = nz = nx / 2) or `nx`x`ny`x`nz`
function parse_size_3d(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) in (1, 3) && !any(isnothing, parts) || error(
        "cannot read the grid size \"$arg\", expected nx or nxXnyXnz, e.g. 512x256x256",
    )
    nx = parts[1]
    ny, nz = length(parts) == 1 ? (div(nx, 2), div(nx, 2)) : (parts[2], parts[3])
    nx >= 2 && ny >= 1 && nz >= 1 ||
        error("grid size \"$arg\": need nx >= 2, ny >= 1 and nz >= 1")
    return nx, ny, nz
end

# header of the columns of the grid size in the printed tables, and the values of one size:
# nx ny in 2D, nx ny nz in 3D
size_header(n) = join(lpad.(("nx", "ny", "nz")[1:length(n)], 6), ' ')
size_columns(n) = join(lpad.(n, 6), ' ')

# value of the option --name=value in args, parsed as T; `default` if it is not given
function option(args, name, T, default)
    i = findlast(startswith("--$name="), args)
    i === nothing && return default
    s = String(split(args[i], "="; limit = 2)[2])
    T === String && return s
    v = tryparse(T, s)
    v === nothing && error("cannot read $(args[i]), expected a value of type $T")
    return v
end

# error for options other than the flags and the --name=value options given
function check_options(args, flags, options)
    for a in args
        startswith(a, "--") || continue
        a in flags ||
            any(o -> startswith(a, "--$o="), options) ||
            error("unknown option $a")
    end
    return
end

# ------------------------------------------------------------------------- raw data

# Raw data of the benchmarks: text files with a header of `#` lines (the provenance of the
# first run that wrote to the file and a line `# columns: ...` naming the columns), then one
# line per measurement. Files of several jobs can be concatenated; the reader below skips
# all `#` lines.
#
# Columns of the solver benchmarks (scripts/benchmark.jl and scripts/benchmark_scaling.jl),
# times in seconds:
const SOLVER_COLUMNS = [
    "job",
    "variant",
    "procs",
    "dimx",
    "dimy",
    "threads",
    "nx_l",
    "ny_l",
    "niter",
    "nt_timed",
    "t_it",
    "t_out",
]
# of the 3D runs of the same scripts (`--3d`), with the layout and the block in z:
const SOLVER_COLUMNS_3D = [
    "job",
    "variant",
    "procs",
    "dimx",
    "dimy",
    "dimz",
    "threads",
    "nx_l",
    "ny_l",
    "nz_l",
    "niter",
    "nt_timed",
    "t_it",
    "t_out",
]
# and of scripts/benchmark_memcopy.jl:
const MEMCOPY_COLUMNS = ["job", "threads", "nx", "ny", "t_copy", "t_triad"]

job_id() = get(ENV, "SLURM_JOB_ID", "local")

# columns and values of one line of a solver benchmark: `dims` the process layout, `n_l`
# the block per process, each with two (2D) or three (3D) entries
function solver_record(variant, nprocs, dims, n_l, niter, perf)
    columns = length(n_l) == 2 ? SOLVER_COLUMNS : SOLVER_COLUMNS_3D
    values = (
        job_id(),
        variant,
        nprocs,
        dims...,
        Threads.nthreads(),
        n_l...,
        niter,
        perf.nt_timed,
        perf.t_it,
        perf.t_out,
    )
    return columns, values
end

# append one line with `values` to `file`; a new file first gets the `header` lines and the
# column names
function append_record(file, header, columns, values)
    length(values) == length(columns) || error("$(length(values)) values for $columns")
    new = !isfile(file) || filesize(file) == 0
    open(file, "a") do io
        if new
            foreach(l -> println(io, "# ", l), header)
            println(io, "# columns: ", join(columns, ' '))
        end
        println(io, join(values, ' '))
    end
    return
end

# all data lines of `files` as named tuples; numbers are parsed, `job` and `variant` stay
# strings
function read_records(files...)
    rows = []
    for file in files
        columns = nothing
        for line in eachline(file)
            l = strip(line)
            isempty(l) && continue
            if startswith(l, "# columns:")
                columns = Symbol.(split(l[(length("# columns:")+1):end]))
                continue
            end
            startswith(l, "#") && continue
            columns === nothing && error("$file: data before the line \"# columns: ...\"")
            f = split(l)
            length(f) == length(columns) || error("$file: cannot read \"$l\"")
            vals = map(zip(columns, f)) do (c, s)
                c in (:job, :variant) && return String(s)
                something(tryparse(Int, s), tryparse(Float64, s), String(s))
            end
            push!(rows, NamedTuple{Tuple(columns)}(Tuple(vals)))
        end
    end
    return rows
end

# ------------------------------------------------------------------------- needs the package

# The 2D solver for a global grid `n = (nx, ny)` on the layout `dims = (dimx, dimy)`, the 3D
# solver for `n = (nx, ny, nz)` and `dims = (dimx, dimy, dimz)`
function run_solver(n, dims; kwargs...)
    if length(n) == 2
        return navier_stokes_2d(;
            nx = n[1],
            ny = n[2],
            dimx = dims[1],
            dimy = dims[2],
            kwargs...,
        )
    end
    return navier_stokes_3d(;
        nx = n[1],
        ny = n[2],
        nz = n[3],
        dimx = dims[1],
        dimy = dims[2],
        dimz = dims[3],
        kwargs...,
    )
end

# all velocities and the pressure of a result are finite
function fields_finite(r)
    fields = haskey(r, :Vz) ? (r.Vx, r.Vy, r.Vz, r.P) : (r.Vx, r.Vy, r.P)
    return all(A -> all(isfinite, A), fields)
end

# keywords of a run with exactly `niter` pressure iterations per step
fixed_iters(niter) = (; niter, eps_tol = 0.0, nchck = niter + 1)

# number of time steps of a benchmark run with `nt_timed` timed steps
nt_total(nt_timed) = CutCellNavierStokes.NT_WARMUP + nt_timed

# Pressure iterations per step so that the timed iterations of a run take about `target`
# seconds: one short calibration run (2 timed steps of NITER_CAL iterations) gives a first
# t_it. Rounded up to a multiple of ndrel = 10, so that the beta updates of every 10th
# iteration enter t_it in their true proportion, and at least NITER_MIN.
const NITER_CAL = 100
const NITER_MIN = 100
function calibrate_niter(run, nt_timed, target)
    perf = run(nt_total(2), NITER_CAL)
    n = target / (nt_timed * perf.t_it)
    return max(NITER_MIN, 10 * ceil(Int, n / 10))
end

# commit, Slurm job and package versions, printed with every benchmark result
function provenance()
    dir = dirname(@__DIR__)
    commit = try
        c = readchomp(`git -C $dir rev-parse --short=12 HEAD`)
        dirty =
            !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`))
        dirty ? c * "+changes" : c
    catch
        "unknown"
    end
    job = get(ENV, "SLURM_JOB_ID", "none")
    nodes = get(ENV, "SLURM_JOB_NODELIST", gethostname())
    pkgs = (CutCellNavierStokes.ParallelStencil, CutCellNavierStokes.ImplicitGlobalGrid)
    versions = join(("$(nameof(m)) $(pkgversion(m))" for m in pkgs), ", ")
    if CutCellNavierStokes.BACKEND == "CUDA"
        C = CutCellNavierStokes.CUDA
        versions *= ", CUDA.jl $(pkgversion(C)), CUDA runtime $(C.runtime_version())"
    end
    return "commit $commit, Slurm job $job on $nodes\n$versions"
end

# header lines of a raw-data file: script, arguments, backend, machine, provenance
function record_header(script)
    return [
        "scripts/$script $(join(ARGS, ' '))",
        "backend: $(CutCellNavierStokes.backend_info())",
        "Julia $VERSION, $(Sys.cpu_info()[1].model), $(Sys.MACHINE)",
        split(provenance(), '\n')...,
    ]
end

# header lines describing the timing method, printed by every solver benchmark
function print_method(; nt_timed, a_eff_text)
    nw = CutCellNavierStokes.NT_WARMUP
    println("timing as in the course: the solver times itself (src/timing.jl);")
    println("       $nw warm-up step(s), then $nt_timed timed steps; the device is")
    println("       synchronised before and after every pressure solve")
    println("eps_tol = 0, nchck > niter: exactly niter pressure iterations per step")
    println("t_it  = t_pressure / niter_timed, beta updates (every ndrel = 10) included")
    println("t_out = (t_loop - t_pressure) / nt_timed, per step outside the iterations")
    println("T_eff = A_eff / t_it, $a_eff_text")
    return
end
