# 3D benchmark of the solver on MPI processes, one device each: the time per pressure
# iteration and the wall time per time step of the flow past a ball, for one global grid
# (default 512x256x256, as the 3D videos of scripts/generate_videos_3d.jl) split into equal
# blocks, one per process.
#
#     srun -n N julia --project=. scripts/benchmark_3d.jl [nxXnyXnz] [--niter=N] [--nt=N]
#          [--time=S] [--k=K] [--out=FILE] [--no-steps] [--sync-kernels]
#
# The layout of the processes is chosen by MPI_Dims_create in 3 dimensions, as in
# `navier_stokes_3d` (e.g. 2 x 2 x 2 for 8 processes, 4 x 2 x 2 for 16); the global grid
# must be divisible by it. scripts/sbatch_daint_bench_3d.sh runs 1, 8 and 16 processes.
# The 3D solver exchanges the halos with update_halo! in every pressure iteration without
# hiding the communication behind computation (unlike the 2D solver).
#
# The timing is that of the course "Solving PDEs in parallel on GPUs with Julia": the solver
# times itself (src/timing.jl). The first time step of every call is a warm-up; from the
# second on, every process synchronises its device before and after each pressure solve, and
# the times are the maxima over the processes.
#
# (a) t_it, t_out: one call with `--nt` timed steps (default 5) of exactly `niter` pressure
# iterations each (eps_tol = 0, nchck > niter, not verbose, no output),
#
#     t_it  = t_pressure / niter_timed,   T_eff = A_eff_3d / t_it per device
#     t_out = (t_loop - t_pressure) / nt_timed
#
# with A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B: P and the search direction read and
# written (2*2), the right-hand side read (1) and the three face-fraction arrays omega_x,
# omega_y, omega_z read (3), the minimum a pressure iteration has to access, as in 2D (a
# normalised speed, not the traffic of this code). `--niter` fixes the iterations per step;
# by default a short calibration run chooses them so that the timed iterations take about
# `--time` seconds (default 20), a multiple of 10 and at least 100.
#
# (b) t_step, the wall time per time step of the real run (what the videos ran: default
# tolerance eps_tol = 1e-6, niter = 50 nx, nchck = nx, verbose output on, ball at x = -5),
# I/O excluded: one call with `--k` timed steps (default 20), t_step = t_loop / nt_timed.
# The mean number of pressure iterations per timed step is niter_timed / nt_timed; it is a
# multiple of nchck = nx, because convergence is only checked every nx iterations. The
# consistency line compares iters * t_it + t_out with t_step. `--no-steps` skips (b).
#
# Process 0 prints the results and, with `--out=FILE`, appends a line to FILE,
#
#     procs dimx dimy dimz nx_l ny_l nz_l t_it t_step iters t_out   (seconds)
#
# (the global grid is dim * n_l in each direction; t_step and iters are NaN when skipped).
# If FILE has a line of a 1-process run of the same global grid it prints the speedups
# t(1) / t(N) and efficiencies t(1) / (N t(N)).
#
# Before the change to the solver's own timer, this script took differences of wall times
# of whole calls, and read the iterations per step from the log (commit 3161383).
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

function parse_size_3d(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) == 3 && !any(isnothing, parts) && all(>=(2), parts) ||
        error("cannot read the grid size \"$arg\", expected nxXnyXnz, e.g. 512x256x256")
    return Tuple(parts)
end

const OPTIONS = ("niter", "nt", "time", "k", "out")

function parse_args(args)
    for a in args
        startswith(a, "--") || continue
        a in ("--no-steps", "--sync-kernels") ||
            any(o -> startswith(a, "--$o="), OPTIONS) ||
            error("unknown option $a")
    end
    size_args = filter(a -> !startswith(a, "--"), args)
    length(size_args) <= 1 || error("more than one grid size given: $size_args")
    sz = isempty(size_args) ? (512, 256, 256) : parse_size_3d(only(size_args))
    niter = option(args, "niter", Int, nothing)
    nt_timed = option(args, "nt", Int, 5)
    target = option(args, "time", Float64, 20.0)
    k = option(args, "k", Int, 20)
    niter === nothing || niter >= 1 || error("--niter must be at least 1")
    nt_timed >= 1 || error("--nt must be at least 1")
    target > 0 || error("--time must be positive")
    k >= 1 || error("--k must be at least 1")
    return (;
        size_arg = sz,
        niter,
        nt_timed,
        target,
        k,
        out = option(args, "out", String, nothing),
        steps = !("--no-steps" in args),
        sync_kernels = "--sync-kernels" in args,
    )
end

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
const A = parse_args(ARGS)
const K, out, nt_timed, sync_kernels = A.k, A.out, A.nt_timed, A.sync_kernels
const dimx, dimy, dimz = MPI.Dims_create(nprocs, (0, 0, 0))
A.size_arg[1] % dimx == 0 && A.size_arg[2] % dimy == 0 && A.size_arg[3] % dimz == 0 ||
    error(
        "global grid $(join(A.size_arg, 'x')) not divisible by the layout $(dimx)x$(dimy)x$(dimz)",
    )
const nx, ny, nz = A.size_arg
const nx_l, ny_l, nz_l = nx ÷ dimx, ny ÷ dimy, nz ÷ dimz

# one call on all processes; returns the solver's timings (maxima over the processes,
# equal on all of them). With `log` the output of process 0 goes to that file.
function solver_run(nx, ny, nz, nt; log = nothing, kwargs...)
    GC.gc()
    call() = navier_stokes_3d(;
        nx,
        ny,
        nz,
        nt,
        dimx,
        dimy,
        dimz,
        sync_kernels,
        do_vis = false,
        kwargs...,
    )
    r = if log !== nothing && me == 0
        open(log, "w") do io
            redirect_stdout(call, io)
        end
    else
        call()
    end
    me == 0 &&
        !all(f -> all(isfinite, f), (r.Vx, r.Vy, r.Vz, r.P)) &&
        error("non-finite fields for $(nx)x$(ny)x$(nz), nt = $nt, $kwargs")
    return MPI.bcast(me == 0 ? r.perf : nothing, comm; root = 0)
end

# nt steps of exactly niter pressure iterations on the full grid, no output
run_fixed(nt, niter) = solver_run(nx, ny, nz, nt; fixed_iters(niter)..., verbose = false)

BLAS.set_num_threads(1)

# warm-up: compile the solver for all code paths, on the same layout (the log of the
# verbose run is discarded)
warm_log = tempname()
solver_run(16dimx, 16dimy, 16dimz, nt_total(1); fixed_iters(10)..., verbose = false)
solver_run(16dimx, 16dimy, 16dimz, nt_total(1); verbose = true, log = warm_log)
me == 0 && rm(warm_log; force = true)

# (a) fixed iterations per step
const niter = A.niter !== nothing ? A.niter : calibrate_niter(run_fixed, nt_timed, A.target)
const perf = run_fixed(nt_total(nt_timed), niter)
const t_it, t_out, T_eff = perf.t_it, perf.t_out, perf.T_eff

# (b) the real configuration, verbose (the log of process 0 is discarded)
t_step, iters = NaN, NaN
if A.steps
    steps_log = tempname()
    p = solver_run(nx, ny, nz, nt_total(K); verbose = true, log = steps_log)
    me == 0 && rm(steps_log; force = true)
    t_step = p.t_loop / p.nt_timed
    iters = p.niter_timed / p.nt_timed
end

if me == 0
    println("CutCellNavierStokes 3D benchmark, scripts/benchmark_3d.jl")
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s\n", VERSION, Sys.MACHINE)
    println(provenance())
    println("sync_kernels = $sync_kernels, flow past the default ball")
    println(
        "global grid $(nx)x$(ny)x$(nz), $nprocs process(es), layout $(dimx)x$(dimy)x$(dimz),",
    )
    println("       block $(nx_l)x$(ny_l)x$(nz_l) per process")
    println("The 3D solver exchanges halos with update_halo! in every pressure iteration,")
    println("       without hiding the communication (unlike 2D); I/O excluded")
    print_method(;
        nt_timed,
        a_eff_text = "per device, A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B",
    )
    println(
        "times: maxima over the processes; niter = $niter",
        A.niter === nothing ? " (calibrated for about $(A.target) s)" : "",
    )
    println("t_step: wall time per step of the real run (eps_tol = 1e-6, niter = 50 nx,")
    println("       nchck = nx, verbose), mean over the $K steps after the warm-up step;")
    println("       iters: mean pressure iterations per step over the same steps,")
    println(
        "       multiples of nchck = nx = $nx (convergence is checked every nx iterations)",
    )
    println()
    @printf(
        "%6s %8s %13s %6s %10s %15s %10s %12s %10s\n",
        "procs",
        "layout",
        "block",
        "niter",
        "t_it [ms]",
        "T_eff [GB/s]/GPU",
        "t_out [ms]",
        "t_step [s]",
        "iters/step"
    )
    @printf(
        "%6d %8s %13s %6d %10.4f %15.2f %10.3f %12.4f %10.1f\n",
        nprocs,
        "$(dimx)x$(dimy)x$(dimz)",
        "$(nx_l)x$(ny_l)x$(nz_l)",
        niter,
        1e3 * t_it,
        T_eff,
        1e3 * t_out,
        t_step,
        iters
    )
    A.steps && @printf(
        "consistency: iters x t_it + t_out = %.4f s, t_step = %.4f s, ratio %.3f\n",
        iters * t_it + t_out,
        t_step,
        (iters * t_it + t_out) / t_step
    )
    if out !== nothing
        # one line per run, see the header
        rows = isfile(out) ? [split(l) for l in readlines(out) if !isempty(strip(l))] : []
        dims_g = (nx, ny, nz)
        same(r) = all(parse(Int, r[1+i]) * parse(Int, r[4+i]) == dims_g[i] for i = 1:3)
        ref = findfirst(r -> r[1] == "1" && same(r), rows)
        if ref !== nothing && length(rows[ref]) >= 11
            t_it1, t_step1 = parse.(Float64, rows[ref][8:9])
            t_out1 = parse(Float64, rows[ref][11])
            @printf(
                "speedup vs 1 process: iteration %.2f, t_out %.2f, time step %.2f\n",
                t_it1 / t_it,
                t_out1 / t_out,
                t_step1 / t_step
            )
            @printf(
                "efficiency vs 1 process: iteration %.3f, t_out %.3f, time step %.3f\n",
                t_it1 / (nprocs * t_it),
                t_out1 / (nprocs * t_out),
                t_step1 / (nprocs * t_step)
            )
        end
        open(out, "a") do io
            println(
                io,
                join((nprocs, dimx, dimy, dimz, nx_l, ny_l, nz_l), ' ') *
                " $t_it $t_step $iters $t_out",
            )
        end
    end
end
