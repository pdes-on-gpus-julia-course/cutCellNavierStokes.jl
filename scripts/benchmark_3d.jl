# 3D benchmark of the solver on MPI processes, one device each: the time per pressure
# iteration and the wall time per time step of the flow past a ball, for one global grid
# (default 512x256x256, as the 3D videos of scripts/generate_videos_3d.jl) split into equal
# blocks, one per process.
#
#     srun -n N julia --project=. scripts/benchmark_3d.jl [nxXnyXnz] [--n2=N] [--k=K]
#          [--nt2=N] [--out=FILE] [--no-steps] [--no-check] [--sync-kernels]
#
# The layout of the processes is chosen by MPI_Dims_create in 3 dimensions, as in
# `navier_stokes_3d` (e.g. 2 x 2 x 2 for 8 processes, 4 x 2 x 2 for 16); the global grid
# must be divisible by it. scripts/sbatch_daint_bench_3d.sh runs 1, 8 and 16 processes.
# The 3D solver exchanges the halos with update_halo! in every pressure iteration without
# hiding the communication behind computation (unlike the 2D solver).
#
# Every call of `navier_stokes_3d` has a large cost of its own (host geometry for 33.5 M
# cells, gathering about 2 GB of fields on process 0) with a jitter of up to about a second,
# so every timed difference below is made about 25 to 30 s long, and its raw wall times are
# printed with their minimum and maximum over the repetitions.
#
# (a) t_it, the time per pressure iteration, from differences of wall times of whole calls
# of `navier_stokes_3d`, as scripts/benchmark_scaling.jl does in 2D (see there and
# scripts/benchmark.jl for the model): eps_tol = 0 and nchck > niter, so that every step
# runs exactly niter iterations, no output, not verbose,
#
#     t_it = (T(NT_P, n2) - T(NT_P, N1)) / (NT_P * (n2 - N1))
#
# The per-call cost cancels. n2 - N1 defaults to the multiple of 10 that makes the
# difference at least 30 s for t_it(N) = 2.6 ms / N^0.7 (2890 for 1 process, 12370 for 8,
# 20090 for 16). T_eff = A_eff_3d / t_it per device, with
#
#     A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B
#
# i.e. P and the search direction read and written (2*2), the right-hand side read (1) and
# the three face-fraction arrays omega_x, omega_y, omega_z read (3), the minimum a pressure
# iteration has to access, as in 2D (a normalised speed, not the traffic of this code).
#
# (b) t_out, the time per step outside the pressure loop, from runs with niter = 0 of NT1
# and `--nt2` (default 1000 N for N processes) steps, as in 2D:
#
#     t_out = (T(nt2, 0) - T(NT1, 0)) / (nt2 - NT1)
#
# (c) t_step, the wall time per time step of the real run (what the videos ran: default
# tolerance eps_tol = 1e-6, niter = 50 nx, nchck = nx, verbose output on, ball at x = -5),
# I/O excluded. The run of K steps (`--k`, default 20 for 1 process, 80 for up to 8, 120
# above) is subtracted from the run of 2K steps, so t_step is the mean over steps K + 1 to
# 2K of a run started from rest and excludes the setup; the minimum over 3 repetitions
# is kept. The solver does not return its iteration counts: the average number of pressure
# iterations per step over steps K + 1 to 2K is read from the "converged in x N iterations"
# lines of the log of process 0 (a step without such a line ran niter iterations). The
# iterations per step are multiples of nchck = nx because convergence is only checked every
# nx iterations. The consistency line compares iters * t_it + t_out with t_step.
#
# (d) direct cross-check of the real configuration (on by default, `--no-check` skips it):
# the same K and 2K steps with eps_tol = 0, niter = the measured iterations per step
# (rounded), nchck = niter + 1; the per-step time is printed next to t_step.
#
# `--no-steps` skips (c) and (d). Process 0 prints the results and, with `--out=FILE`,
# appends a line to FILE,
#
#     procs dimx dimy dimz nx_l ny_l nz_l t_it t_step iters t_out t_check   (seconds)
#
# (the global grid is dim * n_l in each direction; t_step, iters, t_out and t_check are NaN
# when skipped). If FILE has a line of a 1-process run of the same global grid it prints the
# speedups t(1) / t(N) and efficiencies t(1) / (N t(N)).
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

# FIXED DEFINITION, see the header: bytes in GB for ncell cells
a_eff_3d(ncell) = (2 * 2 + 1 + 3) * ncell * sizeof(Float64) / 1e9

const NREP_STEPS = 3    # repetitions of the real runs, the minimum is kept
const NT_OUT = 1000     # steps per process of the longer run without iterations

# rough t_it for N processes, to size the runs so that differences are long
t_it_estimate(N) = 2.6e-3 / N^0.7
default_n2(N) = N1 + 10 * ceil(Int, 30 / (NT_P * t_it_estimate(N)) / 10)
default_nt2(N) = NT_OUT * N
default_k(N) = N == 1 ? 20 : N <= 8 ? 80 : 120

function parse_size_3d(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) == 3 && !any(isnothing, parts) && all(>=(2), parts) ||
        error("cannot read the grid size \"$arg\", expected nxXnyXnz, e.g. 512x256x256")
    return Tuple(parts)
end

function parse_args(args, nprocs)
    sz, n2, k, nt2 = (512, 256, 256), nothing, nothing, nothing
    out, steps, check, sync_kernels = nothing, true, true, false
    for arg in args
        if arg == "--no-steps"
            steps = false
        elseif arg == "--no-check"
            check = false
        elseif arg == "--sync-kernels"
            sync_kernels = true
        elseif startswith(arg, "--n2=")
            n2 = parse(Int, arg[6:end])
        elseif startswith(arg, "--k=")
            k = parse(Int, arg[5:end])
        elseif startswith(arg, "--nt2=")
            nt2 = parse(Int, arg[7:end])
        elseif startswith(arg, "--out=")
            out = arg[7:end]
        elseif startswith(arg, "--")
            error("unknown option $arg")
        else
            sz = parse_size_3d(arg)
        end
    end
    n2 = something(n2, default_n2(nprocs))
    k = something(k, default_k(nprocs))
    nt2 = something(nt2, default_nt2(nprocs))
    n2 > N1 && (n2 - N1) % 10 == 0 ||
        error("--n2 must be larger than $N1 and n2 - $N1 a multiple of ndrel = 10")
    k >= 1 || error("--k must be at least 1")
    nt2 > NT1 || error("--nt2 must be larger than $NT1")
    return sz, n2, k, nt2, out, steps, check, sync_kernels
end

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
const size_arg, n2, K, nt2, out, steps, check, sync_kernels = parse_args(ARGS, nprocs)
const dimx, dimy, dimz = MPI.Dims_create(nprocs, (0, 0, 0))
size_arg[1] % dimx == 0 && size_arg[2] % dimy == 0 && size_arg[3] % dimz == 0 || error(
    "global grid $(join(size_arg, 'x')) not divisible by the layout $(dimx)x$(dimy)x$(dimz)",
)
const nx, ny, nz = size_arg
const nx_l, ny_l, nz_l = nx ÷ dimx, ny ÷ dimy, nz ÷ dimz

# wall time of one call on all processes (maximum over the processes); with `log` the
# output of process 0 is written to that file
function timed_run(nx, ny, nz, nt; log = nothing, kwargs...)
    GC.gc()
    MPI.Barrier(comm)
    t0 = time_ns()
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
    MPI.Barrier(comm)
    t = MPI.Allreduce((time_ns() - t0) / 1e9, max, comm)
    me == 0 &&
        !all(f -> all(isfinite, f), (r.Vx, r.Vy, r.Vz, r.P)) &&
        error("non-finite fields for $(nx)x$(ny)x$(nz), nt = $nt, $kwargs")
    return t
end

# fixed number of pressure iterations per step, no convergence test
fixed_iters(niter) = (; niter, eps_tol = 0.0, nchck = niter + 1, verbose = false)

# wall times of NREP (or n) repetitions of a run on the full grid
reps(nt, n = NREP; kwargs...) = [timed_run(nx, ny, nz, nt; kwargs...) for _ = 1:n]

# pressure iterations of every step from the log of a real run: "converged in x × N
# iterations" lines (x = iter / nx), a step without one hit the maximum niter = 50 nx
function iterations_per_step(log)
    iters = Int[]
    pending = nothing
    for line in eachline(log)
        m = match(r"converged in ([0-9.]+) × N iterations", line)
        if m !== nothing
            pending = max(1, round(Int, parse(Float64, m[1]) * nx))
        elseif startswith(line, "it = ")
            push!(iters, something(pending, 50nx))
            pending = nothing
        end
    end
    return iters
end

BLAS.set_num_threads(1)

# warm-up: compile the solver for all code paths, on the same layout
warm_log = tempname()
timed_run(16dimx, 16dimy, 16dimz, 2; fixed_iters(N1)...)
timed_run(16dimx, 16dimy, 16dimz, 2; fixed_iters(0)...)
timed_run(16dimx, 16dimy, 16dimz, 2; verbose = true, log = warm_log)
me == 0 && rm(warm_log; force = true)

T_a = reps(NT_P; fixed_iters(N1)...)
T_b = reps(NT_P; fixed_iters(n2)...)
t_it = (minimum(T_b) - minimum(T_a)) / (NT_P * (n2 - N1))
T_eff = a_eff_3d(nx_l * ny_l * nz_l) / t_it

T_c = reps(NT1; fixed_iters(0)...)
T_d = reps(nt2; fixed_iters(0)...)
t_out = (minimum(T_d) - minimum(T_c)) / (nt2 - NT1)

t_step, iters, t_check, niter_check = NaN, NaN, NaN, 0
if steps
    log_2K = tempname()
    T_K = reps(K, NREP_STEPS; verbose = true)
    T_2K = reps(2K, NREP_STEPS; verbose = true, log = log_2K)
    t_step = (minimum(T_2K) - minimum(T_K)) / K
    if me == 0
        per_step = iterations_per_step(log_2K)
        length(per_step) == 2K || @warn "log has $(length(per_step)) steps, expected $(2K)"
        iters = sum(per_step[(K+1):end]) / (length(per_step) - K)
        rm(log_2K; force = true)
    end
    iters = MPI.bcast(iters, 0, comm)
end

# the real configuration with a fixed number of iterations per step
if steps && check
    niter_check = round(Int, iters)
    T_Kc = reps(K, NREP_STEPS; fixed_iters(niter_check)...)
    T_2Kc = reps(2K, NREP_STEPS; fixed_iters(niter_check)...)
    t_check = (minimum(T_2Kc) - minimum(T_Kc)) / K
end

# "min X, max Y" of raw wall times
spread(T) = @sprintf("min %.3f s, max %.3f s", minimum(T), maximum(T))
raw(T) = join((@sprintf("%.3f", t) for t in T), " ")

if me == 0
    println("CutCellNavierStokes 3D benchmark, scripts/benchmark_3d.jl")
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s\n", VERSION, Sys.MACHINE)
    println(provenance())
    println("sync_kernels = $sync_kernels, ndrel = 10, flow past the default ball")
    println(
        "global grid $(nx)x$(ny)x$(nz), $nprocs process(es), layout $(dimx)x$(dimy)x$(dimz),",
    )
    println("       block $(nx_l)x$(ny_l)x$(nz_l) per process")
    println("The 3D solver exchanges halos with update_halo! in every pressure iteration,")
    println("       without hiding the communication (unlike 2D); I/O excluded")
    println("t_it:  eps_tol = 0, nchck > niter, $NREP runs per wall time, difference")
    println("       of nt = $NT_P runs with niter = $N1 and niter = $n2")
    println(
        "T_eff = A_eff_3d / t_it per device, A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B",
    )
    println("       (P and search direction read+written, right-hand side read, three")
    println("       face-fraction arrays read)")
    println("t_out: time per step outside the pressure loop, niter = 0, difference of runs")
    println("       with nt = $NT1 and nt = $nt2")
    println(
        "t_step: steps $(K + 1) to $(2K) of a run started from rest, I/O excluded; default",
    )
    println("       tolerance (eps_tol = 1e-6, niter = 50 nx, nchck = nx), verbose,")
    println(
        "       (T(2K) - T(K)) / K for K = $K, minimum of $NREP_STEPS runs; iters: mean",
    )
    println("       pressure iterations per step over those steps, multiples of")
    println(
        "       nchck = nx = $nx because convergence is only checked every nx iterations",
    )
    println("direct check: same K and 2K steps with eps_tol = 0, niter = iters (rounded),")
    println("       nchck = niter + 1")
    t_it > 0 || @warn "non-positive time difference, results not usable" T_a T_b
    println()
    println("raw wall times of whole calls (maximum over processes), all repetitions:")
    println("  T_a  (nt = $NT_P, niter = $N1):   $(spread(T_a))   [$(raw(T_a))]")
    println("  T_b  (nt = $NT_P, niter = $n2):   $(spread(T_b))   [$(raw(T_b))]")
    @printf(
        "       t_it difference (min T_b - min T_a): %.3f s\n",
        minimum(T_b) - minimum(T_a)
    )
    println("  T_c  (nt = $NT1, niter = 0):   $(spread(T_c))   [$(raw(T_c))]")
    println("  T_d  (nt = $nt2, niter = 0):   $(spread(T_d))   [$(raw(T_d))]")
    @printf("       t_out difference: %.3f s\n", minimum(T_d) - minimum(T_c))
    if steps
        println("  T_K  (K = $K, real run):   $(spread(T_K))   [$(raw(T_K))]")
        println("  T_2K (2K = $(2K), real run):   $(spread(T_2K))   [$(raw(T_2K))]")
        @printf("       t_step difference: %.3f s\n", minimum(T_2K) - minimum(T_K))
        if check
            println("  T_Kc  (K, niter = $niter_check): $(spread(T_Kc))   [$(raw(T_Kc))]")
            println(
                "  T_2Kc (2K, niter = $niter_check): $(spread(T_2Kc))   [$(raw(T_2Kc))]",
            )
            @printf(
                "       direct-check difference: %.3f s\n",
                minimum(T_2Kc) - minimum(T_Kc)
            )
        end
    end
    println()
    @printf(
        "%6s %8s %13s %10s %15s %10s %12s %10s\n",
        "procs",
        "layout",
        "block",
        "t_it [ms]",
        "T_eff [GB/s]/GPU",
        "t_out [ms]",
        "t_step [s]",
        "iters/step"
    )
    @printf(
        "%6d %8s %13s %10.4f %15.2f %10.3f %12.4f %10.1f\n",
        nprocs,
        "$(dimx)x$(dimy)x$(dimz)",
        "$(nx_l)x$(ny_l)x$(nz_l)",
        1e3 * t_it,
        T_eff,
        1e3 * t_out,
        t_step,
        iters
    )
    if steps
        @printf(
            "consistency: iters x t_it + t_out = %.4f s, t_step = %.4f s, ratio %.3f\n",
            iters * t_it + t_out,
            t_step,
            (iters * t_it + t_out) / t_step
        )
        check && @printf(
            "direct check: eps_tol = 0, niter = %d: %.4f s/step, t_step %.4f s, ratio %.3f\n",
            niter_check,
            t_check,
            t_step,
            t_check / t_step
        )
    end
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
                join(
                    (nprocs, dimx, dimy, dimz, nx_l, ny_l, nz_l, t_it, t_step, iters),
                    ' ',
                ) * " $t_out $t_check",
            )
        end
    end
end
