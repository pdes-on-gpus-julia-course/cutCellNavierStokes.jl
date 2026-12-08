# 3D benchmark of the solver on MPI processes, one device each: the time per pressure
# iteration and the wall time per time step of the flow past a ball, for one global grid
# (default 512x256x256, as the 3D videos of scripts/generate_videos_3d.jl) split into equal
# blocks, one per process.
#
#     srun -n N julia --project=. scripts/benchmark_3d.jl [nxXnyXnz] [--n2=N] [--k=K]
#          [--out=FILE] [--no-steps] [--sync-kernels]
#
# The layout of the processes is chosen by MPI_Dims_create in 3 dimensions, as in
# `navier_stokes_3d` (e.g. 2 x 2 x 2 for 8 processes, 4 x 2 x 2 for 16); the global grid
# must be divisible by it. scripts/sbatch_daint_bench_3d.sh runs 1, 8 and 16 processes.
#
# (a) t_it, the time per pressure iteration, from differences of wall times of whole calls
# of `navier_stokes_3d`, as scripts/benchmark_scaling.jl does in 2D (see there and
# scripts/benchmark.jl for the model): eps_tol = 0 and nchck > niter, so that every step
# runs exactly niter iterations, no output, not verbose,
#
#     t_it = (T(NT_P, n2) - T(NT_P, N1)) / (NT_P * (n2 - N1))
#
# The per-call cost (grid, face fractions, allocation, gathering the fields on process 0)
# cancels. n2 defaults to 10 + 500 N for N processes, so that the difference is several
# seconds. T_eff = A_eff_3d / t_it per device, with
#
#     A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B
#
# i.e. P and the search direction read and written (2*2), the right-hand side read (1) and
# the three face-fraction arrays omega_x, omega_y, omega_z read (3), the minimum a pressure
# iteration has to access, as in 2D (a normalised speed, not the traffic of this code).
#
# (b) t_step, the wall time per time step of the real run (what the videos ran: default
# tolerance eps_tol = 1e-6, niter = 50 nx, nchck = nx, verbose output on, ball at x = -5).
# The run of K steps (`--k`, default 10) is subtracted from the run of 2K steps, so t_step
# is the mean over steps K + 1 to 2K and excludes the setup; the minimum over 2 repetitions
# is kept. The solver does not return its iteration counts: the average number of pressure
# iterations per step over steps K + 1 to 2K is read from the "converged in x N iterations"
# lines of the log of process 0 (checked every nx iterations; a step without such a line
# ran niter iterations). `--no-steps` skips (b).
#
# Process 0 prints the results and, with `--out=FILE`, appends a line to FILE,
#
#     procs dimx dimy dimz nx_l ny_l nz_l t_it t_step iters     (seconds, iters per step)
#
# (the global grid is dim * n_l in each direction; t_step and iters are NaN with
# --no-steps). If FILE has a line of a 1-process run of the same global grid it prints the
# speedups t(1) / t(N) and efficiencies t(1) / (N t(N)).
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

# FIXED DEFINITION, see the header: bytes in GB for ncell cells
a_eff_3d(ncell) = (2 * 2 + 1 + 3) * ncell * sizeof(Float64) / 1e9

const NREP_STEPS = 2    # repetitions of the real runs, the minimum is kept

function parse_size_3d(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) == 3 && !any(isnothing, parts) && all(>=(2), parts) ||
        error("cannot read the grid size \"$arg\", expected nxXnyXnz, e.g. 512x256x256")
    return Tuple(parts)
end

function parse_args(args, nprocs)
    sz, n2, k, out, steps, sync_kernels = (512, 256, 256), nothing, 10, nothing, true, false
    for arg in args
        if arg == "--no-steps"
            steps = false
        elseif arg == "--sync-kernels"
            sync_kernels = true
        elseif startswith(arg, "--n2=")
            n2 = parse(Int, arg[6:end])
        elseif startswith(arg, "--k=")
            k = parse(Int, arg[5:end])
        elseif startswith(arg, "--out=")
            out = arg[7:end]
        else
            sz = parse_size_3d(arg)
        end
    end
    n2 = something(n2, N1 + 500 * nprocs)
    n2 > N1 && (n2 - N1) % 10 == 0 ||
        error("--n2 must be larger than $N1 and n2 - $N1 a multiple of ndrel = 10")
    k >= 1 || error("--k must be at least 1")
    return sz, n2, k, out, steps, sync_kernels
end

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
const size_arg, n2, K, out, steps, sync_kernels = parse_args(ARGS, nprocs)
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

min_time_it(niter) =
    minimum(timed_run(nx, ny, nz, NT_P; fixed_iters(niter)...) for _ = 1:NREP)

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

# warm-up: compile the solver for both code paths, on the same layout
timed_run(16dimx, 16dimy, 16dimz, 2; fixed_iters(N1)...)
timed_run(16dimx, 16dimy, 16dimz, 2; verbose = true, log = tempname())

T_a = min_time_it(N1)
T_b = min_time_it(n2)
t_it = (T_b - T_a) / (NT_P * (n2 - N1))
T_eff = a_eff_3d(nx_l * ny_l * nz_l) / t_it

t_step, iters = NaN, NaN
if steps
    log_K, log_2K = tempname(), tempname()
    T_K = minimum(
        timed_run(nx, ny, nz, K; verbose = true, log = log_K) for _ = 1:NREP_STEPS
    )
    T_2K = minimum(
        timed_run(nx, ny, nz, 2K; verbose = true, log = log_2K) for _ = 1:NREP_STEPS
    )
    global t_step = (T_2K - T_K) / K
    if me == 0
        per_step = iterations_per_step(log_2K)
        length(per_step) == 2K || @warn "log has $(length(per_step)) steps, expected $(2K)"
        global iters = sum(per_step[(K+1):end]) / (length(per_step) - K)
    end
end

if me == 0
    println("CutCellNavierStokes 3D benchmark, scripts/benchmark_3d.jl")
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s\n", VERSION, Sys.MACHINE)
    println(provenance())
    println("sync_kernels = $sync_kernels, ndrel = 10, flow past the default ball")
    println("global grid $(nx)x$(ny)x$(nz), $nprocs process(es), layout $(dimx)x$(dimy)x$(dimz),")
    println("       block $(nx_l)x$(ny_l)x$(nz_l) per process")
    println("t_it:  eps_tol = 0, nchck > niter, min of $NREP runs per wall time, difference")
    println("       of nt = $NT_P runs with niter = $N1 and niter = $n2")
    println("T_eff = A_eff_3d / t_it per device, A_eff_3d = (2*2 + 1 + 3) * ncell_local * 8 B")
    println("       (P and search direction read+written, right-hand side read, three")
    println("       face-fraction arrays read)")
    println("t_step: default tolerance (eps_tol = 1e-6, niter = 50 nx, nchck = nx), verbose,")
    println("       (T(2K) - T(K)) / K for K = $K, min of $NREP_STEPS runs: mean over steps")
    println("       $(K + 1) to $(2K); iters: mean pressure iterations per step over them")
    t_it > 0 || @warn "non-positive time difference, results not usable" T_a T_b
    @printf(
        "%6s %8s %13s %10s %15s %12s %10s\n",
        "procs",
        "layout",
        "block",
        "t_it [ms]",
        "T_eff [GB/s]/GPU",
        "t_step [s]",
        "iters/step"
    )
    @printf(
        "%6d %8s %13s %10.4f %15.2f %12.4f %10.1f\n",
        nprocs,
        "$(dimx)x$(dimy)x$(dimz)",
        "$(nx_l)x$(ny_l)x$(nz_l)",
        1e3 * t_it,
        T_eff,
        t_step,
        iters
    )
    if out !== nothing
        # one line per run: procs dimx dimy dimz nx_l ny_l nz_l t_it t_step iters
        rows = isfile(out) ? [split(l) for l in readlines(out) if !isempty(strip(l))] : []
        dims_g = (nx, ny, nz)
        same(r) = all(parse(Int, r[1+i]) * parse(Int, r[4+i]) == dims_g[i] for i = 1:3)
        ref = findfirst(r -> r[1] == "1" && same(r), rows)
        if ref !== nothing
            t_it1, t_step1 = parse.(Float64, rows[ref][8:9])
            @printf(
                "speedup vs 1 process: pressure iteration %.2f, time step %.2f\n",
                t_it1 / t_it,
                t_step1 / t_step
            )
            @printf(
                "efficiency vs 1 process: pressure iteration %.3f, time step %.3f\n",
                t_it1 / (nprocs * t_it),
                t_step1 / (nprocs * t_step)
            )
        end
        open(out, "a") do io
            println(io, "$nprocs $dimx $dimy $dimz $nx_l $ny_l $nz_l $t_it $t_step $iters")
        end
    end
end
