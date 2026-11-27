# CPU benchmark of the solver for several thread counts: time per pressure iteration, cost
# of a time step outside the pressure loop and effective memory throughput of the pressure
# iteration.
#
#     julia --project=. scripts/benchmark.jl [--threads=1,2,4] [nx ...]
#     julia --project=. -t 4 scripts/benchmark.jl --worker [nx ...]   # one thread count only
#
# Without size arguments a sweep with ny = nx / 2 is run; sizes given as `nx` (then
# ny = nx / 2) or `nx`x`ny` (e.g. `512x256`) on the command line replace the sweep. Without
# `--threads` the thread counts are the powers of two up to `Sys.CPU_THREADS` and
# `Sys.CPU_THREADS` itself.
#
# The number of Julia threads is fixed at start-up, so the script starts one worker process
# (`--worker`) per thread count, prints its table and finally a summary of the speedups
# relative to the smallest thread count. Setting `JULIA_EXCLUSIVE=1` pins the threads to
# cores, which makes the timings more reproducible; the workers inherit the environment.
#
# The solver has no internal timers, so the costs are taken from wall times of whole
# calls of `navier_stokes_2d`. With `eps_tol = 0` the convergence test never fires and
# every time step runs exactly `niter` pressure iterations; with `nchck > niter` the only
# convergence check is the one at `iter == 1`. The wall time of a call is then
#
#     T(nt, niter) = t_setup + nt * (t_out + c_1 + niter * t_it)
#
# with `t_setup` the per-call cost (grid, face fractions, allocation), `t_out` the
# per-step cost outside the pressure loop (time-step reductions, viscous and advection
# steps, velocity correction, divergence) and `c_1` the extra check at `iter == 1`. Hence
#
#     t_it  = (T(nt, n2) - T(nt, n1)) / (nt * (n2 - n1))
#     t_out = (T(nt2, 0) - T(nt1, 0)) / (nt2 - nt1)    (niter = 0: loop body never runs)
#
# `n1` and `n2` are multiples of `ndrel = 10`, so the two dot products of every 10th
# iteration enter `t_it` in their true proportion; `c_1` cancels in the difference. With
# the default settings the residual is also checked every `nchck = nx` iterations: one
# extra reduction per nx iterations, not included here (negligible). The niter = 0 runs
# are not a physical simulation (the velocity is never projected); they only time the
# code outside the loop, whose cost does not depend on the field values. Each wall time is
# the minimum over `NREP` repetitions, after warm-up calls that compile everything.
#
# The kernels run on the ParallelStencil Threads backend; the remaining broadcasts
# (boundary fluxes, ghost cells, velocity correction, ...) are serial. BLAS is set to the
# number of Julia threads: `dot` is the only BLAS call of the solver, so it uses the same
# cores as the kernels.
using CutCellNavierStokes
using LinearAlgebra
using Printf

# Effective memory access of one pressure iteration in GB. FIXED DEFINITION, keep it
# identical in all later versions so that T_eff stays comparable: P and DP are read and
# written (2 * 2), the right-hand side and the two face-fraction arrays omega_x, omega_y
# are read (3), each nx * ny Float64 values. This is the minimum a pressure iteration has
# to access, not what this implementation accesses (it also writes qx, qy, RP, ZP and
# reads Vx, Vy, QP), so T_eff is a normalised speed, not the memory traffic of the CPU.
a_eff(nx, ny) = (2 * 2 + 3) * nx * ny * sizeof(Float64) / 1e9

const NX_SWEEP = (64, 128, 256, 512, 1024, 2048)
const NREP = 3          # repetitions per measurement, the minimum is kept
const NT_P = 4          # time steps of the runs with pressure iterations
const N1 = 10           # pressure iterations of the shorter run (multiple of ndrel = 10)
const NT1 = 2           # time steps of the shorter run without pressure iterations

# iteration and step counts scaled with the grid size, so that each timed difference is
# between about 0.1 s and a few seconds (about 5 ns per cell and iteration, 25 ns per cell
# and step)
n2_for(ncell) = N1 + 10 * clamp(round(Int, 2e7 / (ncell * NT_P)), 4, 2000)
nt2_for(ncell) = NT1 + clamp(round(Int, 1.6e7 / ncell), 4, 2000)

function timed_run(nx, ny, nt, niter)
    GC.gc()
    t0 = time_ns()
    r = navier_stokes_2d(;
        nx,
        ny,
        nt,
        niter,
        eps_tol = 0.0,
        nchck = niter + 1,
        do_vis = false,
        verbose = false,
    )
    t = (time_ns() - t0) / 1e9
    all(isfinite, r.Vx) && all(isfinite, r.Vy) && all(isfinite, r.P) ||
        error("non-finite fields for nx = $nx, ny = $ny, nt = $nt, niter = $niter")
    return t
end

min_time(nx, ny, nt, niter) = minimum(timed_run(nx, ny, nt, niter) for _ = 1:NREP)

function parse_size(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) in (1, 2) && !any(isnothing, parts) ||
        error("cannot read the grid size \"$arg\", expected nx or nxXny, e.g. 512x256")
    nx = parts[1]
    ny = length(parts) == 1 ? div(nx, 2) : parts[2]
    nx >= 2 && ny >= 1 || error("grid size \"$arg\": need nx >= 2 and ny >= 1")
    return nx, ny
end

function parse_threads(arg)
    counts = tryparse.(Int, split(arg, ','))
    !any(isnothing, counts) && all(>(0), counts) ||
        error("cannot read the thread counts \"$arg\", expected e.g. --threads=1,2,4")
    return sort(unique(counts))
end

function default_threads()
    counts = [2^k for k = 0:floor(Int, log2(Sys.CPU_THREADS))]
    Sys.CPU_THREADS in counts || push!(counts, Sys.CPU_THREADS)
    return counts
end

# measurement for the thread count of this process
function run_worker(sizes)
    blas_threads_default = BLAS.get_num_threads()
    BLAS.set_num_threads(Threads.nthreads())

    # warm-up: compile the solver for both code paths
    timed_run(32, 16, 2, N1)
    timed_run(32, 16, 2, 0)

    println("CutCellNavierStokes CPU benchmark, scripts/benchmark.jl")
    @printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
    @printf(
        "Julia threads: %d (ParallelStencil Threads backend, remaining broadcasts serial), BLAS threads: %d (set here, default %d)\n",
        Threads.nthreads(),
        BLAS.get_num_threads(),
        blas_threads_default
    )
    println("eps_tol = 0, nchck > niter, ndrel = 10, min of $NREP runs per wall time")
    println("t_it:  difference of nt = $NT_P runs with niter = $N1 and niter = n2")
    println("t_out: difference of niter = 0 runs with nt = $NT1 and nt = nt2")
    println("T_eff = A_eff / t_it, A_eff = (2*2 + 3) * nx * ny * 8 B")
    println(
        "break-even = t_out / t_it: pressure iterations per step at which the loop costs",
    )
    println("       as much as the rest of the step")
    println("setup: per-call cost (grid, face fractions, allocation),")
    println("       T(nt = $NT1, niter = 0) - $NT1 t_out")
    println(
        "fit:   (setup + nt (t_out + niter t_it)) / measured wall time of the nt = $NT_P,",
    )
    println("       niter = $N1 run; the check at iter == 1 is not in the model")
    println()
    @printf(
        "%5s %5s %6s %5s %10s %12s %11s %11s %11s %6s\n",
        "nx",
        "ny",
        "n2",
        "nt2",
        "t_it [ms]",
        "T_eff [GB/s]",
        "t_out [ms]",
        "break-even",
        "setup [ms]",
        "fit"
    )
    for (nx, ny) in sizes
        ncell = nx * ny
        n2 = n2_for(ncell)
        nt2 = nt2_for(ncell)
        T_a = min_time(nx, ny, NT_P, N1)
        T_b = min_time(nx, ny, NT_P, n2)
        T_c = min_time(nx, ny, NT1, 0)
        T_d = min_time(nx, ny, nt2, 0)
        t_it = (T_b - T_a) / (NT_P * (n2 - N1))
        t_out = (T_d - T_c) / (nt2 - NT1)
        t_setup = T_c - NT1 * t_out
        # timing noise can make a difference of two wall times zero or negative
        t_it > 0 && t_out > 0 ||
            @warn "non-positive time difference, row not usable" nx ny T_a T_b T_c T_d
        T_eff = t_it > 0 ? a_eff(nx, ny) / t_it : NaN
        break_even = t_it > 0 ? t_out / t_it : NaN
        # consistency of the linear model: predicted / measured wall time of the run (NT_P, N1)
        fit = (t_setup + NT_P * (t_out + N1 * t_it)) / T_a
        @printf(
            "%5d %5d %6d %5d %10.4f %12.2f %11.4f %11.1f %11.2f %6.3f\n",
            nx,
            ny,
            n2,
            nt2,
            1e3 * t_it,
            T_eff,
            1e3 * t_out,
            break_even,
            1e3 * t_setup,
            fit
        )
    end
    return
end

# one worker process per thread count, then a summary of the speedups
function run_driver(threads, size_args)
    # (nx, ny) => thread count => (t_it, t_out) in ms
    results = Dict{Tuple{Int,Int},Dict{Int,Tuple{Float64,Float64}}}()
    for n in threads
        println("=== $n thread", n == 1 ? "" : "s", " ===")
        cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t $n $(@__FILE__) --worker $size_args`
        open(cmd, "r") do io
            for line in eachline(io)
                println(line)
                # result rows: 10 numeric columns, starting with nx and ny
                fields = split(line)
                length(fields) == 10 || continue
                vals = tryparse.(Float64, fields)
                any(isnothing, vals) && continue
                key = (Int(vals[1]), Int(vals[2]))
                get!(results, key, Dict{Int,Tuple{Float64,Float64}}())[n] =
                    (vals[5], vals[7])
            end
        end
        println()
    end

    nref = first(threads)
    println(
        "=== summary: speedup S = t(",
        nref,
        " thread",
        nref == 1 ? "" : "s",
        ") / t(n), efficiency E = S * ",
        nref,
        " / n ===",
    )
    @printf(
        "%5s %5s %4s %10s %8s %6s %11s %8s\n",
        "nx",
        "ny",
        "n",
        "t_it [ms]",
        "S_it",
        "E_it",
        "t_out [ms]",
        "S_out"
    )
    for key in sort(collect(keys(results)))
        rows = results[key]
        haskey(rows, nref) || continue
        it_ref, out_ref = rows[nref]
        for n in threads
            haskey(rows, n) || continue
            t_it, t_out = rows[n]
            S_it = it_ref / t_it
            @printf(
                "%5d %5d %4d %10.4f %8.2f %6.2f %11.4f %8.2f\n",
                key[1],
                key[2],
                n,
                t_it,
                S_it,
                S_it * nref / n,
                t_out,
                out_ref / t_out
            )
        end
    end
    return
end

worker = "--worker" in ARGS
thread_args = filter(a -> startswith(a, "--threads="), ARGS)
size_args = filter(a -> !startswith(a, "--"), ARGS)
unknown = filter(
    a -> startswith(a, "--") && a != "--worker" && !startswith(a, "--threads="),
    ARGS,
)
isempty(unknown) || error("unknown options: $(join(unknown, ", "))")

sizes = isempty(size_args) ? [(nx, div(nx, 2)) for nx in NX_SWEEP] : parse_size.(size_args)

if worker
    run_worker(sizes)
else
    threads =
        isempty(thread_args) ? default_threads() :
        parse_threads(chop(last(thread_args); head = length("--threads="), tail = 0))
    run_driver(threads, size_args)
end
