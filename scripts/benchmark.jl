# Benchmark of the solver: time per pressure iteration, cost of a time step outside the
# pressure loop and effective memory throughput of the pressure iteration, on the backend
# selected for the package (Threads or CUDA, see the documentation).
#
#     julia --project=. [--threads=N,0] scripts/benchmark.jl [nx ...] [--sync-kernels]
#          [--no-fuse] [--no-fuse-update] [--n2=N] [--nt2=N] [--max-work=W]
#
# `--sync-kernels` waits for every kernel, as the solver did before asynchronous launches.
# `--no-fuse` runs the three separate kernels (fluxes and residual) of the pressure
# iteration instead of the fused residual kernel (`fuse_kernels = false`).
# `--no-fuse-update` runs the pressure update and the search vector as separate kernels
# (`fuse_update = false`); `--no-fuse` implies it.
# `--n2` and `--nt2` fix the iteration and step counts for all sizes (default: scaled with
# the grid size, see n2_for). On a GPU the scaled counts are too small: use e.g.
# --n2=10010 --nt2=5002 so that each timed difference is well above the per-call jitter.
# `--max-work=W` (e.g. 4e11) caps the work of a timed difference at W cells x iterations
# (steps), so that large grids stay affordable: n2 is lowered to at most
# N1 + 10 ceil(W / (ncell NT_P 10)) and nt2 to at most NT1 + ceil(W / (2 ncell)), but not
# below N1 + 40 and NT1 + 4. Small grids keep the counts above; on a GH200 4e11 gives about
# 20 s per difference at 16384 x 16384 (the per-call jitter is up to 1 s there: use 1.2e12
# for results within about 2 %). It only matters together with --n2 and --nt2: the default
# counts are far below the cap. The columns n2 and nt2 show the counts used.
#
# Without arguments a sweep with ny = nx / 2 is run; sizes given as `nx` (then ny = nx / 2)
# or `nx`x`ny` (e.g. `512x256`) on the command line replace the sweep.
#
# The solver has no internal timers, so the costs are taken from wall times of whole
# calls of `navier_stokes_2d`. With `eps_tol = 0` the convergence test never fires and
# every time step runs exactly `niter` pressure iterations; with `nchck > niter` the only
# convergence check is the one at `iter == 1`. The wall time of a call is then
#
#     T(nt, niter) = t_setup + nt * (t_out + c_1 + niter * t_it)
#
# with `t_setup` the per-call cost (grid, face fractions, allocation, copies between host
# and device), `t_out` the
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
# On a GPU the kernels run asynchronously, but each call ends by copying the fields to the
# host, so its wall time includes all of its GPU work.
#
# BLAS runs on one thread: `dot` is the only BLAS call of the solver on the CPU (two calls
# every ndrel = 10 pressure iterations), and with the Threads backend the package sets one
# BLAS thread when it is loaded. With OpenBLAS on several threads next to the Julia threads
# of the kernels, a pressure iteration became up to 25 times slower on the M1 Pro from
# 256 x 128 on (OpenBLAS threads dot from about 10^4 elements). On the GPU `dot` runs in
# cuBLAS and the BLAS setting has no effect.
using CutCellNavierStokes
using LinearAlgebra
using Printf

include("benchmark_common.jl")

const NX_SWEEP = (64, 128, 256, 512, 1024, 2048)

# iteration and step counts scaled with the grid size, so that each timed difference is
# between about 0.1 s and a few seconds (about 5 ns per cell and iteration, 25 ns per cell
# and step)
n2_for(ncell) = N1 + 10 * clamp(round(Int, 2e7 / (ncell * NT_P)), 4, 2000)
nt2_for(ncell) = NT1 + clamp(round(Int, 1.6e7 / ncell), 4, 2000)

# lower n2 and nt2 so that a timed difference is at most MAX_WORK cells x iterations
function cap_counts(n2, nt2, ncell)
    MAX_WORK === nothing && return n2, nt2
    n2_max = N1 + 10 * max(4, ceil(Int, MAX_WORK / (ncell * NT_P * 10)))
    nt2_max = NT1 + max(4, ceil(Int, MAX_WORK / (2 * ncell)))
    return min(n2, n2_max), min(nt2, nt2_max)
end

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
        sync_kernels = SYNC,
        fuse_kernels = FUSE,
        fuse_update = FUSE_UPDATE,
        do_vis = false,
        verbose = false,
    )
    t = (time_ns() - t0) / 1e9
    all(isfinite, r.Vx) && all(isfinite, r.Vy) && all(isfinite, r.P) ||
        error("non-finite fields for nx = $nx, ny = $ny, nt = $nt, niter = $niter")
    return t
end

min_time(nx, ny, nt, niter) = minimum(timed_run(nx, ny, nt, niter) for _ = 1:NREP)

const SYNC = "--sync-kernels" in ARGS
const FUSE = !("--no-fuse" in ARGS)
const FUSE_UPDATE = FUSE && !("--no-fuse-update" in ARGS)
function count_arg(name)
    i = findlast(startswith("--$name="), ARGS)
    return i === nothing ? nothing : parse(Int, split(ARGS[i], "=")[2])
end
const N2_FIXED, NT2_FIXED = count_arg("n2"), count_arg("nt2")
const MAX_WORK = let i = findlast(startswith("--max-work="), ARGS)
    i === nothing ? nothing : parse(Float64, split(ARGS[i], "=")[2])
end
MAX_WORK === nothing ||
    (isfinite(MAX_WORK) && MAX_WORK > 0) ||
    error("--max-work must be a positive number")
N2_FIXED === nothing ||
    (N2_FIXED > N1 && (N2_FIXED - N1) % 10 == 0) ||
    error("--n2 must be larger than $N1 and n2 - $N1 a multiple of ndrel = 10")
NT2_FIXED === nothing || NT2_FIXED > NT1 || error("--nt2 must be larger than $NT1")
size_args = filter(a -> !startswith(a, "--"), ARGS)
sizes = isempty(size_args) ? [(nx, div(nx, 2)) for nx in NX_SWEEP] : parse_size.(size_args)

BLAS.set_num_threads(1)

# warm-up: compile the solver for both code paths
timed_run(32, 16, 2, N1)
timed_run(32, 16, 2, 0)

println("CutCellNavierStokes benchmark, scripts/benchmark.jl")
println("backend: ", CutCellNavierStokes.backend_info())
@printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
println(provenance())
@printf(
    "Julia threads: %d (+ %d interactive), BLAS threads: %d\n",
    Threads.nthreads(),
    Threads.nthreads(:interactive),
    BLAS.get_num_threads()
)
println("eps_tol = 0, nchck > niter, ndrel = 10, min of $NREP runs per wall time")
println("sync_kernels = $SYNC, fuse_kernels = $FUSE, fuse_update = $FUSE_UPDATE")
MAX_WORK === nothing ||
    println("max-work = $MAX_WORK cells x iterations (steps) per timed difference")
println("t_it:  difference of nt = $NT_P runs with niter = $N1 and niter = n2")
println("t_out: difference of niter = 0 runs with nt = $NT1 and nt = nt2")
println("T_eff = A_eff / t_it, A_eff = (2*2 + 3) * nx * ny * 8 B")
println("break-even = t_out / t_it: pressure iterations per step at which the loop costs")
println("       as much as the rest of the step")
println("setup: per-call cost (grid, face fractions, allocation, host-device copies),")
println("       T(nt = $NT1, niter = 0) - $NT1 t_out")
println("fit:   (setup + nt (t_out + niter t_it)) / measured wall time of the nt = $NT_P,")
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
    n2, nt2 = cap_counts(
        something(N2_FIXED, n2_for(ncell)),
        something(NT2_FIXED, nt2_for(ncell)),
        ncell,
    )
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
