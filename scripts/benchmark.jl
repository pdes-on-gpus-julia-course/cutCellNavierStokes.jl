# Benchmark of the solver: time per pressure iteration, cost of a time step outside the
# pressure loop and effective memory throughput of the pressure iteration, on the backend
# selected for the package (Threads or CUDA, see the README).
#
#     julia --project=. [--threads=N,0] scripts/benchmark.jl [nx ...]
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
# On a GPU the kernels run asynchronously to the host, but every `@parallel` launch of
# ParallelStencil synchronises at its end, the reductions return their value to the host and
# the solver copies the returned fields to the host, so the wall time of a call includes all
# GPU work of that call.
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

sizes = isempty(ARGS) ? [(nx, div(nx, 2)) for nx in NX_SWEEP] : parse_size.(ARGS)

BLAS.set_num_threads(1)

# warm-up: compile the solver for both code paths
timed_run(32, 16, 2, N1)
timed_run(32, 16, 2, 0)

println("CutCellNavierStokes benchmark, scripts/benchmark.jl")
println("backend: ", CutCellNavierStokes.backend_info())
@printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
@printf(
    "Julia threads: %d (+ %d interactive), BLAS threads: %d\n",
    Threads.nthreads(),
    Threads.nthreads(:interactive),
    BLAS.get_num_threads()
)
println("eps_tol = 0, nchck > niter, ndrel = 10, min of $NREP runs per wall time")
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
