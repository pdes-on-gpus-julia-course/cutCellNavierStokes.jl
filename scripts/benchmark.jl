# Benchmark of the 2D solver, or with `--3d` of the 3D solver, on one device: time per
# pressure iteration, cost of a time step outside the pressure loop and effective memory
# throughput of the pressure iteration, on the backend selected for the package (Threads or
# CUDA, see the documentation).
#
#     julia --project=. [--threads=N,0] scripts/benchmark.jl [--3d] [nx ...]
#          [--variants=a,b] [--niter=N] [--nt=N] [--time=S] [--out=FILE]
#
# Without sizes a sweep with ny = nx / 2 from 64 to 2048 is run, in 3D with ny = nz = nx / 2
# from 32 to 512; sizes given as `nx` (then ny = nx / 2, in 3D also nz = nx / 2), `nx`x`ny`
# (e.g. `512x256`) or in 3D `nx`x`ny`x`nz` (e.g. `512x256x256`) replace the sweep.
# `--variants` names the
# variants of the solver to compare (default: default), from VARIANTS in
# scripts/benchmark_common.jl; for every grid they run back to back, so that drifts of the
# machine hit all of them alike.
#
# The timing is that of the course "Solving PDEs in parallel on GPUs with Julia": the solver
# times itself (src/timing.jl). Every measurement is one call of `navier_stokes_2d` (or
# `navier_stokes_3d`) with one warm-up step and `--nt` timed steps (default 10) of exactly
# `niter` pressure iterations each (eps_tol = 0, nchck > niter). The device is synchronised
# before and after every pressure solve, and
#
#     t_it  = t_pressure / niter_timed            time per pressure iteration
#     T_eff = A_eff / t_it,  A_eff = (2*2 + 3) * nx * ny * 8 B
#                            (3D: A_eff = (2*2 + 1 + 3) * nx * ny * nz * 8 B)
#     t_out = (t_loop - t_pressure) / nt_timed    time per step outside the pressure loop
#
# t_it includes the update of the acceleration parameter every ndrel = 10 iterations (two
# global dot products), as in the course's multi-xPU solver. `--niter` fixes the iterations
# per step; by default they are chosen per grid and variant by a short calibration run so
# that the timed iterations take about `--time` seconds (default 5), rounded up to a
# multiple of 10 and at least 100. break-even = t_out / t_it is the number of pressure
# iterations per step at which the loop costs as much as the rest of the step.
#
# With `--out=FILE` a line per measurement is appended to FILE, in the format of
# SOLVER_COLUMNS (3D: SOLVER_COLUMNS_3D) in scripts/benchmark_common.jl (procs = 1,
# threads = Julia threads).
#
# BLAS runs on one thread: `dot` is the only BLAS call of the solver on the CPU (two calls
# every ndrel = 10 pressure iterations), and OpenBLAS threads next to the Julia threads of
# the kernels made a pressure iteration up to 25 times slower. On the GPU `dot` runs in
# cuBLAS and the BLAS setting has no effect.
using CutCellNavierStokes
using LinearAlgebra
using Printf

include("benchmark_common.jl")

const NX_SWEEP = (64, 128, 256, 512, 1024, 2048)
const NX_SWEEP_3D = (32, 64, 128, 256, 512)

check_options(ARGS, ("--3d",), ("variants", "niter", "nt", "time", "out"))
const IS_3D = "--3d" in ARGS
const VARIANT_NAMES = parse_variants(ARGS)
const NITER_FIXED = option(ARGS, "niter", Int, nothing)
const NT_TIMED = option(ARGS, "nt", Int, 10)
const TARGET = option(ARGS, "time", Float64, 5.0)
const OUT = option(ARGS, "out", String, nothing)
NITER_FIXED === nothing || NITER_FIXED >= 1 || error("--niter must be at least 1")
NT_TIMED >= 1 || error("--nt must be at least 1")
TARGET > 0 || error("--time must be positive")
size_args = filter(a -> !startswith(a, "--"), ARGS)
sizes = if IS_3D
    isempty(size_args) ? [(nx, div(nx, 2), div(nx, 2)) for nx in NX_SWEEP_3D] :
    parse_size_3d.(size_args)
else
    isempty(size_args) ? [(nx, div(nx, 2)) for nx in NX_SWEEP] : parse_size.(size_args)
end
const ONE_PROCESS = IS_3D ? (1, 1, 1) : (1, 1)

# one call with nt steps of exactly niter pressure iterations on the grid n (nx, ny) or
# (nx, ny, nz); returns the solver's timings
function solver_run(n, nt, niter, flags)
    GC.gc()
    r = run_solver(
        n,
        ONE_PROCESS;
        nt,
        fixed_iters(niter)...,
        flags...,
        do_vis = false,
        verbose = false,
    )
    fields_finite(r) ||
        error("non-finite fields for the grid $(join(n, 'x')), nt = $nt, niter = $niter")
    return r.perf
end

BLAS.set_num_threads(1)

# warm-up: compile the solver for every variant
for v in VARIANT_NAMES
    solver_run(IS_3D ? (16, 8, 8) : (32, 16), nt_total(1), 10, VARIANTS[v])
end

println("CutCellNavierStokes ", IS_3D ? "3D" : "2D", " benchmark, scripts/benchmark.jl")
println("backend: ", CutCellNavierStokes.backend_info())
@printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
println(provenance())
@printf(
    "Julia threads: %d (+ %d interactive), BLAS threads: %d\n",
    Threads.nthreads(),
    Threads.nthreads(:interactive),
    BLAS.get_num_threads()
)
for v in VARIANT_NAMES
    println("variant $v: ", join(("$k = $x" for (k, x) in pairs(VARIANTS[v])), ", "))
end
print_method(;
    nt_timed = NT_TIMED,
    a_eff_text = IS_3D ? "A_eff = (2*2 + 1 + 3) * nx * ny * nz * 8 B" :
                 "A_eff = (2*2 + 3) * nx * ny * 8 B",
)
println(
    NITER_FIXED === nothing ?
    "niter: per grid and variant, about $TARGET s of timed pressure iterations" :
    "niter = $NITER_FIXED for all grids",
)
println("break-even = t_out / t_it: pressure iterations per step at which the loop costs")
println("       as much as the rest of the step")
println()
@printf(
    "%-14s %s %6s %4s %10s %12s %11s %11s\n",
    "variant",
    size_header(first(sizes)),
    "niter",
    "nt",
    "t_it [ms]",
    "T_eff [GB/s]",
    "t_out [ms]",
    "break-even"
)
const HEADER = record_header("benchmark.jl")
for n in sizes, v in VARIANT_NAMES
    flags = VARIANTS[v]
    niter =
        NITER_FIXED !== nothing ? NITER_FIXED :
        calibrate_niter((nt, k) -> solver_run(n, nt, k, flags), NT_TIMED, TARGET)
    perf = solver_run(n, nt_total(NT_TIMED), niter, flags)
    (; t_it, t_out, T_eff) = perf
    @printf(
        "%-14s %s %6d %4d %10.4f %12.2f %11.4f %11.1f\n",
        v,
        size_columns(n),
        niter,
        perf.nt_timed,
        1e3 * t_it,
        T_eff,
        1e3 * t_out,
        t_out / t_it
    )
    flush(stdout)
    OUT === nothing ||
        append_record(OUT, HEADER, solver_record(v, 1, ONE_PROCESS, n, niter, perf)...)
end
