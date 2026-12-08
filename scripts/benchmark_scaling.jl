# Weak- and strong-scaling benchmark of the 2D solver on MPI processes, one device each.
#
#     srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l] [--variants=a,b]
#          [--niter=N] [--nt=N] [--time=S] [--out=FILE]
#     srun -n N julia --project=. scripts/benchmark_scaling.jl --global [nxXny] [...]
#     mpiexecjl -n N julia --project=. scripts/benchmark_scaling.jl 256x256 --niter=100
#
# Weak scaling (default): a fixed block of cells per MPI process (and device), the global
# grid is the block times the process layout. The block defaults to 4096x4096.
#
# Strong scaling (`--global`): the size is the global grid, which is split into equal
# blocks, one per process. The grid defaults to 16384x16384, and must be divisible by the
# layout. The layout is chosen by MPI_Dims_create in both modes (e.g. 2 x 1 for 2
# processes, 2 x 2 for 4, 4 x 2 for 8, 4 x 4 for 16).
#
# `--variants` names the variants of the solver to compare (default: default), from
# VARIANTS in scripts/benchmark_common.jl. They run one after the other in the same MPI
# job, so that drifts of the machine hit all of them alike.
#
# The timing is that of the course "Solving PDEs in parallel on GPUs with Julia", as in its
# multi-xPU solver: the solver times itself (src/timing.jl). Every measurement is one call
# of `navier_stokes_2d` with one warm-up step and `--nt` timed steps (default 10) of exactly
# `niter` pressure iterations each (eps_tol = 0, nchck > niter). Every process synchronises
# its device before and after every pressure solve; the times are the maxima over the
# processes, and
#
#     t_it  = t_pressure / niter_timed            time per pressure iteration
#     T_eff = A_eff / t_it per device,  A_eff = (2*2 + 3) * nx_l * ny_l * 8 B
#     t_out = (t_loop - t_pressure) / nt_timed    time per step outside the pressure loop
#
# `--niter` fixes the iterations per step; by default a short calibration run per variant
# chooses them so that the timed iterations take about `--time` seconds (default 10), a
# multiple of 10 and at least 100 (the calibration gives the same value on all processes,
# since the solver's times are maxima over them).
#
# Process 0 prints t_it, t_out and T_eff of one block, i.e. per device, and with
# `--out=FILE` appends a line per variant to FILE, in the format of SOLVER_COLUMNS in
# scripts/benchmark_common.jl. scripts/plot_benchmark.jl computes the efficiencies.
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

check_options(ARGS, ("--global",), ("variants", "niter", "nt", "time", "out"))

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)

const strong = "--global" in ARGS
const size_args = filter(a -> !startswith(a, "--"), ARGS)
length(size_args) <= 1 || error("more than one grid size given: $size_args")
const size_arg =
    isempty(size_args) ? (strong ? (16384, 16384) : (4096, 4096)) :
    parse_size(only(size_args))
const VARIANT_NAMES = parse_variants(ARGS)
const NITER_FIXED = option(ARGS, "niter", Int, nothing)
const nt_timed = option(ARGS, "nt", Int, 10)
const target = option(ARGS, "time", Float64, 10.0)
const out = option(ARGS, "out", String, nothing)
NITER_FIXED === nothing || NITER_FIXED >= 1 || error("--niter must be at least 1")
nt_timed >= 1 || error("--nt must be at least 1")
target > 0 || error("--time must be positive")

const dimx, dimy = MPI.Dims_create(nprocs, (0, 0))
if strong
    size_arg[1] % dimx == 0 && size_arg[2] % dimy == 0 || error(
        "global grid $(size_arg[1])x$(size_arg[2]) not divisible by the layout $(dimx)x$(dimy)",
    )
end
const nx_l, ny_l = strong ? (size_arg[1] ÷ dimx, size_arg[2] ÷ dimy) : size_arg
const nx, ny = dimx * nx_l, dimy * ny_l

# one call on all processes with nt steps of exactly niter pressure iterations; returns the
# solver's timings (maxima over the processes, equal on all of them)
function solver_run(nx, ny, nt, niter, flags)
    GC.gc()
    r = navier_stokes_2d(;
        nx,
        ny,
        nt,
        fixed_iters(niter)...,
        dimx,
        dimy,
        flags...,
        do_vis = false,
        verbose = false,
    )
    perf = MPI.bcast(me == 0 ? r.perf : nothing, comm; root = 0)
    me == 0 &&
        !(all(isfinite, r.Vx) && all(isfinite, r.Vy) && all(isfinite, r.P)) &&
        error("non-finite fields for nx = $nx, ny = $ny, nt = $nt, niter = $niter")
    return perf
end

BLAS.set_num_threads(1)

# warm-up: compile the solver for every variant, on the same layout, with blocks wide
# enough for the hidden exchange
for v in VARIANT_NAMES
    solver_run(64dimx, 64dimy, nt_total(1), 10, VARIANTS[v])
end

if me == 0
    println(
        "CutCellNavierStokes ",
        strong ? "strong" : "weak",
        "-scaling benchmark, scripts/benchmark_scaling.jl",
    )
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s, %d thread(s)\n", VERSION, Sys.MACHINE, Threads.nthreads())
    println(provenance())
    for v in VARIANT_NAMES
        println("variant $v: ", join(("$k = $x" for (k, x) in pairs(VARIANTS[v])), ", "))
    end
    println(
        strong ?
        "strong scaling: global grid $(nx)x$(ny) fixed, split into $nprocs blocks" :
        "weak scaling: block $(nx_l)x$(ny_l) per process fixed",
    )
    print_method(;
        nt_timed,
        a_eff_text = "per device, A_eff = (2*2 + 3) * nx_l * ny_l * 8 B",
    )
    println(
        "times: maxima over the processes; niter ",
        NITER_FIXED === nothing ? "calibrated per variant for about $target s" :
        "= $NITER_FIXED",
    )
    @printf(
        "%-14s %6s %6s %11s %11s %6s %10s %15s %11s\n",
        "variant",
        "procs",
        "layout",
        "block",
        "global",
        "niter",
        "t_it [ms]",
        "T_eff [GB/s]/dev",
        "t_out [ms]"
    )
end
const HEADER = me == 0 ? record_header("benchmark_scaling.jl") : String[]

for v in VARIANT_NAMES
    flags = VARIANTS[v]
    niter =
        NITER_FIXED !== nothing ? NITER_FIXED :
        calibrate_niter((nt, n) -> solver_run(nx, ny, nt, n, flags), nt_timed, target)
    perf = solver_run(nx, ny, nt_total(nt_timed), niter, flags)
    me == 0 || continue
    @printf(
        "%-14s %6d %6s %11s %11s %6d %10.4f %15.2f %11.4f\n",
        v,
        nprocs,
        "$(dimx)x$(dimy)",
        "$(nx_l)x$(ny_l)",
        "$(nx)x$(ny)",
        niter,
        1e3 * perf.t_it,
        perf.T_eff,
        1e3 * perf.t_out
    )
    flush(stdout)
    out === nothing || append_record(
        out,
        HEADER,
        SOLVER_COLUMNS,
        (
            job_id(),
            v,
            nprocs,
            dimx,
            dimy,
            Threads.nthreads(),
            nx_l,
            ny_l,
            niter,
            perf.nt_timed,
            perf.t_it,
            perf.t_out,
        ),
    )
end
