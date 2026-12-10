# Weak- and strong-scaling benchmark of the 2D solver, or with `--3d` of the 3D solver, on
# MPI processes, one device each.
#
#     srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l] [--variants=a,b]
#          [--niter=N] [--nt=N] [--time=S] [--out=FILE]
#     srun -n N julia --project=. scripts/benchmark_scaling.jl --global [nxXny] [...]
#     srun -n N julia --project=. scripts/benchmark_scaling.jl --3d [--global] [nxXnyXnz]
#          [...]
#     mpiexecjl -n N julia --project=. scripts/benchmark_scaling.jl 256x256 --niter=100
#
# Weak scaling (default): a fixed block of cells per MPI process (and device), the global
# grid is the block times the process layout. The block defaults to 4096x4096, in 3D to
# 256x256x256 (the same number of cells).
#
# Strong scaling (`--global`): the size is the global grid, which is split into equal
# blocks, one per process. The grid defaults to 16384x16384, in 3D to 512x256x256 (the grid
# of the 3D videos), and must be divisible by the layout. The layout is chosen by
# MPI_Dims_create in both modes (e.g. 2 x 1 for 2 processes, 2 x 2 for 4, 4 x 2 for 8, 4 x 4
# for 16; in 3D 2 x 2 x 2 for 8, 4 x 2 x 2 for 16).
#
# `--variants` names the variants of the solver to compare (default: default), from
# VARIANTS in scripts/benchmark_common.jl. They run one after the other in the same MPI
# job, so that drifts of the machine hit all of them alike.
#
# The timing is that of the course "Solving PDEs in parallel on GPUs with Julia", as in its
# multi-xPU solver: the solver times itself (src/timing.jl). Every measurement is one call
# of `navier_stokes_2d` (or `navier_stokes_3d`) with one warm-up step and `--nt` timed steps
# (default 10) of exactly `niter` pressure iterations each (eps_tol = 0, nchck > niter).
# Every process synchronises its device before and after every pressure solve; the times
# are the maxima over the processes, and
#
#     t_it  = t_pressure / niter_timed            time per pressure iteration
#     T_eff = A_eff / t_it per device,  A_eff = (2*2 + 3) * nx_l * ny_l * 8 B
#                            (3D: A_eff = (2*2 + 1 + 3) * nx_l * ny_l * nz_l * 8 B)
#     t_out = (t_loop - t_pressure) / nt_timed    time per step outside the pressure loop
#
# `--niter` fixes the iterations per step; by default a short calibration run per variant
# chooses them so that the timed iterations take about `--time` seconds (default 10), a
# multiple of 10 and at least 100 (the calibration gives the same value on all processes,
# since the solver's times are maxima over them).
#
# Process 0 prints t_it, t_out and T_eff of one block, i.e. per device, and with
# `--out=FILE` appends a line per variant to FILE, in the format of SOLVER_COLUMNS (3D:
# SOLVER_COLUMNS_3D) in scripts/benchmark_common.jl. scripts/plot_benchmark.jl computes the
# efficiencies of the 2D runs.
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

check_options(ARGS, ("--global", "--3d"), ("variants", "niter", "nt", "time", "out"))

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)

const strong = "--global" in ARGS
const IS_3D = "--3d" in ARGS
const size_args = filter(a -> !startswith(a, "--"), ARGS)
length(size_args) <= 1 || error("more than one grid size given: $size_args")
const size_arg = if IS_3D
    isempty(size_args) ? (strong ? (512, 256, 256) : (256, 256, 256)) :
    parse_size_3d(only(size_args))
else
    isempty(size_args) ? (strong ? (16384, 16384) : (4096, 4096)) :
    parse_size(only(size_args))
end
const VARIANT_NAMES = parse_variants(ARGS)
const NITER_FIXED = option(ARGS, "niter", Int, nothing)
const nt_timed = option(ARGS, "nt", Int, 10)
const target = option(ARGS, "time", Float64, 10.0)
const out = option(ARGS, "out", String, nothing)
NITER_FIXED === nothing || NITER_FIXED >= 1 || error("--niter must be at least 1")
nt_timed >= 1 || error("--nt must be at least 1")
target > 0 || error("--time must be positive")

# process layout, block per process and global grid: (x, y) in 2D, (x, y, z) in 3D
const dims = Tuple(Int.(MPI.Dims_create(nprocs, ntuple(_ -> 0, length(size_arg)))))
if strong
    all(size_arg .% dims .== 0) || error(
        "global grid $(join(size_arg, 'x')) not divisible by the layout $(join(dims, 'x'))",
    )
end
const n_l = strong ? size_arg .÷ dims : size_arg
const n_g = dims .* n_l

# one call on all processes with nt steps of exactly niter pressure iterations on the
# global grid n; returns the solver's timings (maxima over the processes, equal on all of
# them)
function solver_run(n, nt, niter, flags)
    GC.gc()
    r = run_solver(
        n,
        dims;
        nt,
        fixed_iters(niter)...,
        flags...,
        do_vis = false,
        verbose = false,
    )
    perf = MPI.bcast(me == 0 ? r.perf : nothing, comm; root = 0)
    me == 0 &&
        !fields_finite(r) &&
        error("non-finite fields for the grid $(join(n, 'x')), nt = $nt, niter = $niter")
    return perf
end

BLAS.set_num_threads(1)

# warm-up: compile the solver for every variant, on the same layout, with blocks wide
# enough for the hidden exchange
const N_WARMUP = IS_3D ? (64, 16, 16) : (64, 64)
for v in VARIANT_NAMES
    solver_run(dims .* N_WARMUP, nt_total(1), 10, VARIANTS[v])
end

if me == 0
    println(
        "CutCellNavierStokes ",
        IS_3D ? "3D " : "2D ",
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
        "strong scaling: global grid $(join(n_g, 'x')) fixed, split into $nprocs blocks" :
        "weak scaling: block $(join(n_l, 'x')) per process fixed",
    )
    print_method(;
        nt_timed,
        a_eff_text = IS_3D ?
                     "per device, A_eff = (2*2 + 1 + 3) * nx_l * ny_l * nz_l * 8 B" :
                     "per device, A_eff = (2*2 + 3) * nx_l * ny_l * 8 B",
    )
    println(
        "times: maxima over the processes; niter ",
        NITER_FIXED === nothing ? "calibrated per variant for about $target s" :
        "= $NITER_FIXED",
    )
    @printf(
        "%-14s %6s %8s %13s %13s %6s %10s %15s %11s\n",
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
        calibrate_niter((nt, k) -> solver_run(n_g, nt, k, flags), nt_timed, target)
    perf = solver_run(n_g, nt_total(nt_timed), niter, flags)
    me == 0 || continue
    @printf(
        "%-14s %6d %8s %13s %13s %6d %10.4f %15.2f %11.4f\n",
        v,
        nprocs,
        join(dims, 'x'),
        join(n_l, 'x'),
        join(n_g, 'x'),
        niter,
        1e3 * perf.t_it,
        perf.T_eff,
        1e3 * perf.t_out
    )
    flush(stdout)
    out === nothing ||
        append_record(out, HEADER, solver_record(v, nprocs, dims, n_l, niter, perf)...)
end
