# Weak- and strong-scaling benchmark of the solver on MPI processes, one device each.
#
#     srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l] [--n2=N]
#          [--nt2=N] [--out=FILE] [--no-hide-comm] [--sync-kernels] [--no-event-wait] [--igg-halo]
#          [--no-fuse] [--no-fuse-update]
#     srun -n N julia --project=. scripts/benchmark_scaling.jl --global [nxXny] [--n2=N]
#          [--nt2=N] [--out=FILE] [--no-hide-comm] [--sync-kernels] [--no-event-wait] [--igg-halo]
#          [--no-fuse] [--no-fuse-update]
#     mpiexecjl -n N julia --project=. scripts/benchmark_scaling.jl 256x256 --n2=110
#
# Weak scaling (default): a fixed block of cells per MPI process (and device), the global
# grid is the block times the process layout. The block defaults to 4096x4096.
#
# Strong scaling (`--global`): the size is the global grid, which is split into equal
# blocks, one per process. The grid defaults to 16384x16384, and must be divisible by the
# layout. The layout is chosen by MPI_Dims_create in both modes (e.g. 2 x 1 for 2
# processes, 2 x 2 for 4, 4 x 2 for 8, 4 x 4 for 16).
#
# The times come from differences of wall times of whole calls of `navier_stokes_2d`, as in
# scripts/benchmark.jl (see there for the model):
#
#     t_it  = (T(NT_P, n2) - T(NT_P, N1)) / (NT_P * (n2 - N1))     per pressure iteration
#     t_out = (T(nt2, 0) - T(NT1, 0)) / (nt2 - NT1)                 per step, outside it
#
# The per-call cost cancels in the differences: setup, and here also gathering the fields
# on process 0 at the end of the call. The iteration and step counts n2 and nt2 are set so
# that the differences are several seconds, well above the jitter of the per-call cost.
# Defaults: n2 = 1010 and nt2 = 202 for weak scaling (a GH200 and the default block); for
# strong scaling they grow with the number of processes N, n2 = 10 + 1000 N and
# nt2 = 2 + 200 N, since the time per iteration shrinks about N-fold. Every call starts and
# ends with an MPI barrier, and its wall time is the maximum over the processes.
#
# Process 0 prints t_it, t_out and T_eff = A_eff / t_it of one block, i.e. per device. With
# `--out=FILE` it also appends a line with these numbers to FILE,
#
#     procs dimx dimy nx_l ny_l t_it t_out     (seconds)
#
# in both modes (the global grid is dimx * nx_l by dimy * ny_l). If FILE has a line of a
# 1-process run with the same block (weak) or the same global grid (strong), it prints the
# weak-scaling efficiencies t(1) / t(N), or the strong-scaling speedups t(1) / t(N) and
# efficiencies t(1) / (N t(N)), of t_it and t_out.
#
# `--no-hide-comm` runs the solver with `hide_comm = false`: the halo exchange of the
# pressure then waits for the whole pressure update instead of overlapping with it.
# `--sync-kernels` waits for every kernel, as the solver did before. `--no-event-wait` waits
# for the whole GPU before the hidden pressure update (`event_wait = false`). `--igg-halo`
# exchanges the pressure halo with update_halo! of ImplicitGlobalGrid (`direct_halo =
# false`). `--no-fuse` runs the three separate kernels (fluxes and residual) of the pressure
# iteration instead of the fused residual kernel (`fuse_kernels = false`). `--no-fuse-update`
# runs the pressure update and the search vector as separate kernels instead of fusing them
# into the residual kernel (`fuse_update = false`); `--no-fuse` implies it. Together the
# flags reproduce earlier stages of the solver (scripts/sbatch_daint_stages.sh).
#
# This script was called scripts/benchmark_weak_scaling.jl before strong scaling was added;
# the raw data of steps 4 to 9 on the performance page name it by that name.
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

function parse_args(args, nprocs)
    sz, n2, nt2, out, strong = nothing, nothing, nothing, nothing, false
    hide_comm, sync_kernels, event_wait, direct_halo = true, false, true, true
    fuse_kernels, fuse_update = true, true
    for arg in args
        if arg == "--global"
            strong = true
        elseif arg == "--no-hide-comm"
            hide_comm = false
        elseif arg == "--sync-kernels"
            sync_kernels = true
        elseif arg == "--no-event-wait"
            event_wait = false
        elseif arg == "--igg-halo"
            direct_halo = false
        elseif arg == "--no-fuse"
            fuse_kernels = false
        elseif arg == "--no-fuse-update"
            fuse_update = false
        elseif startswith(arg, "--n2=")
            n2 = parse(Int, arg[6:end])
        elseif startswith(arg, "--nt2=")
            nt2 = parse(Int, arg[7:end])
        elseif startswith(arg, "--out=")
            out = arg[7:end]
        else
            sz = parse_size(arg)
        end
    end
    sz = something(sz, strong ? (16384, 16384) : (4096, 4096))
    n2 = something(n2, strong ? N1 + 1000 * nprocs : 1010)
    nt2 = something(nt2, strong ? NT1 + 200 * nprocs : 202)
    n2 > N1 && (n2 - N1) % 10 == 0 ||
        error("--n2 must be larger than $N1 and n2 - $N1 a multiple of ndrel = 10")
    nt2 > NT1 || error("--nt2 must be larger than $NT1")
    fuse_update &= fuse_kernels
    return (;
        size_arg = sz,
        n2,
        nt2,
        out,
        strong,
        hide_comm,
        sync_kernels,
        event_wait,
        direct_halo,
        fuse_kernels,
        fuse_update,
    )
end

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
const ARGS_P = parse_args(ARGS, nprocs)
const size_arg, n2, nt2, out, strong =
    ARGS_P.size_arg, ARGS_P.n2, ARGS_P.nt2, ARGS_P.out, ARGS_P.strong
const hide_comm, sync_kernels, event_wait =
    ARGS_P.hide_comm, ARGS_P.sync_kernels, ARGS_P.event_wait
const direct_halo, fuse_kernels, fuse_update =
    ARGS_P.direct_halo, ARGS_P.fuse_kernels, ARGS_P.fuse_update
const dimx, dimy = MPI.Dims_create(nprocs, (0, 0))
if strong
    size_arg[1] % dimx == 0 && size_arg[2] % dimy == 0 || error(
        "global grid $(size_arg[1])x$(size_arg[2]) not divisible by the layout $(dimx)x$(dimy)",
    )
end
const nx_l, ny_l = strong ? (size_arg[1] ÷ dimx, size_arg[2] ÷ dimy) : size_arg
const nx, ny = dimx * nx_l, dimy * ny_l

# wall time of one call on all processes (maximum over the processes)
function timed_run(nx, ny, nt, niter)
    GC.gc()
    MPI.Barrier(comm)
    t0 = time_ns()
    r = navier_stokes_2d(;
        nx,
        ny,
        nt,
        niter,
        eps_tol = 0.0,
        nchck = niter + 1,
        dimx,
        dimy,
        hide_comm,
        sync_kernels,
        event_wait,
        direct_halo,
        fuse_kernels,
        fuse_update,
        do_vis = false,
        verbose = false,
    )
    MPI.Barrier(comm)
    t = MPI.Allreduce((time_ns() - t0) / 1e9, max, comm)
    me == 0 &&
        !(all(isfinite, r.Vx) && all(isfinite, r.Vy) && all(isfinite, r.P)) &&
        error("non-finite fields for nx = $nx, ny = $ny, nt = $nt, niter = $niter")
    return t
end

min_time(nt, niter) = minimum(timed_run(nx, ny, nt, niter) for _ = 1:NREP)

BLAS.set_num_threads(1)

# warm-up: compile the solver for both code paths, on the same layout
timed_run(32dimx, 16dimy, 2, N1)
timed_run(32dimx, 16dimy, 2, 0)

T_a = min_time(NT_P, N1)
T_b = min_time(NT_P, n2)
T_c = min_time(NT1, 0)
T_d = min_time(nt2, 0)
t_it = (T_b - T_a) / (NT_P * (n2 - N1))
t_out = (T_d - T_c) / (nt2 - NT1)
T_eff = a_eff(nx_l, ny_l) / t_it

if me == 0
    println(
        "CutCellNavierStokes ",
        strong ? "strong" : "weak",
        "-scaling benchmark, scripts/benchmark_scaling.jl",
    )
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s\n", VERSION, Sys.MACHINE)
    println(provenance())
    println("eps_tol = 0, nchck > niter, ndrel = 10, min of $NREP runs per wall time")
    println(
        "hide_comm = $hide_comm, sync_kernels = $sync_kernels, event_wait = $event_wait, direct_halo = $direct_halo, fuse_kernels = $fuse_kernels, fuse_update = $fuse_update",
    )
    println(
        strong ?
        "strong scaling: global grid $(nx)x$(ny) fixed, split into $nprocs blocks" :
        "weak scaling: block $(nx_l)x$(ny_l) per process fixed",
    )
    println("n2 = $n2, nt2 = $nt2")
    println("t_it:  difference of nt = $NT_P runs with niter = $N1 and niter = $n2")
    println("t_out: difference of niter = 0 runs with nt = $NT1 and nt = $nt2")
    println("T_eff = A_eff / t_it per device, A_eff = (2*2 + 3) * nx_l * ny_l * 8 B")
    t_it > 0 && t_out > 0 ||
        @warn "non-positive time difference, results not usable" T_a T_b T_c T_d
    @printf(
        "%6s %6s %11s %11s %10s %15s %11s\n",
        "procs",
        "layout",
        "block",
        "global",
        "t_it [ms]",
        "T_eff [GB/s]/GPU",
        "t_out [ms]"
    )
    @printf(
        "%6d %6s %11s %11s %10.4f %15.2f %11.4f\n",
        nprocs,
        "$(dimx)x$(dimy)",
        "$(nx_l)x$(ny_l)",
        "$(nx)x$(ny)",
        1e3 * t_it,
        T_eff,
        1e3 * t_out
    )
    if out !== nothing
        # one line per run: procs dimx dimy nx_l ny_l t_it t_out (seconds)
        rows = isfile(out) ? [split(l) for l in readlines(out) if !isempty(strip(l))] : []
        same(r) =
            strong ?
            parse(Int, r[2]) * parse(Int, r[4]) == nx &&
            parse(Int, r[3]) * parse(Int, r[5]) == ny : r[4:5] == ["$nx_l", "$ny_l"]
        ref = findfirst(r -> r[1] == "1" && same(r), rows)
        if ref !== nothing
            t_it1, t_out1 = parse.(Float64, rows[ref][6:7])
            if strong
                @printf(
                    "strong-scaling speedup vs 1 process: pressure iteration %.2f, rest of the step %.2f\n",
                    t_it1 / t_it,
                    t_out1 / t_out
                )
                @printf(
                    "strong-scaling efficiency vs 1 process: pressure iteration %.3f, rest of the step %.3f\n",
                    t_it1 / (nprocs * t_it),
                    t_out1 / (nprocs * t_out)
                )
            else
                @printf(
                    "weak-scaling efficiency vs 1 process: pressure iteration %.3f, rest of the step %.3f\n",
                    t_it1 / t_it,
                    t_out1 / t_out
                )
            end
        end
        open(out, "a") do io
            println(io, "$nprocs $dimx $dimy $nx_l $ny_l $t_it $t_out")
        end
    end
end
