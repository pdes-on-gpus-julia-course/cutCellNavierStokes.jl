# Weak-scaling benchmark of the solver: a fixed block of cells per MPI process (and device),
# the global grid is the block times the process layout.
#
#     srun -n N julia --project=. scripts/benchmark_weak_scaling.jl [nx_lXny_l] [--n2=N]
#          [--nt2=N] [--out=FILE] [--no-hide-comm] [--sync-kernels] [--no-event-wait] [--igg-halo]
#     mpiexecjl -n N julia --project=. scripts/benchmark_weak_scaling.jl 256x256 --n2=110
#
# The local block defaults to 4096x4096; the layout is chosen by MPI_Dims_create (e.g.
# 2 x 2 for 4 processes, 4 x 2 for 8, 4 x 4 for 16). The times come from differences of
# wall times of whole calls of `navier_stokes_2d`, as in scripts/benchmark.jl (see there
# for the model):
#
#     t_it  = (T(NT_P, n2) - T(NT_P, N1)) / (NT_P * (n2 - N1))     per pressure iteration
#     t_out = (T(nt2, 0) - T(NT1, 0)) / (nt2 - NT1)                 per step, outside it
#
# The per-call cost cancels in the differences: setup, and here also gathering the fields
# on process 0 at the end of the call. The iteration and step counts n2 and nt2 (defaults
# 1010 and 202, for a GH200 and the default block) are set so that the differences are
# several seconds, well above the jitter of the per-call cost. Every call starts and ends
# with an MPI barrier, and its wall time is the maximum over the processes.
#
# Process 0 prints t_it, t_out and T_eff = A_eff / t_it of one block, i.e. per device. With
# `--out=FILE` it also appends a line with these numbers to FILE, and if FILE has a line of
# a 1-process run with the same block, it prints the weak-scaling efficiencies
# t_it(1) / t_it(N) and t_out(1) / t_out(N).
#
# `--no-hide-comm` runs the solver with `hide_comm = false`: the halo exchange of the
# pressure then waits for the whole pressure update instead of overlapping with it.
# `--sync-kernels` waits for every kernel, as the solver did before. `--no-event-wait` waits
# for the whole GPU before the hidden pressure update (`event_wait = false`). `--igg-halo`
# exchanges the pressure halo with update_halo! of ImplicitGlobalGrid (`direct_halo =
# false`). Together the flags reproduce earlier stages of the solver
# (scripts/sbatch_daint_stages.sh).
using CutCellNavierStokes
using LinearAlgebra
using Printf
import MPI

include("benchmark_common.jl")

function parse_args(args)
    nx_l, ny_l, n2, nt2, out = 4096, 4096, 1010, 202, nothing
    hide_comm, sync_kernels, event_wait, direct_halo = true, false, true, true
    for arg in args
        if arg == "--no-hide-comm"
            hide_comm = false
        elseif arg == "--sync-kernels"
            sync_kernels = true
        elseif arg == "--no-event-wait"
            event_wait = false
        elseif arg == "--igg-halo"
            direct_halo = false
        elseif startswith(arg, "--n2=")
            n2 = parse(Int, arg[6:end])
        elseif startswith(arg, "--nt2=")
            nt2 = parse(Int, arg[7:end])
        elseif startswith(arg, "--out=")
            out = arg[7:end]
        else
            nx_l, ny_l = parse_size(arg)
        end
    end
    n2 > N1 && (n2 - N1) % 10 == 0 ||
        error("--n2 must be larger than $N1 and n2 - $N1 a multiple of ndrel = 10")
    nt2 > NT1 || error("--nt2 must be larger than $NT1")
    return nx_l, ny_l, n2, nt2, out, hide_comm, sync_kernels, event_wait, direct_halo
end

MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
const nx_l, ny_l, n2, nt2, out, hide_comm, sync_kernels, event_wait, direct_halo =
    parse_args(ARGS)
const dimx, dimy = MPI.Dims_create(nprocs, (0, 0))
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
    println("CutCellNavierStokes weak-scaling benchmark, scripts/benchmark_weak_scaling.jl")
    println("backend: ", CutCellNavierStokes.backend_info())
    @printf("Julia %s, %s\n", VERSION, Sys.MACHINE)
    println(provenance())
    println("eps_tol = 0, nchck > niter, ndrel = 10, min of $NREP runs per wall time")
    println(
        "hide_comm = $hide_comm, sync_kernels = $sync_kernels, event_wait = $event_wait, direct_halo = $direct_halo",
    )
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
        ref = findfirst(r -> r[1] == "1" && r[4:5] == ["$nx_l", "$ny_l"], rows)
        if ref !== nothing
            t_it1, t_out1 = parse.(Float64, rows[ref][6:7])
            @printf(
                "weak-scaling efficiency vs 1 process: pressure iteration %.3f, rest of the step %.3f\n",
                t_it1 / t_it,
                t_out1 / t_out
            )
        end
        open(out, "a") do io
            println(io, "$nprocs $dimx $dimy $nx_l $ny_l $t_it $t_out")
        end
    end
end
