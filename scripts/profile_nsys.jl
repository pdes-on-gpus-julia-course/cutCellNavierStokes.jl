# Short run of the solver for a timeline in Nsight Systems, one MPI process per GPU (CUDA
# backend). Started by scripts/sbatch_nsys.sh, which records only between
# CUDA.Profile.start() and CUDA.Profile.stop():
#
#     sbatch scripts/sbatch_nsys.sh <stage> [nx_lXny_l]
#
# with a stage of scripts/sbatch_daint_stages.sh (keys of STAGES below, update-hidden is the
# solver default; the old names nohide and hide are sync-exposed and sync-hidden), and an
# optional block per GPU (default 4096x4096).
#
# A first call compiles the solver; the second call, which is recorded, makes NT time steps
# with NITER pressure iterations each on the block per GPU (eps_tol = 0,
# no convergence check, as in the benchmarks). The recorded call includes the set-up and
# the gathering of the fields at the end; the pressure iterations are the long regular part
# of the timeline in between.
using CutCellNavierStokes
using CUDA
import MPI

include("benchmark_common.jl")
const NT, NITER = 2, 30

# keyword values of each stage, in the order of the optimisation steps
stage(
    sync_kernels,
    hide_comm,
    event_wait,
    direct_halo,
    fuse_kernels = false,
    fuse_update = false,
) = (; sync_kernels, hide_comm, event_wait, direct_halo, fuse_kernels, fuse_update)
const STAGES = Dict(
    "sync-exposed" => stage(true, false, false, false),
    "sync-hidden" => stage(true, true, false, false),
    "async-exposed" => stage(false, false, false, false),
    "async-hidden" => stage(false, true, false, false),
    "event-hidden" => stage(false, true, true, false),
    "direct-exposed" => stage(false, false, true, true),
    "direct-hidden" => stage(false, true, true, true),
    "fused-hidden" => stage(false, true, true, true, true),
    "update-hidden" => stage(false, true, true, true, true, true),
    "nohide" => stage(true, false, false, false),
    "hide" => stage(true, true, false, false),
)
length(ARGS) in (1, 2) && haskey(STAGES, ARGS[1]) || error(
    "usage: julia --project=. scripts/profile_nsys.jl <stage> [nx_lXny_l], stages $(keys(STAGES))",
)
const sync_kernels, hide_comm, event_wait, direct_halo, fuse_kernels, fuse_update =
    STAGES[ARGS[1]]
const NX_L, NY_L = length(ARGS) == 2 ? parse_size(ARGS[2]) : (4096, 4096)

MPI.Init()
const comm = MPI.COMM_WORLD
const dimx, dimy = MPI.Dims_create(MPI.Comm_size(comm), (0, 0))

run(nx, ny, nt) = navier_stokes_2d(;
    nx,
    ny,
    nt,
    niter = NITER,
    eps_tol = 0.0,
    nchck = NITER + 1,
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

# compile on the same layout and with hiding active (blocks wider than the boundary strips)
run(64dimx, 64dimy, 1)
MPI.Barrier(comm)
CUDA.Profile.start()
run(dimx * NX_L, dimy * NY_L, NT)
CUDA.Profile.stop()
MPI.Comm_rank(comm) == 0 && println(
    "profiled: ",
    CutCellNavierStokes.backend_info(),
    ", stage $(ARGS[1]), $(STAGES[ARGS[1]]), $NT steps × $NITER pressure iterations, block $(NX_L)x$(NY_L)",
)
