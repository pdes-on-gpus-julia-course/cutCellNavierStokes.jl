# Short run of the solver for a timeline in Nsight Systems, one MPI process per GPU (CUDA
# backend). Started by scripts/sbatch_nsys.sh, which records only between
# CUDA.Profile.start() and CUDA.Profile.stop():
#
#     sbatch scripts/sbatch_nsys.sh hide      # hide_comm = true
#     sbatch scripts/sbatch_nsys.sh nohide    # hide_comm = false
#
# A first call compiles the solver; the second call, which is recorded, makes NT time steps
# with NITER pressure iterations each on a block of 4096 × 4096 cells per GPU (eps_tol = 0,
# no convergence check, as in the benchmarks). The recorded call includes the set-up and
# the gathering of the fields at the end; the pressure iterations are the long regular part
# of the timeline in between.
using CutCellNavierStokes
using CUDA
import MPI

const NX_L, NY_L = 4096, 4096
const NT, NITER = 2, 30

length(ARGS) == 1 && ARGS[1] in ("hide", "nohide") ||
    error("usage: julia --project=. scripts/profile_nsys.jl hide | nohide")
const hide_comm = ARGS[1] == "hide"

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
    ", hide_comm = $hide_comm, $NT steps × $NITER pressure iterations, block $(NX_L)x$(NY_L)",
)
