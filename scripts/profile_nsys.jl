# Short run of the solver for a timeline in Nsight Systems, one MPI process per GPU (CUDA
# backend). Started by scripts/sbatch_nsys.sh, which records only between
# CUDA.Profile.start() and CUDA.Profile.stop():
#
#     sbatch scripts/sbatch_nsys.sh <variant> [nx_lXny_l]
#
# with a variant of the solver (VARIANTS in scripts/benchmark_common.jl, e.g. default or
# no-hide) and an optional block per GPU (default 4096x4096).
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

length(ARGS) in (1, 2) && haskey(VARIANTS, ARGS[1]) || error(
    "usage: julia --project=. scripts/profile_nsys.jl <variant> [nx_lXny_l], variants $(join(VARIANT_ORDER, ", "))",
)
const FLAGS = VARIANTS[ARGS[1]]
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
    FLAGS...,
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
    ", variant $(ARGS[1]), $FLAGS, $NT steps × $NITER pressure iterations, block $(NX_L)x$(NY_L)",
)
