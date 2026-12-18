# Short run of the solver for an Nsight Systems timeline, one MPI process per GPU; started
# by scripts/sbatch_nsys.sh <variant> [nx_lXny_l] (block per GPU, default 4096x4096).
#
# A first call compiles; the second, recorded between CUDA.Profile.start() and stop(), makes
# NT steps of NITER pressure iterations. It includes set-up and gathering; the pressure
# iterations are the long regular part of the timeline.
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
