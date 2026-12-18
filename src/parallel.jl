# Domain decomposition over MPI processes with ImplicitGlobalGrid: the global nx × ny cells
# are split into equal blocks of nx_l × ny_l cells, one per process (and device).
#
# The local arrays keep the one-cell ghost layer of the serial solver, which is the halo of
# ImplicitGlobalGrid: P (nx_l+2, ny_l+2) overlaps its neighbours by 2 cells, the staggered
# Vx (nx_l+3, ny_l+2) and Vy (nx_l+2, ny_l+3) by 3 in their own direction. Cell values are
# disjoint between processes; the faces on a process boundary are duplicated (local face
# nx_l+1 of Vx is face 1 of the right neighbour, the same for Vy in y), and both processes
# compute them from identical halo values. Physical boundary conditions are applied only on
# the sides of the global domain (flags `inlet`, `outlet`, `bottom`, `top`); everywhere else
# the ghost values come from `update_halo!`.

"""
    init_decomposition_2d(nx, ny; dimx = 0, dimy = 0)

Initialise MPI (if needed) and the global grid of ImplicitGlobalGrid for the global grid of
`nx × ny` cells. The process topology is `dimx × dimy` (0: chosen by `MPI_Dims_create`);
`nx` and `ny` must be divisible by the number of processes in their direction. Returns the
local block size `nx_l, ny_l`, its offset `ox, oy` (in cells) in the global grid and the
flags of the sides of the global domain owned by this process. Free the global grid with
[`finalize_decomposition`](@ref).
"""
function init_decomposition_2d(nx, ny; dimx = 0, dimy = 0)
    MPI.Initialized() || MPI.Init()
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    dims_req = MPI.Dims_create(nprocs, (dimx, dimy, 1))

    nx % dims_req[1] == 0 && ny % dims_req[2] == 0 || error(
        "the grid nx × ny = $nx × $ny cannot be split into $(dims_req[1]) × $(dims_req[2]) equal blocks",
    )

    nx_l, ny_l = nx ÷ dims_req[1], ny ÷ dims_req[2]
    me::Int, dims, nprocs::Int, coords, comm::MPI.Comm = init_global_grid(
        nx_l + 2,
        ny_l + 2,
        1;
        dimx = dims_req[1],
        dimy = dims_req[2],
        dimz = 1,
        init_MPI = false,
        quiet = true,
        # one GPU per process: by the node-local rank if the process sees several GPUs;
        # with one visible GPU (e.g. Slurm's --gpus-per-task=1) it is already the process's
        select_device = visible_devices() > 1,
    )

    dims = (Int(dims[1]), Int(dims[2]))
    coords = (Int(coords[1]), Int(coords[2]))

    return (;
        me,
        nprocs,
        dims,
        coords,
        comm,
        nx_l,
        ny_l,
        ox = coords[1] * nx_l,
        oy = coords[2] * ny_l,
        inlet = coords[1] == 0,
        outlet = coords[1] == dims[1] - 1,
        bottom = coords[2] == 0,
        top = coords[2] == dims[2] - 1,
    )
end

function init_decomposition_3d(nx, ny, nz; dimx = 0, dimy = 0, dimz = 0)
    MPI.Initialized() || MPI.Init()
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    dims_req = MPI.Dims_create(nprocs, (dimx, dimy, dimz))

    nx % dims_req[1] == 0 && ny % dims_req[2] == 0 && nz % dims_req[3] == 0 || error(
        "the grid nx × ny × nz = $nx × $ny × $nz cannot be split into $(dims_req[1]) × $(dims_req[2]) × $(dims_req[3]) equal blocks",
    )

    nx_l, ny_l, nz_l = nx ÷ dims_req[1], ny ÷ dims_req[2], nz ÷ dims_req[3]
    me::Int, dims, nprocs::Int, coords, comm::MPI.Comm = init_global_grid(
        nx_l + 2,
        ny_l + 2,
        nz_l + 2;
        dimx = dims_req[1],
        dimy = dims_req[2],
        dimz = dims_req[3],
        init_MPI = false,
        quiet = true,
        # one GPU per process: by the node-local rank if the process sees several GPUs;
        # with one visible GPU (e.g. Slurm's --gpus-per-task=1) it is already the process's
        select_device = visible_devices() > 1,
    )

    dims = (Int(dims[1]), Int(dims[2]), Int(dims[3]))
    coords = (Int(coords[1]), Int(coords[2]), Int(coords[3]))

    return (;
        me,
        nprocs,
        dims,
        coords,
        comm,
        nx_l,
        ny_l,
        nz_l,
        ox = coords[1] * nx_l,
        oy = coords[2] * ny_l,
        oz = coords[3] * nz_l,
        inlet = coords[1] == 0,
        outlet = coords[1] == dims[1] - 1,
        bottom = coords[2] == 0,
        top = coords[2] == dims[2] - 1,
        front = coords[3] == 0,
        back = coords[3] == dims[3] - 1,
    )
end

"""
    CutCellNavierStokes.finalize_decomposition()

Finalise the global grid of ImplicitGlobalGrid and free its halo buffers. MPI stays
initialised, so that the solver can be called again in the same session (MPI.jl finalises
it at exit).
"""
finalize_decomposition() = finalize_global_grid(; finalize_MPI = false)

# reductions over all processes; on one process the value itself
global_max(x, comm) = MPI.Allreduce(x, max, comm)
global_sum(x, comm) = MPI.Allreduce(x, +, comm)

"""
    gather_inner(A, grid)

Gather the local blocks `A` (host arrays of equal size on all processes, cell or face values
without ghosts) into one global array on process 0, which it returns; `nothing` on the
other processes. The block of the process at `coords` starts at `coords .* (nx_l, ny_l)`,
so that face arrays (one value more than the cells in their direction) get their global
size and the duplicated faces on process boundaries are written twice, with equal values.
"""
function gather_inner(A::AbstractMatrix, grid)
    (; nx, ny, dims, me, comm) = grid
    nprocs = prod(dims)
    nprocs == 1 && return Matrix(A)

    n1, n2 = size(A)
    buf = MPI.Gather(Matrix{Float64}(A), comm; root = 0)
    me == 0 || return nothing

    G = zeros(Float64, (dims[1] - 1) * nx + n1, (dims[2] - 1) * ny + n2)
    for r = 0:(nprocs-1)
        cx, cy = MPI.Cart_coords(comm, r)
        block = reshape(view(buf, r*n1*n2 .+ (1:(n1*n2))), n1, n2)
        G[cx*nx .+ (1:n1), cy*ny .+ (1:n2)] .= block
    end

    return G
end

# 3D blocks: the same with the block of the process at `coords` starting at
# `coords .* (nx_l, ny_l, nz_l)`
function gather_inner(A::AbstractArray{<:Any,3}, grid)
    (; nx, ny, nz, dims, me, comm) = grid
    nprocs = prod(dims)
    nprocs == 1 && return Array{Float64,3}(A)

    n1, n2, n3 = size(A)
    n = n1 * n2 * n3
    buf = MPI.Gather(Array{Float64,3}(A), comm; root = 0)
    me == 0 || return nothing

    G = zeros(
        Float64,
        (dims[1] - 1) * nx + n1,
        (dims[2] - 1) * ny + n2,
        (dims[3] - 1) * nz + n3,
    )
    for r = 0:(nprocs-1)
        cx, cy, cz = MPI.Cart_coords(comm, r)
        block = reshape(view(buf, r*n .+ (1:n)), n1, n2, n3)
        G[cx*nx .+ (1:n1), cy*ny .+ (1:n2), cz*nz .+ (1:n3)] .= block
    end

    return G
end
