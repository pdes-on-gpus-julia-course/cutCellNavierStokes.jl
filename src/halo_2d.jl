# Direct halo exchange of the pressure: one message per side, all four at once.
# ImplicitGlobalGrid's update_halo! also fills the corners and waits after each direction.
# No pressure stencil reads the corners, so they are skipped here.

# boundary values of P into the send buffers: rows 2 and nx+1, columns 2 and ny+1
@parallel_indices (i) function pack_halo_2d!(s_left, s_right, s_bottom, s_top, P, nx, ny)
    @inbounds if i <= ny
        s_left[i] = P[2, i+1]
        s_right[i] = P[nx+1, i+1]
    end

    @inbounds if i <= nx
        s_bottom[i] = P[i+1, 2]
        s_top[i] = P[i+1, ny+1]
    end

    return
end

# received values into the ghost cells, only on sides with a neighbour (the others hold
# boundary conditions)
@parallel_indices (i) function unpack_halo_2d!(
    P,
    r_left,
    r_right,
    r_bottom,
    r_top,
    nx,
    ny,
    left,
    right,
    bottom,
    top,
)
    @inbounds if i <= ny
        left && (P[1, i+1] = r_left[i])
        right && (P[nx+2, i+1] = r_right[i])
    end

    @inbounds if i <= nx
        bottom && (P[i+1, 1] = r_bottom[i])
        top && (P[i+1, ny+2] = r_top[i])
    end

    return
end

# MPI can read device buffers only with CUDA-aware MPI (IGG_CUDAAWARE_MPI > 0, read as IGG
# reads it)
direct_halo_supported() =
    BACKEND == "Threads" || parse(Int, get(ENV, "IGG_CUDAAWARE_MPI", "0")) > 0

# Neighbours and buffers, allocated once per run; `nothing` (use update_halo!) if not
# requested, on one process, or without CUDA-aware MPI on the GPU.
function halo_buffers_2d(grid, direct_halo)
    (; nx, ny, nprocs, comm) = grid
    direct_halo && nprocs > 1 && direct_halo_supported() || return nothing

    # ranks of the neighbours, MPI.PROC_NULL on the sides of the global domain
    left, right = MPI.Cart_shift(comm, 0, 1)
    bottom, top = MPI.Cart_shift(comm, 1, 1)

    return (;
        ranks = (left, right, bottom, top),
        has = (left, right, bottom, top) .!= MPI.PROC_NULL,
        send = (@zeros(ny), @zeros(ny), @zeros(nx), @zeros(nx)),
        recv = (@zeros(ny), @zeros(ny), @zeros(nx), @zeros(nx)),
        reqs = MPI.MultiRequest(8),
    )
end

# Exchange the ghost cells of P. Pack and unpack run on the task stream: pack follows the
# kernels queued before, later kernels follow unpack, without extra waits.
function exchange_halo_2d!(P, halo, grid)
    (; nx, ny, comm) = grid
    (; ranks, has, send, recv, reqs) = halo
    left, right, bottom, top = ranks

    # pack; MPI reads the buffers, so wait for it
    @launch (1:max(nx, ny)) pack_halo_2d!(send[1], send[2], send[3], send[4], P, nx, ny)
    @synchronize()

    # all receives and sends at once; tag = direction of travel
    MPI.Irecv!(recv[1], comm, reqs[1]; source = left, tag = 2)
    MPI.Irecv!(recv[2], comm, reqs[2]; source = right, tag = 1)
    MPI.Irecv!(recv[3], comm, reqs[3]; source = bottom, tag = 4)
    MPI.Irecv!(recv[4], comm, reqs[4]; source = top, tag = 3)
    MPI.Isend(send[1], comm, reqs[5]; dest = left, tag = 1)
    MPI.Isend(send[2], comm, reqs[6]; dest = right, tag = 2)
    MPI.Isend(send[3], comm, reqs[7]; dest = bottom, tag = 3)
    MPI.Isend(send[4], comm, reqs[8]; dest = top, tag = 4)
    MPI.Waitall(reqs)

    # unpack
    @launch (1:max(nx, ny)) unpack_halo_2d!(
        P,
        recv[1],
        recv[2],
        recv[3],
        recv[4],
        nx,
        ny,
        has[1],
        has[2],
        has[3],
        has[4],
    )

    return
end

# halo of P: direct exchange if set up, otherwise ImplicitGlobalGrid (which needs the
# kernels writing P finished: sync_before_exchange)
function exchange_pressure_halo_2d!(P, halo, grid)
    if halo === nothing
        update_halo!(P)
    else
        exchange_halo_2d!(P, halo, grid)
    end
    return
end
