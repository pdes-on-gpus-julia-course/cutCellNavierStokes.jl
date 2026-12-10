# Direct halo exchange of the pressure in 3D: one message per side, all six sides at once, as
# in halo_2d.jl. ImplicitGlobalGrid's update_halo! exchanges x, then y, then z (it also fills
# the edges and corners), with a wait for each; no pressure stencil reads the edges or
# corners, so they are not exchanged here.

# boundary values of P into the send buffers: the planes 2 and n+1 of each direction, without
# the ghost values of the other directions
@parallel_indices (i, j) function pack_halo_3d!(
    s_left,
    s_right,
    s_bottom,
    s_top,
    s_front,
    s_back,
    P,
    nx,
    ny,
    nz,
)
    @inbounds if i <= ny && j <= nz
        s_left[i, j] = P[2, i+1, j+1]
        s_right[i, j] = P[nx+1, i+1, j+1]
    end

    @inbounds if i <= nx && j <= nz
        s_bottom[i, j] = P[i+1, 2, j+1]
        s_top[i, j] = P[i+1, ny+1, j+1]
    end

    @inbounds if i <= nx && j <= ny
        s_front[i, j] = P[i+1, j+1, 2]
        s_back[i, j] = P[i+1, j+1, nz+1]
    end

    return
end

# received values into the ghost cells, only on sides with a neighbour (the others hold
# boundary conditions)
@parallel_indices (i, j) function unpack_halo_3d!(
    P,
    r_left,
    r_right,
    r_bottom,
    r_top,
    r_front,
    r_back,
    nx,
    ny,
    nz,
    left,
    right,
    bottom,
    top,
    front,
    back,
)
    @inbounds if i <= ny && j <= nz
        left && (P[1, i+1, j+1] = r_left[i, j])
        right && (P[nx+2, i+1, j+1] = r_right[i, j])
    end

    @inbounds if i <= nx && j <= nz
        bottom && (P[i+1, 1, j+1] = r_bottom[i, j])
        top && (P[i+1, ny+2, j+1] = r_top[i, j])
    end

    @inbounds if i <= nx && j <= ny
        front && (P[i+1, j+1, 1] = r_front[i, j])
        back && (P[i+1, j+1, nz+2] = r_back[i, j])
    end

    return
end

# Neighbours and buffers, allocated once per run; `nothing` (use update_halo!) if not
# requested, on one process, or without CUDA-aware MPI on the GPU (direct_halo_supported,
# halo_2d.jl).
function halo_buffers_3d(grid, direct_halo)
    (; nx, ny, nz, nprocs, comm) = grid
    direct_halo && nprocs > 1 && direct_halo_supported() || return nothing

    # ranks of the neighbours, MPI.PROC_NULL on the sides of the global domain
    left, right = MPI.Cart_shift(comm, 0, 1)
    bottom, top = MPI.Cart_shift(comm, 1, 1)
    front, back = MPI.Cart_shift(comm, 2, 1)
    ranks = (left, right, bottom, top, front, back)

    return (;
        ranks,
        has = ranks .!= MPI.PROC_NULL,
        send = (
            @zeros(ny, nz),
            @zeros(ny, nz),
            @zeros(nx, nz),
            @zeros(nx, nz),
            @zeros(nx, ny),
            @zeros(nx, ny),
        ),
        recv = (
            @zeros(ny, nz),
            @zeros(ny, nz),
            @zeros(nx, nz),
            @zeros(nx, nz),
            @zeros(nx, ny),
            @zeros(nx, ny),
        ),
        reqs = MPI.MultiRequest(12),
    )
end

# Exchange the ghost cells of P. Pack and unpack run on the task stream: pack follows the
# kernels queued before, later kernels follow unpack, without extra waits.
function exchange_halo_3d!(P, halo, grid)
    (; nx, ny, nz, comm) = grid
    (; ranks, has, send, recv, reqs) = halo
    left, right, bottom, top, front, back = ranks
    faces = (1:max(nx, ny), 1:max(ny, nz))

    # pack; MPI reads the buffers, so wait for it
    @launch faces pack_halo_3d!(
        send[1],
        send[2],
        send[3],
        send[4],
        send[5],
        send[6],
        P,
        nx,
        ny,
        nz,
    )
    @synchronize()

    # all receives and sends at once; tag = direction of travel
    MPI.Irecv!(recv[1], comm, reqs[1]; source = left, tag = 2)
    MPI.Irecv!(recv[2], comm, reqs[2]; source = right, tag = 1)
    MPI.Irecv!(recv[3], comm, reqs[3]; source = bottom, tag = 4)
    MPI.Irecv!(recv[4], comm, reqs[4]; source = top, tag = 3)
    MPI.Irecv!(recv[5], comm, reqs[5]; source = front, tag = 6)
    MPI.Irecv!(recv[6], comm, reqs[6]; source = back, tag = 5)
    MPI.Isend(send[1], comm, reqs[7]; dest = left, tag = 1)
    MPI.Isend(send[2], comm, reqs[8]; dest = right, tag = 2)
    MPI.Isend(send[3], comm, reqs[9]; dest = bottom, tag = 3)
    MPI.Isend(send[4], comm, reqs[10]; dest = top, tag = 4)
    MPI.Isend(send[5], comm, reqs[11]; dest = front, tag = 5)
    MPI.Isend(send[6], comm, reqs[12]; dest = back, tag = 6)
    MPI.Waitall(reqs)

    # unpack
    @launch faces unpack_halo_3d!(
        P,
        recv[1],
        recv[2],
        recv[3],
        recv[4],
        recv[5],
        recv[6],
        nx,
        ny,
        nz,
        has[1],
        has[2],
        has[3],
        has[4],
        has[5],
        has[6],
    )

    return
end

# halo of P: direct exchange if set up, otherwise ImplicitGlobalGrid (which needs the
# kernels writing P finished: sync_before_exchange)
function exchange_pressure_halo_3d!(P, halo, grid)
    if halo === nothing
        update_halo!(P)
    else
        exchange_halo_3d!(P, halo, grid)
    end
    return
end
