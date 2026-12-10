# Grid and device fields of the 3D solver: a duct with inlet/outlet in x and no-slip walls
# in y (`bottom`, `top`) and z (`front`, `back`).
@views function make_grid_3d(lx, ly, lz, nx_g, ny_g, nz_g, dec)
    (; nx_l, ny_l, nz_l, ox, oy, oz) = dec
    dx = lx / nx_g
    dy = ly / ny_g
    dz = lz / nz_g

    xc_g = LinRange(-lx/2+dx/2, lx/2-dx/2, nx_g)
    yc_g = LinRange(-ly/2+dy/2, ly/2-dy/2, ny_g)
    zc_g = LinRange(-lz/2+dz/2, lz/2-dz/2, nz_g)
    xv_g = LinRange(-lx/2, lx/2, nx_g+1)
    yv_g = LinRange(-ly/2, ly/2, ny_g+1)
    zv_g = LinRange(-lz/2, lz/2, nz_g+1)

    xc = collect(xc_g)[ox .+ (1:nx_l)]
    yc = collect(yc_g)[oy .+ (1:ny_l)]
    zc = collect(zc_g)[oz .+ (1:nz_l)]
    xv = collect(xv_g)[ox .+ (1:(nx_l+1))]
    yv = collect(yv_g)[oy .+ (1:(ny_l+1))]
    zv = collect(zv_g)[oz .+ (1:(nz_l+1))]

    return (;
        lx,
        ly,
        lz,
        nx = nx_l,
        ny = ny_l,
        nz = nz_l,
        nx_g,
        ny_g,
        nz_g,
        dx,
        dy,
        dz,
        xc,
        yc,
        zc,
        xv,
        yv,
        zv,
        xc_g,
        yc_g,
        zc_g,
        xv_g,
        yv_g,
        zv_g,
        dec...,
    )
end

# All fields of the time loop, on the device of the backend.
Base.@kwdef mutable struct Fields3D{A<:AbstractArray{Float64,3}}
    Vx::A     # x-velocity, boundary faces included: inflow and outflow
    Vy::A     # y-velocity, zero on the walls
    Vz::A
    # second velocity buffers: the viscous and advection steps write here, then swap
    Vx2::A
    Vy2::A
    Vz2::A
    P::A      # pressure, ghosts hold the inlet/outlet Dirichlet conditions
    P2::A     # second pressure buffer: the fused pressure iteration writes here, then swap
    DP::A     # pressure search vector
    RP::A     # continuity residual
    ZP::A     # preconditioned residual
    ZP0::A    # preconditioned residual history
    theta::A  # velocity divergence
    # velocities interpolated to the faces of the other component
    Vyx::A    # y-velocity on the x-faces
    Vzx::A
    Vxy::A    # x-velocity on the y-faces (the rows of the domain walls are not used)
    Vzy::A
    Vxz::A
    Vyz::A
    # fluid fluxes through the faces
    qx::A
    qy::A
    qz::A
end

# zero velocities; initial guess of the pressure: linear profile from Pin to Pout, ghost
# values from the boundary conditions and the neighbouring processes
@views function init_fields_3d(grid, Pin, Pout)
    (; lx, nx, ny, nz, xc, yc, zc) = grid
    P_h = zeros(nx+2, ny+2, nz+2)
    xc3 = reshape(xc, :, 1, 1)   # outside @., which would broadcast reshape itself
    @. P_h[2:(end-1), 2:(end-1), 2:(end-1)] = Pin + (Pout - Pin) * (xc3 + lx / 2) / lx
    P = Data.Array(P_h)

    set_pressure_ghosts_3d!(P, Pin, Pout, grid)
    sync_before_exchange(grid)
    update_halo!(P)

    return Fields3D(;
        Vx = @zeros(nx+3, ny+2, nz+2),
        Vy = @zeros(nx+2, ny+3, nz+2),
        Vz = @zeros(nx+2, ny+2, nz+3),
        Vx2 = @zeros(nx+3, ny+2, nz+2),
        Vy2 = @zeros(nx+2, ny+3, nz+2),
        Vz2 = @zeros(nx+2, ny+2, nz+3),
        P,
        P2 = copy(P),  # with valid ghost values before the first swap
        DP = @zeros(nx, ny, nz),
        RP = @zeros(nx, ny, nz),
        ZP = @zeros(nx, ny, nz),
        ZP0 = @zeros(nx, ny, nz),
        theta = @zeros(nx, ny, nz),
        Vyx = @zeros(nx+1, ny, nz),
        Vzx = @zeros(nx+1, ny, nz),
        Vxy = @zeros(nx, ny+1, nz),
        Vzy = @zeros(nx, ny+1, nz),
        Vxz = @zeros(nx, ny, nz+1),
        Vyz = @zeros(nx, ny, nz+1),
        qx = @zeros(nx+1, ny, nz),
        qy = @zeros(nx, ny+1, nz),
        qz = @zeros(nx, ny, nz+1),
    )
end

# swap the velocities with their second buffers, after a step that wrote into the buffers
function swap_velocity_buffers!(F::Fields3D)
    F.Vx, F.Vx2 = F.Vx2, F.Vx
    F.Vy, F.Vy2 = F.Vy2, F.Vy
    F.Vz, F.Vz2 = F.Vz2, F.Vz
    return
end

# swap the pressure with its second buffer, after a kernel that wrote into the buffer
function swap_pressure_buffers!(F::Fields3D)
    F.P, F.P2 = F.P2, F.P
    return
end

# global inner values of the velocities and the pressure on process 0, as plain host arrays
# without the ghost values (`nothing` on the other processes)
function gather_fields(F::Fields3D, grid)
    inner(A) = Array(A)[2:(end-1), 2:(end-1), 2:(end-1)]
    Vx = gather_inner(inner(F.Vx), grid)
    Vy = gather_inner(inner(F.Vy), grid)
    Vz = gather_inner(inner(F.Vz), grid)
    P = gather_inner(inner(F.P), grid)

    return Vx, Vy, Vz, P
end
