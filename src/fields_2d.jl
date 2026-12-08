# Grid and device fields of the 2D solver.

# Grid of the local block `dec` (see init_decomposition_2d) of the global nx_g × ny_g grid on
# [-lx/2, lx/2] × [-ly/2, ly/2]: global cell centres (xc_g, yc_g) and vertices (xv_g, yv_g),
# and the local ones (xc, yc, xv, yv), which are elements of the global ranges: the face
# fractions computed from them are bitwise those of the serial run. `nx`, `ny` are the
# local cell counts; the decomposition (communicator, topology, boundary flags) is included
@views function make_grid_2d(lx, ly, nx_g, ny_g, dec)
    (; nx_l, ny_l, ox, oy) = dec
    dx = lx / nx_g
    dy = ly / ny_g

    xc_g = LinRange(-lx/2+dx/2, lx/2-dx/2, nx_g)
    yc_g = LinRange(-ly/2+dy/2, ly/2-dy/2, ny_g)
    xv_g = LinRange(-lx/2, lx/2, nx_g+1)
    yv_g = LinRange(-ly/2, ly/2, ny_g+1)

    xc = collect(xc_g)[ox .+ (1:nx_l)]
    yc = collect(yc_g)[oy .+ (1:ny_l)]
    xv = collect(xv_g)[ox .+ (1:(nx_l+1))]
    yv = collect(yv_g)[oy .+ (1:(ny_l+1))]

    return (;
        lx,
        ly,
        nx = nx_l,
        ny = ny_l,
        nx_g,
        ny_g,
        dx,
        dy,
        xc,
        yc,
        xv,
        yv,
        xc_g,
        yc_g,
        xv_g,
        yv_g,
        dec...,
    )
end

# All fields of the time loop, on the device of the backend.
Base.@kwdef mutable struct Fields2D{A<:AbstractMatrix{Float64}}
    Vx::A     # x-velocity, boundary faces included: inflow and outflow
    Vy::A     # y-velocity, zero on the walls
    # second velocity buffers: the viscous and advection steps write here, then swap
    Vx2::A
    Vy2::A
    P::A      # pressure, ghosts hold the inlet/outlet Dirichlet conditions
    P2::A     # second pressure buffer: the fused pressure iteration writes here, then swap
    DP::A     # pressure search vector
    RP::A     # continuity residual
    ZP::A     # preconditioned residual
    ZP0::A    # preconditioned residual history
    theta::A  # velocity divergence
    # velocities interpolated to the faces of the other component
    Vyx::A    # y-velocity on the x-faces
    Vxy::A    # x-velocity on the y-faces (the rows of the domain walls are not used)
    # fluid fluxes through the faces
    qx::A
    qy::A
end

# zero velocities; initial guess of the pressure: linear profile from Pin to Pout, ghost
# values from the boundary conditions and the neighbouring processes
@views function init_fields_2d(grid, Pin, Pout)
    (; lx, nx, ny, xc, yc) = grid
    P_h = zeros(nx+2, ny+2)
    @. P_h[2:(end-1), 2:(end-1)] = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    P = Data.Array(P_h)

    set_pressure_ghosts_2d!(P, Pin, Pout, grid)
    sync_before_exchange(grid)
    update_halo!(P)

    return Fields2D(;
        Vx = @zeros(nx+3, ny+2),
        Vy = @zeros(nx+2, ny+3),
        Vx2 = @zeros(nx+3, ny+2),
        Vy2 = @zeros(nx+2, ny+3),
        P,
        P2 = copy(P),  # with valid ghost values before the first swap
        DP = @zeros(nx, ny),
        RP = @zeros(nx, ny),
        ZP = @zeros(nx, ny),
        ZP0 = @zeros(nx, ny),
        theta = @zeros(nx, ny),
        Vyx = @zeros(nx+1, ny),
        Vxy = @zeros(nx, ny+1),
        qx = @zeros(nx+1, ny),
        qy = @zeros(nx, ny+1),
    )
end

# swap the velocities with their second buffers, after a step that wrote into the buffers
function swap_velocity_buffers!(F::Fields2D)
    F.Vx, F.Vx2 = F.Vx2, F.Vx
    F.Vy, F.Vy2 = F.Vy2, F.Vy
    return
end

# swap the pressure with its second buffer, after a kernel that wrote into the buffer
function swap_pressure_buffers!(F::Fields2D)
    F.P, F.P2 = F.P2, F.P
    return
end

# global inner values of the velocities and the pressure on process 0, as plain host arrays
# without the ghost values (`nothing` on the other processes)
function gather_fields(F::Fields2D, grid)
    inner(A) = Array(A)[2:(end-1), 2:(end-1)]
    Vx = gather_inner(inner(F.Vx), grid)
    Vy = gather_inner(inner(F.Vy), grid)
    P = gather_inner(inner(F.P), grid)

    return Vx, Vy, P
end
