# Grid and device fields of the 2D solver.

# cell centres (xc, yc) and vertices (xv, yv) of the nx × ny grid on [-lx/2, lx/2] × [-ly/2, ly/2]
function make_grid(lx, ly, nx, ny)
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    return (; lx, ly, nx, ny, dx, dy, xc, yc, xv, yv)
end

# All fields of the time loop, on the device of the backend.
Base.@kwdef mutable struct Fields{A<:AbstractMatrix}
    Vx::A     # x-velocity, boundary faces included: inflow and outflow
    Vy::A     # y-velocity, zero on the walls
    # second velocity buffers: the viscous and advection steps write here, then swap
    Vx2::A
    Vy2::A
    P::A      # pressure, ghosts hold the inlet/outlet Dirichlet conditions
    DP::A     # pressure search vector
    RP::A     # continuity residual
    ZP::A     # preconditioned residual
    ZP0::A    # preconditioned residual history
    theta::A  # velocity divergence
    # velocities interpolated to the faces of the other component
    Vyx::A    # y-velocity on the x-faces
    Vxy::A    # x-velocity on the interior y-faces
    # fluid fluxes through the faces
    qx::A
    qy::A
end

# zero velocities; initial guess of the pressure: linear profile from Pin to Pout, ghost
# values from the boundary conditions
@views function init_fields(grid, Pin, Pout)
    (; lx, nx, ny, xc, yc) = grid
    P_h = zeros(nx+2, ny+2)
    @. P_h[2:(end-1), 2:(end-1)] = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    P = Data.Array(P_h)
    set_pressure_ghosts!(P, Pin, Pout)
    return Fields(;
        Vx = @zeros(nx+3, ny+2),
        Vy = @zeros(nx+2, ny+3),
        Vx2 = @zeros(nx+3, ny+2),
        Vy2 = @zeros(nx+2, ny+3),
        P,
        DP = @zeros(nx, ny),
        RP = @zeros(nx, ny),
        ZP = @zeros(nx, ny),
        ZP0 = @zeros(nx, ny),
        theta = @zeros(nx, ny),
        Vyx = @zeros(nx+1, ny),
        Vxy = @zeros(nx, ny-1),
        qx = @zeros(nx+1, ny),
        qy = @zeros(nx, ny+1),
    )
end

# swap the velocities with their second buffers, after a step that wrote into the buffers
function swap_velocity_buffers!(F::Fields)
    F.Vx, F.Vx2 = F.Vx2, F.Vx
    F.Vy, F.Vy2 = F.Vy2, F.Vy
    return
end
