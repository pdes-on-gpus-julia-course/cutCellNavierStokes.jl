# ghost values of the velocities: zero gradient at the inlet and outlet, no slip (mirrored
# Vx) at the walls; the Vy ghost rows beyond the walls are not used and stay zero.
# The inlet/outlet ghosts are set first, then the wall ghosts of Vx, corners included
@parallel_indices (iy) function set_ghosts_inlet_outlet!(Vx, Vy)
    @inbounds begin
        if 2 <= iy <= size(Vx, 2) - 1
            Vx[1, iy] = Vx[2, iy]
            Vx[size(Vx, 1), iy] = Vx[size(Vx, 1)-1, iy]
        end
        Vy[1, iy] = Vy[2, iy]
        Vy[size(Vy, 1), iy] = Vy[size(Vy, 1)-1, iy]
    end
    return
end

@parallel_indices (ix) function set_ghosts_walls!(Vx)
    @inbounds begin
        Vx[ix, 1] = -Vx[ix, 2]
        Vx[ix, size(Vx, 2)] = -Vx[ix, size(Vx, 2)-1]
    end
    return
end

function set_ghost_cells!(Vx, Vy)
    @launch (1:size(Vy, 2)) set_ghosts_inlet_outlet!(Vx, Vy)
    @launch (1:size(Vx, 1)) set_ghosts_walls!(Vx)
    return
end

# ghost values of the pressure: Dirichlet Pin and Pout on the inlet and outlet faces,
# zero gradient at the walls (no effect on the result: the wall faces have omega_y = 0)
@parallel_indices (iy) function set_pressure_ghosts_inlet_outlet!(P, Pin, Pout)
    @inbounds begin
        P[1, iy] = 2 * Pin - P[2, iy]
        P[size(P, 1), iy] = 2 * Pout - P[size(P, 1)-1, iy]
    end
    return
end

@parallel_indices (ix) function set_pressure_ghosts_walls!(P)
    @inbounds begin
        P[ix, 1] = P[ix, 2]
        P[ix, size(P, 2)] = P[ix, size(P, 2)-1]
    end
    return
end

function set_pressure_ghosts!(P, Pin, Pout)
    @launch (2:(size(P, 2)-1)) set_pressure_ghosts_inlet_outlet!(P, Pin, Pout)
    @launch (1:size(P, 1)) set_pressure_ghosts_walls!(P)
    return
end

# Kernels of the time step, one per broadcast statement of the broadcasting version in
# test/broadcast_reference.jl, with the same arithmetic (the velocity correction and its
# mask share one kernel per component). Index (ix, iy) runs over the updated values; the
# inner values of P, Vx and Vy are at offset +1 in both directions (ghost layer), the
# interior y-faces of Vy at (+1, +2). The kernels over the interior y-faces (ny - 1 rows)
# and vertices are not launched when that range is empty (ny = 1), which the CUDA launch
# configuration of ParallelStencil does not handle.

# explicit Euler step of the viscous term, into the second buffers
@parallel_indices (ix, iy) function viscous_step_x!(Vx2, Vx, delta_t, eta, dx, dy)
    @inbounds Vx2[ix+1, iy+1] =
        Vx[ix+1, iy+1] +
        delta_t *
        eta *
        (
            (Vx[ix+2, iy+1] - 2 * Vx[ix+1, iy+1] + Vx[ix, iy+1]) / dx^2 +
            (Vx[ix+1, iy+2] - 2 * Vx[ix+1, iy+1] + Vx[ix+1, iy]) / dy^2
        )
    return
end

@parallel_indices (ix, iy) function viscous_step_y!(Vy2, Vy, delta_t, eta, dx, dy)
    @inbounds Vy2[ix+1, iy+2] =
        Vy[ix+1, iy+2] +
        delta_t *
        eta *
        (
            (Vy[ix+2, iy+2] - 2 * Vy[ix+1, iy+2] + Vy[ix, iy+2]) / dx^2 +
            (Vy[ix+1, iy+3] - 2 * Vy[ix+1, iy+2] + Vy[ix+1, iy+1]) / dy^2
        )
    return
end

# y-velocity on the x-faces
@parallel_indices (ix, iy) function interpolate_Vyx!(Vyx, Vy)
    @inbounds Vyx[ix, iy] =
        0.25 * (Vy[ix, iy+1] + Vy[ix+1, iy+1] + Vy[ix, iy+2] + Vy[ix+1, iy+2])
    return
end

# x-velocity on the interior y-faces
@parallel_indices (ix, iy) function interpolate_Vxy!(Vxy, Vx)
    @inbounds Vxy[ix, iy] =
        0.25 * (Vx[ix+1, iy+1] + Vx[ix+2, iy+1] + Vx[ix+1, iy+2] + Vx[ix+2, iy+2])
    return
end

# first order upwind advection, non-conservative form (V⋅∇)V, into the second buffers
@parallel_indices (ix, iy) function advection_step_x!(Vx2, Vx, Vyx, delta_t, dx, dy)
    @inbounds Vx2[ix+1, iy+1] =
        Vx[ix+1, iy+1] -
        delta_t * (
            max(Vx[ix+1, iy+1], 0) * (Vx[ix+1, iy+1] - Vx[ix, iy+1]) / dx +
            min(Vx[ix+1, iy+1], 0) * (Vx[ix+2, iy+1] - Vx[ix+1, iy+1]) / dx +
            max(Vyx[ix, iy], 0) * (Vx[ix+1, iy+1] - Vx[ix+1, iy]) / dy +
            min(Vyx[ix, iy], 0) * (Vx[ix+1, iy+2] - Vx[ix+1, iy+1]) / dy
        )
    return
end

@parallel_indices (ix, iy) function advection_step_y!(Vy2, Vy, Vxy, delta_t, dx, dy)
    @inbounds Vy2[ix+1, iy+2] =
        Vy[ix+1, iy+2] -
        delta_t * (
            max(Vxy[ix, iy], 0) * (Vy[ix+1, iy+2] - Vy[ix, iy+2]) / dx +
            min(Vxy[ix, iy], 0) * (Vy[ix+2, iy+2] - Vy[ix+1, iy+2]) / dx +
            max(Vy[ix+1, iy+2], 0) * (Vy[ix+1, iy+2] - Vy[ix+1, iy+1]) / dy +
            min(Vy[ix+1, iy+2], 0) * (Vy[ix+1, iy+3] - Vy[ix+1, iy+2]) / dy
        )
    return
end

# pressure update along the search vector
@parallel_indices (ix, iy) function update_pressure!(P, DP, alpha)
    @inbounds P[ix+1, iy+1] += alpha * DP[ix, iy]
    return
end

# fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
@parallel_indices (ix, iy) function flux_x!(qx, Vx, P, omega_x, delta_t, dx)
    @inbounds qx[ix, iy] =
        omega_x[ix, iy] * (Vx[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx)
    return
end

@parallel_indices (ix, iy) function flux_y!(qy, Vy, P, omega_y, delta_t, dy)
    @inbounds qy[ix, iy] =
        omega_y[ix, iy] * (Vy[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy)
    return
end

# continuity residual
@parallel_indices (ix, iy) function residual!(RP, qx, qy, dx, dy)
    @inbounds RP[ix, iy] =
        -((qx[ix+1, iy] - qx[ix, iy]) / dx + (qy[ix, iy+1] - qy[ix, iy]) / dy)
    return
end

# save the preconditioned residual
@parallel_indices (ix, iy) function save_residual!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy]
    return
end

# preconditioned residual
@parallel_indices (ix, iy) function precondition!(ZP, QP, RP, delta_t)
    @inbounds ZP[ix, iy] = QP[ix, iy] * RP[ix, iy] / delta_t
    return
end

# change of the preconditioned residual since it was saved
@parallel_indices (ix, iy) function residual_change!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy] - ZP0[ix, iy]
    return
end

# search vector
@parallel_indices (ix, iy) function update_search!(DP, ZP, beta)
    @inbounds DP[ix, iy] = DP[ix, iy] * beta + ZP[ix, iy]
    return
end

# velocity correction, then zero velocity inside the body; the wall faces of Vy are included
# and reset to zero by the mask (omega_y = 0 on the walls)
@parallel_indices (ix, iy) function correct_Vx!(Vx, P, omega_x, delta_t, dx)
    @inbounds begin
        Vx[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx
        Vx[ix+1, iy+1] = ifelse(omega_x[ix, iy] > 0, Vx[ix+1, iy+1], 0.0)
    end
    return
end

@parallel_indices (ix, iy) function correct_Vy!(Vy, P, omega_y, delta_t, dy)
    @inbounds begin
        Vy[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy
        Vy[ix+1, iy+1] = ifelse(omega_y[ix, iy] > 0, Vy[ix+1, iy+1], 0.0)
    end
    return
end

# divergence of the fluid flux
@parallel_indices (ix, iy) function divergence!(theta, Vx, Vy, omega_x, omega_y, dx, dy)
    @inbounds theta[ix, iy] =
        (omega_x[ix+1, iy] * Vx[ix+2, iy+1] - omega_x[ix, iy] * Vx[ix+1, iy+1]) / dx +
        (omega_y[ix, iy+1] * Vy[ix+1, iy+2] - omega_y[ix, iy] * Vy[ix+1, iy+1]) / dy
    return
end
