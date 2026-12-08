# ghost values of the velocities: zero gradient at the inlet and outlet, no slip (mirrored
# Vx) at the walls; the Vy ghost rows beyond the walls are not used and stay zero.
# The inlet/outlet ghosts are set first, then the wall ghosts of Vx, corners included.
# Each side is set only if this process owns it (flags `inlet`, `outlet`, `bottom`, `top`);
# the ghost values on the process boundaries come from update_halo!
@parallel_indices (iy) function set_ghosts_inlet_outlet_2d!(Vx, Vy, inlet, outlet)
    @inbounds begin
        if inlet
            if 2 <= iy <= size(Vx, 2) - 1
                Vx[1, iy] = Vx[2, iy]
            end
            Vy[1, iy] = Vy[2, iy]
        end

        if outlet
            if 2 <= iy <= size(Vx, 2) - 1
                Vx[size(Vx, 1), iy] = Vx[size(Vx, 1)-1, iy]
            end
            Vy[size(Vy, 1), iy] = Vy[size(Vy, 1)-1, iy]
        end
    end

    return
end

@parallel_indices (ix) function set_ghosts_walls_bottom_top_2d!(Vx, bottom, top)
    @inbounds begin
        if bottom
            Vx[ix, 1] = -Vx[ix, 2]
        end

        if top
            Vx[ix, size(Vx, 2)] = -Vx[ix, size(Vx, 2)-1]
        end
    end

    return
end

function set_ghost_cells_2d!(Vx, Vy, grid)
    (; inlet, outlet, bottom, top) = grid

    (inlet || outlet) &&
        @launch (1:size(Vy, 2)) set_ghosts_inlet_outlet_2d!(Vx, Vy, inlet, outlet)

    (bottom || top) &&
        @launch (1:size(Vx, 1)) set_ghosts_walls_bottom_top_2d!(Vx, bottom, top)

    return
end

# ghost values of the pressure: Dirichlet Pin and Pout on the inlet and outlet faces,
# zero gradient at the walls (no effect on the result: the wall faces have omega_y = 0);
# only on the sides of the domain owned by this process
@parallel_indices (iy) function set_pressure_ghosts_inlet_outlet_2d!(
    P,
    Pin,
    Pout,
    inlet,
    outlet,
)
    @inbounds begin
        if inlet
            P[1, iy] = 2 * Pin - P[2, iy]
        end

        if outlet
            P[size(P, 1), iy] = 2 * Pout - P[size(P, 1)-1, iy]
        end
    end

    return
end

@parallel_indices (ix) function set_pressure_ghosts_walls_bottom_top_2d!(P, bottom, top)
    @inbounds begin
        if bottom
            P[ix, 1] = P[ix, 2]
        end

        if top
            P[ix, size(P, 2)] = P[ix, size(P, 2)-1]
        end
    end

    return
end

function set_pressure_ghosts_2d!(P, Pin, Pout, grid)
    (; inlet, outlet, bottom, top) = grid

    (inlet || outlet) && @launch (2:(size(P, 2)-1)) set_pressure_ghosts_inlet_outlet_2d!(
        P,
        Pin,
        Pout,
        inlet,
        outlet,
    )

    (bottom || top) &&
        @launch (1:size(P, 1)) set_pressure_ghosts_walls_bottom_top_2d!(P, bottom, top)

    return
end

# Kernels of the time step, one per broadcast statement of the broadcasting version in
# test/broadcast_reference_2d.jl, with the same arithmetic (the velocity correction and its
# mask share one kernel per component). Index (ix, iy) runs over the updated values; the
# inner values of P, Vx and Vy are at offset +1 in both directions (ghost layer). The kernels
# updating Vy (and Vxy) are indexed by the local y-face (ix, iy), iy = 1:ny+1, and launched
# over the faces that are not on a domain wall (see vy_face_range); they are not launched
# when that range is empty (ny = 1 on one process), which the CUDA launch configuration of
# ParallelStencil does not handle.

# explicit Euler step of the viscous term, into the second buffers
@parallel_indices (ix, iy) function viscous_step_x_2d!(Vx2, Vx, delta_t, eta, dx, dy)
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

@parallel_indices (ix, iy) function viscous_step_y_2d!(Vy2, Vy, delta_t, eta, dx, dy)
    @inbounds Vy2[ix+1, iy+1] =
        Vy[ix+1, iy+1] +
        delta_t *
        eta *
        (
            (Vy[ix+2, iy+1] - 2 * Vy[ix+1, iy+1] + Vy[ix, iy+1]) / dx^2 +
            (Vy[ix+1, iy+2] - 2 * Vy[ix+1, iy+1] + Vy[ix+1, iy]) / dy^2
        )
    return
end

# y-velocity on the x-faces
@parallel_indices (ix, iy) function interpolate_Vyx_2d!(Vyx, Vy)
    @inbounds Vyx[ix, iy] =
        0.25 * (Vy[ix, iy+1] + Vy[ix+1, iy+1] + Vy[ix, iy+2] + Vy[ix+1, iy+2])
    return
end

# x-velocity on the y-faces
@parallel_indices (ix, iy) function interpolate_Vxy_2d!(Vxy, Vx)
    @inbounds Vxy[ix, iy] =
        0.25 * (Vx[ix+1, iy] + Vx[ix+2, iy] + Vx[ix+1, iy+1] + Vx[ix+2, iy+1])
    return
end

# first order upwind advection, non-conservative form (V⋅∇)V, into the second buffers
@parallel_indices (ix, iy) function advection_step_x_2d!(Vx2, Vx, Vyx, delta_t, dx, dy)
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

@parallel_indices (ix, iy) function advection_step_y_2d!(Vy2, Vy, Vxy, delta_t, dx, dy)
    @inbounds Vy2[ix+1, iy+1] =
        Vy[ix+1, iy+1] -
        delta_t * (
            max(Vxy[ix, iy], 0) * (Vy[ix+1, iy+1] - Vy[ix, iy+1]) / dx +
            min(Vxy[ix, iy], 0) * (Vy[ix+2, iy+1] - Vy[ix+1, iy+1]) / dx +
            max(Vy[ix+1, iy+1], 0) * (Vy[ix+1, iy+1] - Vy[ix+1, iy]) / dy +
            min(Vy[ix+1, iy+1], 0) * (Vy[ix+1, iy+2] - Vy[ix+1, iy+1]) / dy
        )
    return
end

# pressure update along the search vector
@parallel_indices (ix, iy) function update_pressure_2d!(P, DP, alpha)
    @inbounds P[ix+1, iy+1] += alpha * DP[ix, iy]
    return
end

# fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
@parallel_indices (ix, iy) function flux_x_2d!(qx, Vx, P, omega_x, delta_t, dx)
    @inbounds qx[ix, iy] =
        omega_x[ix, iy] * (Vx[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx)
    return
end

@parallel_indices (ix, iy) function flux_y_2d!(qy, Vy, P, omega_y, delta_t, dy)
    @inbounds qy[ix, iy] =
        omega_y[ix, iy] * (Vy[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy)
    return
end

# continuity residual
@parallel_indices (ix, iy) function residual_2d!(RP, qx, qy, dx, dy)
    @inbounds RP[ix, iy] =
        -((qx[ix+1, iy] - qx[ix, iy]) / dx + (qy[ix, iy+1] - qy[ix, iy]) / dy)
    return
end

# continuity residual with the four face fluxes of the cell computed inline: the same
# operations as flux_x_2d!, flux_y_2d! and residual_2d!, without the arrays qx and qy
@parallel_indices (ix, iy) function residual_fused_2d!(
    RP,
    Vx,
    Vy,
    P,
    omega_x,
    omega_y,
    delta_t,
    dx,
    dy,
)
    @inbounds begin
        qx_w =
            omega_x[ix, iy] *
            (Vx[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx)
        qx_e =
            omega_x[ix+1, iy] *
            (Vx[ix+2, iy+1] - delta_t * (P[ix+2, iy+1] - P[ix+1, iy+1]) / dx)
        qy_s =
            omega_y[ix, iy] *
            (Vy[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy)
        qy_n =
            omega_y[ix, iy+1] *
            (Vy[ix+1, iy+2] - delta_t * (P[ix+1, iy+2] - P[ix+1, iy+1]) / dy)

        RP[ix, iy] = -((qx_e - qx_w) / dx + (qy_n - qy_s) / dy)
    end
    return
end

# One pressure iteration in a single pass: residual (as residual_fused_2d!), preconditioned
# residual, search vector, and the pressure update of the next iteration, written into the
# second buffer P2 (the stencil reads the neighbours of P). ZP is only stored on request.
@parallel_indices (ix, iy) function pressure_iteration_2d!(
    P2,
    DP,
    ZP,
    P,
    Vx,
    Vy,
    omega_x,
    omega_y,
    QP,
    delta_t,
    dx,
    dy,
    alpha,
    beta,
    save_ZP,
)
    @inbounds begin
        qx_w =
            omega_x[ix, iy] *
            (Vx[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx)
        qx_e =
            omega_x[ix+1, iy] *
            (Vx[ix+2, iy+1] - delta_t * (P[ix+2, iy+1] - P[ix+1, iy+1]) / dx)
        qy_s =
            omega_y[ix, iy] *
            (Vy[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy)
        qy_n =
            omega_y[ix, iy+1] *
            (Vy[ix+1, iy+2] - delta_t * (P[ix+1, iy+2] - P[ix+1, iy+1]) / dy)

        RP_c = -((qx_e - qx_w) / dx + (qy_n - qy_s) / dy)
        ZP_c = QP[ix, iy] * RP_c / delta_t
        DP_c = DP[ix, iy] * beta + ZP_c

        if save_ZP
            ZP[ix, iy] = ZP_c
        end
        DP[ix, iy] = DP_c
        P2[ix+1, iy+1] = P[ix+1, iy+1] + alpha * DP_c
    end
    return
end

# save the preconditioned residual
@parallel_indices (ix, iy) function save_residual_2d!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy]
    return
end

# preconditioned residual
@parallel_indices (ix, iy) function precondition_2d!(ZP, QP, RP, delta_t)
    @inbounds ZP[ix, iy] = QP[ix, iy] * RP[ix, iy] / delta_t
    return
end

# change of the preconditioned residual since it was saved
@parallel_indices (ix, iy) function residual_change_2d!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy] - ZP0[ix, iy]
    return
end

# search vector
@parallel_indices (ix, iy) function update_search_2d!(DP, ZP, beta)
    @inbounds DP[ix, iy] = DP[ix, iy] * beta + ZP[ix, iy]
    return
end

# velocity correction, then zero velocity inside the body; the wall faces of Vy are included
# and reset to zero by the mask (omega_y = 0 on the walls)
@parallel_indices (ix, iy) function correct_Vx_2d!(Vx, P, omega_x, delta_t, dx)
    @inbounds begin
        Vx[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx
        Vx[ix+1, iy+1] = ifelse(omega_x[ix, iy] > 0, Vx[ix+1, iy+1], 0.0)
    end
    return
end

@parallel_indices (ix, iy) function correct_Vy_2d!(Vy, P, omega_y, delta_t, dy)
    @inbounds begin
        Vy[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy
        Vy[ix+1, iy+1] = ifelse(omega_y[ix, iy] > 0, Vy[ix+1, iy+1], 0.0)
    end
    return
end

# divergence of the fluid flux
@parallel_indices (ix, iy) function divergence_2d!(theta, Vx, Vy, omega_x, omega_y, dx, dy)
    @inbounds theta[ix, iy] =
        (omega_x[ix+1, iy] * Vx[ix+2, iy+1] - omega_x[ix, iy] * Vx[ix+1, iy+1]) / dx +
        (omega_y[ix, iy+1] * Vy[ix+1, iy+2] - omega_y[ix, iy] * Vy[ix+1, iy+1]) / dy
    return
end
