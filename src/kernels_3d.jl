# Kernels of the 3D solver: boundary conditions and the stages of the time step, the 3D
# counterparts of kernels_2d.jl (names with suffix `_3d`).


@parallel_indices (iy, iz) function set_ghosts_inlet_outlet_3d!(Vx, Vy, Vz, inlet, outlet)
    @inbounds begin
        if iy <= size(Vx, 2) && iz <= size(Vx, 3)
            if inlet
                Vx[1, iy, iz] = Vx[2, iy, iz]
            end
            if outlet
                Vx[size(Vx, 1), iy, iz] = Vx[size(Vx, 1)-1, iy, iz]
            end
        end

        if iy <= size(Vy, 2) && iz <= size(Vy, 3)
            if inlet
                Vy[1, iy, iz] = Vy[2, iy, iz]
            end
            if outlet
                Vy[size(Vy, 1), iy, iz] = Vy[size(Vy, 1)-1, iy, iz]
            end
        end

        if iy <= size(Vz, 2) && iz <= size(Vz, 3)
            if inlet
                Vz[1, iy, iz] = Vz[2, iy, iz]
            end
            if outlet
                Vz[size(Vz, 1), iy, iz] = Vz[size(Vz, 1)-1, iy, iz]
            end
        end
    end

    return
end

@parallel_indices (ix, iz) function set_ghosts_walls_bottom_top_3d!(Vx, Vz, bottom, top)
    @inbounds begin
        if ix <= size(Vx, 1) && iz <= size(Vx, 3)
            if bottom
                Vx[ix, 1, iz] = -Vx[ix, 2, iz]
            end
            if top
                Vx[ix, size(Vx, 2), iz] = -Vx[ix, size(Vx, 2)-1, iz]
            end
        end

        if ix <= size(Vz, 1) && iz <= size(Vz, 3)
            if bottom
                Vz[ix, 1, iz] = -Vz[ix, 2, iz]
            end
            if top
                Vz[ix, size(Vz, 2), iz] = -Vz[ix, size(Vz, 2)-1, iz]
            end
        end
    end

    return
end

@parallel_indices (ix, iy) function set_ghosts_walls_front_back_3d!(Vx, Vy, front, back)
    @inbounds begin
        if ix <= size(Vx, 1) && iy <= size(Vx, 2)
            if front
                Vx[ix, iy, 1] = -Vx[ix, iy, 2]
            end
            if back
                Vx[ix, iy, size(Vx, 3)] = -Vx[ix, iy, size(Vx, 3)-1]
            end
        end

        if ix <= size(Vy, 1) && iy <= size(Vy, 2)
            if front
                Vy[ix, iy, 1] = -Vy[ix, iy, 2]
            end
            if back
                Vy[ix, iy, size(Vy, 3)] = -Vy[ix, iy, size(Vy, 3)-1]
            end
        end
    end

    return
end

function set_ghost_cells_3d!(Vx, Vy, Vz, grid)
    (; inlet, outlet, bottom, top, front, back) = grid

    (inlet || outlet) && @launch (1:size(Vy, 2), 1:size(Vz, 3)) set_ghosts_inlet_outlet_3d!(
        Vx,
        Vy,
        Vz,
        inlet,
        outlet,
    )

    (bottom || top) &&
        @launch (1:size(Vx, 1), 1:size(Vz, 3)) set_ghosts_walls_bottom_top_3d!(
            Vx,
            Vz,
            bottom,
            top,
        )

    (front || back) &&
        @launch (1:size(Vx, 1), 1:size(Vy, 2)) set_ghosts_walls_front_back_3d!(
            Vx,
            Vy,
            front,
            back,
        )

    return
end

@parallel_indices (iy, iz) function set_pressure_ghosts_inlet_outlet_3d!(
    P,
    Pin,
    Pout,
    inlet,
    outlet,
)
    @inbounds begin
        if inlet
            P[1, iy, iz] = 2 * Pin - P[2, iy, iz]
        end

        if outlet
            P[size(P, 1), iy, iz] = 2 * Pout - P[size(P, 1)-1, iy, iz]
        end
    end

    return
end

@parallel_indices (ix, iz) function set_pressure_ghosts_walls_bottom_top_3d!(P, bottom, top)
    @inbounds begin
        if bottom
            P[ix, 1, iz] = P[ix, 2, iz]
        end

        if top
            P[ix, size(P, 2), iz] = P[ix, size(P, 2)-1, iz]
        end
    end

    return
end

@parallel_indices (ix, iy) function set_pressure_ghosts_walls_front_back_3d!(P, front, back)
    @inbounds begin
        if front
            P[ix, iy, 1] = P[ix, iy, 2]
        end

        if back
            P[ix, iy, size(P, 3)] = P[ix, iy, size(P, 3)-1]
        end
    end

    return
end

function set_pressure_ghosts_3d!(P, Pin, Pout, grid)
    (; inlet, outlet, bottom, top, front, back) = grid

    (inlet || outlet) &&
        @launch (2:(size(P, 2)-1), 2:(size(P, 3)-1)) set_pressure_ghosts_inlet_outlet_3d!(
            P,
            Pin,
            Pout,
            inlet,
            outlet,
        )

    (bottom || top) &&
        @launch (1:size(P, 1), 1:size(P, 3)) set_pressure_ghosts_walls_bottom_top_3d!(
            P,
            bottom,
            top,
        )

    (front || back) &&
        @launch (1:size(P, 1), 1:size(P, 2)) set_pressure_ghosts_walls_front_back_3d!(
            P,
            front,
            back,
        )

    return
end


# explicit Euler step of the viscous term (7-point Laplacian), into the second buffers
@parallel_indices (ix, iy, iz) function viscous_step_x_3d!(
    Vx2,
    Vx,
    delta_t,
    eta,
    dx,
    dy,
    dz,
)
    @inbounds Vx2[ix+1, iy+1, iz+1] =
        Vx[ix+1, iy+1, iz+1] +
        delta_t *
        eta *
        (
            (Vx[ix+2, iy+1, iz+1] - 2 * Vx[ix+1, iy+1, iz+1] + Vx[ix, iy+1, iz+1]) / dx^2 +
            (Vx[ix+1, iy+2, iz+1] - 2 * Vx[ix+1, iy+1, iz+1] + Vx[ix+1, iy, iz+1]) / dy^2 +
            (Vx[ix+1, iy+1, iz+2] - 2 * Vx[ix+1, iy+1, iz+1] + Vx[ix+1, iy+1, iz]) / dz^2
        )
    return
end

@parallel_indices (ix, iy, iz) function viscous_step_y_3d!(
    Vy2,
    Vy,
    delta_t,
    eta,
    dx,
    dy,
    dz,
)
    @inbounds Vy2[ix+1, iy+1, iz+1] =
        Vy[ix+1, iy+1, iz+1] +
        delta_t *
        eta *
        (
            (Vy[ix+2, iy+1, iz+1] - 2 * Vy[ix+1, iy+1, iz+1] + Vy[ix, iy+1, iz+1]) / dx^2 +
            (Vy[ix+1, iy+2, iz+1] - 2 * Vy[ix+1, iy+1, iz+1] + Vy[ix+1, iy, iz+1]) / dy^2 +
            (Vy[ix+1, iy+1, iz+2] - 2 * Vy[ix+1, iy+1, iz+1] + Vy[ix+1, iy+1, iz]) / dz^2
        )
    return
end

@parallel_indices (ix, iy, iz) function viscous_step_z_3d!(
    Vz2,
    Vz,
    delta_t,
    eta,
    dx,
    dy,
    dz,
)
    @inbounds Vz2[ix+1, iy+1, iz+1] =
        Vz[ix+1, iy+1, iz+1] +
        delta_t *
        eta *
        (
            (Vz[ix+2, iy+1, iz+1] - 2 * Vz[ix+1, iy+1, iz+1] + Vz[ix, iy+1, iz+1]) / dx^2 +
            (Vz[ix+1, iy+2, iz+1] - 2 * Vz[ix+1, iy+1, iz+1] + Vz[ix+1, iy, iz+1]) / dy^2 +
            (Vz[ix+1, iy+1, iz+2] - 2 * Vz[ix+1, iy+1, iz+1] + Vz[ix+1, iy+1, iz]) / dz^2
        )
    return
end

# velocities interpolated to the faces of another component: average of the four values
# around the face in the plane of the two components
# y-velocity on the x-faces
@parallel_indices (ix, iy, iz) function interpolate_Vyx_3d!(Vyx, Vy)
    @inbounds Vyx[ix, iy, iz] =
        0.25 * (
            Vy[ix, iy+1, iz+1] +
            Vy[ix+1, iy+1, iz+1] +
            Vy[ix, iy+2, iz+1] +
            Vy[ix+1, iy+2, iz+1]
        )
    return
end

# z-velocity on the x-faces
@parallel_indices (ix, iy, iz) function interpolate_Vzx_3d!(Vzx, Vz)
    @inbounds Vzx[ix, iy, iz] =
        0.25 * (
            Vz[ix, iy+1, iz+1] +
            Vz[ix+1, iy+1, iz+1] +
            Vz[ix, iy+1, iz+2] +
            Vz[ix+1, iy+1, iz+2]
        )
    return
end

# x-velocity on the y-faces
@parallel_indices (ix, iy, iz) function interpolate_Vxy_3d!(Vxy, Vx)
    @inbounds Vxy[ix, iy, iz] =
        0.25 * (
            Vx[ix+1, iy, iz+1] +
            Vx[ix+2, iy, iz+1] +
            Vx[ix+1, iy+1, iz+1] +
            Vx[ix+2, iy+1, iz+1]
        )
    return
end

# z-velocity on the y-faces
@parallel_indices (ix, iy, iz) function interpolate_Vzy_3d!(Vzy, Vz)
    @inbounds Vzy[ix, iy, iz] =
        0.25 * (
            Vz[ix+1, iy, iz+1] +
            Vz[ix+1, iy+1, iz+1] +
            Vz[ix+1, iy, iz+2] +
            Vz[ix+1, iy+1, iz+2]
        )
    return
end

# x-velocity on the z-faces
@parallel_indices (ix, iy, iz) function interpolate_Vxz_3d!(Vxz, Vx)
    @inbounds Vxz[ix, iy, iz] =
        0.25 * (
            Vx[ix+1, iy+1, iz] +
            Vx[ix+2, iy+1, iz] +
            Vx[ix+1, iy+1, iz+1] +
            Vx[ix+2, iy+1, iz+1]
        )
    return
end

# y-velocity on the z-faces
@parallel_indices (ix, iy, iz) function interpolate_Vyz_3d!(Vyz, Vy)
    @inbounds Vyz[ix, iy, iz] =
        0.25 * (
            Vy[ix+1, iy+1, iz] +
            Vy[ix+1, iy+2, iz] +
            Vy[ix+1, iy+1, iz+1] +
            Vy[ix+1, iy+2, iz+1]
        )
    return
end

# first order upwind advection, non-conservative form (V⋅∇)V, into the second buffers
@parallel_indices (ix, iy, iz) function advection_step_x_3d!(
    Vx2,
    Vx,
    Vyx,
    Vzx,
    delta_t,
    dx,
    dy,
    dz,
)
    @inbounds Vx2[ix+1, iy+1, iz+1] =
        Vx[ix+1, iy+1, iz+1] -
        delta_t * (
            max(Vx[ix+1, iy+1, iz+1], 0) * (Vx[ix+1, iy+1, iz+1] - Vx[ix, iy+1, iz+1]) /
            dx +
            min(Vx[ix+1, iy+1, iz+1], 0) * (Vx[ix+2, iy+1, iz+1] - Vx[ix+1, iy+1, iz+1]) /
            dx +
            max(Vyx[ix, iy, iz], 0) * (Vx[ix+1, iy+1, iz+1] - Vx[ix+1, iy, iz+1]) / dy +
            min(Vyx[ix, iy, iz], 0) * (Vx[ix+1, iy+2, iz+1] - Vx[ix+1, iy+1, iz+1]) / dy +
            max(Vzx[ix, iy, iz], 0) * (Vx[ix+1, iy+1, iz+1] - Vx[ix+1, iy+1, iz]) / dz +
            min(Vzx[ix, iy, iz], 0) * (Vx[ix+1, iy+1, iz+2] - Vx[ix+1, iy+1, iz+1]) / dz
        )
    return
end

@parallel_indices (ix, iy, iz) function advection_step_y_3d!(
    Vy2,
    Vy,
    Vxy,
    Vzy,
    delta_t,
    dx,
    dy,
    dz,
)
    @inbounds Vy2[ix+1, iy+1, iz+1] =
        Vy[ix+1, iy+1, iz+1] -
        delta_t * (
            max(Vxy[ix, iy, iz], 0) * (Vy[ix+1, iy+1, iz+1] - Vy[ix, iy+1, iz+1]) / dx +
            min(Vxy[ix, iy, iz], 0) * (Vy[ix+2, iy+1, iz+1] - Vy[ix+1, iy+1, iz+1]) / dx +
            max(Vy[ix+1, iy+1, iz+1], 0) * (Vy[ix+1, iy+1, iz+1] - Vy[ix+1, iy, iz+1]) /
            dy +
            min(Vy[ix+1, iy+1, iz+1], 0) * (Vy[ix+1, iy+2, iz+1] - Vy[ix+1, iy+1, iz+1]) /
            dy +
            max(Vzy[ix, iy, iz], 0) * (Vy[ix+1, iy+1, iz+1] - Vy[ix+1, iy+1, iz]) / dz +
            min(Vzy[ix, iy, iz], 0) * (Vy[ix+1, iy+1, iz+2] - Vy[ix+1, iy+1, iz+1]) / dz
        )
    return
end

@parallel_indices (ix, iy, iz) function advection_step_z_3d!(
    Vz2,
    Vz,
    Vxz,
    Vyz,
    delta_t,
    dx,
    dy,
    dz,
)
    @inbounds Vz2[ix+1, iy+1, iz+1] =
        Vz[ix+1, iy+1, iz+1] -
        delta_t * (
            max(Vxz[ix, iy, iz], 0) * (Vz[ix+1, iy+1, iz+1] - Vz[ix, iy+1, iz+1]) / dx +
            min(Vxz[ix, iy, iz], 0) * (Vz[ix+2, iy+1, iz+1] - Vz[ix+1, iy+1, iz+1]) / dx +
            max(Vyz[ix, iy, iz], 0) * (Vz[ix+1, iy+1, iz+1] - Vz[ix+1, iy, iz+1]) / dy +
            min(Vyz[ix, iy, iz], 0) * (Vz[ix+1, iy+2, iz+1] - Vz[ix+1, iy+1, iz+1]) / dy +
            max(Vz[ix+1, iy+1, iz+1], 0) * (Vz[ix+1, iy+1, iz+1] - Vz[ix+1, iy+1, iz]) /
            dz +
            min(Vz[ix+1, iy+1, iz+1], 0) * (Vz[ix+1, iy+1, iz+2] - Vz[ix+1, iy+1, iz+1]) /
            dz
        )
    return
end

# pressure update along the search vector
@parallel_indices (ix, iy, iz) function update_pressure_3d!(P, DP, alpha)
    @inbounds P[ix+1, iy+1, iz+1] += alpha * DP[ix, iy, iz]
    return
end

# fluid fluxes of the corrected velocity, zero through the walls (omega_y, omega_z = 0)
@parallel_indices (ix, iy, iz) function flux_x_3d!(qx, Vx, P, omega_x, delta_t, dx)
    @inbounds qx[ix, iy, iz] =
        omega_x[ix, iy, iz] *
        (Vx[ix+1, iy+1, iz+1] - delta_t * (P[ix+1, iy+1, iz+1] - P[ix, iy+1, iz+1]) / dx)
    return
end

@parallel_indices (ix, iy, iz) function flux_y_3d!(qy, Vy, P, omega_y, delta_t, dy)
    @inbounds qy[ix, iy, iz] =
        omega_y[ix, iy, iz] *
        (Vy[ix+1, iy+1, iz+1] - delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy, iz+1]) / dy)
    return
end

@parallel_indices (ix, iy, iz) function flux_z_3d!(qz, Vz, P, omega_z, delta_t, dz)
    @inbounds qz[ix, iy, iz] =
        omega_z[ix, iy, iz] *
        (Vz[ix+1, iy+1, iz+1] - delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy+1, iz]) / dz)
    return
end

# continuity residual
@parallel_indices (ix, iy, iz) function residual_3d!(RP, qx, qy, qz, dx, dy, dz)
    @inbounds RP[ix, iy, iz] = -(
        (qx[ix+1, iy, iz] - qx[ix, iy, iz]) / dx +
        (qy[ix, iy+1, iz] - qy[ix, iy, iz]) / dy +
        (qz[ix, iy, iz+1] - qz[ix, iy, iz]) / dz
    )
    return
end

# continuity residual with the six face fluxes of the cell computed inline: the same
# operations as flux_x_3d!, flux_y_3d!, flux_z_3d! and residual_3d!, without the arrays qx,
# qy and qz
@parallel_indices (ix, iy, iz) function residual_fused_3d!(
    RP,
    Vx,
    Vy,
    Vz,
    P,
    omega_x,
    omega_y,
    omega_z,
    delta_t,
    dx,
    dy,
    dz,
)
    @inbounds begin
        qx_w =
            omega_x[ix, iy, iz] * (
                Vx[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix, iy+1, iz+1]) / dx
            )
        qx_e =
            omega_x[ix+1, iy, iz] * (
                Vx[ix+2, iy+1, iz+1] -
                delta_t * (P[ix+2, iy+1, iz+1] - P[ix+1, iy+1, iz+1]) / dx
            )
        qy_s =
            omega_y[ix, iy, iz] * (
                Vy[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy, iz+1]) / dy
            )
        qy_n =
            omega_y[ix, iy+1, iz] * (
                Vy[ix+1, iy+2, iz+1] -
                delta_t * (P[ix+1, iy+2, iz+1] - P[ix+1, iy+1, iz+1]) / dy
            )
        qz_f =
            omega_z[ix, iy, iz] * (
                Vz[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy+1, iz]) / dz
            )
        qz_b =
            omega_z[ix, iy, iz+1] * (
                Vz[ix+1, iy+1, iz+2] -
                delta_t * (P[ix+1, iy+1, iz+2] - P[ix+1, iy+1, iz+1]) / dz
            )

        RP[ix, iy, iz] = -((qx_e - qx_w) / dx + (qy_n - qy_s) / dy + (qz_b - qz_f) / dz)
    end
    return
end

# One pressure iteration in a single pass: residual (as residual_fused_3d!), preconditioned
# residual, search vector, and the pressure update of the next iteration, written into the
# second buffer P2 (the stencil reads the neighbours of P). ZP is only stored on request.
@parallel_indices (ix, iy, iz) function pressure_iteration_3d!(
    P2,
    DP,
    ZP,
    P,
    Vx,
    Vy,
    Vz,
    omega_x,
    omega_y,
    omega_z,
    QP,
    delta_t,
    dx,
    dy,
    dz,
    alpha,
    beta,
    save_ZP,
)
    @inbounds begin
        qx_w =
            omega_x[ix, iy, iz] * (
                Vx[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix, iy+1, iz+1]) / dx
            )
        qx_e =
            omega_x[ix+1, iy, iz] * (
                Vx[ix+2, iy+1, iz+1] -
                delta_t * (P[ix+2, iy+1, iz+1] - P[ix+1, iy+1, iz+1]) / dx
            )
        qy_s =
            omega_y[ix, iy, iz] * (
                Vy[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy, iz+1]) / dy
            )
        qy_n =
            omega_y[ix, iy+1, iz] * (
                Vy[ix+1, iy+2, iz+1] -
                delta_t * (P[ix+1, iy+2, iz+1] - P[ix+1, iy+1, iz+1]) / dy
            )
        qz_f =
            omega_z[ix, iy, iz] * (
                Vz[ix+1, iy+1, iz+1] -
                delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy+1, iz]) / dz
            )
        qz_b =
            omega_z[ix, iy, iz+1] * (
                Vz[ix+1, iy+1, iz+2] -
                delta_t * (P[ix+1, iy+1, iz+2] - P[ix+1, iy+1, iz+1]) / dz
            )

        RP_c = -((qx_e - qx_w) / dx + (qy_n - qy_s) / dy + (qz_b - qz_f) / dz)
        ZP_c = QP[ix, iy, iz] * RP_c / delta_t
        DP_c = DP[ix, iy, iz] * beta + ZP_c

        if save_ZP
            ZP[ix, iy, iz] = ZP_c
        end
        DP[ix, iy, iz] = DP_c
        P2[ix+1, iy+1, iz+1] = P[ix+1, iy+1, iz+1] + alpha * DP_c
    end
    return
end

# save the preconditioned residual
@parallel_indices (ix, iy, iz) function save_residual_3d!(ZP0, ZP)
    @inbounds ZP0[ix, iy, iz] = ZP[ix, iy, iz]
    return
end

# preconditioned residual
@parallel_indices (ix, iy, iz) function precondition_3d!(ZP, QP, RP, delta_t)
    @inbounds ZP[ix, iy, iz] = QP[ix, iy, iz] * RP[ix, iy, iz] / delta_t
    return
end

# change of the preconditioned residual since it was saved
@parallel_indices (ix, iy, iz) function residual_change_3d!(ZP0, ZP)
    @inbounds ZP0[ix, iy, iz] = ZP[ix, iy, iz] - ZP0[ix, iy, iz]
    return
end

# search vector
@parallel_indices (ix, iy, iz) function update_search_3d!(DP, ZP, beta)
    @inbounds DP[ix, iy, iz] = DP[ix, iy, iz] * beta + ZP[ix, iy, iz]
    return
end

# velocity correction, then zero velocity inside the body; the wall faces of Vy and Vz are
# included and reset to zero by the mask (omega_y, omega_z = 0 on the walls)
@parallel_indices (ix, iy, iz) function correct_Vx_3d!(Vx, P, omega_x, delta_t, dx)
    @inbounds begin
        Vx[ix+1, iy+1, iz+1] -= delta_t * (P[ix+1, iy+1, iz+1] - P[ix, iy+1, iz+1]) / dx
        Vx[ix+1, iy+1, iz+1] = ifelse(omega_x[ix, iy, iz] > 0, Vx[ix+1, iy+1, iz+1], 0.0)
    end
    return
end

@parallel_indices (ix, iy, iz) function correct_Vy_3d!(Vy, P, omega_y, delta_t, dy)
    @inbounds begin
        Vy[ix+1, iy+1, iz+1] -= delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy, iz+1]) / dy
        Vy[ix+1, iy+1, iz+1] = ifelse(omega_y[ix, iy, iz] > 0, Vy[ix+1, iy+1, iz+1], 0.0)
    end
    return
end

@parallel_indices (ix, iy, iz) function correct_Vz_3d!(Vz, P, omega_z, delta_t, dz)
    @inbounds begin
        Vz[ix+1, iy+1, iz+1] -= delta_t * (P[ix+1, iy+1, iz+1] - P[ix+1, iy+1, iz]) / dz
        Vz[ix+1, iy+1, iz+1] = ifelse(omega_z[ix, iy, iz] > 0, Vz[ix+1, iy+1, iz+1], 0.0)
    end
    return
end

# divergence of the fluid flux
@parallel_indices (ix, iy, iz) function divergence_3d!(
    theta,
    Vx,
    Vy,
    Vz,
    omega_x,
    omega_y,
    omega_z,
    dx,
    dy,
    dz,
)
    @inbounds theta[ix, iy, iz] =
        (
            omega_x[ix+1, iy, iz] * Vx[ix+2, iy+1, iz+1] -
            omega_x[ix, iy, iz] * Vx[ix+1, iy+1, iz+1]
        ) / dx +
        (
            omega_y[ix, iy+1, iz] * Vy[ix+1, iy+2, iz+1] -
            omega_y[ix, iy, iz] * Vy[ix+1, iy+1, iz+1]
        ) / dy +
        (
            omega_z[ix, iy, iz+1] * Vz[ix+1, iy+1, iz+2] -
            omega_z[ix, iy, iz] * Vz[ix+1, iy+1, iz+1]
        ) / dz
    return
end
