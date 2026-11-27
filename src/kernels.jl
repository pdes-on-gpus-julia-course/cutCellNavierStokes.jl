
# copy the velocities into the extended arrays and set the ghost values:
# zero gradient at the inlet and outlet, no slip at the walls
@views function set_ghost_cells!(Vxe, Vye, Vx, Vy)
    @. Vxe[2:(end-1), 2:(end-1)] = Vx
    @. Vxe[1, 2:(end-1)] = Vx[1, :]
    @. Vxe[end, 2:(end-1)] = Vx[end, :]
    @. Vxe[:, 1] = -Vxe[:, 2]
    @. Vxe[:, end] = -Vxe[:, end-1]
    @. Vye[2:(end-1), :] = Vy
    @. Vye[1, :] = Vy[1, :]
    @. Vye[end, :] = Vy[end, :]
    return
end

# preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, scaled by delta_t
# in the iterations, zero in the cells completely covered by the body
@views function init_preconditioner!(QP, omega_x, omega_y, dx, dy)
    @. QP =
        (omega_x[1:(end-1), :] + omega_x[2:end, :]) / dx^2 +
        (omega_y[:, 1:(end-1)] + omega_y[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    return
end

# initial guess: linear pressure profile
function init_pressure!(P, xc, yc, Pin, Pout, lx)
    @. P = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    return
end

# time step: advection, diffusion, and acceleration limits
function compute_timestep(Vx, Vy, dx, dy, eta, f)
    delta_t_adv = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy)) / 2.1
    delta_t_visc = min(dx, dy)^2 / eta / 4.1
    delta_t_force = sqrt(min(dx, dy) / f) / 2.1
    return min(delta_t_adv, delta_t_visc, delta_t_force)
end

# explicit Euler step of the viscous term, using the extended arrays Vxe, Vye for the neighbours
@parallel function diffuse_velocity!(Vx, Vy, Vxe, Vye, eta, delta_t, dx, dy)
    @all(Vx) = @all(Vx) + delta_t * eta * (@d2_xi(Vxe) / dx^2 + @d2_yi(Vxe) / dy^2)
    @inn_y(Vy) = @inn_y(Vy) + delta_t * eta * (@d2_xi(Vye) / dx^2 + @d2_yi(Vye) / dy^2)
    return
end

# velocities interpolated to the faces of the other component
@parallel function interpolate_velocities!(Vyx, Vxy, Vx, Vye)
    @all(Vyx) = @av(Vye)
    @all(Vxy) = @av(Vx)
    return
end

# velocity advection, first order upwind, non-conservative form (V⋅∇)V
@parallel_indices (ix, iy) function advect_velocity_Vx!(Vx, Vxe, Vyx, delta_t, dx, dy)
    if ix <= size(Vx, 1) && iy <= size(Vx, 2)
        Vx[ix, iy] -=
            delta_t * (
                max(Vx[ix, iy], 0) * (Vxe[ix+1, iy+1] - Vxe[ix, iy+1]) / dx +
                min(Vx[ix, iy], 0) * (Vxe[ix+2, iy+1] - Vxe[ix+1, iy+1]) / dx +
                max(Vyx[ix, iy], 0) * (Vxe[ix+1, iy+1] - Vxe[ix+1, iy]) / dy +
                min(Vyx[ix, iy], 0) * (Vxe[ix+1, iy+2] - Vxe[ix+1, iy+1]) / dy
            )
    end
    return
end

@parallel_indices (ix, iy) function advect_velocity_Vy!(Vy, Vye, Vxy, delta_t, dx, dy)
    if ix <= size(Vy, 1) && iy <= size(Vy, 2) - 2
        Vy[ix, iy+1] -=
            delta_t * (
                max(Vxy[ix, iy], 0) * (Vye[ix+1, iy+1] - Vye[ix, iy+1]) / dx +
                min(Vxy[ix, iy], 0) * (Vye[ix+2, iy+1] - Vye[ix+1, iy+1]) / dx +
                max(Vy[ix, iy+1], 0) * (Vye[ix+1, iy+1] - Vye[ix+1, iy]) / dy +
                min(Vy[ix, iy+1], 0) * (Vye[ix+1, iy+2] - Vye[ix+1, iy+1]) / dy
            )
    end
    return
end

# pressure update along the search vector
@parallel function update_pressure!(P, DP, alpha)
    @all(P) = @all(P) + alpha * @all(DP)
    return
end

# fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet
@parallel function compute_fluxes_interior!(
    qx,
    qy,
    Vx,
    Vy,
    P,
    omega_x,
    omega_y,
    delta_t,
    dx,
    dy,
)
    @inn_x(qx) = @inn_x(omega_x) * (@inn_x(Vx) - delta_t * @d_xa(P) / dx)
    @inn_y(qy) = @inn_y(omega_y) * (@inn_y(Vy) - delta_t * @d_ya(P) / dy)

    return
end

function compute_fluxes_boundary!(
    qx,
    qy,
    Vx,
    Vy,
    P,
    omega_x,
    omega_y,
    Pin,
    Pout,
    delta_t,
    dx,
    dy,
)

    @. qx[1, :] = omega_x[1, :] * (Vx[1, :] - delta_t * (P[1, :] - Pin) / (dx / 2)) # inlet
    @. qx[end, :] = omega_x[end, :] * (Vx[end, :] - delta_t * (Pout - P[end, :]) / (dx / 2)) # outlet
    return
end

# continuity residual: negative divergence of the fluid fluxes
@parallel function compute_residual!(RP, qx, qy, dx, dy)
    @all(RP) = -@d_xa(qx)/dx - @d_ya(qy)/dy
    return
end

# preconditioned residual
@parallel function precondition!(ZP, QP, RP, delta_t)
    @all(ZP) = @all(RP)*@all(QP) / delta_t
    return
end

# search vector update
@parallel function update_search_direction!(DP, ZP, beta)
    @all(DP) = @all(DP) * beta + @all(ZP)
    return
end

# velocity correction step, zero velocity inside the body
@parallel function correct_velocity_interior!(Vx, Vy, P, delta_t, dx, dy)
    @inn_x(Vx) = @inn_x(Vx) - delta_t * @d_xa(P)/dx
    @inn_y(Vy) = @inn_y(Vy) - delta_t * @d_ya(P)/dy
    return
end

function correct_velocity_boundary!(Vx, Vy, P, omega_x, omega_y, Pin, Pout, delta_t, dx, dy)
    @. Vx[1, :] -= delta_t * (P[1, :] - Pin) / (dx / 2)
    @. Vx[end, :] -= delta_t * (Pout - P[end, :]) / (dx / 2)
    @. Vx = ifelse(omega_x > 0, Vx, 0.0)
    @. Vy = ifelse(omega_y > 0, Vy, 0.0)

end

# divergence of the fluid flux
@parallel_indices (ix, iy) function compute_divergence!(
    theta,
    Vx,
    Vy,
    omega_x,
    omega_y,
    dx,
    dy,
)
    if ix <= size(theta, 1) && iy <= size(theta, 2)
        theta[ix, iy] =
            (omega_x[ix+1, iy] * Vx[ix+1, iy] - omega_x[ix, iy] * Vx[ix, iy]) / dx +
            (omega_y[ix, iy+1] * Vy[ix, iy+1] - omega_y[ix, iy] * Vy[ix, iy]) / dy
    end
    return
end

# velocity magnitude in the cell centres
@parallel function compute_velocity_magnitude!(Vc, Vx, Vy)
    @all(Vc) = sqrt(@av_xa(Vx)^2 + @av_ya(Vy)^2)
    return
end

# vorticity in the interior vertices
@parallel function compute_vorticity!(vort_z, Vx, Vy, dx, dy)
    @all(vort_z) = @d_xi(Vy) / dx - @d_yi(Vx) / dy
    return
end
