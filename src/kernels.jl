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
@views function diffuse_velocity!(Vx, Vy, Vxe, Vye, eta, delta_t, dx, dy)
    @. Vx +=
        delta_t *
        eta *
        (
            (
                Vxe[3:end, 2:(end-1)] - 2 * Vxe[2:(end-1), 2:(end-1)] +
                Vxe[1:(end-2), 2:(end-1)]
            ) / dx^2 +
            (
                Vxe[2:(end-1), 3:end] - 2 * Vxe[2:(end-1), 2:(end-1)] +
                Vxe[2:(end-1), 1:(end-2)]
            ) / dy^2
        )
    @. Vy[:, 2:(end-1)] +=
        delta_t *
        eta *
        (
            (
                Vye[3:end, 2:(end-1)] - 2 * Vye[2:(end-1), 2:(end-1)] +
                Vye[1:(end-2), 2:(end-1)]
            ) / dx^2 +
            (
                Vye[2:(end-1), 3:end] - 2 * Vye[2:(end-1), 2:(end-1)] +
                Vye[2:(end-1), 1:(end-2)]
            ) / dy^2
        )
    return
end

# velocities interpolated to the faces of the other component
@views function interpolate_velocities!(Vyx, Vxy, Vx, Vye)
    @. Vyx =
        0.25 * (
            Vye[1:(end-1), 1:(end-1)] +
            Vye[2:end, 1:(end-1)] +
            Vye[1:(end-1), 2:end] +
            Vye[2:end, 2:end]
        )
    @. Vxy =
        0.25 * (
            Vx[1:(end-1), 1:(end-1)] +
            Vx[2:end, 1:(end-1)] +
            Vx[1:(end-1), 2:end] +
            Vx[2:end, 2:end]
        )
    return
end

# velocity advection, first order upwind, non-conservative form (V⋅∇)V
@views function advect_velocity!(Vx, Vy, Vxe, Vye, Vyx, Vxy, delta_t, dx, dy)
    @. Vx -=
        delta_t * (
            max(Vx, 0) * (Vxe[2:(end-1), 2:(end-1)] - Vxe[1:(end-2), 2:(end-1)]) / dx +
            min(Vx, 0) * (Vxe[3:end, 2:(end-1)] - Vxe[2:(end-1), 2:(end-1)]) / dx +
            max(Vyx, 0) * (Vxe[2:(end-1), 2:(end-1)] - Vxe[2:(end-1), 1:(end-2)]) / dy +
            min(Vyx, 0) * (Vxe[2:(end-1), 3:end] - Vxe[2:(end-1), 2:(end-1)]) / dy
        )
    @. Vy[:, 2:(end-1)] -=
        delta_t * (
            max(Vxy, 0) * (Vye[2:(end-1), 2:(end-1)] - Vye[1:(end-2), 2:(end-1)]) / dx +
            min(Vxy, 0) * (Vye[3:end, 2:(end-1)] - Vye[2:(end-1), 2:(end-1)]) / dx +
            max(Vy[:, 2:(end-1)], 0) *
            (Vye[2:(end-1), 2:(end-1)] - Vye[2:(end-1), 1:(end-2)]) / dy +
            min(Vy[:, 2:(end-1)], 0) * (Vye[2:(end-1), 3:end] - Vye[2:(end-1), 2:(end-1)]) /
            dy
        )
    return
end

# pressure update along the search vector
function update_pressure!(P, DP, alpha)
    @. P += alpha * DP
    return
end

# fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet
@views function compute_fluxes!(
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
    @. qx[2:(end-1), :] =
        omega_x[2:(end-1), :] *
        (Vx[2:(end-1), :] - delta_t * (P[2:end, :] - P[1:(end-1), :]) / dx) # interior
    @. qy[:, 2:(end-1)] =
        omega_y[:, 2:(end-1)] *
        (Vy[:, 2:(end-1)] - delta_t * (P[:, 2:end] - P[:, 1:(end-1)]) / dy) # interior
    @. qx[1, :] = omega_x[1, :] * (Vx[1, :] - delta_t * (P[1, :] - Pin) / (dx / 2)) # inlet
    @. qx[end, :] = omega_x[end, :] * (Vx[end, :] - delta_t * (Pout - P[end, :]) / (dx / 2)) # outlet
    return
end

# continuity residual: negative divergence of the fluid fluxes
@views function compute_residual!(RP, qx, qy, dx, dy)
    @. RP =
        -((qx[2:end, :] - qx[1:(end-1), :]) / dx + (qy[:, 2:end] - qy[:, 1:(end-1)]) / dy)
    return
end

# preconditioned residual
function precondition!(ZP, QP, RP, delta_t)
    @. ZP = QP * RP / delta_t
    return
end

# search vector update
function update_search_direction!(DP, ZP, beta)
    @. DP = DP * beta + ZP
    return
end

# velocity correction step, zero velocity inside the body
@views function correct_velocity!(Vx, Vy, P, omega_x, omega_y, Pin, Pout, delta_t, dx, dy)
    @. Vx[2:(end-1), :] -= delta_t * (P[2:end, :] - P[1:(end-1), :]) / dx
    @. Vx[1, :] -= delta_t * (P[1, :] - Pin) / (dx / 2)
    @. Vx[end, :] -= delta_t * (Pout - P[end, :]) / (dx / 2)
    @. Vy[:, 2:(end-1)] -= delta_t * (P[:, 2:end] - P[:, 1:(end-1)]) / dy
    @. Vx = ifelse(omega_x > 0, Vx, 0.0)
    @. Vy = ifelse(omega_y > 0, Vy, 0.0)
    return
end

# divergence of the fluid flux
@views function compute_divergence!(theta, Vx, Vy, omega_x, omega_y, dx, dy)
    @. theta =
        (omega_x[2:end, :] * Vx[2:end, :] - omega_x[1:(end-1), :] * Vx[1:(end-1), :]) / dx +
        (omega_y[:, 2:end] * Vy[:, 2:end] - omega_y[:, 1:(end-1)] * Vy[:, 1:(end-1)]) / dy
    return
end

# velocity magnitude in the cell centres
@views function compute_velocity_magnitude!(Vc, Vx, Vy)
    @. Vc = sqrt(
        (0.5 * (Vx[1:(end-1), :] + Vx[2:end, :]))^2 +
        (0.5 * (Vy[:, 1:(end-1)] + Vy[:, 2:end]))^2,
    )
    return
end

# vorticity in the interior vertices
@views function compute_vorticity!(vort_z, Vx, Vy, dx, dy)
    @. vort_z =
        (Vy[2:end, 2:(end-1)] - Vy[1:(end-1), 2:(end-1)]) / dx -
        (Vx[2:(end-1), 2:end] - Vx[2:(end-1), 1:(end-1)]) / dy
    return
end
