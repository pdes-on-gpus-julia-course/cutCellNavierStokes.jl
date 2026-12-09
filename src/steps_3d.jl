@views function max_abs_velocity(F::Fields3D, grid)
    Vx_max = global_max(maximum(abs, F.Vx[2:(end-1), 2:(end-1), 2:(end-1)]), grid.comm)
    Vy_max = global_max(maximum(abs, F.Vy[2:(end-1), 2:(end-1), 2:(end-1)]), grid.comm)
    Vz_max = global_max(maximum(abs, F.Vz[2:(end-1), 2:(end-1), 2:(end-1)]), grid.comm)
    return Vx_max, Vy_max, Vz_max
end

function time_step(F::Fields3D, grid, eta, f)
    (; dx, dy, dz) = grid
    Vx_max, Vy_max, Vz_max = max_abs_velocity(F, grid)

    h_min = min(dx, dy, dz)
    delta_t_adv = min(dx / Vx_max, dy / Vy_max, dz / Vz_max) / 2.1
    delta_t_visc = h_min^2 / eta / 6.1
    delta_t_force = sqrt(h_min / f) / 2.1

    return min(delta_t_adv, delta_t_visc, delta_t_force)
end

# local y-faces updated by the Vy kernels: `vy_face_range` of steps_2d.jl, shared with 2D (a
# second definition here would overwrite it, which precompilation does not allow).
# Local z-faces updated by the Vz kernels: all but the faces on a domain wall, whose velocity
# is zero (on one process the interior faces 2:nz)
vz_face_range(grid) = (grid.front ? 2 : 1):(grid.back ? grid.nz : grid.nz+1)

# ghost values of the velocities: boundary conditions on the sides of the domain, then the
# halo from the neighbouring processes
function update_velocity_ghosts!(Vx, Vy, Vz, grid)
    set_ghost_cells_3d!(Vx, Vy, Vz, grid)
    sync_before_exchange(grid)
    update_halo!(Vx, Vy, Vz)
    return
end

function diffuse!(F::Fields3D, grid, delta_t, eta)
    (; nx, ny, nz, dx, dy, dz) = grid
    (; Vx, Vy, Vz, Vx2, Vy2, Vz2) = F
    jy = vy_face_range(grid)
    kz = vz_face_range(grid)

    update_velocity_ghosts!(Vx, Vy, Vz, grid)

    @launch (1:(nx+1), 1:ny, 1:nz) viscous_step_x_3d!(Vx2, Vx, delta_t, eta, dx, dy, dz)
    isempty(jy) ||
        @launch (1:nx, jy, 1:nz) viscous_step_y_3d!(Vy2, Vy, delta_t, eta, dx, dy, dz)
    isempty(kz) ||
        @launch (1:nx, 1:ny, kz) viscous_step_z_3d!(Vz2, Vz, delta_t, eta, dx, dy, dz)
    swap_velocity_buffers!(F)

    return
end

function advect!(F::Fields3D, grid, delta_t)
    (; nx, ny, nz, dx, dy, dz) = grid
    (; Vx, Vy, Vz, Vx2, Vy2, Vz2, Vyx, Vzx, Vxy, Vzy, Vxz, Vyz) = F
    jy = vy_face_range(grid)
    kz = vz_face_range(grid)

    update_velocity_ghosts!(Vx, Vy, Vz, grid)

    @launch (1:(nx+1), 1:ny, 1:nz) interpolate_Vyx_3d!(Vyx, Vy)
    @launch (1:(nx+1), 1:ny, 1:nz) interpolate_Vzx_3d!(Vzx, Vz)
    if !isempty(jy)
        @launch (1:nx, jy, 1:nz) interpolate_Vxy_3d!(Vxy, Vx)
        @launch (1:nx, jy, 1:nz) interpolate_Vzy_3d!(Vzy, Vz)
    end
    if !isempty(kz)
        @launch (1:nx, 1:ny, kz) interpolate_Vxz_3d!(Vxz, Vx)
        @launch (1:nx, 1:ny, kz) interpolate_Vyz_3d!(Vyz, Vy)
    end

    @launch (1:(nx+1), 1:ny, 1:nz) advection_step_x_3d!(
        Vx2,
        Vx,
        Vyx,
        Vzx,
        delta_t,
        dx,
        dy,
        dz,
    )
    isempty(jy) || @launch (1:nx, jy, 1:nz) advection_step_y_3d!(
        Vy2,
        Vy,
        Vxy,
        Vzy,
        delta_t,
        dx,
        dy,
        dz,
    )
    isempty(kz) || @launch (1:nx, 1:ny, kz) advection_step_z_3d!(
        Vz2,
        Vz,
        Vxz,
        Vyz,
        delta_t,
        dx,
        dy,
        dz,
    )
    swap_velocity_buffers!(F)

    return
end

# pressure Poisson equation, variational immersed boundary (Batty et al., 2007), solved with
# preconditioned accelerated pseudo-transient iterations. Returns the updated `beta` for the
# next time step and the number of iterations run.
function solve_pressure!(
    F::Fields3D,
    ops,
    grid,
    delta_t,
    beta,
    Pin,
    Pout;
    eps_tol,
    niter,
    nchck,
    ndrel,
    verbose,
)
    (; nx, ny, nz, nx_g, dx, dy, dz, me, comm) = grid
    (; Vx, Vy, Vz, P, DP, RP, ZP, ZP0, qx, qy, qz) = F
    (; omega_x_d, omega_y_d, omega_z_d, QP) = ops
    cells = (1:nx, 1:ny, 1:nz)

    iters = 0
    for iter = 1:niter
        iters = iter

        # update solution, refresh the ghost values (Dirichlet pressure at the inlet and
        # outlet, halo from the neighbouring processes)
        alpha = 0.99 * (1 + beta)
        @launch cells update_pressure_3d!(P, DP, alpha)
        set_pressure_ghosts_3d!(P, Pin, Pout, grid)
        sync_before_exchange(grid)
        update_halo!(P)

        # fluid fluxes of the corrected velocity, zero through the walls (omega = 0)
        @launch (1:(nx+1), 1:ny, 1:nz) flux_x_3d!(qx, Vx, P, omega_x_d, delta_t, dx)
        @launch (1:nx, 1:(ny+1), 1:nz) flux_y_3d!(qy, Vy, P, omega_y_d, delta_t, dy)
        @launch (1:nx, 1:ny, 1:(nz+1)) flux_z_3d!(qz, Vz, P, omega_z_d, delta_t, dz)

        # compute residual
        @launch cells residual_3d!(RP, qx, qy, qz, dx, dy, dz)

        # check convergence; global maximum, so that all processes stop at the same iteration
        if iter == 1 || iter % nchck == 0
            err = global_max(maximum(abs, RP), comm)
            if err < eps_tol
                verbose &&
                    me == 0 &&
                    @printf("  converged in %.1f × N iterations\n", iter / nx_g)
                break
            end
        end

        # save old residual
        if iter % ndrel == 0
            @launch cells save_residual_3d!(ZP0, ZP)
        end

        # preconditioned residual
        @launch cells precondition_3d!(ZP, QP, RP, delta_t)

        # update beta
        if iter % ndrel == 0
            @launch cells residual_change_3d!(ZP0, ZP)
            DP2 = global_sum(dot(vec(DP), vec(DP)), comm)
            if DP2 > 0
                gamma = abs(global_sum(dot(vec(DP), vec(ZP0)), comm)) / DP2
                beta = (1 - sqrt(gamma))^2
            end
        end

        # update search vector
        @launch cells update_search_3d!(DP, ZP, beta)
    end

    return beta, iters
end

# velocity correction step, zero velocity inside the body; the wall faces of Vy and Vz are
# included and reset to zero by the mask (omega_y, omega_z = 0 on the walls)
function project!(F::Fields3D, ops, grid, delta_t)
    (; nx, ny, nz, dx, dy, dz) = grid
    (; Vx, Vy, Vz, P) = F
    (; omega_x_d, omega_y_d, omega_z_d) = ops

    @launch (1:(nx+1), 1:ny, 1:nz) correct_Vx_3d!(Vx, P, omega_x_d, delta_t, dx)
    @launch (1:nx, 1:(ny+1), 1:nz) correct_Vy_3d!(Vy, P, omega_y_d, delta_t, dy)
    @launch (1:nx, 1:ny, 1:(nz+1)) correct_Vz_3d!(Vz, P, omega_z_d, delta_t, dz)

    return
end

# divergence of the fluid flux, into F.theta
function flux_divergence!(F::Fields3D, ops, grid)
    (; nx, ny, nz, dx, dy, dz) = grid
    (; theta, Vx, Vy, Vz) = F
    (; omega_x_d, omega_y_d, omega_z_d) = ops

    @launch (1:nx, 1:ny, 1:nz) divergence_3d!(
        theta,
        Vx,
        Vy,
        Vz,
        omega_x_d,
        omega_y_d,
        omega_z_d,
        dx,
        dy,
        dz,
    )

    return
end

# per-step log line, global maxima, printed by process 0
function print_step(it, t, delta_t, F::Fields3D, grid)
    V_max = max(max_abs_velocity(F, grid)...)
    theta_max = global_max(maximum(abs, F.theta), grid.comm)

    grid.me == 0 && @printf(
        "it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
        it,
        t,
        delta_t,
        V_max,
        theta_max
    )

    return
end
