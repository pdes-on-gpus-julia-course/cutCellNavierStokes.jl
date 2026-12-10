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

# Boundary strip width (x, y, z) for @hide_communication. x is wider for coalesced access.
const HALO_WIDTH_3D = (16, 2, 2)

# hiding needs several processes and blocks wider than two boundary strips
hides_communication_3d(grid) =
    grid.nprocs > 1 &&
    grid.nx > 2 * HALO_WIDTH_3D[1] &&
    grid.ny > 2 * HALO_WIDTH_3D[2] &&
    grid.nz > 2 * HALO_WIDTH_3D[3]

# boundary strips of the local block (as in @hide_communication) and the inner range
function pressure_ranges_3d(grid)
    (; nx, ny, nz) = grid
    wx, wy, wz = HALO_WIDTH_3D

    strips = (
        ((nx-wx+1):nx, (wy+1):(ny-wy), (wz+1):(nz-wz)),  # right
        (1:nx, 1:wy, (wz+1):(nz-wz)),                    # bottom
        (1:nx, (ny-wy+1):ny, (wz+1):(nz-wz)),            # top
        (1:nx, 1:ny, 1:wz),                              # front
        (1:nx, 1:ny, (nz-wz+1):nz),                      # back
        (1:wx, (wy+1):(ny-wy), (wz+1):(nz-wz)),          # left
    )
    inner = ((wx+1):(nx-wx), (wy+1):(ny-wy), (wz+1):(nz-wz))

    return strips, inner
end

@static if BACKEND == "CUDA"
    function update_pressure_hidden_3d!(P, DP, alpha, grid, halo)
        launch(r, s) =
            @parallel_async memopt = false swap_double_buffers = false r stream = s update_pressure_3d!(
                P,
                DP,
                alpha,
            )
        exchange() = exchange_pressure_halo_3d!(P, halo, grid)
        strips, inner = pressure_ranges_3d(grid)
        hidden_update!(launch, exchange, (P, DP), strips, inner, halo !== nothing)
        return
    end

    function pressure_iteration_hidden_3d!(
        F,
        ops,
        grid,
        delta_t,
        alpha,
        beta,
        save_ZP,
        halo,
    )
        (; dx, dy, dz) = grid
        (; Vx, Vy, Vz, P, P2, DP, ZP) = F
        (; omega_x_d, omega_y_d, omega_z_d, QP) = ops

        launch(r, s) =
            @parallel_async memopt = false swap_double_buffers = false r stream = s pressure_iteration_3d!(
                P2,
                DP,
                ZP,
                P,
                Vx,
                Vy,
                Vz,
                omega_x_d,
                omega_y_d,
                omega_z_d,
                QP,
                delta_t,
                dx,
                dy,
                dz,
                alpha,
                beta,
                save_ZP,
            )
        arrays = (P2, DP, ZP, P, Vx, Vy, Vz, omega_x_d, omega_y_d, omega_z_d, QP)
        exchange() = exchange_pressure_halo_3d!(P2, halo, grid)
        strips, inner = pressure_ranges_3d(grid)
        hidden_update!(launch, exchange, arrays, strips, inner, halo !== nothing)
        return
    end
end

# Pressure update and halo exchange of P. With `hide`, the exchange overlaps the update of
# the inner cells; `halo` selects the exchange (see exchange_pressure_halo_3d!).
function update_pressure_and_halo_3d!(P, DP, alpha, grid, hide, event_wait, halo)
    (; nx, ny, nz) = grid

    # hidden, ordered by events (CUDA only)
    @static if BACKEND == "CUDA"
        if hide && event_wait
            update_pressure_hidden_3d!(P, DP, alpha, grid, halo)
            return
        end
    end

    if hide
        # @hide_communication waits for all queued kernels itself; it only accepts a plain
        # @parallel
        sync_before_exchange(grid)
        @hide_communication HALO_WIDTH_3D begin
            @parallel memopt = false swap_double_buffers = false (1:nx, 1:ny, 1:nz) update_pressure_3d!(
                P,
                DP,
                alpha,
            )
            exchange_pressure_halo_3d!(P, halo, grid)
        end
    else
        # exposed: update, wait, exchange
        @launch (1:nx, 1:ny, 1:nz) update_pressure_3d!(P, DP, alpha)
        halo === nothing && sync_before_exchange(grid)  # the direct exchange waits itself
        exchange_pressure_halo_3d!(P, halo, grid)
    end

    return
end

# Fused pressure iteration (pressure_iteration_3d!) into P2, halo exchange of P2, then swap:
# F.P holds the pressure of the next iteration. `hide`, `halo` as above.
function pressure_iteration_and_halo_3d!(
    F::Fields3D,
    ops,
    grid,
    delta_t,
    alpha,
    beta,
    save_ZP,
    hide,
    event_wait,
    halo,
)
    (; nx, ny, nz, dx, dy, dz) = grid
    (; Vx, Vy, Vz, P, P2, DP, ZP) = F
    (; omega_x_d, omega_y_d, omega_z_d, QP) = ops

    # hidden, ordered by events (CUDA only)
    @static if BACKEND == "CUDA"
        if hide && event_wait
            pressure_iteration_hidden_3d!(F, ops, grid, delta_t, alpha, beta, save_ZP, halo)
            swap_pressure_buffers!(F)
            return
        end
    end

    if hide
        sync_before_exchange(grid)
        @hide_communication HALO_WIDTH_3D begin
            @parallel memopt = false swap_double_buffers = false (1:nx, 1:ny, 1:nz) pressure_iteration_3d!(
                P2,
                DP,
                ZP,
                P,
                Vx,
                Vy,
                Vz,
                omega_x_d,
                omega_y_d,
                omega_z_d,
                QP,
                delta_t,
                dx,
                dy,
                dz,
                alpha,
                beta,
                save_ZP,
            )
            exchange_pressure_halo_3d!(P2, halo, grid)
        end
    else
        @launch (1:nx, 1:ny, 1:nz) pressure_iteration_3d!(
            P2,
            DP,
            ZP,
            P,
            Vx,
            Vy,
            Vz,
            omega_x_d,
            omega_y_d,
            omega_z_d,
            QP,
            delta_t,
            dx,
            dy,
            dz,
            alpha,
            beta,
            save_ZP,
        )
        halo === nothing && sync_before_exchange(grid)
        exchange_pressure_halo_3d!(P2, halo, grid)
    end

    swap_pressure_buffers!(F)

    return
end

# Pressure Poisson equation, variational immersed boundary (Batty et al., 2007), solved with
# preconditioned accelerated pseudo-transient iterations. Returns the updated `beta` for the
# next time step and the number of iterations run (the converged iteration included).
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
    hide_comm,
    event_wait,
    halo,
    fuse_kernels,
    fuse_update,
)
    (; nx, ny, nz, nx_g, dx, dy, dz, me, comm) = grid
    (; Vx, Vy, Vz, DP, RP, ZP, ZP0, qx, qy, qz) = F
    (; omega_x_d, omega_y_d, omega_z_d, QP) = ops
    cells = (1:nx, 1:ny, 1:nz)
    hide = hide_comm && hides_communication_3d(grid)

    # true after a fused iteration: it has already written P of the next iteration, whose
    # pressure update is then skipped
    updated = false

    iters = 0
    for iter = 1:niter
        iters = iter

        # update P, then halo and the ghost values of the boundary conditions (Dirichlet
        # pressure at the inlet and outlet)
        alpha = 0.99 * (1 + beta)
        if !updated
            update_pressure_and_halo_3d!(F.P, DP, alpha, grid, hide, event_wait, halo)
            set_pressure_ghosts_3d!(F.P, Pin, Pout, grid)
        end
        updated = false

        # Whole iteration and the pressure update of the next one in one kernel. Not when
        # the residual is checked, beta changes, or after the last iteration; ZP is stored
        # when the next iteration saves it.
        check = iter == 1 || iter % nchck == 0
        if fuse_update && !check && iter % ndrel != 0 && iter < niter
            save_ZP = (iter + 1) % ndrel == 0
            pressure_iteration_and_halo_3d!(
                F,
                ops,
                grid,
                delta_t,
                alpha,
                beta,
                save_ZP,
                hide,
                event_wait,
                halo,
            )
            set_pressure_ghosts_3d!(F.P, Pin, Pout, grid)
            updated = true
            continue
        end

        P = F.P
        if fuse_kernels
            # residual with the fluxes of the corrected velocity computed inline
            @launch cells residual_fused_3d!(
                RP,
                Vx,
                Vy,
                Vz,
                P,
                omega_x_d,
                omega_y_d,
                omega_z_d,
                delta_t,
                dx,
                dy,
                dz,
            )
        else
            # fluid fluxes of the corrected velocity, zero through the walls (omega = 0)
            @launch (1:(nx+1), 1:ny, 1:nz) flux_x_3d!(qx, Vx, P, omega_x_d, delta_t, dx)
            @launch (1:nx, 1:(ny+1), 1:nz) flux_y_3d!(qy, Vy, P, omega_y_d, delta_t, dy)
            @launch (1:nx, 1:ny, 1:(nz+1)) flux_z_3d!(qz, Vz, P, omega_z_d, delta_t, dz)

            # compute residual
            @launch cells residual_3d!(RP, qx, qy, qz, dx, dy, dz)
        end

        # check convergence; global maximum, so that all processes stop at the same iteration
        if check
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
