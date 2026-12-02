# Stages of one time step of the 2D solver (Chorin projection), each launching the kernels of
# kernels_2d.jl on the fields. The arrays are taken out of the structs into local variables
# before the launches.

# maximum of |Vx| and |Vy| over the inner values of all processes; the reductions of the
# inner views run on the device (GPU arrays: GPUArrays' mapreduce)
@views function max_abs_velocity(F::Fields2D, grid)
    Vx_max = global_max(maximum(abs, F.Vx[2:(end-1), 2:(end-1)]), grid.comm)
    Vy_max = global_max(maximum(abs, F.Vy[2:(end-1), 2:(end-1)]), grid.comm)
    return Vx_max, Vy_max
end

# time step: advection, diffusion, and acceleration limits, equal on all processes
function time_step(F::Fields2D, grid, eta, f)
    (; dx, dy) = grid
    Vx_max, Vy_max = max_abs_velocity(F, grid)
    delta_t_adv = min(dx / Vx_max, dy / Vy_max) / 2.1
    delta_t_visc = min(dx, dy)^2 / eta / 4.1
    delta_t_force = sqrt(min(dx, dy) / f) / 2.1
    return min(delta_t_adv, delta_t_visc, delta_t_force)
end

# local y-faces updated by the Vy kernels: all but the faces on a domain wall, whose
# velocity is zero (on one process the interior faces 2:ny)
vy_face_range(grid) = (grid.bottom ? 2 : 1):(grid.top ? grid.ny : grid.ny+1)

# ghost values of the velocities: boundary conditions on the sides of the domain, then the
# halo from the neighbouring processes
function update_velocity_ghosts!(Vx, Vy, grid)
    set_ghost_cells_2d!(Vx, Vy, grid)
    update_halo!(Vx, Vy)
    return
end

# velocity diffusion: explicit Euler step of the viscous term into the second buffers, then
# swap: an in-place update would read neighbours that are already updated
function diffuse!(F::Fields2D, grid, delta_t, eta)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, Vx2, Vy2) = F
    jy = vy_face_range(grid)
    update_velocity_ghosts!(Vx, Vy, grid)
    @launch (1:(nx+1), 1:ny) viscous_step_x_2d!(Vx2, Vx, delta_t, eta, dx, dy)
    isempty(jy) || @launch (1:nx, jy) viscous_step_y_2d!(Vy2, Vy, delta_t, eta, dx, dy)
    swap_velocity_buffers!(F)
    return
end

# velocity advection, first order upwind, into the second buffers, then swap
function advect!(F::Fields2D, grid, delta_t)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, Vx2, Vy2, Vyx, Vxy) = F
    jy = vy_face_range(grid)
    update_velocity_ghosts!(Vx, Vy, grid)
    @launch (1:(nx+1), 1:ny) interpolate_Vyx_2d!(Vyx, Vy)
    isempty(jy) || @launch (1:nx, jy) interpolate_Vxy_2d!(Vxy, Vx)
    # hint: non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
    @launch (1:(nx+1), 1:ny) advection_step_x_2d!(Vx2, Vx, Vyx, delta_t, dx, dy)
    isempty(jy) || @launch (1:nx, jy) advection_step_y_2d!(Vy2, Vy, Vxy, delta_t, dx, dy)
    swap_velocity_buffers!(F)
    return
end

# pressure Poisson equation, variational immersed boundary (Batty et al., 2007), solved with
# preconditioned accelerated pseudo-transient iterations. `beta` carries over from one time
# step to the next: it is passed in and the updated value returned.
function solve_pressure!(
    F::Fields2D,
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
    (; nx, ny, nx_g, dx, dy, me, comm) = grid
    (; Vx, Vy, P, DP, RP, ZP, ZP0, qx, qy) = F
    (; omega_x_d, omega_y_d, QP) = ops
    for iter = 1:niter
        # update solution, refresh the ghost values (Dirichlet pressure at the inlet and
        # outlet, halo from the neighbouring processes)
        alpha = 0.99 * (1 + beta)
        @launch (1:nx, 1:ny) update_pressure_2d!(P, DP, alpha)
        set_pressure_ghosts_2d!(P, Pin, Pout, grid)
        update_halo!(P)

        # fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
        @launch (1:(nx+1), 1:ny) flux_x_2d!(qx, Vx, P, omega_x_d, delta_t, dx)
        @launch (1:nx, 1:(ny+1)) flux_y_2d!(qy, Vy, P, omega_y_d, delta_t, dy)

        # compute residual
        @launch (1:nx, 1:ny) residual_2d!(RP, qx, qy, dx, dy)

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
            @launch (1:nx, 1:ny) save_residual_2d!(ZP0, ZP)
        end
        # preconditioned residual
        @launch (1:nx, 1:ny) precondition_2d!(ZP, QP, RP, delta_t)
        # update beta
        if iter % ndrel == 0
            @launch (1:nx, 1:ny) residual_change_2d!(ZP0, ZP)
            DP2 = global_sum(dot(vec(DP), vec(DP)), comm)
            if DP2 > 0
                gamma = abs(global_sum(dot(vec(DP), vec(ZP0)), comm)) / DP2
                beta = (1 - sqrt(gamma))^2
            end
        end
        # update search vector
        @launch (1:nx, 1:ny) update_search_2d!(DP, ZP, beta)
    end
    return beta
end

# velocity correction step, zero velocity inside the body; the wall faces of Vy are
# included and reset to zero by the mask (omega_y = 0 on the walls)
function project!(F::Fields2D, ops, grid, delta_t)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, P) = F
    (; omega_x_d, omega_y_d) = ops
    @launch (1:(nx+1), 1:ny) correct_Vx_2d!(Vx, P, omega_x_d, delta_t, dx)
    @launch (1:nx, 1:(ny+1)) correct_Vy_2d!(Vy, P, omega_y_d, delta_t, dy)
    return
end

# divergence of the fluid flux, into F.theta
function flux_divergence!(F::Fields2D, ops, grid)
    (; nx, ny, dx, dy) = grid
    (; theta, Vx, Vy) = F
    (; omega_x_d, omega_y_d) = ops
    @launch (1:nx, 1:ny) divergence_2d!(theta, Vx, Vy, omega_x_d, omega_y_d, dx, dy)
    return
end

# per-step log line, global maxima, printed by process 0
function print_step(it, t, delta_t, F::Fields2D, grid)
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
