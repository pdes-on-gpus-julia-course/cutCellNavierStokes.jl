# Stages of one time step of the 2D solver (Chorin projection), each launching the kernels of
# kernels_2d.jl on the fields. The arrays are taken out of the structs into local variables
# before the launches.

# time step: advection, diffusion, and acceleration limits; the reductions of the inner
# views run on the device (GPU arrays: GPUArrays' mapreduce)
@views function time_step(F::Fields, grid, eta, f)
    (; dx, dy) = grid
    delta_t_adv =
        min(
            dx / maximum(abs, F.Vx[2:(end-1), 2:(end-1)]),
            dy / maximum(abs, F.Vy[2:(end-1), 2:(end-1)]),
        ) / 2.1
    delta_t_visc = min(dx, dy)^2 / eta / 4.1
    delta_t_force = sqrt(min(dx, dy) / f) / 2.1
    return min(delta_t_adv, delta_t_visc, delta_t_force)
end

# velocity diffusion: explicit Euler step of the viscous term into the second buffers, then
# swap: an in-place update would read neighbours that are already updated
function diffuse!(F::Fields, grid, delta_t, eta)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, Vx2, Vy2) = F
    set_ghost_cells!(Vx, Vy)
    @launch (1:(nx+1), 1:ny) viscous_step_x!(Vx2, Vx, delta_t, eta, dx, dy)
    ny > 1 && @launch (1:nx, 1:(ny-1)) viscous_step_y!(Vy2, Vy, delta_t, eta, dx, dy)
    swap_velocity_buffers!(F)
    return
end

# velocity advection, first order upwind, into the second buffers, then swap
function advect!(F::Fields, grid, delta_t)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, Vx2, Vy2, Vyx, Vxy) = F
    set_ghost_cells!(Vx, Vy)
    @launch (1:(nx+1), 1:ny) interpolate_Vyx!(Vyx, Vy)
    ny > 1 && @launch (1:nx, 1:(ny-1)) interpolate_Vxy!(Vxy, Vx)
    # hint: non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
    @launch (1:(nx+1), 1:ny) advection_step_x!(Vx2, Vx, Vyx, delta_t, dx, dy)
    ny > 1 && @launch (1:nx, 1:(ny-1)) advection_step_y!(Vy2, Vy, Vxy, delta_t, dx, dy)
    swap_velocity_buffers!(F)
    return
end

# pressure Poisson equation, variational immersed boundary (Batty et al., 2007), solved with
# preconditioned accelerated pseudo-transient iterations. `beta` carries over from one time
# step to the next: it is passed in and the updated value returned.
function solve_pressure!(
    F::Fields,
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
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, P, DP, RP, ZP, ZP0, qx, qy) = F
    (; omega_x_d, omega_y_d, QP) = ops
    for iter = 1:niter
        # update solution, refresh the ghost values (Dirichlet pressure at the inlet and outlet)
        alpha = 0.99 * (1 + beta)
        @launch (1:nx, 1:ny) update_pressure!(P, DP, alpha)
        set_pressure_ghosts!(P, Pin, Pout)

        # fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
        @launch (1:(nx+1), 1:ny) flux_x!(qx, Vx, P, omega_x_d, delta_t, dx)
        @launch (1:nx, 1:(ny+1)) flux_y!(qy, Vy, P, omega_y_d, delta_t, dy)

        # compute residual
        @launch (1:nx, 1:ny) residual!(RP, qx, qy, dx, dy)

        # check convergence
        if iter == 1 || iter % nchck == 0
            err = maximum(abs, RP)
            if err < eps_tol
                verbose && @printf("  converged in %.1f × N iterations\n", iter / nx)
                break
            end
        end
        # save old residual
        if iter % ndrel == 0
            @launch (1:nx, 1:ny) save_residual!(ZP0, ZP)
        end
        # preconditioned residual
        @launch (1:nx, 1:ny) precondition!(ZP, QP, RP, delta_t)
        # update beta
        if iter % ndrel == 0
            @launch (1:nx, 1:ny) residual_change!(ZP0, ZP)
            DP2 = dot(vec(DP), vec(DP))
            if DP2 > 0
                gamma = abs(dot(vec(DP), vec(ZP0))) / DP2
                beta = (1 - sqrt(gamma))^2
            end
        end
        # update search vector
        @launch (1:nx, 1:ny) update_search!(DP, ZP, beta)
    end
    return beta
end

# velocity correction step, zero velocity inside the body; the wall faces of Vy are
# included and reset to zero by the mask (omega_y = 0 on the walls)
function project!(F::Fields, ops, grid, delta_t)
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, P) = F
    (; omega_x_d, omega_y_d) = ops
    @launch (1:(nx+1), 1:ny) correct_Vx!(Vx, P, omega_x_d, delta_t, dx)
    @launch (1:nx, 1:(ny+1)) correct_Vy!(Vy, P, omega_y_d, delta_t, dy)
    return
end

# divergence of the fluid flux, into F.theta
function flux_divergence!(F::Fields, ops, grid)
    (; nx, ny, dx, dy) = grid
    (; theta, Vx, Vy) = F
    (; omega_x_d, omega_y_d) = ops
    @launch (1:nx, 1:ny) divergence!(theta, Vx, Vy, omega_x_d, omega_y_d, dx, dy)
    return
end

# per-step log line
@views function print_step(it, t, delta_t, F::Fields)
    @printf(
        "it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
        it,
        t,
        delta_t,
        max(
            maximum(abs, F.Vx[2:(end-1), 2:(end-1)]),
            maximum(abs, F.Vy[2:(end-1), 2:(end-1)]),
        ),
        maximum(abs, F.theta)
    )
    return
end
