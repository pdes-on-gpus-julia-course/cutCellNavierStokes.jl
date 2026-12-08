# Stages of one time step of the 2D solver (Chorin projection).

# global maximum of |Vx| and |Vy| over the inner values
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

# local y-faces updated by the Vy kernels: all except those on a domain wall
vy_face_range(grid) = (grid.bottom ? 2 : 1):(grid.top ? grid.ny : grid.ny+1)

# velocity ghost values: boundary conditions, then halo exchange
function update_velocity_ghosts!(Vx, Vy, grid)
    set_ghost_cells_2d!(Vx, Vy, grid)
    sync_before_exchange(grid)
    update_halo!(Vx, Vy)
    return
end

# explicit viscous step into the second buffers, then swap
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

# Boundary strip width (x, y) for @hide_communication. x is wider for coalesced access.
const HALO_WIDTH_2D = (16, 2)

# hiding needs several processes and blocks wider than two boundary strips
hides_communication_2d(grid) =
    grid.nprocs > 1 && grid.nx > 2 * HALO_WIDTH_2D[1] && grid.ny > 2 * HALO_WIDTH_2D[2]

# boundary strips of the local block (as in @hide_communication) and the inner range
function pressure_ranges_2d(grid)
    (; nx, ny) = grid
    wx, wy = HALO_WIDTH_2D

    strips = (
        ((nx-wx+1):nx, (wy+1):(ny-wy)),  # right
        (1:nx, 1:wy),                    # bottom
        (1:nx, (ny-wy+1):ny),            # top
        (1:wx, (wy+1):(ny-wy)),          # left
    )
    inner = ((wx+1):(nx-wx), (wy+1):(ny-wy))

    return strips, inner
end

@static if BACKEND == "CUDA"
    # reusable events, created on first use (needs a CUDA context)
    const EVENTS = CuEvent[]
    const QUEUED, INNER_DONE, HALO_DONE = 1, 2, 3

    function stream_event(i)
        while length(EVENTS) < i
            push!(EVENTS, CuEvent(CUDA.EVENT_DISABLE_TIMING))
        end
        return EVENTS[i]
    end

    # Hidden update without blocking the host before it: the side streams wait for the task
    # stream on the GPU (event), not via @synchronize. `launch(range, stream)` starts the
    # kernel that writes the inner values of `P` on a range; `arrays` are all its arrays.
    function hidden_update_2d!(launch, P, arrays, grid, halo)
        strips, inner = pressure_ranges_2d(grid)
        task = CUDA.stream()
        s_inner = ParallelStencil.ParallelKernel.get_custream(1)

        # CUDA.jl would order every use of an array on another stream (also the exchange)
        # after its last use, i.e. after the inner cells: off here, the order is explicit below
        foreach(A -> CUDA.enable_synchronization!(A, false), arrays)

        # side streams start after the queued kernels (they write DP or P)
        queued = stream_event(QUEUED)
        CUDA.record(queued, task)

        # boundary strips first, on high priority streams
        for (i, r) in enumerate(strips)
            s = ParallelStencil.ParallelKernel.get_priority_custream(i)
            CUDA.wait(queued, s)
            launch(r, s)
        end

        # inner cells overlap the exchange
        CUDA.wait(queued, s_inner)
        launch(inner, s_inner)

        # wait for the strips (blocking wait as in @synchronize: CUDA.jl's default polling
        # wait was slower)
        for i in eachindex(strips)
            @synchronize(ParallelStencil.ParallelKernel.get_priority_custream(i))
        end

        if halo === nothing
            # update_halo! runs on its own high priority streams
            exchange_pressure_halo_2d!(P, halo, grid)
        else
            # direct exchange on a high priority stream (idle now): on the task stream, its
            # pack and unpack kernels would wait behind the blocks of the inner kernel
            s_halo = ParallelStencil.ParallelKernel.get_priority_custream(1)
            CUDA.stream!(s_halo) do
                exchange_pressure_halo_2d!(P, halo, grid)
            end

            # later kernels on the task stream wait for the unpack
            halo_done = stream_event(HALO_DONE)
            CUDA.record(halo_done, s_halo)
            CUDA.wait(halo_done, task)
        end

        # later kernels on the task stream wait for the inner cells (GPU side again)
        inner_done = stream_event(INNER_DONE)
        CUDA.record(inner_done, s_inner)
        CUDA.wait(inner_done, task)

        foreach(A -> CUDA.enable_synchronization!(A, true), arrays)

        return
    end

    function update_pressure_hidden_2d!(P, DP, alpha, grid, halo)
        launch(r, s) =
            @parallel_async memopt = false swap_double_buffers = false r stream = s update_pressure_2d!(
                P,
                DP,
                alpha,
            )
        hidden_update_2d!(launch, P, (P, DP), grid, halo)
        return
    end

    function pressure_iteration_hidden_2d!(
        F,
        ops,
        grid,
        delta_t,
        alpha,
        beta,
        save_ZP,
        halo,
    )
        (; dx, dy) = grid
        (; Vx, Vy, P, P2, DP, ZP) = F
        (; omega_x_d, omega_y_d, QP) = ops

        launch(r, s) =
            @parallel_async memopt = false swap_double_buffers = false r stream = s pressure_iteration_2d!(
                P2,
                DP,
                ZP,
                P,
                Vx,
                Vy,
                omega_x_d,
                omega_y_d,
                QP,
                delta_t,
                dx,
                dy,
                alpha,
                beta,
                save_ZP,
            )
        arrays = (P2, DP, ZP, P, Vx, Vy, omega_x_d, omega_y_d, QP)
        hidden_update_2d!(launch, P2, arrays, grid, halo)
        return
    end
end

# Pressure update and halo exchange of P. With `hide`, the exchange overlaps the update of
# the inner cells; `halo` selects the exchange (see exchange_pressure_halo_2d!).
function update_pressure_and_halo_2d!(P, DP, alpha, grid, hide, event_wait, halo)
    (; nx, ny) = grid

    # hidden, ordered by events (CUDA only)
    @static if BACKEND == "CUDA"
        if hide && event_wait
            update_pressure_hidden_2d!(P, DP, alpha, grid, halo)
            return
        end
    end

    if hide
        # @hide_communication waits for all queued kernels itself; it only accepts a plain
        # @parallel with 3D ranges
        sync_before_exchange(grid)
        @hide_communication HALO_WIDTH_2D begin
            @parallel memopt = false swap_double_buffers = false (1:nx, 1:ny, 1:1) update_pressure_2d!(
                P,
                DP,
                alpha,
            )
            exchange_pressure_halo_2d!(P, halo, grid)
        end
    else
        # exposed: update, wait, exchange
        @launch (1:nx, 1:ny) update_pressure_2d!(P, DP, alpha)
        halo === nothing && sync_before_exchange(grid)  # the direct exchange waits itself
        exchange_pressure_halo_2d!(P, halo, grid)
    end

    return
end

# Fused pressure iteration (pressure_iteration_2d!) into P2, halo exchange of P2, then swap:
# F.P holds the pressure of the next iteration. `hide`, `halo` as above.
function pressure_iteration_and_halo_2d!(
    F::Fields2D,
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
    (; nx, ny, dx, dy) = grid
    (; Vx, Vy, P, P2, DP, ZP) = F
    (; omega_x_d, omega_y_d, QP) = ops

    # hidden, ordered by events (CUDA only)
    @static if BACKEND == "CUDA"
        if hide && event_wait
            pressure_iteration_hidden_2d!(F, ops, grid, delta_t, alpha, beta, save_ZP, halo)
            swap_pressure_buffers!(F)
            return
        end
    end

    if hide
        sync_before_exchange(grid)
        @hide_communication HALO_WIDTH_2D begin
            @parallel memopt = false swap_double_buffers = false (1:nx, 1:ny, 1:1) pressure_iteration_2d!(
                P2,
                DP,
                ZP,
                P,
                Vx,
                Vy,
                omega_x_d,
                omega_y_d,
                QP,
                delta_t,
                dx,
                dy,
                alpha,
                beta,
                save_ZP,
            )
            exchange_pressure_halo_2d!(P2, halo, grid)
        end
    else
        @launch (1:nx, 1:ny) pressure_iteration_2d!(
            P2,
            DP,
            ZP,
            P,
            Vx,
            Vy,
            omega_x_d,
            omega_y_d,
            QP,
            delta_t,
            dx,
            dy,
            alpha,
            beta,
            save_ZP,
        )
        halo === nothing && sync_before_exchange(grid)
        exchange_pressure_halo_2d!(P2, halo, grid)
    end

    swap_pressure_buffers!(F)

    return
end

# Pressure Poisson equation with cut cells (Batty et al., 2007), preconditioned accelerated
# pseudo-transient iterations. Returns the updated `beta` for the next time step and the
# number of iterations run (the converged iteration included).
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
    hide_comm,
    event_wait,
    halo,
    fuse_kernels,
    fuse_update,
)
    (; nx, ny, nx_g, dx, dy, me, comm) = grid
    (; Vx, Vy, DP, RP, ZP, ZP0, qx, qy) = F
    (; omega_x_d, omega_y_d, QP) = ops
    hide = hide_comm && hides_communication_2d(grid)

    # true after a fused iteration: it has already written P of the next iteration, whose
    # pressure update is then skipped
    updated = false

    iters = 0
    for iter = 1:niter
        iters = iter

        # update P, then halo and inlet/outlet ghost values
        alpha = 0.99 * (1 + beta)
        if !updated
            update_pressure_and_halo_2d!(F.P, DP, alpha, grid, hide, event_wait, halo)
            set_pressure_ghosts_2d!(F.P, Pin, Pout, grid)
        end
        updated = false

        # Whole iteration and the pressure update of the next one in one kernel. Not when
        # the residual is checked, beta changes, or after the last iteration; ZP is stored
        # when the next iteration saves it.
        check = iter == 1 || iter % nchck == 0
        if fuse_update && !check && iter % ndrel != 0 && iter < niter
            save_ZP = (iter + 1) % ndrel == 0
            pressure_iteration_and_halo_2d!(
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
            set_pressure_ghosts_2d!(F.P, Pin, Pout, grid)
            updated = true
            continue
        end

        P = F.P
        if fuse_kernels
            # residual with the fluxes of the corrected velocity computed inline
            @launch (1:nx, 1:ny) residual_fused_2d!(
                RP,
                Vx,
                Vy,
                P,
                omega_x_d,
                omega_y_d,
                delta_t,
                dx,
                dy,
            )
        else
            # fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
            @launch (1:(nx+1), 1:ny) flux_x_2d!(qx, Vx, P, omega_x_d, delta_t, dx)
            @launch (1:nx, 1:(ny+1)) flux_y_2d!(qy, Vy, P, omega_y_d, delta_t, dy)

            # compute residual
            @launch (1:nx, 1:ny) residual_2d!(RP, qx, qy, dx, dy)
        end

        # global check, so that all processes stop together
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

    return beta, iters
end

# velocity correction, zero velocity in the body and on the walls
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

# one log line per step, printed by process 0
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
