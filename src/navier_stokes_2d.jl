"""
    navier_stokes_2d(; kwargs...)

Simulate 2D incompressible flow past a rigid body in the channel
`[-lx/2, lx/2] × [-ly/2, ly/2]`, driven from rest by the pressure drop `f * lx`.
See [Usage](@ref) for a walkthrough.

# Keywords
- `lx = 20.0`, `ly = 10.0`: channel size.
- `eta = 1e-3`: kinematic viscosity (density 1).
- `f = 1.0`, `Pout = 0.0`: mean pressure gradient and outlet pressure.
- `potential = cylinder(-lx / 4, 0.05, 1.0)`: the body, `(x, y) -> phi` with `phi > 0` in
  the fluid; see [`cylinder`](@ref) and the other bodies.
- `nx = 256`, `ny = 128`, `nt = 5000`: number of cells and time steps.
- `eps_tol = 1e-6`, `niter = 50nx`: tolerance and iteration limit of the pressure solve.
- `nchck = nx`, `ndrel = 10`: check the residual every `nchck` and update the
  acceleration every `ndrel` pressure iterations.
- `dimx = 0`, `dimy = 0`: MPI processes in x and y (0: chosen by MPI).
- `hide_comm`, `event_wait`, `direct_halo`, `fuse_kernels`, `fuse_update` (all `true`),
  `sync_kernels = false`: performance switches that do not change the results; see
  [Backends and MPI](@ref).
- `do_vis = true`, `nvis = 20`, `vis_start = 1`, `vort_range = 10.0`,
  `outfile = "results/navier_stokes_2d.mp4"`: animation of the flow.
- `verbose = true`: print one line per time step.
- `probes = ()`: points `(x, y)` where the velocity is recorded every time step.

# Returns
A named tuple `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t, history, perf)`
of host arrays for the whole grid; see [Usage](@ref) for the fields. With several MPI
processes only process 0 returns it, the others return `nothing`.
"""
function navier_stokes_2d(;
    # physics
    lx = 20.0,       # domain length
    ly = 10.0,       # domain height
    eta = 1e-3,      # fluid viscosity, density ρ = 1
    f = 1.0,         # pressure gradient in the x direction
    Pout = 0.0,      # outlet pressure
    potential = cylinder(-lx / 4, 0.05, 1.0), # body, fluid where potential > 0
    # numerics
    nx = 256,
    ny = 128,
    nt = 5000,
    nvis = 20,
    vis_start = 1,
    vort_range = 10.0,
    eps_tol = 1e-6,
    niter = 50nx,
    nchck = 1nx,
    ndrel = 10,
    # parallelisation: MPI processes in x and y (0: chosen by MPI_Dims_create)
    dimx = 0,
    dimy = 0,
    hide_comm = true,
    sync_kernels = false,
    event_wait = true,
    direct_halo = true,
    fuse_kernels = true,
    fuse_update = true,
    # output
    do_vis = true,
    verbose = true,
    outfile = joinpath("results", "navier_stokes_2d.mp4"),
    probes = (),
)
    Pin = Pout + f * lx   # inlet pressure

    # split the grid over the MPI processes (sets up ImplicitGlobalGrid)
    dec = init_decomposition_2d(nx, ny; dimx, dimy)

    # global switch read by @launch, restored at the end
    sync_before = SYNC_KERNELS[]
    SYNC_KERNELS[] = sync_kernels

    try
        # local grid, face fractions of the body, fields on the device
        grid = make_grid_2d(lx, ly, nx, ny, dec)
        ops = cut_cell_operators_2d(grid, potential)
        F = init_fields_2d(grid, Pin, Pout)

        # buffers of the direct pressure halo exchange (nothing: update_halo!)
        halo = halo_buffers_2d(grid, direct_halo)

        # optional output: animation frames and probe history
        vis = do_vis ? init_vis_2d(grid, F, potential; vort_range) : nothing
        hist = isempty(probes) ? nothing : init_history_2d(probes, grid, nt)

        beta = 0.8  # acceleration of the pressure iterations, adapted by solve_pressure!
        t = 0.0
        timer = LoopTimer()  # wall times after the warm-up step, see timing.jl
        for it = 1:nt
            start_step!(timer, it)

            # step size from the current velocities (global, same on all processes)
            delta_t = time_step(F, grid, eta, f)

            # predictor: explicit viscous and advection steps
            diffuse!(F, grid, delta_t, eta)
            advect!(F, grid, delta_t)

            # pressure that makes the velocity divergence free (timed)
            t0 = pressure_tic(it)
            beta, iters = solve_pressure!(
                F,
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
                fuse_update = fuse_update && fuse_kernels,
            )
            pressure_toc!(timer, it, t0, iters)
            verbose &&
                grid.me == 0 &&
                iters >= niter &&
                @printf("  pressure not converged in %d iterations\n", niter)

            # corrector: subtract the pressure gradient
            project!(F, ops, grid, delta_t)
            t += delta_t

            # divergence left after the projection, for the log
            flux_divergence!(F, ops, grid)

            # output
            hist === nothing || record_history_2d!(hist, it, t, F, ops, grid)
            verbose && print_step(it, t, delta_t, F, grid)
            if do_vis && (it >= vis_start && it % nvis == 0 || it == nt)
                record_frame!(vis, F, grid)
            end
        end
        stop_timer!(timer)
        perf = performance(timer, a_eff_2d(grid.nx, grid.ny), grid.comm)
        verbose && print_performance(perf, grid.me)

        do_vis && grid.me == 0 && save_animation(vis, outfile)

        # global inner values as plain host arrays on process 0, without the ghost values
        Vx, Vy, P = gather_fields(F, grid)
        theta = gather_inner(Array(F.theta), grid)
        omega_x = gather_inner(ops.omega_x, grid)
        omega_y = gather_inner(ops.omega_y, grid)

        grid.me == 0 || return nothing
        xc, yc, xv, yv = grid.xc_g, grid.yc_g, grid.xv_g, grid.yv_g
        history = hist === nothing ? nothing : (; hist.t, hist.Q, hist.Vx, hist.Vy)

        return (; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t, history, perf)
    finally
        SYNC_KERNELS[] = sync_before
        finalize_decomposition()
    end
end
