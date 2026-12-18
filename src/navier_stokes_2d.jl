"""
    navier_stokes_2d(; kwargs...)

Simulate 2D incompressible flow through a channel with an immersed rigid body and return
the final fields.

The channel is `[-lx/2, lx/2] × [-ly/2, ly/2]` with walls at the bottom and top. The fluid
starts at rest and is driven by the pressure drop `f * lx` between inlet and outlet. Time
stepping uses Chorin's projection method (Chorin, 1968); the body is represented with
variational cut cells (Batty et al., 2007), and the pressure equation is solved with
accelerated pseudo-transient iterations (Räss et al., 2022).

# Keywords

Physics:
- `lx = 20.0`, `ly = 10.0`: length and height of the channel.
- `eta = 1e-3`: kinematic viscosity (the density is 1).
- `f = 1.0`: mean pressure gradient along the channel.
- `Pout = 0.0`: pressure at the outlet. The inlet pressure is `Pout + f * lx`.
- `potential = cylinder(-lx / 4, 0.05, 1.0)`: the body, a function `(x, y) -> phi` with
  `phi > 0` in the fluid and `phi <= 0` in the solid. See [`cylinder`](@ref),
  [`ellipse`](@ref), [`rectangle`](@ref), [`triangle`](@ref), [`no_body`](@ref),
  [`body_union`](@ref), [`body_intersection`](@ref) and [`complement`](@ref). The default
  cylinder sits slightly off the centreline to trigger vortex shedding.

Numerics:
- `nx = 256`, `ny = 128`: number of cells in x and y.
- `nt = 5000`: number of time steps. The step size is chosen by the solver.
- `eps_tol = 1e-6`: the pressure iterations stop when the largest continuity residual is
  below this value.
- `niter = 50nx`: maximum number of pressure iterations per time step.
- `nchck = nx`: the residual is checked every `nchck` pressure iterations.
- `ndrel = 10`: the acceleration parameter of the pressure iterations is updated every
  `ndrel` iterations.

Parallelisation:
- `dimx = 0`, `dimy = 0`: number of MPI processes in x and y. With `0` the layout is chosen
  by `MPI_Dims_create`. `nx` must be divisible by `dimx` and `ny` by `dimy`.
- `hide_comm = true`: on the GPU, overlap the halo exchange of the pressure with the
  update of the inner cells (ParallelStencil's `@hide_communication`). Only active with
  several processes and blocks wider than 32 × 4 cells; no effect with Threads.
- `event_wait = true`: with `hide_comm`, order the overlapping streams with CUDA events
  instead of a full wait for the GPU before each pressure update. Same results; `false`
  uses `@hide_communication`, for benchmarking.
- `direct_halo = true`: exchange the pressure halo with one message per side, all sides at
  once, instead of `update_halo!` of ImplicitGlobalGrid. Same results. On the GPU only
  with CUDA-aware MPI (`IGG_CUDAAWARE_MPI=1`), otherwise `update_halo!` is used.
- `fuse_kernels = true`: compute the residual of the pressure iteration in one kernel that
  forms the face fluxes inline, instead of writing them to `qx` and `qy` first. Same
  results, less memory traffic; `false` runs the three separate kernels.
- `fuse_update = true`: run a whole pressure iteration (residual, search vector and the
  pressure update of the next iteration) in one kernel, with a second pressure buffer. Used
  in the iterations without convergence check or update of the damping. Same results, less
  memory traffic; `false` runs the separate kernels in every iteration, and so does
  `fuse_kernels = false`.
- `sync_kernels = false`: wait for every kernel before launching the next. Same results,
  slower on the GPU; for benchmarking. No effect with Threads.

Output:
- `do_vis = true`: record an animation of velocity magnitude, vorticity and pressure.
- `nvis = 20`: a frame is recorded every `nvis` time steps.
- `vis_start = 1`: no frames before time step `vis_start`, e.g. to leave out the start of
  the flow from rest. The last step is always recorded.
- `vort_range = 10.0`: the colour scale of the vorticity panel spans `±vort_range`.
- `outfile = "results/navier_stokes_2d.mp4"`: where the animation is written.
- `verbose = true`: print one line per time step.
- `probes = ()`: points `(x, y)` at which the velocity is recorded after every time step,
  e.g. `probes = [(-2.0, 0.05)]`. See `history` below.

# Returns

A named tuple `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t, history, perf)`:
- `Vx` `(nx+1, ny)`, `Vy` `(nx, ny+1)`: velocities on the cell faces.
- `P` `(nx, ny)`: pressure in the cell centres.
- `theta` `(nx, ny)`: divergence of the fluid flux.
- `omega_x`, `omega_y`: fluid fractions of the faces, sized like `Vx` and `Vy`.
- `xc`, `yc`, `xv`, `yv`: coordinates of the cell centres and cell corners.
- `t`: the simulated time.
- `history`: `nothing` without `probes`. Otherwise a named tuple `(; t, Q, Vx, Vy)` with one
  entry per time step: the time `t`, the flow rate `Q` through the inlet, and the
  velocities `Vx`, `Vy` in the centre of the cell containing each probe, as `nt × nprobes`
  matrices.
- `perf`: timings of the time loop, measured as in the course "Solving PDEs in parallel on
  GPUs with Julia". The first time step is a warm-up; from the second on, the device is
  synchronised before and after each pressure solve. A named tuple with
  `t_it` (wall time per pressure iteration, s), `T_eff = A_eff / t_it` (effective memory
  throughput per device, GB/s, with `A_eff = (2·2 + 3) · nx_l · ny_l · 8` bytes of the local
  block, in `A_eff` in GB), `t_out` (wall time per time step outside the pressure
  iterations, s, output included), the counts `niter_timed` and `nt_timed` and the totals
  `t_pressure` and `t_loop` (s). With several processes the totals are the maxima over the
  processes. `NaN` for `nt = 1`. With `verbose`, the line
  `Time = …, T_eff = … GB/s (niter = …)` is printed at the end.

The arrays are plain `Array`s on the host, whatever the backend (see
[`CutCellNavierStokes.set_backend`](@ref)).

When started on several MPI processes (e.g. `mpiexecjl -n 4 julia --project script.jl`),
the grid is split into `dimx × dimy` equal blocks, one per process and device. Process 0
writes the log and the animation and returns the fields of the whole grid; the other
processes return `nothing`.
"""
function navier_stokes_2d(;
    # physics
    lx = 20.0,       # domain length
    ly = 10.0,       # domain height
    eta = 1e-3,        # fluid viscosity, density ρ = 1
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
