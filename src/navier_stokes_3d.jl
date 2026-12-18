"""
    navier_stokes_3d(; kwargs...)

Simulate 3D incompressible flow past a rigid body in the duct
`[-lx/2, lx/2] × [-ly/2, ly/2] × [-lz/2, lz/2]`, driven from rest by the pressure drop
`f * lx`. The keywords are those of [`navier_stokes_2d`](@ref), with these differences:

- `lz = 10.0`, `nz = 64`, `dimz = 0`: size, cells and MPI processes in z; `nx = 128`,
  `ny = 64` by default.
- `potential = ball(-lx / 4, 0.05, 0.05, 1.0)`: the body, `(x, y, z) -> phi`; see
  [`ball`](@ref).
- `do_vis = true`, `nvis = 100`, `vis_start = 1`, `outdir = "results/navier_stokes_3d"`:
  VTK output of `P`, `V` and `phi`; open `navier_stokes_3d.pvd` in ParaView.
- No `probes`, `outfile` or `vort_range`.

Returns `(; Vx, Vy, Vz, P, theta, omega_x, omega_y, omega_z, xc, yc, zc, xv, yv, zv, t,
perf)` on process 0 and `nothing` on the others.
"""
function navier_stokes_3d(;
    # physics
    lx = 20.0,       # duct length
    ly = 10.0,       # duct height
    lz = 10.0,       # duct depth
    eta = 1e-3,      # fluid viscosity, density ρ = 1
    f = 1.0,         # pressure gradient in the x direction
    Pout = 0.0,      # outlet pressure
    potential = ball(-lx / 4, 0.05, 0.05, 1.0), # body, fluid where potential > 0
    # numerics
    nx = 128,
    ny = 64,
    nz = 64,
    nt = 5000,
    eps_tol = 1e-6,
    niter = 50nx,
    nchck = 1nx,
    ndrel = 10,
    # parallelisation: MPI processes in x, y and z (0: chosen by MPI_Dims_create)
    dimx = 0,
    dimy = 0,
    dimz = 0,
    hide_comm = true,
    sync_kernels = false,
    event_wait = true,
    direct_halo = true,
    fuse_kernels = true,
    fuse_update = true,
    # output
    do_vis = true,
    nvis = 100,
    vis_start = 1,
    outdir = joinpath("results", "navier_stokes_3d"),
    verbose = true,
)
    Pin = Pout + f * lx   # inlet pressure

    # split the grid over the MPI processes (sets up ImplicitGlobalGrid)
    dec = init_decomposition_3d(nx, ny, nz; dimx, dimy, dimz)

    # global switch read by @launch, restored at the end
    sync_before = SYNC_KERNELS[]
    SYNC_KERNELS[] = sync_kernels

    try
        # local grid, face fractions of the body, fields on the device
        grid = make_grid_3d(lx, ly, lz, nx, ny, nz, dec)
        ops = cut_cell_operators_3d(grid, potential)
        F = init_fields_3d(grid, Pin, Pout)

        # buffers of the direct pressure halo exchange (nothing: update_halo!)
        halo = halo_buffers_3d(grid, direct_halo)

        # optional output: VTK snapshots
        out = do_vis ? init_vis_3d(grid, potential, outdir) : nothing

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
            verbose && print_step(it, t, delta_t, F, grid)
            if do_vis && (it >= vis_start && it % nvis == 0 || it == nt)
                record_frame!(out, F, grid, t)
            end
        end
        stop_timer!(timer)
        perf = performance(timer, a_eff_3d(grid.nx, grid.ny, grid.nz), grid.comm)
        verbose && print_performance(perf, grid.me)

        # global inner values as plain host arrays on process 0, without the ghost values
        Vx, Vy, Vz, P = gather_fields(F, grid)
        theta = gather_inner(Array(F.theta), grid)
        omega_x = gather_inner(ops.omega_x, grid)
        omega_y = gather_inner(ops.omega_y, grid)
        omega_z = gather_inner(ops.omega_z, grid)

        grid.me == 0 || return nothing
        (; xc_g, yc_g, zc_g, xv_g, yv_g, zv_g) = grid

        return (;
            Vx,
            Vy,
            Vz,
            P,
            theta,
            omega_x,
            omega_y,
            omega_z,
            xc = xc_g,
            yc = yc_g,
            zc = zc_g,
            xv = xv_g,
            yv = yv_g,
            zv = zv_g,
            t,
            perf,
        )
    finally
        SYNC_KERNELS[] = sync_before
        finalize_decomposition()
    end
end
