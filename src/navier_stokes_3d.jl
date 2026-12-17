"""
    navier_stokes_3d(; kwargs...)

Simulate 3D incompressible flow through a duct with an immersed rigid body and return the
final fields.

The duct is `[-lx/2, lx/2] × [-ly/2, ly/2] × [-lz/2, lz/2]` with no-slip walls at the sides
in y and z. The fluid starts at rest and is driven by the pressure drop `f * lx` between
inlet and outlet. Time stepping uses Chorin's projection method; the body is represented with
variational cut cells, as in [`navier_stokes_2d`](@ref).

# Keywords

Physics:
- `lx = 20.0`, `ly = 10.0`, `lz = 10.0`: length, height and depth of the duct.
- `eta = 1e-3`: kinematic viscosity (the density is 1).
- `f = 1.0`: mean pressure gradient along the duct.
- `Pout = 0.0`: pressure at the outlet. The inlet pressure is `Pout + f * lx`.
- `potential = ball(-lx / 4, 0.05, 0.05, 1.0)`: the body, a function `(x, y, z) -> phi` with
  `phi > 0` in the fluid and `phi <= 0` in the solid. See [`ball`](@ref); bodies are
  combined with [`body_union`](@ref), [`body_intersection`](@ref) and [`complement`](@ref).
  The default ball sits slightly off the centreline to break the symmetry of the flow.

Numerics:
- `nx = 128`, `ny = 64`, `nz = 64`: number of cells in x, y and z.
- `nt = 5000`: number of time steps. The step size is chosen by the solver.
- `eps_tol = 1e-6`: the pressure iterations stop when the largest continuity residual is
  below this value.
- `niter = 50nx`: maximum number of pressure iterations per time step.
- `nchck = nx`: the residual is checked every `nchck` pressure iterations.
- `ndrel = 10`: the acceleration parameter of the pressure iterations is updated every
  `ndrel` iterations.

Parallelisation:
- `dimx = 0`, `dimy = 0`, `dimz = 0`: number of MPI processes in x, y and z. With `0` the
  layout is chosen by `MPI_Dims_create`. `nx`, `ny` and `nz` must be divisible by `dimx`,
  `dimy` and `dimz`.
- `hide_comm = true`: on the GPU, overlap the halo exchange of the pressure with the
  update of the inner cells (ParallelStencil's `@hide_communication`). Only active with
  several processes and blocks wider than 32 × 4 × 4 cells; no effect with Threads.
- `event_wait = true`: with `hide_comm`, order the overlapping streams with CUDA events
  instead of a full wait for the GPU before each pressure update. Same results; `false`
  uses `@hide_communication`, for benchmarking.
- `direct_halo = true`: exchange the pressure halo with one message per side, all six sides
  at once, instead of `update_halo!` of ImplicitGlobalGrid. Same results. On the GPU only
  with CUDA-aware MPI (`IGG_CUDAAWARE_MPI=1`), otherwise `update_halo!` is used.
- `fuse_kernels = true`: compute the residual of the pressure iteration in one kernel that
  forms the face fluxes inline, instead of writing them to `qx`, `qy` and `qz` first. Same
  results, less memory traffic; `false` runs the four separate kernels.
- `fuse_update = true`: run a whole pressure iteration (residual, search vector and the
  pressure update of the next iteration) in one kernel, with a second pressure buffer. Used
  in the iterations without convergence check or update of the damping. Same results, less
  memory traffic; `false` runs the separate kernels in every iteration, and so does
  `fuse_kernels = false`.
- `sync_kernels = false`: wait for every kernel before launching the next. Same results,
  slower on the GPU; for benchmarking. No effect with Threads.

Output:
- `do_vis = true`: write the fields as VTK files for ParaView: pressure `P`, velocity `V`
  (in the cell centres) and the body potential `phi` (the body is its contour at 0).
- `nvis = 100`: a frame is written every `nvis` time steps, and after the last step.
- `vis_start = 1`: no frames before time step `vis_start`, e.g. to leave out the start of
  the flow from rest. The last step is always written.
- `outdir = "results/navier_stokes_3d"`: where the files are written. Open
  `navier_stokes_3d.pvd` in ParaView: it lists the frames with their times. Each frame is
  one `.pvtr` file with a directory holding a block per MPI process.
- `verbose = true`: print one line per time step.

# Returns

A named tuple `(; Vx, Vy, Vz, P, theta, omega_x, omega_y, omega_z, xc, yc, zc, xv, yv, zv, t, perf)`:
- `Vx` `(nx+1, ny, nz)`, `Vy` `(nx, ny+1, nz)`, `Vz` `(nx, ny, nz+1)`: velocities on the
  cell faces.
- `P` `(nx, ny, nz)`: pressure in the cell centres.
- `theta` `(nx, ny, nz)`: divergence of the fluid flux.
- `omega_x`, `omega_y`, `omega_z`: fluid fractions of the face areas, sized like `Vx`, `Vy`
  and `Vz`.
- `xc`, `yc`, `zc`, `xv`, `yv`, `zv`: coordinates of the cell centres and cell corners.
- `t`: the simulated time.
- `perf`: timings of the time loop, as in [`navier_stokes_2d`](@ref), with
  `A_eff = (2·2 + 1 + 3) · nx_l · ny_l · nz_l · 8` bytes of the local block (the pressure and
  the search direction read and written, the right-hand side and the three face fractions
  read). The mean wall time of a timed step is `t_loop / nt_timed`.

The arrays are plain `Array`s on the host, whatever the backend (see
[`CutCellNavierStokes.set_backend`](@ref)).

When started on several MPI processes (e.g. `mpiexecjl -n 8 julia --project script.jl`), the
grid is split into `dimx × dimy × dimz` equal blocks, one per process and device. Process 0
writes the log and the collection and returns the fields of the whole grid; the other
processes return `nothing`. Every process writes its own block of each frame.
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
