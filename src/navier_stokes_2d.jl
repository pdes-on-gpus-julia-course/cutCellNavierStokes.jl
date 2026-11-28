"""
    navier_stokes_2d(; kwargs...)

Solve the 2D incompressible Navier-Stokes equations in a channel with an immersed rigid body
(Chorin projection, variational cut cells). The flow is driven by the pressure drop `f * lx`.

The body is given by `potential(x, y)`: fluid where `potential > 0`, solid where `potential <= 0`.
Predefined potentials: `cylinder`, `ellipse`, `rectangle`, `triangle`, `no_body`, combined with `body_union`,
`body_intersection` and `complement`. The default is a cylinder of radius 1 at `(-lx/4, 0.05)`,
slightly off the centreline to trigger vortex shedding.

Physics keywords: `lx`, `ly`, `potential`, `eta`, `f`, `Pout`.
Numerics keywords: `nx`, `ny`, `nt`, `nvis`, `eps_tol`, `niter`, `nchck`, `ndrel`.
Parallelisation keywords: `dimx`, `dimy`.
Output keywords: `do_vis` (figure and animation saved to `outfile`), `verbose` (per-step log).

Returns a named tuple `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)` with the final fields, the
divergence of the fluid flux `theta`, the face fluid fractions `omega_x`, `omega_y`, the grid and the final time.
The fields are plain `Array`s on the host, whatever the backend.

The kernels run on the backend selected with [`CutCellNavierStokes.set_backend`](@ref).

Started on several MPI processes (e.g. `mpiexecjl -n 4 julia --project script.jl`), the
global `nx × ny` grid is split into `dimx × dimy` equal blocks, one per process and device
(`dimx = dimy = 0`: chosen by `MPI_Dims_create`); `nx` and `ny` must be divisible by them.
Process 0 then writes the log, the figure and the animation, and returns the global fields;
the other processes return `nothing`.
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
    eps_tol = 1e-6,
    niter = 50nx,
    nchck = 1nx,
    ndrel = 10,
    # parallelisation: MPI processes in x and y (0: chosen by MPI_Dims_create)
    dimx = 0,
    dimy = 0,
    # output
    do_vis = true,
    verbose = true,
    outfile = joinpath("results", "navier_stokes_2d.mp4"),
)
    Pin = Pout + f * lx   # inlet pressure
    dec = init_decomposition(nx, ny; dimx, dimy)
    try
        grid = make_grid(lx, ly, nx, ny, dec)
        ops = cut_cell_operators(grid, potential)
        F = init_fields(grid, Pin, Pout)
        vis = do_vis ? init_vis(grid, F, potential) : nothing
        beta = 0.8
        t = 0.0
        for it = 1:nt
            delta_t = time_step(F, grid, eta, f)
            diffuse!(F, grid, delta_t, eta)
            advect!(F, grid, delta_t)
            beta = solve_pressure!(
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
            )
            project!(F, ops, grid, delta_t)
            t += delta_t
            flux_divergence!(F, ops, grid)
            verbose && print_step(it, t, delta_t, F, grid)
            if do_vis && (it % nvis == 0 || it == nt)
                record_frame!(vis, F, grid)
            end
        end
        do_vis && grid.me == 0 && save_animation(vis, outfile)
        # global inner values as plain host arrays on process 0, without the ghost values
        Vx, Vy, P = gather_fields(F, grid)
        theta = gather_inner(Array(F.theta), grid)
        omega_x = gather_inner(ops.omega_x, grid)
        omega_y = gather_inner(ops.omega_y, grid)
        grid.me == 0 || return nothing
        xc, yc, xv, yv = grid.xc_g, grid.yc_g, grid.xv_g, grid.yv_g
        return (; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)
    finally
        finalize_decomposition()
    end
end
