module CutCellNavierStokes

include("potentials.jl")
using .BoundaryPotentials

using Preferences

# Backend of the kernels, fixed when the package is precompiled: "Threads" (default, CPU) or
# "CUDA" (Nvidia GPU). Set with `CutCellNavierStokes.set_backend("CUDA")`, which writes the
# preference to LocalPreferences.toml of the active project; a change takes effect after
# restarting Julia (the package is then precompiled again).
const BACKENDS = ("Threads", "CUDA")
const BACKEND = @load_preference("backend", "Threads")
BACKEND in BACKENDS || error(
    "unknown backend \"$BACKEND\" in the preferences of CutCellNavierStokes, use one of $BACKENDS",
)

# CUDA is loaded before ParallelStencil so that ParallelStencil's CUDA extension is active
@static if BACKEND == "CUDA"
    using CUDA
end
using ParallelStencil
# Bounds checks: each kernel body is wrapped in @inbounds. ParallelStencil's own
# `inbounds = true` is not used: with Threads (v0.17) it puts @inbounds around the
# Threads.@threads loop, outside the closure holding the loop body, where it has no effect.
# Julia started with --check-bounds=yes (as Pkg.test does) ignores @inbounds, so the tests
# catch out-of-bounds indices in the kernels
@static if BACKEND == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2, inbounds = false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds = false)
end

# Launch of a kernel over explicit index ranges: ParallelStencil's `@parallel ranges kernelcall`
# with its handling of memory-optimised and double-buffered kernels switched off. Left on
# (the default of v0.17), that handling adds closures assigning to the kernel arguments at
# every launch; they never run for the `@parallel_indices` kernels used here, but they make
# Julia box every variable passed to a kernel, so that the whole solver loop is type-unstable.
macro launch(ranges, kernelcall)
    return esc(:(@parallel memopt = false swap_double_buffers = false $ranges $kernelcall))
end

using CairoMakie
using Printf
using LinearAlgebra

# With the Threads backend BLAS runs on one thread, for the whole Julia session. The only BLAS
# calls of the solver are two dot products every `ndrel` pressure iterations; with the 8
# default OpenBLAS threads next to the Julia threads of the kernels, the default case
# (256 x 128) ran 2 (one Julia thread) to 17 (four) times slower on the Apple M1 Pro. On the
# GPU the dot products run in cuBLAS and the setting is left alone.
function __init__()
    @static if BACKEND == "Threads"
        BLAS.set_num_threads(1)
    end
    return
end

export navier_stokes_2d
export cylinder,
    ellipse, rectangle, triangle, no_body, body_union, body_intersection, complement

"""
    CutCellNavierStokes.set_backend(backend)

Select the backend of the kernels, `"Threads"` (CPU, default) or `"CUDA"` (Nvidia GPU). The
choice is stored in LocalPreferences.toml of the active project and takes effect after
restarting Julia.
"""
function set_backend(backend::AbstractString)
    backend in BACKENDS ||
        throw(ArgumentError("unknown backend \"$backend\", use one of $BACKENDS"))
    @set_preferences!("backend" => String(backend))
    if backend != BACKEND
        @info "CutCellNavierStokes backend set to $backend, restart Julia to use it"
    end
    return backend
end

"""
    CutCellNavierStokes.backend_info()

Backend of this session as a string: thread count for Threads, device name for CUDA.
"""
function backend_info()
    @static if BACKEND == "CUDA"
        return "CUDA, device: $(CUDA.name(CUDA.device()))"
    else
        return "Threads, $(Threads.nthreads()) Julia threads"
    end
end

# ghost values of the velocities: zero gradient at the inlet and outlet, no slip (mirrored
# Vx) at the walls; the Vy ghost rows beyond the walls are not used and stay zero.
# The inlet/outlet ghosts are set first, then the wall ghosts of Vx, corners included
@parallel_indices (iy) function set_ghosts_inlet_outlet!(Vx, Vy)
    @inbounds begin
        if 2 <= iy <= size(Vx, 2) - 1
            Vx[1, iy] = Vx[2, iy]
            Vx[size(Vx, 1), iy] = Vx[size(Vx, 1)-1, iy]
        end
        Vy[1, iy] = Vy[2, iy]
        Vy[size(Vy, 1), iy] = Vy[size(Vy, 1)-1, iy]
    end
    return
end

@parallel_indices (ix) function set_ghosts_walls!(Vx)
    @inbounds begin
        Vx[ix, 1] = -Vx[ix, 2]
        Vx[ix, size(Vx, 2)] = -Vx[ix, size(Vx, 2)-1]
    end
    return
end

function set_ghost_cells!(Vx, Vy)
    @launch (1:size(Vy, 2)) set_ghosts_inlet_outlet!(Vx, Vy)
    @launch (1:size(Vx, 1)) set_ghosts_walls!(Vx)
    return
end

# ghost values of the pressure: Dirichlet Pin and Pout on the inlet and outlet faces,
# zero gradient at the walls (no effect on the result: the wall faces have omega_y = 0)
@parallel_indices (iy) function set_pressure_ghosts_inlet_outlet!(P, Pin, Pout)
    @inbounds begin
        P[1, iy] = 2 * Pin - P[2, iy]
        P[size(P, 1), iy] = 2 * Pout - P[size(P, 1)-1, iy]
    end
    return
end

@parallel_indices (ix) function set_pressure_ghosts_walls!(P)
    @inbounds begin
        P[ix, 1] = P[ix, 2]
        P[ix, size(P, 2)] = P[ix, size(P, 2)-1]
    end
    return
end

function set_pressure_ghosts!(P, Pin, Pout)
    @launch (2:(size(P, 2)-1)) set_pressure_ghosts_inlet_outlet!(P, Pin, Pout)
    @launch (1:size(P, 1)) set_pressure_ghosts_walls!(P)
    return
end

# Kernels of the time step, one per broadcast statement of the broadcasting version in
# test/broadcast_reference.jl, with the same arithmetic (the velocity correction and its
# mask share one kernel per component). Index (ix, iy) runs over the updated values; the
# inner values of P, Vx and Vy are at offset +1 in both directions (ghost layer), the
# interior y-faces of Vy at (+1, +2). The kernels over the interior y-faces (ny - 1 rows)
# and vertices are not launched when that range is empty (ny = 1), which the CUDA launch
# configuration of ParallelStencil does not handle.

# explicit Euler step of the viscous term, into the second buffers
@parallel_indices (ix, iy) function viscous_step_x!(Vx2, Vx, delta_t, eta, dx, dy)
    @inbounds Vx2[ix+1, iy+1] =
        Vx[ix+1, iy+1] +
        delta_t *
        eta *
        (
            (Vx[ix+2, iy+1] - 2 * Vx[ix+1, iy+1] + Vx[ix, iy+1]) / dx^2 +
            (Vx[ix+1, iy+2] - 2 * Vx[ix+1, iy+1] + Vx[ix+1, iy]) / dy^2
        )
    return
end

@parallel_indices (ix, iy) function viscous_step_y!(Vy2, Vy, delta_t, eta, dx, dy)
    @inbounds Vy2[ix+1, iy+2] =
        Vy[ix+1, iy+2] +
        delta_t *
        eta *
        (
            (Vy[ix+2, iy+2] - 2 * Vy[ix+1, iy+2] + Vy[ix, iy+2]) / dx^2 +
            (Vy[ix+1, iy+3] - 2 * Vy[ix+1, iy+2] + Vy[ix+1, iy+1]) / dy^2
        )
    return
end

# y-velocity on the x-faces
@parallel_indices (ix, iy) function interpolate_Vyx!(Vyx, Vy)
    @inbounds Vyx[ix, iy] =
        0.25 * (Vy[ix, iy+1] + Vy[ix+1, iy+1] + Vy[ix, iy+2] + Vy[ix+1, iy+2])
    return
end

# x-velocity on the interior y-faces
@parallel_indices (ix, iy) function interpolate_Vxy!(Vxy, Vx)
    @inbounds Vxy[ix, iy] =
        0.25 * (Vx[ix+1, iy+1] + Vx[ix+2, iy+1] + Vx[ix+1, iy+2] + Vx[ix+2, iy+2])
    return
end

# first order upwind advection, non-conservative form (V⋅∇)V, into the second buffers
@parallel_indices (ix, iy) function advection_step_x!(Vx2, Vx, Vyx, delta_t, dx, dy)
    @inbounds Vx2[ix+1, iy+1] =
        Vx[ix+1, iy+1] -
        delta_t * (
            max(Vx[ix+1, iy+1], 0) * (Vx[ix+1, iy+1] - Vx[ix, iy+1]) / dx +
            min(Vx[ix+1, iy+1], 0) * (Vx[ix+2, iy+1] - Vx[ix+1, iy+1]) / dx +
            max(Vyx[ix, iy], 0) * (Vx[ix+1, iy+1] - Vx[ix+1, iy]) / dy +
            min(Vyx[ix, iy], 0) * (Vx[ix+1, iy+2] - Vx[ix+1, iy+1]) / dy
        )
    return
end

@parallel_indices (ix, iy) function advection_step_y!(Vy2, Vy, Vxy, delta_t, dx, dy)
    @inbounds Vy2[ix+1, iy+2] =
        Vy[ix+1, iy+2] -
        delta_t * (
            max(Vxy[ix, iy], 0) * (Vy[ix+1, iy+2] - Vy[ix, iy+2]) / dx +
            min(Vxy[ix, iy], 0) * (Vy[ix+2, iy+2] - Vy[ix+1, iy+2]) / dx +
            max(Vy[ix+1, iy+2], 0) * (Vy[ix+1, iy+2] - Vy[ix+1, iy+1]) / dy +
            min(Vy[ix+1, iy+2], 0) * (Vy[ix+1, iy+3] - Vy[ix+1, iy+2]) / dy
        )
    return
end

# pressure update along the search vector
@parallel_indices (ix, iy) function update_pressure!(P, DP, alpha)
    @inbounds P[ix+1, iy+1] += alpha * DP[ix, iy]
    return
end

# fluid fluxes of the corrected velocity, zero through the walls (omega_y = 0)
@parallel_indices (ix, iy) function flux_x!(qx, Vx, P, omega_x, delta_t, dx)
    @inbounds qx[ix, iy] =
        omega_x[ix, iy] * (Vx[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx)
    return
end

@parallel_indices (ix, iy) function flux_y!(qy, Vy, P, omega_y, delta_t, dy)
    @inbounds qy[ix, iy] =
        omega_y[ix, iy] * (Vy[ix+1, iy+1] - delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy)
    return
end

# continuity residual
@parallel_indices (ix, iy) function residual!(RP, qx, qy, dx, dy)
    @inbounds RP[ix, iy] =
        -((qx[ix+1, iy] - qx[ix, iy]) / dx + (qy[ix, iy+1] - qy[ix, iy]) / dy)
    return
end

# save the preconditioned residual
@parallel_indices (ix, iy) function save_residual!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy]
    return
end

# preconditioned residual
@parallel_indices (ix, iy) function precondition!(ZP, QP, RP, delta_t)
    @inbounds ZP[ix, iy] = QP[ix, iy] * RP[ix, iy] / delta_t
    return
end

# change of the preconditioned residual since it was saved
@parallel_indices (ix, iy) function residual_change!(ZP0, ZP)
    @inbounds ZP0[ix, iy] = ZP[ix, iy] - ZP0[ix, iy]
    return
end

# search vector
@parallel_indices (ix, iy) function update_search!(DP, ZP, beta)
    @inbounds DP[ix, iy] = DP[ix, iy] * beta + ZP[ix, iy]
    return
end

# velocity correction, then zero velocity inside the body; the wall faces of Vy are included
# and reset to zero by the mask (omega_y = 0 on the walls)
@parallel_indices (ix, iy) function correct_Vx!(Vx, P, omega_x, delta_t, dx)
    @inbounds begin
        Vx[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix, iy+1]) / dx
        Vx[ix+1, iy+1] = ifelse(omega_x[ix, iy] > 0, Vx[ix+1, iy+1], 0.0)
    end
    return
end

@parallel_indices (ix, iy) function correct_Vy!(Vy, P, omega_y, delta_t, dy)
    @inbounds begin
        Vy[ix+1, iy+1] -= delta_t * (P[ix+1, iy+1] - P[ix+1, iy]) / dy
        Vy[ix+1, iy+1] = ifelse(omega_y[ix, iy] > 0, Vy[ix+1, iy+1], 0.0)
    end
    return
end

# divergence of the fluid flux
@parallel_indices (ix, iy) function divergence!(theta, Vx, Vy, omega_x, omega_y, dx, dy)
    @inbounds theta[ix, iy] =
        (omega_x[ix+1, iy] * Vx[ix+2, iy+1] - omega_x[ix, iy] * Vx[ix+1, iy+1]) / dx +
        (omega_y[ix, iy+1] * Vy[ix+1, iy+2] - omega_y[ix, iy] * Vy[ix+1, iy+1]) / dy
    return
end

# visualisation: velocity magnitude in the cell centres
@parallel_indices (ix, iy) function velocity_magnitude!(Vc, Vx, Vy)
    @inbounds Vc[ix, iy] = sqrt(
        (0.5 * (Vx[ix+1, iy+1] + Vx[ix+2, iy+1]))^2 +
        (0.5 * (Vy[ix+1, iy+1] + Vy[ix+1, iy+2]))^2,
    )
    return
end

# visualisation: vorticity in the interior vertices
@parallel_indices (ix, iy) function vorticity!(vort_z, Vx, Vy, dx, dy)
    @inbounds vort_z[ix, iy] =
        (Vy[ix+2, iy+2] - Vy[ix+1, iy+2]) / dx - (Vx[ix+2, iy+2] - Vx[ix+2, iy+1]) / dy
    return
end

# velocity magnitude and vorticity for the figures, on the device
function vis_fields!(Vc, vort_z, Vx, Vy, dx, dy)
    nx, ny = size(Vc)
    @launch (1:nx, 1:ny) velocity_magnitude!(Vc, Vx, Vy)
    nx > 1 && ny > 1 && @launch (1:(nx-1), 1:(ny-1)) vorticity!(vort_z, Vx, Vy, dx, dy)
    return
end

# inner values of a field with ghost layer, as a plain host Array
host_inner(A) = Array(A)[2:(end-1), 2:(end-1)]

"""
    face_fraction(phi, ax, ay, bx, by; nsub = 8)

Fluid fraction of the face from `(ax, ay)` to `(bx, by)` for the potential `phi` (fluid where
`phi > 0`). 

We're assuming here the boundary doesnt cross a voxel face more than once. Should be accurate as long as the grid spacing is small enough.
"""
function face_fraction(phi, ax, ay, bx, by; nsub = 8)
    p(s) = phi(ax + s * (bx - ax), ay + s * (by - ay)) #Helper function, parametrixes the potential along the voxel face
    frac = 0.0
    s0, f0 = 0.0, p(0.0)
    for k = 1:nsub
        s1 = k / nsub
        f1 = p(s1)
        if f0 > 0 && f1 > 0
            frac += s1 - s0
        elseif (f0 > 0) != (f1 > 0) #Check where the crossing took place in this subsection
            lo, hi, flo = s0, s1, f0
            while hi - lo > 4 * eps(hi)
                m = (lo + hi) / 2
                fm = p(m)
                if (fm > 0) == (flo > 0)
                    lo, flo = m, fm
                else
                    hi = m
                end
            end
            sstar = (lo + hi) / 2
            frac += f0 > 0 ? sstar - s0 : s1 - sstar
        end
        s0, f0 = s1, f1
    end
    return frac
end

# fluid fractions of the faces for the body described by `potential`, zero on the walls
function get_omega(nx, ny, xv, yv, potential)
    omega_x =
        [face_fraction(potential, xv[i], yv[j], xv[i], yv[j+1]) for i = 1:(nx+1), j = 1:ny]
    omega_y =
        [face_fraction(potential, xv[i], yv[j], xv[i+1], yv[j]) for i = 1:nx, j = 1:(ny+1)]
    @. omega_y[:, 1] = 0
    @. omega_y[:, end] = 0
    return omega_x, omega_y
end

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
Output keywords: `do_vis` (figure and animation saved to `outfile`), `verbose` (per-step log).

Returns a named tuple `(; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)` with the final fields, the
divergence of the fluid flux `theta`, the face fluid fractions `omega_x`, `omega_y`, the grid and the final time.
The fields are plain `Array`s on the host, whatever the backend.

The kernels run on the backend selected with [`CutCellNavierStokes.set_backend`](@ref).
"""
@views function navier_stokes_2d(;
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
    # output
    do_vis = true,
    verbose = true,
    outfile = joinpath("results", "navier_stokes_2d.mp4"),
)
    Pin = Pout + f * lx   # inlet pressure
    beta = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    # initialisation, all fields on the device of the backend
    # P, Vx and Vy carry one layer of ghost values on every side: the inner values are
    # P[2:end-1, 2:end-1] (nx, ny), Vx[2:end-1, 2:end-1] (nx+1, ny), Vy[2:end-1, 2:end-1] (nx, ny+1).
    # Each velocity is one larger than P in its own direction; the Vy rows beyond the walls
    # are never read and only keep this layout uniform
    Vx = @zeros(nx+3, ny+2)  # x-velocity, boundary faces included: inflow and outflow
    Vy = @zeros(nx+2, ny+3)  # y-velocity, zero on the walls
    # second velocity buffers: the viscous and advection steps write here, then swap
    Vx2 = @zeros(nx+3, ny+2)
    Vy2 = @zeros(nx+2, ny+3)
    DP = @zeros(nx, ny)     # pressure search vector
    RP = @zeros(nx, ny)     # continuity residual
    ZP = @zeros(nx, ny)     # preconditioned residual
    ZP0 = @zeros(nx, ny)     # preconditioned residual history
    theta = @zeros(nx, ny)     # velocity divergence
    # velocities interpolated to the faces of the other component
    Vyx = @zeros(nx+1, ny)   # y-velocity on the x-faces
    Vxy = @zeros(nx, ny-1)   # x-velocity on the interior y-faces
    # fluid fluxes through the faces
    qx = @zeros(nx+1, ny)
    qy = @zeros(nx, ny+1)
    # face fractions from the user's potential, computed once on the host
    omega_x, omega_y = get_omega(nx, ny, xv, yv, potential)
    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, scaled by delta_t in the iterations
    # zero in the cells completely covered by the body; computed on the host
    QP_h = zeros(nx, ny)
    @. QP_h =
        (omega_x[1:(end-1), :] + omega_x[2:end, :]) / dx^2 +
        (omega_y[:, 1:(end-1)] + omega_y[:, 2:end]) / dy^2
    @. QP_h = ifelse(QP_h > 0, inv(QP_h), 0.0)
    # initial guess: linear pressure profile, ghost values from the boundary conditions
    P_h = zeros(nx+2, ny+2)
    @. P_h[2:(end-1), 2:(end-1)] = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    # copies on the device
    omega_x_d = Data.Array(omega_x)
    omega_y_d = Data.Array(omega_y)
    QP = Data.Array(QP_h)    # preconditioner
    P = Data.Array(P_h)     # pressure, ghosts hold the inlet/outlet Dirichlet conditions
    set_pressure_ghosts!(P, Pin, Pout)
    if do_vis
        # vorticity in the interior vertices and velocity magnitude in cell centres
        vort_z = @zeros(nx-1, ny-1)
        Vc = @zeros(nx, ny)
        # make figure, plotted from host copies
        fig = Figure(size = (600, 900))
        ax = (
            Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "|V|"),
            Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Ωz"),
            Axis(fig[3, 1][1, 1]; aspect = DataAspect(), title = "P"),
        )
        plt = (
            heatmap!(ax[1], xc, yc, Array(Vc); colormap = :turbo),
            heatmap!(
                ax[2],
                xv[2:(end-1)],
                yv[2:(end-1)],
                Array(vort_z);
                colormap = :vik,
                colorrange = (-10, 10),
            ),
            heatmap!(ax[3], xc, yc, host_inner(P); colormap = :roma),
        )
        # body outline: zero level of the potential
        phi_c = potential.(xc, yc')
        for i = 1:3
            if any(<=(0), phi_c) && any(>(0), phi_c)
                contour!(
                    ax[i],
                    xc,
                    yc,
                    phi_c;
                    levels = [0.0],
                    color = :white,
                    linewidth = 2,
                )
            end
            Colorbar(fig[i, 1][1, 2], plt[i])
        end
        display(fig)
        # make animation
        anim = VideoStream(fig)
    end
    # time loop
    t = 0.0
    for it = 1:nt
        # time step: advection, diffusion, and acceleration limits; the reductions of the
        # inner views run on the device (GPU arrays: GPUArrays' mapreduce)
        delta_t_adv =
            min(
                dx / maximum(abs, Vx[2:(end-1), 2:(end-1)]),
                dy / maximum(abs, Vy[2:(end-1), 2:(end-1)]),
            ) / 2.1
        delta_t_visc = min(dx, dy)^2 / eta / 4.1
        delta_t_force = sqrt(min(dx, dy) / f) / 2.1
        delta_t = min(delta_t_adv, delta_t_visc, delta_t_force)
        # velocity diffusion step
        set_ghost_cells!(Vx, Vy)
        # explicit Euler step of the viscous term into the second buffers, then swap: an
        # in-place update would read neighbours that are already updated
        @launch (1:(nx+1), 1:ny) viscous_step_x!(Vx2, Vx, delta_t, eta, dx, dy)
        ny > 1 && @launch (1:nx, 1:(ny-1)) viscous_step_y!(Vy2, Vy, delta_t, eta, dx, dy)
        Vx, Vx2 = Vx2, Vx
        Vy, Vy2 = Vy2, Vy
        # velocity advection, first order upwind
        set_ghost_cells!(Vx, Vy)
        @launch (1:(nx+1), 1:ny) interpolate_Vyx!(Vyx, Vy)
        ny > 1 && @launch (1:nx, 1:(ny-1)) interpolate_Vxy!(Vxy, Vx)
        # hint: non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
        @launch (1:(nx+1), 1:ny) advection_step_x!(Vx2, Vx, Vyx, delta_t, dx, dy)
        ny > 1 && @launch (1:nx, 1:(ny-1)) advection_step_y!(Vy2, Vy, Vxy, delta_t, dx, dy)
        Vx, Vx2 = Vx2, Vx
        Vy, Vy2 = Vy2, Vy
        # pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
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
                # skip the update if the search vector vanishes (pressure already exact), avoids 0 / 0
                # dot of the vectors (vec shares the memory): BLAS on the CPU, the same call as
                # for the matrices; cuBLAS on the GPU, where dot of 2D arrays would use a
                # generic kernel with atomic additions (summation order not deterministic)
                DP2 = dot(vec(DP), vec(DP))
                if DP2 > 0
                    gamma = abs(dot(vec(DP), vec(ZP0))) / DP2
                    beta = (1 - sqrt(gamma))^2
                end
            end
            # update search vector
            @launch (1:nx, 1:ny) update_search!(DP, ZP, beta)
        end
        # velocity correction step, zero velocity inside the body; the wall faces of Vy are
        # included and reset to zero by the mask (omega_y = 0 on the walls)
        @launch (1:(nx+1), 1:ny) correct_Vx!(Vx, P, omega_x_d, delta_t, dx)
        @launch (1:nx, 1:(ny+1)) correct_Vy!(Vy, P, omega_y_d, delta_t, dy)
        t += delta_t
        # divergence of the fluid flux
        @launch (1:nx, 1:ny) divergence!(theta, Vx, Vy, omega_x_d, omega_y_d, dx, dy)
        verbose && @printf(
            "it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
            it,
            t,
            delta_t,
            max(
                maximum(abs, Vx[2:(end-1), 2:(end-1)]),
                maximum(abs, Vy[2:(end-1), 2:(end-1)]),
            ),
            maximum(abs, theta)
        )
        # update figures
        if do_vis && (it % nvis == 0 || it == nt)
            vis_fields!(Vc, vort_z, Vx, Vy, dx, dy)
            plt[1][3] = Array(Vc)
            plt[2][3] = Array(vort_z)
            plt[3][3] = host_inner(P)
            #display(fig)
            recordframe!(anim)
        end
    end
    if do_vis
        mkpath(dirname(abspath(outfile)))
        save(outfile, anim)
    end
    # inner values as plain host arrays, without the ghost values
    Vx = host_inner(Vx)
    Vy = host_inner(Vy)
    P = host_inner(P)
    theta = Array(theta)
    return (; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)
end
end
