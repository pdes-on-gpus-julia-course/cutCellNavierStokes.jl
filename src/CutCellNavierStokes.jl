module CutCellNavierStokes

include("potentials.jl")
using .BoundaryPotentials

using CairoMakie
using Printf
using LinearAlgebra

export navier_stokes_2d
export cylinder,
    ellipse, rectangle, triangle, no_body, body_union, body_intersection, complement

# copy the velocities into the extended arrays and set the ghost values
function set_ghost_cells!(Vxe, Vye, Vx, Vy)
    @. Vxe[2:(end-1), 2:(end-1)] = Vx
    @. Vxe[1, 2:(end-1)] = Vx[1, :]
    @. Vxe[end, 2:(end-1)] = Vx[end, :]
    @. Vxe[:, 1] = -Vxe[:, 2]
    @. Vxe[:, end] = -Vxe[:, end-1]
    @. Vye[2:(end-1), :] = Vy
    @. Vye[1, :] = Vy[1, :]
    @. Vye[end, :] = Vy[end, :]
    return
end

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
    # initialisation
    P = zeros(nx, ny)     # pressure
    Vx = zeros(nx+1, ny)   # x-velocity, boundary faces included: inflow and outflow
    Vy = zeros(nx, ny+1)   # y-velocity, zero on the walls
    DP = zeros(nx, ny)     # pressure search vector
    RP = zeros(nx, ny)     # continuity residual
    ZP = zeros(nx, ny)     # preconditioned residual
    ZP0 = zeros(nx, ny)     # preconditioned residual history
    QP = zeros(nx, ny)     # preconditioner
    theta = zeros(nx, ny)     # velocity divergence
    # velocities extended with ghost cells: zero gradient at the inlet and outlet, no slip at the walls
    Vxe = zeros(nx+3, ny+2)
    Vye = zeros(nx+2, ny+1)
    # velocities interpolated to the faces of the other component
    Vyx = zeros(nx+1, ny)   # y-velocity on the x-faces
    Vxy = zeros(nx, ny-1)   # x-velocity on the interior y-faces
    # fluid fluxes through the faces
    qx = zeros(nx+1, ny)
    qy = zeros(nx, ny+1)
    # vorticity in the interior vertices and velocity magnitude in cell centres
    vort_z = zeros(nx-1, ny-1)
    Vc = zeros(nx, ny)
    omega_x, omega_y = get_omega(nx, ny, xv, yv, potential)
    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, scaled by delta_t in the iterations
    # zero in the cells completely covered by the body
    @. QP =
        (omega_x[1:(end-1), :] + omega_x[2:end, :]) / dx^2 +
        (omega_y[:, 1:(end-1)] + omega_y[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    # initial guess: linear pressure profile
    @. P = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    if do_vis
        # make figure
        fig = Figure(size = (600, 900))
        ax = (
            Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "|V|"),
            Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Ωz"),
            Axis(fig[3, 1][1, 1]; aspect = DataAspect(), title = "P"),
        )
        plt = (
            heatmap!(ax[1], xc, yc, Vc; colormap = :turbo),
            heatmap!(
                ax[2],
                xv[2:(end-1)],
                yv[2:(end-1)],
                vort_z;
                colormap = :vik,
                colorrange = (-10, 10),
            ),
            heatmap!(ax[3], xc, yc, P; colormap = :roma),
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
        # time step: advection, diffusion, and acceleration limits
        delta_t_adv = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy)) / 2.1
        delta_t_visc = min(dx, dy)^2 / eta / 4.1
        delta_t_force = sqrt(min(dx, dy) / f) / 2.1
        delta_t = min(delta_t_adv, delta_t_visc, delta_t_force)
        # velocity diffusion step
        set_ghost_cells!(Vxe, Vye, Vx, Vy)
        # explicit Euler step of the viscous term, using the extended arrays Vxe, Vye for the neighbours
        @. Vx +=
            delta_t *
            eta *
            (
                (
                    Vxe[3:end, 2:(end-1)] - 2 * Vxe[2:(end-1), 2:(end-1)] +
                    Vxe[1:(end-2), 2:(end-1)]
                ) / dx^2 +
                (
                    Vxe[2:(end-1), 3:end] - 2 * Vxe[2:(end-1), 2:(end-1)] +
                    Vxe[2:(end-1), 1:(end-2)]
                ) / dy^2
            )
        @. Vy[:, 2:(end-1)] +=
            delta_t *
            eta *
            (
                (
                    Vye[3:end, 2:(end-1)] - 2 * Vye[2:(end-1), 2:(end-1)] +
                    Vye[1:(end-2), 2:(end-1)]
                ) / dx^2 +
                (
                    Vye[2:(end-1), 3:end] - 2 * Vye[2:(end-1), 2:(end-1)] +
                    Vye[2:(end-1), 1:(end-2)]
                ) / dy^2
            )
        # velocity advection, first order upwind
        set_ghost_cells!(Vxe, Vye, Vx, Vy)
        @. Vyx =
            0.25 * (
                Vye[1:(end-1), 1:(end-1)] +
                Vye[2:end, 1:(end-1)] +
                Vye[1:(end-1), 2:end] +
                Vye[2:end, 2:end]
            )
        @. Vxy =
            0.25 * (
                Vx[1:(end-1), 1:(end-1)] +
                Vx[2:end, 1:(end-1)] +
                Vx[1:(end-1), 2:end] +
                Vx[2:end, 2:end]
            )
        # hint: non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
        @. Vx -=
            delta_t * (
                max(Vx, 0) * (Vxe[2:(end-1), 2:(end-1)] - Vxe[1:(end-2), 2:(end-1)]) / dx +
                min(Vx, 0) * (Vxe[3:end, 2:(end-1)] - Vxe[2:(end-1), 2:(end-1)]) / dx +
                max(Vyx, 0) * (Vxe[2:(end-1), 2:(end-1)] - Vxe[2:(end-1), 1:(end-2)]) / dy +
                min(Vyx, 0) * (Vxe[2:(end-1), 3:end] - Vxe[2:(end-1), 2:(end-1)]) / dy
            )
        @. Vy[:, 2:(end-1)] -=
            delta_t * (
                max(Vxy, 0) * (Vye[2:(end-1), 2:(end-1)] - Vye[1:(end-2), 2:(end-1)]) / dx +
                min(Vxy, 0) * (Vye[3:end, 2:(end-1)] - Vye[2:(end-1), 2:(end-1)]) / dx +
                max(Vy[:, 2:(end-1)], 0) *
                (Vye[2:(end-1), 2:(end-1)] - Vye[2:(end-1), 1:(end-2)]) / dy +
                min(Vy[:, 2:(end-1)], 0) *
                (Vye[2:(end-1), 3:end] - Vye[2:(end-1), 2:(end-1)]) / dy
            )
        # pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
        for iter = 1:niter
            # update solution
            alpha = 0.99 * (1 + beta)
            @. P += alpha * DP

            # fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet
            @. qx[2:(end-1), :] =
                omega_x[2:(end-1), :] *
                (Vx[2:(end-1), :] - delta_t * (P[2:end, :] - P[1:(end-1), :]) / dx) # interior
            @. qy[:, 2:(end-1)] =
                omega_y[:, 2:(end-1)] *
                (Vy[:, 2:(end-1)] - delta_t * (P[:, 2:end] - P[:, 1:(end-1)]) / dy) # interior
            @. qx[1, :] = omega_x[1, :] * (Vx[1, :] - delta_t * (P[1, :] - Pin) / (dx / 2)) # inlet
            @. qx[end, :] =
                omega_x[end, :] * (Vx[end, :] - delta_t * (Pout - P[end, :]) / (dx / 2)) # outlet

            # compute residual
            @. RP = -(
                (qx[2:end, :] - qx[1:(end-1), :]) / dx +
                (qy[:, 2:end] - qy[:, 1:(end-1)]) / dy
            )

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
                @. ZP0 = ZP
            end
            # preconditioned residual
            @. ZP = QP * RP / delta_t
            # update beta
            if iter % ndrel == 0
                @. ZP0 = ZP - ZP0
                # skip the update if the search vector vanishes (pressure already exact), avoids 0 / 0
                DP2 = dot(DP, DP)
                if DP2 > 0
                    gamma = abs(dot(DP, ZP0)) / DP2
                    beta = (1 - sqrt(gamma))^2
                end
            end
            # update search vector
            @. DP = DP * beta + ZP
        end
        # velocity correction step, zero velocity inside the body
        @. Vx[2:(end-1), :] -= delta_t*(P[2:end, :] - P[1:(end-1), :])/dx
        @. Vx[1, :] -= delta_t*(P[1, :] - Pin)/(dx/2)
        @. Vx[end, :] -= delta_t*(Pout - P[end, :])/(dx/2)
        @. Vy[:, 2:(end-1)] -= delta_t*(P[:, 2:end] - P[:, 1:(end-1)])/dy
        @. Vx = ifelse(omega_x > 0, Vx, 0.0)
        @. Vy = ifelse(omega_y > 0, Vy, 0.0)
        t += delta_t
        # divergence of the fluid flux
        @. theta =
            (omega_x[2:end, :] * Vx[2:end, :] - omega_x[1:(end-1), :] * Vx[1:(end-1), :]) /
            dx +
            (omega_y[:, 2:end] * Vy[:, 2:end] - omega_y[:, 1:(end-1)] * Vy[:, 1:(end-1)]) /
            dy
        verbose && @printf(
            "it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
            it,
            t,
            delta_t,
            max(maximum(abs, Vx), maximum(abs, Vy)),
            maximum(abs, theta)
        )
        # update figures
        if do_vis && (it % nvis == 0 || it == nt)
            @. Vc = sqrt(
                (0.5 * (Vx[1:(end-1), :] + Vx[2:end, :]))^2 +
                (0.5 * (Vy[:, 1:(end-1)] + Vy[:, 2:end]))^2,
            )
            @. vort_z =
                (Vy[2:end, 2:(end-1)] - Vy[1:(end-1), 2:(end-1)]) / dx -
                (Vx[2:(end-1), 2:end] - Vx[2:(end-1), 1:(end-1)]) / dy
            plt[1][3] = Vc
            plt[2][3] = vort_z
            plt[3][3] = P
            #display(fig)
            recordframe!(anim)
        end
    end
    if do_vis
        mkpath(dirname(abspath(outfile)))
        save(outfile, anim)
    end
    return (; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)
end
end
