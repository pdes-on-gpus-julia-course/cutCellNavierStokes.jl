# Broadcasting version of the solver (CPU arrays, ghost-cell layout), kept as an independent
# reference for the ParallelStencil kernels of the package; it is also the code of the CPU
# baseline benchmark in docs/benchmarks/b0_cpu_baseline_apple_m1_pro.txt. The numerics are
# those of the package before the kernel port, statement by statement; only the
# visualisation is left out. The face fractions come from the package (`get_omega_2d`, the same
# CPU code for both versions).
module BroadcastReference2D

using LinearAlgebra
using Printf
using CutCellNavierStokes: cylinder, get_omega_2d

export navier_stokes_2d_broadcast

@views function set_ghost_cells_2d!(Vx, Vy)
    @. Vx[1, 2:(end-1)] = Vx[2, 2:(end-1)]
    @. Vx[end, 2:(end-1)] = Vx[end-1, 2:(end-1)]
    @. Vx[:, 1] = -Vx[:, 2]
    @. Vx[:, end] = -Vx[:, end-1]
    @. Vy[1, :] = Vy[2, :]
    @. Vy[end, :] = Vy[end-1, :]
    return
end

@views function set_pressure_ghosts_2d!(P, Pin, Pout)
    @. P[1, 2:(end-1)] = 2 * Pin - P[2, 2:(end-1)]
    @. P[end, 2:(end-1)] = 2 * Pout - P[end-1, 2:(end-1)]
    @. P[:, 1] = P[:, 2]
    @. P[:, end] = P[:, end-1]
    return
end

"""
    navier_stokes_2d_broadcast(; kwargs...)

Same keywords and return value as `navier_stokes_2d`, without visualisation (`do_vis` is
accepted and must be `false`).
"""
@views function navier_stokes_2d_broadcast(;
    # physics
    lx = 20.0,
    ly = 10.0,
    eta = 1e-3,
    f = 1.0,
    Pout = 0.0,
    potential = cylinder(-lx / 4, 0.05, 1.0),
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
    do_vis = false,
    verbose = false,
    outfile = "",
)
    do_vis && throw(ArgumentError("the broadcasting reference has no visualisation"))
    Pin = Pout + f * lx
    beta = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    # initialisation
    P = zeros(nx+2, ny+2)
    Vx = zeros(nx+3, ny+2)
    Vy = zeros(nx+2, ny+3)
    Vx2 = zeros(nx+3, ny+2)
    Vy2 = zeros(nx+2, ny+3)
    DP = zeros(nx, ny)
    RP = zeros(nx, ny)
    ZP = zeros(nx, ny)
    ZP0 = zeros(nx, ny)
    QP = zeros(nx, ny)
    theta = zeros(nx, ny)
    Vyx = zeros(nx+1, ny)
    Vxy = zeros(nx, ny-1)
    qx = zeros(nx+1, ny)
    qy = zeros(nx, ny+1)
    omega_x, omega_y = get_omega_2d(nx, ny, xv, yv, potential)
    @. QP =
        (omega_x[1:(end-1), :] + omega_x[2:end, :]) / dx^2 +
        (omega_y[:, 1:(end-1)] + omega_y[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    @. P[2:(end-1), 2:(end-1)] = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    set_pressure_ghosts_2d!(P, Pin, Pout)
    # time loop
    t = 0.0
    for it = 1:nt
        delta_t_adv =
            min(
                dx / maximum(abs, Vx[2:(end-1), 2:(end-1)]),
                dy / maximum(abs, Vy[2:(end-1), 2:(end-1)]),
            ) / 2.1
        delta_t_visc = min(dx, dy)^2 / eta / 4.1
        delta_t_force = sqrt(min(dx, dy) / f) / 2.1
        delta_t = min(delta_t_adv, delta_t_visc, delta_t_force)
        # velocity diffusion step
        set_ghost_cells_2d!(Vx, Vy)
        @. Vx2[2:(end-1), 2:(end-1)] =
            Vx[2:(end-1), 2:(end-1)] +
            delta_t *
            eta *
            (
                (
                    Vx[3:end, 2:(end-1)] - 2 * Vx[2:(end-1), 2:(end-1)] +
                    Vx[1:(end-2), 2:(end-1)]
                ) / dx^2 +
                (
                    Vx[2:(end-1), 3:end] - 2 * Vx[2:(end-1), 2:(end-1)] +
                    Vx[2:(end-1), 1:(end-2)]
                ) / dy^2
            )
        @. Vy2[2:(end-1), 3:(end-2)] =
            Vy[2:(end-1), 3:(end-2)] +
            delta_t *
            eta *
            (
                (
                    Vy[3:end, 3:(end-2)] - 2 * Vy[2:(end-1), 3:(end-2)] +
                    Vy[1:(end-2), 3:(end-2)]
                ) / dx^2 +
                (
                    Vy[2:(end-1), 4:(end-1)] - 2 * Vy[2:(end-1), 3:(end-2)] +
                    Vy[2:(end-1), 2:(end-3)]
                ) / dy^2
            )
        Vx, Vx2 = Vx2, Vx
        Vy, Vy2 = Vy2, Vy
        # velocity advection, first order upwind
        set_ghost_cells_2d!(Vx, Vy)
        @. Vyx =
            0.25 * (
                Vy[1:(end-1), 2:(end-2)] +
                Vy[2:end, 2:(end-2)] +
                Vy[1:(end-1), 3:(end-1)] +
                Vy[2:end, 3:(end-1)]
            )
        @. Vxy =
            0.25 * (
                Vx[2:(end-2), 2:(end-2)] +
                Vx[3:(end-1), 2:(end-2)] +
                Vx[2:(end-2), 3:(end-1)] +
                Vx[3:(end-1), 3:(end-1)]
            )
        @. Vx2[2:(end-1), 2:(end-1)] =
            Vx[2:(end-1), 2:(end-1)] -
            delta_t * (
                max(Vx[2:(end-1), 2:(end-1)], 0) *
                (Vx[2:(end-1), 2:(end-1)] - Vx[1:(end-2), 2:(end-1)]) / dx +
                min(Vx[2:(end-1), 2:(end-1)], 0) *
                (Vx[3:end, 2:(end-1)] - Vx[2:(end-1), 2:(end-1)]) / dx +
                max(Vyx, 0) * (Vx[2:(end-1), 2:(end-1)] - Vx[2:(end-1), 1:(end-2)]) / dy +
                min(Vyx, 0) * (Vx[2:(end-1), 3:end] - Vx[2:(end-1), 2:(end-1)]) / dy
            )
        @. Vy2[2:(end-1), 3:(end-2)] =
            Vy[2:(end-1), 3:(end-2)] -
            delta_t * (
                max(Vxy, 0) * (Vy[2:(end-1), 3:(end-2)] - Vy[1:(end-2), 3:(end-2)]) / dx +
                min(Vxy, 0) * (Vy[3:end, 3:(end-2)] - Vy[2:(end-1), 3:(end-2)]) / dx +
                max(Vy[2:(end-1), 3:(end-2)], 0) *
                (Vy[2:(end-1), 3:(end-2)] - Vy[2:(end-1), 2:(end-3)]) / dy +
                min(Vy[2:(end-1), 3:(end-2)], 0) *
                (Vy[2:(end-1), 4:(end-1)] - Vy[2:(end-1), 3:(end-2)]) / dy
            )
        Vx, Vx2 = Vx2, Vx
        Vy, Vy2 = Vy2, Vy
        # pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
        for iter = 1:niter
            alpha = 0.99 * (1 + beta)
            @. P[2:(end-1), 2:(end-1)] += alpha * DP
            set_pressure_ghosts_2d!(P, Pin, Pout)
            @. qx =
                omega_x * (
                    Vx[2:(end-1), 2:(end-1)] -
                    delta_t * (P[2:end, 2:(end-1)] - P[1:(end-1), 2:(end-1)]) / dx
                )
            @. qy =
                omega_y * (
                    Vy[2:(end-1), 2:(end-1)] -
                    delta_t * (P[2:(end-1), 2:end] - P[2:(end-1), 1:(end-1)]) / dy
                )
            @. RP = -(
                (qx[2:end, :] - qx[1:(end-1), :]) / dx +
                (qy[:, 2:end] - qy[:, 1:(end-1)]) / dy
            )
            if iter == 1 || iter % nchck == 0
                err = maximum(abs, RP)
                if err < eps_tol
                    verbose && @printf("  converged in %.1f × N iterations\n", iter / nx)
                    break
                end
            end
            if iter % ndrel == 0
                @. ZP0 = ZP
            end
            @. ZP = QP * RP / delta_t
            if iter % ndrel == 0
                @. ZP0 = ZP - ZP0
                DP2 = dot(DP, DP)
                if DP2 > 0
                    gamma = abs(dot(DP, ZP0)) / DP2
                    beta = (1 - sqrt(gamma))^2
                end
            end
            @. DP = DP * beta + ZP
        end
        # velocity correction step, zero velocity inside the body
        @. Vx[2:(end-1), 2:(end-1)] -=
            delta_t * (P[2:end, 2:(end-1)] - P[1:(end-1), 2:(end-1)]) / dx
        @. Vy[2:(end-1), 2:(end-1)] -=
            delta_t * (P[2:(end-1), 2:end] - P[2:(end-1), 1:(end-1)]) / dy
        @. Vx[2:(end-1), 2:(end-1)] = ifelse(omega_x > 0, Vx[2:(end-1), 2:(end-1)], 0.0)
        @. Vy[2:(end-1), 2:(end-1)] = ifelse(omega_y > 0, Vy[2:(end-1), 2:(end-1)], 0.0)
        t += delta_t
        @. theta =
            (
                omega_x[2:end, :] * Vx[3:(end-1), 2:(end-1)] -
                omega_x[1:(end-1), :] * Vx[2:(end-2), 2:(end-1)]
            ) / dx +
            (
                omega_y[:, 2:end] * Vy[2:(end-1), 3:(end-1)] -
                omega_y[:, 1:(end-1)] * Vy[2:(end-1), 2:(end-2)]
            ) / dy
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
    end
    Vx = copy(Vx[2:(end-1), 2:(end-1)])
    Vy = copy(Vy[2:(end-1), 2:(end-1)])
    P = copy(P[2:(end-1), 2:(end-1)])
    return (; Vx, Vy, P, theta, omega_x, omega_y, xc, yc, xv, yv, t)
end

end
