# Cut-cell geometry: fluid fractions of the cell faces from a body potential, computed
# once on the host.

"""
    segment_fraction(p; nsub = 8)

Fluid fraction of a segment parametrised by `s ∈ [0, 1]`, where `p(s)` is the potential at
parameter `s` (fluid where `p(s) > 0`). Shared by the 2D faces ([`face_fraction_2d`](@ref)) and
the lines across the 3D faces ([`face_fraction_3d`](@ref)).

The segment is split into `nsub` intervals. Where `p` changes sign between the ends of an
interval, the crossing is located by bisection. This assumes that the boundary crosses each
interval at most once, which holds as long as the grid is fine compared to the body.
"""
function segment_fraction(p; nsub = 8)
    frac = 0.0
    s0, f0 = 0.0, p(0.0)

    for k = 1:nsub
        s1 = k / nsub
        f1 = p(s1)
        if f0 > 0 && f1 > 0
            frac += s1 - s0
        elseif (f0 > 0) != (f1 > 0) # the boundary crosses this interval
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

"""
    face_fraction_2d(phi, ax, ay, bx, by; nsub = 8)

Fluid fraction of the 2D face from `(ax, ay)` to `(bx, by)` for the potential `phi` (fluid
where `phi > 0`), with [`segment_fraction`](@ref).
"""
face_fraction_2d(phi, ax, ay, bx, by; nsub = 8) =
    segment_fraction(s -> phi(ax + s * (bx - ax), ay + s * (by - ay)); nsub)

# fluid fractions of the local faces for the body described by `potential`, zero on the
# walls (bottom/top: this block has the bottom/top wall of the domain)
function get_omega_2d(nx, ny, xv, yv, potential, bottom = true, top = true)
    omega_x = [
        face_fraction_2d(potential, xv[i], yv[j], xv[i], yv[j+1]) for i = 1:(nx+1), j = 1:ny
    ]
    omega_y = [
        face_fraction_2d(potential, xv[i], yv[j], xv[i+1], yv[j]) for i = 1:nx, j = 1:(ny+1)
    ]

    bottom && (@. omega_y[:, 1] = 0)
    top && (@. omega_y[:, end] = 0)

    return omega_x, omega_y
end

# preconditioner of the pressure iterations: 2 / Gershgorin row sum of the weighted Poisson
# operator, scaled by delta_t in the iterations; zero in the cells completely covered by the
# body. Computed on the host
@views function preconditioner_2d(omega_x, omega_y, dx, dy)
    nx, ny = size(omega_y, 1), size(omega_x, 2)
    QP = zeros(nx, ny)

    @. QP =
        (omega_x[1:(end-1), :] + omega_x[2:end, :]) / dx^2 +
        (omega_y[:, 1:(end-1)] + omega_y[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)

    return QP
end

# face fractions from the user's potential, computed once on the host (omega_x, omega_y),
# their copies on the device (omega_x_d, omega_y_d) and the preconditioner on the device (QP)
function cut_cell_operators_2d(grid, potential)
    (; nx, ny, dx, dy, xv, yv, bottom, top) = grid

    omega_x, omega_y = get_omega_2d(nx, ny, xv, yv, potential, bottom, top)
    QP = Data.Array(preconditioner_2d(omega_x, omega_y, dx, dy))
    omega_x_d = Data.Array(omega_x)
    omega_y_d = Data.Array(omega_y)

    return (; omega_x, omega_y, omega_x_d, omega_y_d, QP)
end
