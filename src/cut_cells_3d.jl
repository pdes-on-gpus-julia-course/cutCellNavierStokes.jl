# Cut-cell geometry of the 3D solver: fluid fractions of the areas of the cell faces from a
# body potential `phi(x, y, z)`, computed once on the host. The 1D root finding is
# `segment_fraction` of cut_cells_2d.jl.

"""
    face_fraction_3d(phi, a, b, d; nsub = 8)

Fluid fraction of the area of the rectangular face spanned by the edge from `a` to `b` and
the offset `d` (points and offset as `(x, y, z)` tuples), for the potential `phi` (fluid
where `phi > 0`).

The face is cut into `nsub` strips parallel to `a → b`; the fluid fraction of the line
through the middle of each strip comes from [`segment_fraction`](@ref) and the strips are
averaged: exact along the lines (up to the bisection), midpoint rule across them. Faces
that the boundary does not cut are exactly 0 or 1.
"""
function face_fraction_3d(phi, (ax, ay, az), (bx, by, bz), (dx, dy, dz); nsub = 8)
    frac = 0.0

    for m = 1:nsub
        o = (m - 0.5) / nsub
        ox, oy, oz = ax + o * dx, ay + o * dy, az + o * dz
        frac += segment_fraction(
            s -> phi(ox + s * (bx - ax), oy + s * (by - ay), oz + s * (bz - az));
            nsub,
        )
    end

    return frac / nsub
end

# fluid fractions of the local faces for the body described by `potential`, zero on the
# walls (bottom/top: y-walls, front/back: z-walls of the domain owned by this block).
# omega_x[i, j, k] is the face at x = xv[i] spanning [yv[j], yv[j+1]] × [zv[k], zv[k+1]],
# likewise omega_y (at y = yv[j]) and omega_z (at z = zv[k]); lines along y for the x-faces,
# along x for the y- and z-faces
function get_omega_3d(
    nx,
    ny,
    nz,
    xv,
    yv,
    zv,
    potential,
    bottom = true,
    top = true,
    front = true,
    back = true,
)
    omega_x = [
        face_fraction_3d(
            potential,
            (xv[i], yv[j], zv[k]),
            (xv[i], yv[j+1], zv[k]),
            (0.0, 0.0, zv[k+1] - zv[k]),
        ) for i = 1:(nx+1), j = 1:ny, k = 1:nz
    ]

    omega_y = [
        face_fraction_3d(
            potential,
            (xv[i], yv[j], zv[k]),
            (xv[i+1], yv[j], zv[k]),
            (0.0, 0.0, zv[k+1] - zv[k]),
        ) for i = 1:nx, j = 1:(ny+1), k = 1:nz
    ]

    omega_z = [
        face_fraction_3d(
            potential,
            (xv[i], yv[j], zv[k]),
            (xv[i+1], yv[j], zv[k]),
            (0.0, yv[j+1] - yv[j], 0.0),
        ) for i = 1:nx, j = 1:ny, k = 1:(nz+1)
    ]

    bottom && (@. omega_y[:, 1, :] = 0)
    top && (@. omega_y[:, end, :] = 0)
    front && (@. omega_z[:, :, 1] = 0)
    back && (@. omega_z[:, :, end] = 0)

    return omega_x, omega_y, omega_z
end

# preconditioner of the pressure iterations: 2D formula of cut_cells_2d.jl with the z term;
# zero in the cells completely covered by the body. Computed on the host
@views function preconditioner_3d(omega_x, omega_y, omega_z, dx, dy, dz)
    nx, ny, nz = size(omega_y, 1), size(omega_x, 2), size(omega_x, 3)
    QP = zeros(nx, ny, nz)

    @. QP =
        (omega_x[1:(end-1), :, :] + omega_x[2:end, :, :]) / dx^2 +
        (omega_y[:, 1:(end-1), :] + omega_y[:, 2:end, :]) / dy^2 +
        (omega_z[:, :, 1:(end-1)] + omega_z[:, :, 2:end]) / dz^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)

    return QP
end

# face fractions from the user's potential, computed once on the host (omega_x, omega_y,
# omega_z), their copies on the device (omega_*_d) and the preconditioner on the device (QP)
function cut_cell_operators_3d(grid, potential)
    (; nx, ny, nz, dx, dy, dz, xv, yv, zv, bottom, top, front, back) = grid

    omega_x, omega_y, omega_z =
        get_omega_3d(nx, ny, nz, xv, yv, zv, potential, bottom, top, front, back)
    QP = Data.Array(preconditioner_3d(omega_x, omega_y, omega_z, dx, dy, dz))
    omega_x_d = Data.Array(omega_x)
    omega_y_d = Data.Array(omega_y)
    omega_z_d = Data.Array(omega_z)

    return (; omega_x, omega_y, omega_z, omega_x_d, omega_y_d, omega_z_d, QP)
end
