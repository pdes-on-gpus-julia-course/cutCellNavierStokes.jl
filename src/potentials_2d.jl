# Potentials (level-set functions) describing rigid bodies immersed in the fluid.
#
# A potential is any function `phi(x, y)` with the sign convention
#
# - `phi(x, y) > 0`: fluid,
# - `phi(x, y) <= 0`: solid (the body, including its boundary `phi = 0`).
#
# Only the sign of `phi` is used to compute the cut-cell face fractions, so `phi` does not
# have to be a distance function. Bodies are combined with [`body_union`](@ref),
# [`body_intersection`](@ref) and [`complement`](@ref); these and [`no_body`](@ref) take any
# number of coordinates, so that they serve the 3D potentials `phi(x, y, z)` of
# potentials_3d.jl as well.

"""
    cylinder(xi, yi, ri)

Circular body with centre `(xi, yi)` and radius `ri`.
"""
function cylinder(xi, yi, ri)
    potential(x, y) = (x - xi)^2 + (y - yi)^2 - ri^2
    return potential
end

"""
    ellipse(xi, yi, a, b)

Axis-aligned elliptical body with centre `(xi, yi)` and semi-axes `a` (in x) and `b` (in y).
"""
function ellipse(xi, yi, a, b)
    potential(x, y) = ((x - xi) / a)^2 + ((y - yi) / b)^2 - 1
    return potential
end

"""
    rectangle(xi, yi, wx, wy)

Axis-aligned rectangular body with centre `(xi, yi)`, width `wx` and height `wy`.
The potential is the signed distance to the rectangle.
"""
function rectangle(xi, yi, wx, wy)
    function potential(x, y)
        dx = abs(x - xi) - wx / 2
        dy = abs(y - yi) - wy / 2
        return hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0)
    end

    return potential
end

"""
    triangle(x1, y1, x2, y2, x3, y3)

Triangular body with vertices `(x1, y1)`, `(x2, y2)`, `(x3, y3)`, in either orientation.
The potential is the largest signed distance to the lines through the edges, positive outside.
"""
function triangle(x1, y1, x2, y2, x3, y3)
    # counter-clockwise vertex order, so the outward normal of edge (a, b) is (by - ay, ax - bx)
    if (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1) < 0
        x2, y2, x3, y3 = x3, y3, x2, y2
    end

    edges = ((x1, y1, x2, y2), (x2, y2, x3, y3), (x3, y3, x1, y1))
    edge_distance((ax, ay, bx, by), x, y) =
        ((by - ay) * (x - ax) + (ax - bx) * (y - ay)) / hypot(bx - ax, by - ay)
    potential(x, y) = maximum(e -> edge_distance(e, x, y), edges)

    return potential
end

"""
    no_body()

Empty domain: fluid everywhere.
"""
no_body() = (xs...) -> 1.0

"""
    body_union(potentials...)

Body made of all the given bodies (solid where any of them is solid).
"""
body_union(potentials...) = (xs...) -> minimum(p -> p(xs...), potentials)

"""
    body_intersection(potentials...)

Body made of the overlap of the given bodies (solid where all of them are solid).
"""
body_intersection(potentials...) = (xs...) -> maximum(p -> p(xs...), potentials)

"""
    complement(potential)

Swaps fluid and solid.
"""
complement(potential) = (xs...) -> -potential(xs...)
