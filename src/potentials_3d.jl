# Potentials (level-set functions) describing rigid bodies immersed in the fluid of the 3D
# solver: functions `phi(x, y, z)` with the sign convention of potentials_2d.jl
#
# - `phi(x, y, z) > 0`: fluid,
# - `phi(x, y, z) <= 0`: solid (the body, including its boundary `phi = 0`).
#
# [`no_body`](@ref), [`body_union`](@ref), [`body_intersection`](@ref) and
# [`complement`](@ref) of potentials_2d.jl work for 3D potentials as well.

"""
    ball(xi, yi, zi, ri)

Spherical body with centre `(xi, yi, zi)` and radius `ri`.
"""
function ball(xi, yi, zi, ri)
    potential(x, y, z) = (x - xi)^2 + (y - yi)^2 + (z - zi)^2 - ri^2
    return potential
end

"""
    gear(xi, yi, zi, s; axis = :z)

Gear wheel with centre `(xi, yi, zi)`, filling the cube of half-width `s` around it, with
its rotation axis along `axis` (`:x`, `:y` or `:z`).

A port of the signed distance function of the gear by P_Malin
(<https://www.shadertoy.com/view/Msl3Rn>, CC BY-NC-SA 3.0): a thin disc of radius `0.84s`
with 16 teeth and four holes, on a finned hub that extends from the disc to the face of the
cube in the `-axis` direction. The potential is (up to the cut-off far from the gear) the
signed distance to the body.
"""
function gear(xi, yi, zi, s; axis = :z)
    axis in (:x, :y, :z) || throw(ArgumentError("axis must be :x, :y or :z, got $axis"))
    scale = 0.8                 # size of the gear in the unit cube of the shader
    nteeth = 16
    tooth_normal = (1.0, 0.55) ./ hypot(1.0, 0.55)

    # signed distance to the gear in the shader's frame: axis along y, hub towards -y
    function gear_distance(px, py, pz)
        outer_cylinder = hypot(px, pz) - 1.05
        outer_cylinder > 0.5 && return outer_cylinder

        # fold the angle about the axis into the sector of one tooth
        sector = nteeth / 2pi
        stepped = floor(atan(px, pz) * sector + 0.5) / sector
        sn, cs = sincos(-stepped)
        tx = abs(cs * px + sn * pz)
        tz = abs(-sn * px + cs * pz)

        gear_dist = tx * tooth_normal[1] + tz * tooth_normal[2] - 0.55
        slab_dist = abs(py + 0.1) - 0.15
        hole_dist = hypot(abs(px) - 0.35, abs(pz) - 0.35) - 0.2
        bar_dist = max(py - 0.1, tz - 0.15)

        d = max(gear_dist, slab_dist, outer_cylinder, -hole_dist)
        return min(d, bar_dist)
    end

    function potential(x, y, z)
        qx, qy, qz = (x - xi) / s, (y - yi) / s, (z - zi) / s

        # signed distance to the bounding cube [-1, 1]^3
        bx, by, bz = abs(qx) - 1, abs(qy) - 1, abs(qz) - 1
        box = min(max(bx, by, bz), 0.0) + hypot(max(bx, 0.0), max(by, 0.0), max(bz, 0.0))

        # rotate the gear axis (y in the shader's frame) onto `axis`, hub towards -axis
        px, py, pz = axis === :z ? (qx, qz, -qy) : axis === :x ? (qz, qx, qy) : (qx, qy, qz)

        return s *
               scale *
               max(box / scale, gear_distance(px / scale, py / scale, pz / scale))
    end

    return potential
end
