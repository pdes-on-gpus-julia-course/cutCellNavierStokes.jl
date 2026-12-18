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
(<https://www.shadertoy.com/view/Msl3Rn>, CC BY-NC-SA 3.0, with changes by NVIDIA under the
same license): a thin disc of radius `0.84s` with 16 teeth and four holes, on a finned hub
that extends from the disc to the face of the cube in the `-axis` direction. The potential
is (up to the cut-off far from the gear) the signed distance to the body. The port starts
from the version in the SDF explorer dataset; see [References](@ref references-shapes).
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

"""
    monster(xi, yi, zi, s)

Mike (from Monsters, Inc., Pixar) standing upright along `y` and facing upstream (`-x`), with
the centre of its bounding box at `(xi, yi, zi)` and half its height `s`; it is `1.42s` wide
(in `z`) and `1.13s` deep (in `x`).

A port of the signed distance function of the monster by Inigo Quilez
(<https://www.shadertoy.com/view/MsXGWr>, CC BY-NC-SA 3.0, with changes by NVIDIA under the
same license): a round body with a face, eyes, horns and a mouth full of teeth, on two legs
with feet, and two arms with four fingers each. The potential is (up to the cut-off far
from the monster) about the signed distance to the body. The port starts from the version
in the SDF explorer dataset; see [References](@ref references-shapes).
"""
function monster(xi, yi, zi, s)
    half_height = 1.55          # half the height of the monster in the shader's frame
    centre = 1.45               # height of its centre in the shader's frame
    k = half_height / s
    function potential(x, y, z)
        # shader's frame: up along y, the face towards +z, mirror symmetric in x
        px, py, pz = k * (z - zi), k * (y - yi) + centre, -k * (x - xi)
        far = hypot(px, py - centre, pz) - 2.2
        far > 0.5 && return far / k
        return monster_distance(px, py, pz) / k
    end
    return potential
end

smoothstep(e0, e1, x) =
    e0 == e1 ? float(x >= e1) :
    (t = clamp((x - e0) / (e1 - e0), 0.0, 1.0); t * t * (3 - 2t))

# smooth minimum of `a` and `b`, blending over the width `k`
function smooth_min(a, b, k)
    h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1 - h)
end

# distance from `p` to the segment from `a` to `b`, and the position `h` (from 0 at `a` to 1
# at `b`) of the closest point on it
function segment_distance(a, b, p)
    pa, ba = p .- a, b .- a
    h = clamp(sum(pa .* ba) / sum(ba .* ba), 0.0, 1.0)
    return hypot((pa .- ba .* h)...), h
end

# limbs of the monster, segments blended into its body: start, end, radius at the start,
# decrease of the radius towards the end, blending width
const MONSTER_LIMBS = (
    ((0.83, 0.15, 0.0), (1.02, -0.6, -0.1), 0.07, 0.0, 0.03),         # arms
    ((1.02, -0.6, -0.1), (0.95, -1.2, 0.1), 0.07, 0.02, 0.06),
    ((0.95, -1.2, 0.1), (0.97, -1.5, 0.0), 0.03, 0.0, 0.01),           # fingers
    ((0.97, -1.5, 0.0), (0.95, -1.7, 0.0) .- 0.01sin(3.0), 0.03, 0.01, 0.02),
    ((0.95, -1.2, 0.1), (1.05, -1.5, 0.1), 0.03, 0.0, 0.02),
    ((1.05, -1.5, 0.1), (1.0, -1.75, 0.1) .- 0.01sin(3.0), 0.03, 0.01, 0.02),
    ((0.95, -1.2, 0.1), (0.98, -1.5, 0.2), 0.03, 0.0, 0.03),
    ((0.98, -1.5, 0.2), (0.95, -1.7, 0.15) .- 0.01sin(3.0), 0.03, 0.01, 0.03),
    ((0.95, -1.2, 0.1), (0.85, -1.4, 0.2), 0.04, 0.01, 0.05),
    ((0.85, -1.4, 0.2), (0.85, -1.63, 0.15) .+ 0.01sin(3.0), 0.03, 0.01, 0.03),
    ((0.5, -0.5, 0.0), (0.6, -1.2, 0.1), 0.14, 0.08, 0.06),            # legs
    ((0.6, -1.2, 0.1), (0.5, -1.8, 0.0), 0.06, 0.0, 0.06),
    ((0.5, -1.8, 0.0), (0.6, -1.8, 0.4), 0.09, 0.02, 0.06),            # toes
    ((0.5, -1.8, 0.0), (0.77, -1.8, 0.35), 0.08, 0.02, 0.06),
    ((0.5, -1.8, 0.0), (0.9, -1.8, 0.2), 0.07, 0.02, 0.06),
)

# signed distance to the monster in the shader's frame (feet at y = 0, face towards +z);
# the shader's `if` cut-offs of the limbs are dropped, which keeps the function continuous
function monster_distance(x, y, z)
    y -= 1.8
    x = abs(x)
    p = (x, y, z)

    # body, deformed into a head with a brow and a face
    qx, qy, qz = x, y - 0.3 * (1 - hypot(x, z)) * smoothstep(0.0, 0.2, y), z
    qy *= 1.05
    qz *= 1 + 0.1 * smoothstep(0.0, 0.5, qz) * smoothstep(-0.5, 0.5, y)
    dd = hypot(x, 0.75 * (y - 0.65), z - 0.8)
    am = clamp(4 * abs(y - 0.45), 0.0, 1.0)
    fo = -0.03 * (1 - smoothstep(0.0, 0.04am, abs(dd - 0.42))) * am
    dd2 = hypot(x, 0.25 * (y - 0.65), z - 0.8)
    am2 = clamp(1.5 * (y - 0.45), 0.0, 1.0)
    fo2 = -0.085 * (1 - smoothstep(0.0, 0.08am2, abs(dd2 - 0.42))) * am2
    qy += -0.05 + 0.05 * qx
    d = hypot(qx, qy, qz) - 0.9 + fo + fo2

    for (a, b, r, dr, k) in MONSTER_LIMBS
        l, h = segment_distance(a, b, p)
        d = smooth_min(d, l - r + dr * h, k)
    end

    # horns: bent ellipsoids
    hx, hy, hz = x - 0.25, y - 0.7, z
    hx, hy = 0.6hx - 0.8hy, 0.8hx + 0.6hy
    hx += 0.8hy^2
    d = min(d, (hypot(hx / 0.13, hy / 0.5, hz / 0.16) - 1) * 0.13)

    # eyes
    d = min(d, hypot(x, 0.8 * (y - 0.25), z - 0.35) - 0.5)

    # mouth, carved out of the body, with lips
    mo = (hypot(x, 1.2 * (qy + 0.35), 0.25 * (qz - 1.0)) - 0.3) / 1.2
    mo = max(mo, -qy - 0.35 - 0.1 * sqrt(smoothstep(0.0, 0.2, abs(x - 0.3))))
    lip = smoothstep(0.0, 0.05, mo + 0.02) - smoothstep(0.05, 0.1, mo + 0.02)
    d -= 0.03 * lip * clamp(10 * (-qy - 0.4), 0.0, 1.0)
    d = max(d, -mo)
    d += 0.01 * (smoothstep(0.0, 0.05, mo + 0.062) - smoothstep(0.05, 0.1, mo + 0.062))

    # teeth, repeated along x
    if x < 0.3
        d = min(d, hypot(mod(x, 0.16) - 0.08, 2 * (y + 0.37), z - 0.65) - 0.08)
    end
    return 0.8d
end

"""
    tie_fighter(xi, yi, zi, s)

TIE fighter flying upstream (cockpit towards `-x`), its two hexagonal wings upright along `y`
and parallel to the flow, with the centre of its cockpit ball at `(xi, yi, zi)` and half its
height `s`.

A port of the signed distance function of the TIE fighter by Nimitz
(<https://www.shadertoy.com/view/ltfGDs>, CC BY-NC-SA 3.0, with changes by NVIDIA under the same
license): a cockpit ball with windows and an engine, two pylons and two wings with spokes. The
potential is (up to the cut-off far from the craft) about the signed distance to the body.
The port starts from the version in the SDF explorer dataset; see
[References](@ref references-shapes).
"""
function tie_fighter(xi, yi, zi, s)
    k = TIE_HALF_HEIGHT / s
    function potential(x, y, z)
        # shader's frame: wings normal to x, upright along y, cockpit towards +z
        px, py, pz = k * (z - zi), k * (y - yi), -k * (x - xi)
        far = hypot(px, py, pz) - 3.5
        far > 0.5 && return far / k
        return tie_distance(px, py, pz) / k
    end
    return potential
end

const TIE_HALF_HEIGHT = 2.7     # half the height of the craft (its wings) in the shader's frame

# primitives and foldings of the shader
tri(x) = abs(x - floor(x) - 0.5)

function sdbox(px, py, pz, bx, by, bz)
    dx, dy, dz = abs(px) - bx, abs(py) - by, abs(pz) - bz
    return min(max(dx, dy, dz), 0.0) + hypot(max(dx, 0.0), max(dy, 0.0), max(dz, 0.0))
end

# cylinder along y with radius `r` and half-length `h`
function sdcyl(px, py, pz, r, h)
    dx, dy = hypot(px, pz) - r, abs(py) - h
    return min(max(dx, dy), 0.0) + hypot(max(dx, 0.0), max(dy, 0.0))
end

# torus about y
sdtorus(px, py, pz, R, r) = hypot(hypot(px, pz) - R, py) - r

# hexagonal prism along z
function sdhexprism(px, py, pz, hx, hz)
    qx, qy, qz = abs(px), abs(py), abs(pz)
    return max(qz - hz, max(qy * 0.866025 + qx * 0.5, qx) - hx)
end

function smoothfloor(x, k)
    xk = x + 0.5k
    return floor(xk - 1) + smoothstep(0.0, k, xk - floor(xk))
end

# mirror `(a, b)` into a sector of the plane, folding with the planes of normals `n1`, `n2`
function fold2(a, b, n1, n2)
    a, b = abs(a), abs(b)
    t = 2 * min(0.0, a * n1[1] + b * n1[2])
    a, b = a - n1[1] * t, b - n1[2] * t
    t = 2 * min(0.0, a * n2[1] + b * n2[2])
    return a - n2[1] * t, b - n2[2] * t
end
fold_hex(a, b) = fold2(a, b, (-0.5, 0.8657), (-0.8657, 0.5))
fold_oct(a, b) = fold2(a, b, (-0.7071, 0.7071), (-0.9237, 0.3827))

# signed distance to the TIE fighter in the shader's frame (cockpit ball of radius 0.7 at the
# origin, cockpit window towards +z, wings at x = ±1.71)
function tie_distance(bx, by, bz)
    mn = hypot(bx, by, bz) - 0.7                                # cockpit ball

    # cockpit window: spokes and centre carved out of the ball
    px, py, pz = bx, by, bz - 0.8
    qx, qy = fold_oct(0.9239px + 0.3827py, -0.3827px + 0.9239py)    # rotated by pi/8
    qz = pz
    pz += hypot(px, py) * 0.46
    px, py = fold_oct(px, py)
    mn = max(mn, -sdbox(px - 0.32, py - 0.2, pz, 0.3, 0.3, 0.04))
    mn = max(mn, -sdbox(qx, qy, qz, 0.45, 0.15, 0.17))
    mn = min(mn, sdtorus(by, bz - 0.545, bx, 0.4, 0.035))     # window lip
    mn = max(mn, -sdtorus(bx, by - 0.585, bz, 0.41, 0.03))    # hatch

    # engine, in polar coordinates about z
    mn = max(mn, -(bz + 0.6))
    lx, ly, lz = hypot(bx, by) - 0.33, bz + 0.55, atan(by, bx)
    mn = min(mn, sdbox(lx, ly, lz, 0.29 + 0.35bz, 0.25, 4.0))
    lz = lz * 1.7 - floor(lz * 1.7) - 0.5
    mn = min(mn, sdbox(lx + 0.03, ly + 0.09, lz, 0.05, 0.1, 0.2))

    # both sides of the craft
    px, py, pz = abs(bx) - 1.1, by, bz
    mn = min(mn, sdcyl(px + 0.87, pz - 0.43, py + 0.48, 0.038, 0.1))  # gun ports

    wd = 0.61                   # distance of the wings from the pylons
    wg = 1.25                   # size of the wings
    radius = 0.22 + smoothfloor((abs(px + 0.12) - 0.15) * 4, 0.1) * 0.04
    mn = min(mn, sdcyl(py, px, pz, radius, 0.6))              # pylon

    ppx, ppy, ppz = px, 0.95py, pz
    rx, ry, rz = px, abs(py) - 0.5, pz
    py *= 0.65
    pz = abs(pz) - 0.16
    qx, qy, qz = px, py, pz
    mn = min(
        mn,
        sdbox(
            rx + 0.3,
            ry + 0.37,
            rz,
            0.35,
            0.12 - smoothfloor(2rx - 0.4, 0.1) * 0.1 * (-1.7rx),
            0.015 - 0.15rx,
        ),
    )                                                           # side structure
    mn = min(mn, sdbox(rx, ry + 0.5, rz, 0.6, 0.038, 0.18 + 0.5rx))

    # wings: hexagons in the (z, y) plane
    pz, py = fold_hex(pz, py) .- 0.5
    ppz, ppy = fold_hex(ppz, ppy) .- 0.5
    mn = min(mn, sdbox(px - wd, py - wg, pz, 0.05, 0.01, 0.6))          # outer edge
    qy, qz = fold_hex(qy, qz) .- 0.5
    mn = min(
        mn,
        sdbox(
            qx - wd,
            qy + 0.495 + abs(qx - wd) * 0.07,
            qz,
            0.16 - 0.07qz,
            0.015 - 0.005qz,
            wg + 0.27,
        ),
    )                                                                   # spokes
    mn = min(mn, sdbox(qx - wd, qy + 0.5, qz, 0.12 - 0.05qz, 0.04, wg + 0.26))
    mn = min(mn, sdbox(ppx - wd, ppy + 0.35, ppz, 0.12, 0.35, 0.5))    # wing centres
    width = 0.15 + tri(ppy * ppz * 30 * tri(2.5ppy)) * 0.06
    mn = min(mn, sdbox(ppx - wd, ppy + 0.35, ppz, width, 0.25, 0.485))
    mn = min(mn, sdbox(px - wd, py, pz, 0.04, wg, 1.0))                # wing plates

    # engine port
    return min(mn, sdhexprism(bx, by, bz + 0.6, 0.15, 0.02))
end
