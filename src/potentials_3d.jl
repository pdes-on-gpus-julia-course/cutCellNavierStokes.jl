# Potentials (level-set functions) describing rigid bodies immersed in the fluid of the 3D
# solver: functions `phi(x, y, z)` with the sign convention of potentials.jl
#
# - `phi(x, y, z) > 0`: fluid,
# - `phi(x, y, z) <= 0`: solid (the body, including its boundary `phi = 0`).
#
# [`no_body`](@ref), [`body_union`](@ref), [`body_intersection`](@ref) and
# [`complement`](@ref) of potentials.jl work for 3D potentials as well.

"""
    ball(xi, yi, zi, ri)

Spherical body with centre `(xi, yi, zi)` and radius `ri`.
"""
function ball(xi, yi, zi, ri)
    potential(x, y, z) = (x - xi)^2 + (y - yi)^2 + (z - zi)^2 - ri^2
    return potential
end
