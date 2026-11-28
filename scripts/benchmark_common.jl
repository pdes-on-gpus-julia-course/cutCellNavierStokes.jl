# Definitions shared by the benchmarks scripts/benchmark.jl (one device) and
# scripts/benchmark_weak_scaling.jl (MPI processes, one device each).

# Effective memory access of one pressure iteration in GB. FIXED DEFINITION, keep it
# identical in all later versions so that T_eff stays comparable: P and DP are read and
# written (2 * 2), the right-hand side and the two face-fraction arrays omega_x, omega_y
# are read (3), each nx * ny Float64 values. This is the minimum a pressure iteration has
# to access, not what this implementation accesses (it also writes qx, qy, RP, ZP and
# reads Vx, Vy, QP), so T_eff is a normalised speed, not the memory traffic of the CPU.
a_eff(nx, ny) = (2 * 2 + 3) * nx * ny * sizeof(Float64) / 1e9

const NREP = 3          # repetitions per measurement, the minimum is kept
const NT_P = 4          # time steps of the runs with pressure iterations
const N1 = 10           # pressure iterations of the shorter run (multiple of ndrel = 10)
const NT1 = 2           # time steps of the shorter run without pressure iterations

function parse_size(arg)
    parts = tryparse.(Int, split(lowercase(arg), 'x'))
    length(parts) in (1, 2) && !any(isnothing, parts) ||
        error("cannot read the grid size \"$arg\", expected nx or nxXny, e.g. 512x256")
    nx = parts[1]
    ny = length(parts) == 1 ? div(nx, 2) : parts[2]
    nx >= 2 && ny >= 1 || error("grid size \"$arg\": need nx >= 2 and ny >= 1")
    return nx, ny
end
