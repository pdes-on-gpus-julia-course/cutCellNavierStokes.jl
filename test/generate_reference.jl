# Regenerates the reference fields for the "regression: full fields" testsets (2D and 3D).
#
# Run only after an intentional change to the numerics, and review the resulting diff:
#
#     julia --project=. test/generate_reference.jl
using CutCellNavierStokes
using DelimitedFiles

include("reference_case.jl")

(; Vx, Vy, P) = navier_stokes_2d(; REF_CASE...)
refdir = joinpath(@__DIR__, "reference")
mkpath(refdir)
for (name, field) in (("Vx", Vx), ("Vy", Vy), ("P", P))
    writedlm(joinpath(refdir, "$name.txt"), field)
end
println("reference fields written to ", refdir)

# 3D: serial runs
for (name, case) in pairs(REF_CASES_3D)
    r = navier_stokes_3d(; case..., do_vis = false, verbose = false)
    println("3D reference fields written to ", write_reference_3d(name, r))
end
