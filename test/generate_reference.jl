# Regenerates the reference fields for the "regression: full fields" testset.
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
