module CutCellNavierStokes

using Printf
using LinearAlgebra
using CairoMakie

include("backend.jl")
include("parallel.jl")
include("potentials.jl")
include("cut_cells.jl")
include("kernels_2d.jl")
include("fields_2d.jl")
include("steps_2d.jl")
include("history.jl")
include("visualisation.jl")
include("navier_stokes_2d.jl")

export navier_stokes_2d, backend_info
export cylinder,
    ellipse, rectangle, triangle, no_body, body_union, body_intersection, complement

end
