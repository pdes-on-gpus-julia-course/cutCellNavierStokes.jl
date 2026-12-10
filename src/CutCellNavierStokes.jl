module CutCellNavierStokes

using Printf
using LinearAlgebra
using CairoMakie

include("backend.jl")
include("parallel.jl")
include("timing.jl")
include("potentials_2d.jl")
include("potentials_3d.jl")
include("cut_cells_2d.jl")
include("cut_cells_3d.jl")
include("kernels_2d.jl")
include("kernels_3d.jl")
include("fields_2d.jl")
include("fields_3d.jl")
include("halo_2d.jl")
include("halo_3d.jl")
include("hide_comm.jl")
include("steps_2d.jl")
include("steps_3d.jl")
include("history_2d.jl")
include("visualisation_2d.jl")
include("visualisation_3d.jl")
include("navier_stokes_2d.jl")
include("navier_stokes_3d.jl")

export navier_stokes_2d, navier_stokes_3d, backend_info
export cylinder,
    ellipse, rectangle, triangle, no_body, body_union, body_intersection, complement
export ball, gear, monster, tie_fighter

end
