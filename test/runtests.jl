using CutCellNavierStokes
using Test
using DelimitedFiles

include("reference_case.jl")
include("helpers.jl")
println("CutCellNavierStokes tests, backend: ", CutCellNavierStokes.backend_info())

# small cases without visualisation
quiet = (; do_vis = false, verbose = false)

@testset "CutCellNavierStokes.jl" begin
    include("test_2d.jl")
    include("test_3d.jl")

    # domain decomposition on 4 MPI processes (test_mpi.jl), only with the MPI library of
    # MPI.jl (MPICH_jll): with a system MPI (e.g. Cray MPICH on daint) mpiexec is the job
    # launcher of the cluster, and the decomposition is tested on the local machine
    @testset "MPI (4 processes)" begin
        MPI = CutCellNavierStokes.MPI
        if endswith(MPI.MPIPreferences.binary, "_jll")
            cmd = `$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(Base.active_project()) $(joinpath(@__DIR__, "test_mpi.jl"))`
            @test success(pipeline(cmd; stdout, stderr))
        else
            @info "MPI tests skipped: MPI.jl uses the system MPI library ($(MPI.MPIPreferences.binary)), run test/test_mpi.jl with its launcher"
        end
    end
end
