using CutCellNavierStokes
using Test
using DelimitedFiles

include("reference_case.jl")
println("CutCellNavierStokes tests, backend: ", CutCellNavierStokes.backend_info())

# small cases without visualisation
quiet = (; do_vis = false, verbose = false)

@testset "CutCellNavierStokes.jl" begin
    include("test_2d.jl")
    include("test_3d.jl")

    # waiting or not for each kernel must give identical bits (checks the GPU path)
    @testset "asynchronous kernel launches" begin
        case = (; REF_CASE..., do_vis = false, verbose = false, probes = [(-2.0, 0.05)])
        r_async = navier_stokes_2d(; case..., sync_kernels = false)
        r_sync = navier_stokes_2d(; case..., sync_kernels = true)
        for name in (:Vx, :Vy, :P, :theta)
            @test getfield(r_async, name) == getfield(r_sync, name)
        end
        @test r_async.t == r_sync.t
        @test r_async.history == r_sync.history
        @test !CutCellNavierStokes.SYNC_KERNELS[]
    end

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
