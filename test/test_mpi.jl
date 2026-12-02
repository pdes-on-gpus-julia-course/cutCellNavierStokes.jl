# Tests of the domain decomposition, on 4 MPI processes:
#
#     mpiexecjl -n 4 julia --project test/test_mpi.jl
#
# (run by runtests.jl when MPI.jl uses its own MPI library). Every case is solved by all
# processes with the layouts 2 × 2, 4 × 1 and 1 × 4; process 0 compares the gathered fields
# with the serial broadcasting reference. The global reductions of the dot products sum the
# local sums of the processes, in another order than the serial dot product: the fields
# differ at rounding level, allowed up to 1e-10 relative (the face fractions are exact).
using CutCellNavierStokes
using Test
using DelimitedFiles
import MPI

include("reference_case.jl")
include("broadcast_reference.jl")
using .BroadcastReference

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)
MPI.Comm_size(comm) == 4 || error("test_mpi.jl runs on 4 MPI processes")

me == 0 &&
    println("CutCellNavierStokes MPI tests, backend: ", CutCellNavierStokes.backend_info())

const quiet = (; do_vis = false, verbose = false)
const LAYOUTS = ((2, 2), (4, 1), (1, 4))
const TOL = 1e-10

# fields of the solver on all processes (layout dimx × dimy) against the broadcasting
# reference, on process 0; the scales are those of runtests.jl
function compare_with_reference(case, ref; dimx, dimy)
    r = navier_stokes_2d(; case..., quiet..., dimx, dimy)
    me == 0 || return @test r === nothing
    @test r.omega_x == ref.omega_x && r.omega_y == ref.omega_y
    @test r.xc == ref.xc && r.yc == ref.yc && r.xv == ref.xv && r.yv == ref.yv
    @test abs(r.t - ref.t) <= TOL * ref.t
    V_scale = max(maximum(abs, ref.Vx), maximum(abs, ref.Vy))
    h = min(step(ref.xv), step(ref.yv))
    scales = (; Vx = V_scale, Vy = V_scale, P = maximum(abs, ref.P), theta = V_scale / h)
    for name in (:Vx, :Vy, :P, :theta)
        field, field_ref = getfield(r, name), getfield(ref, name)
        @test field isa Array{Float64,2} && size(field) == size(field_ref)
        @test all(isfinite, field)
        @test maximum(abs, field .- field_ref) <= TOL * scales[name]
    end
    return
end

@testset "CutCellNavierStokes.jl on 4 MPI processes" begin
    cases = (
        # the regression case, cylinder crossing process boundaries in x (4 × 1) and y
        REF_CASE,
        # cylinder at the corner of the four blocks of the 2 × 2 layout
        (; potential = cylinder(0.3, 0.2, 1.5), nx = 48, ny = 24, nt = 15),
        # bodies touching the inlet and the bottom wall, the top wall, and the outlet
        (;
            potential = body_union(
                rectangle(-10.0, -3.0, 2.0, 4.0),
                cylinder(4.0, 5.0, 1.5),
                rectangle(10.0, 0.0, 1.0, 2.0),
            ),
            nx = 48,
            ny = 24,
            nt = 15,
        ),
        # fixed number of pressure iterations (eps_tol = 0), non-default physics
        (;
            lx = 8.0,
            ly = 3.0,
            eta = 5e-3,
            f = 0.5,
            Pout = 2.0,
            potential = ellipse(-1.0, 0.3, 1.0, 0.5),
            nx = 40,
            ny = 16,
            nt = 15,
            eps_tol = 0.0,
            niter = 55,
            nchck = 13,
            ndrel = 7,
        ),
        # one cell per process in y with the 1 × 4 layout: every Vy face is on a process
        # boundary or a wall
        (; nx = 8, ny = 4, nt = 10),
    )
    for case in cases
        ref = me == 0 ? navier_stokes_2d_broadcast(; case..., quiet...) : nothing
        for (dimx, dimy) in LAYOUTS
            @testset "$(case.nx) × $(case.ny), layout $dimx × $dimy" begin
                compare_with_reference(case, ref; dimx, dimy)
            end
        end
    end

    # Hiding the halo exchange of the pressure behind its update must not change a single
    # bit: every cell is updated once with the same arithmetic, only the order of the
    # launches differs. The cases above have blocks too small to hide the exchange; here the
    # blocks are wide enough in all layouts (160 × 40: 80 × 20, 40 × 40, 160 × 10). With
    # Threads, @hide_communication runs the block as written, so this checks the GPU path.
    @testset "hidden halo exchange, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
        case = (; potential = cylinder(0.3, 0.2, 1.5), nx = 160, ny = 40, nt = 5)
        grid = (; nprocs = 4, nx = case.nx ÷ dimx, ny = case.ny ÷ dimy)
        @test CutCellNavierStokes.hides_communication(grid)
        r_hide = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm = true)
        r_plain = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm = false)
        if me == 0
            for name in (:Vx, :Vy, :P, :theta)
                @test getfield(r_hide, name) == getfield(r_plain, name)
            end
            @test r_hide.t == r_plain.t
        end
    end

    # waiting or not for each kernel must give identical bits, with and without hiding
    @testset "asynchronous kernel launches, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
        case = (; potential = cylinder(0.3, 0.2, 1.5), nx = 160, ny = 40, nt = 5)
        for hide_comm in (true, false)
            r_async = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm)
            r_sync = navier_stokes_2d(;
                case...,
                quiet...,
                dimx,
                dimy,
                hide_comm,
                sync_kernels = true,
            )
            if me == 0
                for name in (:Vx, :Vy, :P, :theta)
                    @test getfield(r_async, name) == getfield(r_sync, name)
                end
                @test r_async.t == r_sync.t
            end
        end
    end

    @testset "regression: full fields" begin
        r = navier_stokes_2d(; REF_CASE...)
        if me == 0
            refdir = joinpath(@__DIR__, "reference")
            for (name, field) in (("Vx", r.Vx), ("Vy", r.Vy), ("P", r.P))
                ref = readdlm(joinpath(refdir, "$name.txt"), Float64)
                @test size(field) == size(ref)
                @test maximum(abs, field .- ref) / maximum(abs, ref) < 1e-10
            end
        end
    end

    @testset "probes and flow rate history, layout $dimx × $dimy" for (dimx, dimy) in
                                                                      LAYOUTS
        # one probe in each quarter of the channel, so that they lie on different processes
        probes = [(-5.0, -2.5), (5.0, -2.5), (-5.0, 2.5), (5.0, 2.5)]
        nx, ny, nt = 32, 16, 6
        r = navier_stokes_2d(; nx, ny, nt, probes, dimx, dimy, quiet...)
        if me == 0
            h = r.history
            @test size(h.Vx) == size(h.Vy) == (nt, 4)
            @test h.t[end] == r.t
            @test h.Q[end] ≈ step(r.yv) * sum(r.omega_x[1, :] .* r.Vx[1, :])
            for (k, (x, y)) in enumerate(probes)
                i, j = searchsortedlast(r.xv, x), searchsortedlast(r.yv, y)
                @test h.Vx[end, k] ≈ (r.Vx[i, j] + r.Vx[i+1, j]) / 2
                @test h.Vy[end, k] ≈ (r.Vy[i, j] + r.Vy[i, j+1]) / 2
            end
        end
    end

    @testset "default layout and grid that cannot be split" begin
        # MPI_Dims_create: 2 × 2
        r = navier_stokes_2d(; nx = 32, ny = 16, nt = 2, quiet...)
        me == 0 && @test size(r.P) == (32, 16)
        @test_throws ErrorException navier_stokes_2d(; nx = 31, ny = 16, nt = 1, quiet...)
        @test_throws ErrorException navier_stokes_2d(;
            nx = 32,
            ny = 18,
            nt = 1,
            dimx = 1,
            dimy = 4,
            quiet...,
        )
    end

    @testset "visualisation: one file, written by process 0" begin
        dir = MPI.bcast(me == 0 ? mktempdir() : nothing, comm; root = 0)
        outfile = joinpath(dir, "anim.mp4")
        navier_stokes_2d(;
            nx = 32,
            ny = 16,
            nt = 4,
            nvis = 2,
            do_vis = true,
            verbose = false,
            outfile,
        )
        MPI.Barrier(comm)
        me == 0 && @test readdir(dir) == ["anim.mp4"]
    end
end
