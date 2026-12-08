# Tests of the domain decomposition, on 4 MPI processes:
#
#     mpiexecjl -n 4 julia --project test/test_mpi.jl
#
# (run by runtests.jl when MPI.jl uses its own MPI library). Every case is solved by all
# processes with the layouts 2 × 2, 4 × 1 and 1 × 4; process 0 compares the gathered fields
# with the serial broadcasting reference. In 3D the cases are compared with the stored fields
# of the serial run (test/reference/3d), each on the layouts listed in LAYOUTS_3D. The global
# reductions of the dot products sum the local sums of the processes, in another order than the serial dot product: the fields
# differ at rounding level, allowed up to 1e-10 relative (the face fractions are exact).
using CutCellNavierStokes
using Test
using DelimitedFiles
import MPI

include("reference_case.jl")
include("broadcast_reference_2d.jl")
using .BroadcastReference2D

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

# the same for the 3D solver, layout dimx × dimy × dimz, against the stored fields `ref` of
# the serial run (read_reference_3d)
# Every 3D solve costs a few seconds of fixed overhead, so not every case runs on every
# layout. Together the layouts split each direction in two and in four (so that blocks
# have neighbours on both sides), each pair of directions, and each case touches at least
# one boundary in every direction it is split in:
# - ball: the three splits over two directions, the ball sits at the corner of the blocks;
# - walls: 4 × 1 × 1 for the bodies at the inlet and the outlet across the blocks in x,
#   1 × 2 × 2 for those at the walls across the blocks in y and z;
# - thin: 1 × 4 × 1 and 1 × 1 × 4, one cell per process in y or z.
const LAYOUTS_3D = (;
    ball = ((2, 2, 1), (2, 1, 2), (1, 2, 2)),
    walls = ((4, 1, 1), (1, 2, 2)),
    thin = ((1, 4, 1), (1, 1, 4)),
)

function compare_with_reference_3d(case, ref; dimx, dimy, dimz)
    r = navier_stokes_3d(; case..., quiet..., dimx, dimy, dimz)
    me == 0 || return @test r === nothing
    @test abs(r.t - ref.t) <= TOL * ref.t
    V_scale = max(maximum(abs, ref.Vx), maximum(abs, ref.Vy), maximum(abs, ref.Vz))
    h = min(step(r.xv), step(r.yv), step(r.zv))
    scales = (;
        Vx = V_scale,
        Vy = V_scale,
        Vz = V_scale,
        P = maximum(abs, ref.P),
        theta = V_scale / h,
    )
    for name in (:Vx, :Vy, :Vz, :P, :theta)
        field, field_ref = getfield(r, name), getfield(ref, name)
        @test field isa Array{Float64,3} && size(field) == size(field_ref)
        @test all(isfinite, field)
        @test maximum(abs, field .- field_ref) <= TOL * scales[name]
    end
    return
end

@testset "CutCellNavierStokes.jl on 4 MPI processes" begin
    cases = (
        # the regression case, cylinder crossing process boundaries in x (4 × 1) and y
        REF_CASE_2D,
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
        @test CutCellNavierStokes.hides_communication_2d(grid)
        r_hide = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm = true)
        r_plain = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm = false)

        # hidden with a full GPU wait instead of events (@hide_communication)
        r_wait = navier_stokes_2d(;
            case...,
            quiet...,
            dimx,
            dimy,
            hide_comm = true,
            event_wait = false,
        )

        if me == 0
            for name in (:Vx, :Vy, :P, :theta)
                @test getfield(r_hide, name) == getfield(r_plain, name)
                @test getfield(r_wait, name) == getfield(r_plain, name)
            end
            @test r_hide.t == r_plain.t
            @test r_wait.t == r_plain.t
        end
    end

    # the direct halo exchange of P must give the bits of update_halo!, hidden and exposed
    @testset "direct halo exchange, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
        case = (; potential = cylinder(0.3, 0.2, 1.5), nx = 160, ny = 40, nt = 5)
        for hide_comm in (true, false)
            r_direct = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm)
            r_igg = navier_stokes_2d(;
                case...,
                quiet...,
                dimx,
                dimy,
                hide_comm,
                direct_halo = false,
            )
            if me == 0
                for name in (:Vx, :Vy, :P, :theta)
                    @test getfield(r_direct, name) == getfield(r_igg, name)
                end
                @test r_direct.t == r_igg.t
            end
        end
    end

    # waiting or not for each kernel must give identical bits, with and without hiding
    @testset "async kernel launches, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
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

    # fusing the flux and residual kernels must give identical bits, with and without hiding
    @testset "fused pressure kernels, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
        case = (; potential = cylinder(0.3, 0.2, 1.5), nx = 160, ny = 40, nt = 5)
        for hide_comm in (true, false)
            r_fused = navier_stokes_2d(; case..., quiet..., dimx, dimy, hide_comm)
            r_plain = navier_stokes_2d(;
                case...,
                quiet...,
                dimx,
                dimy,
                hide_comm,
                fuse_kernels = false,
            )
            if me == 0
                for name in (:Vx, :Vy, :P, :theta)
                    @test getfield(r_fused, name) == getfield(r_plain, name)
                end
                @test r_fused.t == r_plain.t
            end
        end
        # the unfused legacy path of the earlier stages of the performance page
        r_fused = navier_stokes_2d(; case..., quiet..., dimx, dimy)
        r_legacy = navier_stokes_2d(;
            case...,
            quiet...,
            dimx,
            dimy,
            fuse_kernels = false,
            direct_halo = false,
            event_wait = false,
        )
        if me == 0
            for name in (:Vx, :Vy, :P, :theta)
                @test getfield(r_fused, name) == getfield(r_legacy, name)
            end
        end
    end

    # the fused pressure iteration against the separate kernels, on every exchange path
    @testset "fused pressure update, layout $dimx × $dimy" for (dimx, dimy) in LAYOUTS
        case = (; potential = cylinder(0.3, 0.2, 1.5), nx = 160, ny = 40, nt = 5)
        paths = (
            (; hide_comm = true),
            (; hide_comm = false),
            (; hide_comm = true, event_wait = false),
            (; hide_comm = true, direct_halo = false),
            (; hide_comm = false, direct_halo = false),
        )
        for path in paths
            r_fused = navier_stokes_2d(; case..., quiet..., dimx, dimy, path...)
            r_plain = navier_stokes_2d(;
                case...,
                quiet...,
                dimx,
                dimy,
                path...,
                fuse_update = false,
            )
            if me == 0
                for name in (:Vx, :Vy, :P, :theta)
                    @test getfield(r_fused, name) == getfield(r_plain, name)
                end
                @test r_fused.t == r_plain.t
            end
        end
    end

    @testset "regression: full fields" begin
        r = navier_stokes_2d(; REF_CASE_2D...)
        if me == 0
            refdir = REF_DIR_2D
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

    @testset "3D" begin
        for (name, case) in pairs(REF_CASES_3D)
            ref = me == 0 ? read_reference_3d(name) : nothing
            for (dimx, dimy, dimz) in LAYOUTS_3D[name]
                @testset "$name $(case.nx) × $(case.ny) × $(case.nz), layout $dimx × $dimy × $dimz" begin
                    compare_with_reference_3d(case, ref; dimx, dimy, dimz)
                end
            end
        end

        @testset "default layout and grid that cannot be split" begin
            # MPI_Dims_create: 2 × 2 × 1
            r = navier_stokes_3d(; nx = 8, ny = 4, nz = 4, nt = 2, quiet...)
            me == 0 && @test size(r.P) == (8, 4, 4)
            @test_throws ErrorException navier_stokes_3d(;
                nx = 8,
                ny = 4,
                nz = 6,
                nt = 1,
                dimx = 1,
                dimy = 1,
                dimz = 4,
                quiet...,
            )
        end

        @testset "VTK output: a block per process" begin
            dir = MPI.bcast(me == 0 ? mktempdir() : nothing, comm; root = 0)
            outdir = joinpath(dir, "out")
            nx, ny, nz = 8, 4, 4
            r = navier_stokes_3d(;
                nx,
                ny,
                nz,
                nt = 3,
                nvis = 2,
                dimx = 2,
                dimy = 2,
                dimz = 1,
                do_vis = true,
                verbose = false,
                outdir,
            )
            MPI.Barrier(comm)
            if me == 0
                frames = ["navier_stokes_3d_000$i" for i = 1:2]
                @test sort(readdir(outdir)) ==
                      sort(["navier_stokes_3d.pvd"; frames .* ".pvtr"; frames])
                for frame in frames
                    blocks = readdir(joinpath(outdir, frame))
                    @test length(blocks) == 4 && all(endswith(".vtr"), blocks)
                    pvtr = read(joinpath(outdir, frame * ".pvtr"), String)
                    @test count("<Piece", pvtr) == 4
                    # the blocks share the vertex planes between them
                    for ext in ("0 4 0 2 0 4", "4 8 0 2 0 4", "0 4 2 4 0 4", "4 8 2 4 0 4")
                        @test occursin("Extent=\"$ext\"", pvtr)
                    end
                end
                pvd = read(joinpath(outdir, "navier_stokes_3d.pvd"), String)
                @test count("<DataSet", pvd) == 2
                times =
                    [parse(Float64, m[1]) for m in eachmatch(r"timestep=\"([^\"]+)\"", pvd)]
                @test times[end] ≈ r.t
            end
        end
    end
end
