# Tests of the 3D solver, included by runtests.jl (which defines `quiet`).

# fully developed flow in the rectangular duct |y| < ly/2, |z| < lz/2 driven by the pressure
# gradient f (series solution, e.g. White, Viscous Fluid Flow, eq. 3-48)
function duct_flow(y, z; ly, lz, eta, f, nterms = 51)
    a, b = ly / 2, lz / 2
    s = 0.0
    for n = 1:2:(2nterms-1)
        s +=
            (-1)^((n - 1) ÷ 2) / n^3 *
            (1 - cosh(n * pi * z / (2a)) / cosh(n * pi * b / (2a))) *
            cos(n * pi * y / (2a))
    end
    return 16 * a^2 * f / (eta * pi^3) * s
end

@testset "3D" begin
    @testset "interface" begin
        nx, ny, nz = 16, 8, 6
        # nothing is written without output, even with an output directory given
        dir = mktempdir()
        r = navier_stokes_3d(; nx, ny, nz, nt = 2, outdir = joinpath(dir, "out"), quiet...)
        @test isempty(readdir(dir))
        @test size(r.Vx) == size(r.omega_x) == (nx + 1, ny, nz)
        @test size(r.Vy) == size(r.omega_y) == (nx, ny + 1, nz)
        @test size(r.Vz) == size(r.omega_z) == (nx, ny, nz + 1)
        @test size(r.P) == size(r.theta) == (nx, ny, nz)
        @test length(r.xc) == nx && length(r.yc) == ny && length(r.zc) == nz
        @test length(r.xv) == nx + 1 && length(r.yv) == ny + 1 && length(r.zv) == nz + 1
        @test r.xv[1] ≈ -10 && r.yv[end] ≈ 5 && r.zv[1] ≈ -5
        @test all(x -> x isa Array{Float64,3}, (r.Vx, r.Vy, r.Vz, r.P, r.theta))
        @test r.t > 0
    end

    @testset "potentials" begin
        @test ball(1.0, 0.0, 0.0, 0.5)(1.2, 0.0, 0.0) < 0 &&
              ball(1.0, 0.0, 0.0, 0.5)(0.0, 0.0, 0.0) > 0
        for axis in (:x, :y, :z)
            g = gear(1.0, 2.0, 3.0, 2.0; axis)
            e = ntuple(d -> d == findfirst(==(axis), (:x, :y, :z)) ? 1.0 : 0.0, 3)
            @test g(1.0, 2.0, 3.0) < 0                         # hub
            @test g((1.0, 2.0, 3.0) .- 1.5 .* e...) < 0        # hub, towards -axis
            @test g((1.0, 2.0, 3.0) .+ 1.5 .* e...) > 0        # beyond the disc
            @test g(10.0, 2.0, 3.0) > 0 && g(1.0, -9.0, 3.0) > 0
        end
        @test_throws ArgumentError gear(0.0, 0.0, 0.0, 1.0; axis = :w)
        # the monster: upright along y, mirror symmetric in z, filling its bounding box
        m = monster(1.0, 2.0, 3.0, 2.0)
        @test m(1.0, 2.5, 3.0) < 0                              # body
        @test m(0.4, 2.1, 3.3) > 0                              # open mouth, upstream
        @test m(1.0, 0.4, 3.0) > 0                              # between the legs
        @test m(-5.0, 2.0, 3.0) > 0 && m(1.0, 30.0, 3.0) > 0
        for p in ((0.7, 2.4, 3.31), (1.2, 0.3, 2.1), (0.2, 3.8, 3.9))
            x, y, z = p
            @test m(x, y, z) ≈ m(x, y, 6.0 - z)
        end
        # height 2s (in y), width 1.42s (in z)
        r = range(-2.5, 2.5, 101)
        solid = [(x, y, z) for x in r, y in r, z in r if m(1.0 + x, 2.0 + y, 3.0 + z) <= 0]
        @test all(isapprox.(extrema(p -> p[2], solid), (-2.0, 2.0); atol = 0.05))
        @test all(isapprox.(extrema(last.(solid)), (-1.42, 1.42); atol = 0.05))
        # the TIE fighter: wings upright along y, mirror symmetric in z, filling its bounding box
        t = tie_fighter(1.0, 2.0, 3.0, 2.0)
        f = 2.0 / 2.7                                           # shader units to world units
        @test t(1.0, 2.0, 3.0) < 0                              # cockpit ball
        @test t(1.0, 3.5, 3.0 + 1.71f) < 0                      # wing plate
        @test t(1.0 - 0.75f, 2.0, 3.0) > 0                      # open window, upstream
        @test t(1.0, 2.0 + 1.0f, 3.0 + 1.3f) > 0                # between ball and wing
        @test t(-9.0, 2.0, 3.0) > 0 && t(1.0, 30.0, 3.0) > 0
        for p in ((0.7, 2.4, 3.31), (1.2, 0.3, 2.1), (0.2, 3.8, 3.9))
            x, y, z = p
            @test t(x, y, z) ≈ t(x, y, 6.0 - z)
        end
        # height 2s (in y), width 1.41s (in z), depth 1.61s (in x)
        solid = [(x, y, z) for x in r, y in r, z in r if t(1.0 + x, 2.0 + y, 3.0 + z) <= 0]
        @test all(isapprox.(extrema(first.(solid)), (-1.61, 1.61); atol = 0.05))
        @test all(isapprox.(extrema(p -> p[2], solid), (-2.0, 2.0); atol = 0.05))
        @test all(isapprox.(extrema(last.(solid)), (-1.41, 1.41); atol = 0.05))
        # the combinators of potentials_2d.jl take any number of coordinates
        u = body_union(ball(-1.0, 0.0, 0.0, 0.5), ball(1.0, 0.0, 0.0, 0.5))
        @test u(-1.0, 0.0, 0.0) < 0 && u(1.0, 0.1, -0.1) < 0 && u(0.0, 0.0, 0.0) > 0
        n = body_intersection(ball(-0.5, 0.0, 0.0, 1.0), ball(0.5, 0.0, 0.0, 1.0))
        @test n(0.0, 0.0, 0.3) < 0 && n(-1.2, 0.0, 0.0) > 0
        @test complement(ball(0.0, 0.0, 0.0, 1.0))(0.0, 0.0, 2.0) < 0
        @test no_body()(0.3, -0.7, 0.2) > 0
        # the gear: rotating the gear onto another axis rotates its potential
        gx, gy, gz = (gear(0.0, 0.0, 0.0, 1.0; axis) for axis in (:x, :y, :z))
        for p in ((0.31, -0.42, 0.57), (0.7, 0.1, -0.25), (-0.05, 0.6, 0.66))
            x, y, z = p
            @test gy(x, y, z) ≈ gz(x, -z, y)
            @test gy(x, y, z) ≈ gx(y, z, x)
        end
    end

    @testset "cut-cell face fractions" begin
        lx, ly, lz, nx, ny, nz = 8.0, 4.0, 4.0, 32, 16, 16
        xv, yv, zv = LinRange(-lx/2, lx/2, nx+1),
        LinRange(-ly/2, ly/2, ny+1),
        LinRange(-lz/2, lz/2, nz+1)
        dx, dy, dz = lx / nx, ly / ny, lz / nz
        get_omega_3d = CutCellNavierStokes.get_omega_3d

        # a body that does not depend on z: the x- and y-faces of every layer are the
        # faces of the 2D grid, the z-faces are all equal
        cyl = cylinder(-1.1, 0.13, 0.9)
        ox, oy, oz = get_omega_3d(nx, ny, nz, xv, yv, zv, (x, y, z) -> cyl(x, y))
        ox2, oy2 = CutCellNavierStokes.get_omega_2d(nx, ny, xv, yv, cyl)
        @test all(k -> isapprox(ox[:, :, k], ox2; atol = 1e-14), 1:nz)
        @test all(k -> isapprox(oy[:, :, k], oy2; atol = 1e-14), 1:nz)
        @test all(iszero, oz[:, :, 1]) && all(iszero, oz[:, :, end])
        @test all(k -> oz[:, :, k] == oz[:, :, 2], 2:nz)
        @test all(0 .<= oz .<= 1)
        # closed area of a z-layer: the disc, up to the midpoint rule across the faces
        @test sum(1 .- oz[:, :, 2]) * dx * dy ≈ pi * 0.9^2 rtol = 5e-3

        # a ball: the closed area of the faces in each plane is the disc cut from the ball
        xi, yi, zi, ri = -0.7, 0.11, -0.23, 1.3
        ox, oy, oz = get_omega_3d(nx, ny, nz, xv, yv, zv, ball(xi, yi, zi, ri))
        @test all(0 .<= ox .<= 1) && all(0 .<= oy .<= 1) && all(0 .<= oz .<= 1)
        # walls are closed
        @test all(iszero, oy[:, 1, :]) && all(iszero, oy[:, end, :])
        @test all(iszero, oz[:, :, 1]) && all(iszero, oz[:, :, end])
        disc(d) = pi * max(ri^2 - d^2, 0)
        for i = 1:(nx+1)
            @test sum(1 .- ox[i, :, :]) * dy * dz ≈ disc(xv[i] - xi) atol = 0.02
        end
        for j = 2:ny
            @test sum(1 .- oy[:, j, :]) * dx * dz ≈ disc(yv[j] - yi) atol = 0.02
        end
        for k = 2:nz
            @test sum(1 .- oz[:, :, k]) * dx * dy ≈ disc(zv[k] - zi) atol = 0.02
        end
        # faces far from the ball are open, the face at its centre is closed
        h = sqrt(dx^2 + dy^2 + dz^2)
        far = [
            sqrt((x - xi)^2 + (y - yi)^2 + (z - zi)^2) > ri + h for x in xv,
            y in LinRange(-ly/2+dy/2, ly/2-dy/2, ny),
            z in LinRange(-lz/2+dz/2, lz/2-dz/2, nz)
        ]
        @test all(ox[far] .== 1)
        @test ox[argmin(abs.(xv .- xi)), ny÷2+1, nz÷2] == 0

        # a box with its faces on grid planes: the faces are open or closed, and the faces
        # touching the box are closed (phi = 0 is solid)
        box = body_intersection(
            (x, y, z) -> abs(x) - 1.0,
            (x, y, z) -> abs(y) - 0.5,
            (x, y, z) -> abs(z) - 0.75,
        )
        ox, oy, oz = get_omega_3d(nx, ny, nz, xv, yv, zv, box)
        @test sum(1 .- ox[nx÷2+1, :, :]) * dy * dz ≈ 1.0 * 1.5
        @test count(iszero, ox) == 9 * 4 * 6 && all(x -> x == 0 || x ≈ 1, ox)

        # preconditioner: zero in the cells inside the body, positive elsewhere
        QP = CutCellNavierStokes.preconditioner_3d(ox, oy, oz, dx, dy, dz)
        @test size(QP) == (nx, ny, nz)
        @test all(iszero, QP[(nx÷2-3):(nx÷2+4), (ny÷2-1):(ny÷2+2), (nz÷2-2):(nz÷2+3)])
        @test count(iszero, QP) == 8 * 4 * 6
        @test QP[1, 4, 4] ≈ 1 / (2 / dx^2 + 2 / dy^2 + 2 / dz^2)
    end

    @testset "fluid at rest without forcing" begin
        (; Vx, Vy, Vz, P, theta) =
            navier_stokes_3d(; f = 0.0, nx = 16, ny = 8, nz = 8, nt = 5, quiet...)
        @test all(iszero, Vx) && all(iszero, Vy) && all(iszero, Vz)
        @test all(iszero, P) && all(iszero, theta)
    end

    @testset "duct flow" begin
        lx, ly, lz, eta, f = 10.0, 4.0, 4.0, 1.0, 0.1
        case = (; potential = no_body(), lx, ly, lz, eta, f, nx = 4, ny = 16, nz = 16)

        @testset "start-up" begin
            # early on the viscous boundary layers have not reached the centre: Vx = f t there
            (; Vx, Vy, Vz, t) = navier_stokes_3d(; case..., nt = 10, quiet...)
            @test all(isfinite, Vx)
            @test maximum(Vx) ≈ f * t rtol = 1e-3
            @test maximum(abs, Vy) < 1e-6 && maximum(abs, Vz) < 1e-6
        end

        @testset "steady state" begin
            (; Vx, Vy, Vz, P, theta, xc, yc, zc, t) =
                navier_stokes_3d(; case..., nt = 1500, quiet...)
            @test t > 15
            V_ana = [duct_flow(y, z; ly, lz, eta, f) for y in yc, z in zc]
            Vmax = duct_flow(0.0, 0.0; ly, lz, eta, f)
            # the profile of the series solution on every x-face, uniform in x
            @test maximum(abs, Vx .- reshape(V_ana, 1, size(V_ana)...)) / Vmax < 1e-2
            @test maximum(abs, Vx .- Vx[1:1, :, :]) / Vmax < 1e-4
            # symmetric in y and z and under the exchange of y and z
            @test Vx ≈ reverse(Vx; dims = 2) rtol = 1e-8
            @test Vx ≈ reverse(Vx; dims = 3) rtol = 1e-8
            @test Vx ≈ permutedims(Vx, (1, 3, 2)) rtol = 1e-8
            # no cross flow, linear pressure, divergence-free
            @test maximum(abs, Vy) / Vmax < 1e-4 && maximum(abs, Vz) / Vmax < 1e-4
            P_ana = @. f * lx * (1 - (xc + lx / 2) / lx)
            @test maximum(abs, P .- P_ana) / (f * lx) < 1e-3
            @test maximum(abs, theta) < 1e-4
        end
    end

    @testset "flow past the ball" begin
        lx, ly, lz, eps_tol = 8.0, 4.0, 4.0, 1e-8
        nx, ny, nz = 32, 16, 16
        dy, dz = ly / ny, lz / nz

        @testset "projection" begin
            (; Vx, Vy, Vz, P, theta, omega_x, omega_y, omega_z) = navier_stokes_3d(;
                lx,
                ly,
                lz,
                potential = ball(-1.5, 0.1, -0.05, 0.8),
                nx,
                ny,
                nz,
                nt = 20,
                eps_tol,
                quiet...,
            )
            @test all(isfinite, Vx) && all(isfinite, Vy) && all(isfinite, Vz)
            @test all(isfinite, P)
            @test maximum(abs, Vy) > 0 && maximum(abs, Vz) > 0
            # the fluid flux is divergence-free to the solver tolerance
            @test maximum(abs, theta) < 10 * eps_tol
            # no flow through the walls and through the faces covered by the ball
            @test all(iszero, Vy[:, 1, :]) && all(iszero, Vy[:, end, :])
            @test all(iszero, Vz[:, :, 1]) && all(iszero, Vz[:, :, end])
            @test any(iszero, omega_x) && all(iszero, Vx[omega_x .== 0])
            @test all(iszero, Vy[omega_y .== 0]) && all(iszero, Vz[omega_z .== 0])
            # mass conservation: the same flow rate through every cross-section
            Q = vec(sum(omega_x .* Vx; dims = (2, 3))) .* dy .* dz
            @test Q[1] > 0
            @test maximum(abs, Q .- Q[1]) / Q[1] < 1e-7
        end

        @testset "mirror symmetry" begin
            # a ball on the axis of the duct: the flow is symmetric about the planes y = 0
            # and z = 0
            (; Vx, Vy, Vz, P) = navier_stokes_3d(;
                lx,
                ly,
                lz,
                potential = ball(-1.5, 0.0, 0.0, 0.8),
                nx,
                ny,
                nz,
                nt = 20,
                eps_tol,
                quiet...,
            )
            scale, tol = maximum(abs, Vx), 1e-10
            @test maximum(abs, Vy) > 1e-3 * scale
            @test maximum(abs, Vx .- reverse(Vx; dims = 2)) / scale < tol
            @test maximum(abs, Vx .- reverse(Vx; dims = 3)) / scale < tol
            @test maximum(abs, Vy .+ reverse(Vy; dims = 2)) / scale < tol
            @test maximum(abs, Vz .+ reverse(Vz; dims = 3)) / scale < tol
            @test maximum(abs, Vy .- reverse(Vy; dims = 3)) / scale < tol
            @test maximum(abs, Vz .- reverse(Vz; dims = 2)) / scale < tol
            @test maximum(abs, P .- reverse(P; dims = 2)) / maximum(abs, P) < tol
            @test maximum(abs, P .- reverse(P; dims = 3)) / maximum(abs, P) < tol
        end

        @testset "exchange of y and z" begin
            # a cube on the axis of a square duct, its faces on grid planes: the face
            # fractions are symmetric under the exchange of y and z (those of a ball are
            # not: exact along the lines of a face, midpoint rule across them), and so is the
            # flow, with Vy mapped onto Vz
            cube = body_intersection(
                (x, y, z) -> abs(x + 1.5) - 0.5,
                (x, y, z) -> abs(y) - 0.75,
                (x, y, z) -> abs(z) - 0.75,
            )
            (; Vx, Vy, Vz, P, omega_x, omega_y, omega_z) = navier_stokes_3d(;
                lx,
                ly,
                lz,
                potential = cube,
                nx,
                ny,
                nz,
                nt = 20,
                eps_tol,
                quiet...,
            )
            yz = (1, 3, 2)
            @test omega_x ≈ permutedims(omega_x, yz) atol = 1e-14
            @test omega_z ≈ permutedims(omega_y, yz) atol = 1e-14
            scale, tol = maximum(abs, Vx), 1e-10
            @test maximum(abs, Vy) > 1e-3 * scale
            @test maximum(abs, Vx .- permutedims(Vx, yz)) / scale < tol
            @test maximum(abs, Vz .- permutedims(Vy, yz)) / scale < tol
            @test maximum(abs, P .- permutedims(P, yz)) / maximum(abs, P) < tol
        end

        @testset "gear" begin
            # one axis is enough: the potentials of the other axes are rotations of this one
            # (testset "potentials"), and the solver does not see the axis
            r = navier_stokes_3d(;
                lx,
                ly,
                lz,
                potential = gear(-1.0, 0.0, 0.0, 1.5; axis = :x),
                nx,
                ny,
                nz,
                nt = 5,
                quiet...,
            )
            @test all(isfinite, r.Vx) && all(isfinite, r.P)
            @test any(iszero, r.omega_x) && maximum(abs, r.theta) < 1e-5
        end
    end

    @testset "output kernel" begin
        # velocity in the cell centres, against the broadcast; exact on Threads, rounding
        # level on a GPU
        tol = CutCellNavierStokes.BACKEND == "Threads" ? 0.0 : 1e-10
        nx, ny, nz = 5, 4, 3
        Vx, Vy, Vz = rand(nx + 3, ny + 2, nz + 2),
        rand(nx + 2, ny + 3, nz + 2),
        rand(nx + 2, ny + 2, nz + 3)
        Data = CutCellNavierStokes.Data
        Vc = ntuple(_ -> Data.Array(zeros(nx, ny, nz)), 3)
        Vx_d, Vy_d, Vz_d = Data.Array(Vx), Data.Array(Vy), Data.Array(Vz)
        @eval CutCellNavierStokes @launch (1:($nx), 1:($ny), 1:($nz)) cell_velocity_3d!(
            $(Vc[1]),
            $(Vc[2]),
            $(Vc[3]),
            $Vx_d,
            $Vy_d,
            $Vz_d,
        )
        I = (2:(nx+1), 2:(ny+1), 2:(nz+1))
        @views Vc_ref = (
            @.(0.5 * (Vx[2:(end-2), I[2], I[3]] + Vx[3:(end-1), I[2], I[3]])),
            @.(0.5 * (Vy[I[1], 2:(end-2), I[3]] + Vy[I[1], 3:(end-1), I[3]])),
            @.(0.5 * (Vz[I[1], I[2], 2:(end-2)] + Vz[I[1], I[2], 3:(end-1)])),
        )
        for d = 1:3
            @test maximum(abs, Array(Vc[d]) .- Vc_ref[d]) <= tol
        end
    end

    @testset "VTK output" begin
        mktempdir() do dir
            outdir = joinpath(dir, "out")
            nx, ny, nz = 8, 4, 4
            r = navier_stokes_3d(;
                nx,
                ny,
                nz,
                nt = 5,
                nvis = 2,
                do_vis = true,
                verbose = false,
                outdir,
            )
            # frames after steps 2, 4 and the last step 5
            frames = ["navier_stokes_3d_000$i" for i = 1:3]
            @test sort(readdir(outdir)) ==
                  sort(["navier_stokes_3d.pvd"; frames .* ".pvtr"; frames])
            for frame in frames
                blocks = readdir(joinpath(outdir, frame))
                @test length(blocks) == 1 && endswith(blocks[1], ".vtr")
                vtr = read(joinpath(outdir, frame, blocks[1]), String)
                for name in ("P", "V", "phi")
                    @test occursin("Name=\"$name\"", vtr)
                end
                @test occursin("WholeExtent=\"0 $nx 0 $ny 0 $nz\"", vtr)
                pvtr = read(joinpath(outdir, frame * ".pvtr"), String)
                @test count("<Piece", pvtr) == 1
            end
            # the collection lists the frames in order, the last one at the final time
            pvd = read(joinpath(outdir, "navier_stokes_3d.pvd"), String)
            times = [parse(Float64, m[1]) for m in eachmatch(r"timestep=\"([^\"]+)\"", pvd)]
            files = [m[1] for m in eachmatch(r"file=\"([^\"]+)\"", pvd)]
            @test length(times) == 3 && issorted(times) && times[end] ≈ r.t
            @test files == frames .* ".pvtr"
            # a second run into the same directory starts a new collection
            navier_stokes_3d(; nx, ny, nz, nt = 1, do_vis = true, verbose = false, outdir)
            pvd = read(joinpath(outdir, "navier_stokes_3d.pvd"), String)
            @test count("<DataSet", pvd) == 1
        end
    end

    @testset "regression: full fields" begin
        # compares the serial run against the stored fields (also the reference of the 3D
        # MPI tests), regenerate with test/generate_reference.jl
        for (name, case) in pairs(REF_CASES_3D)
            r = navier_stokes_3d(; case..., quiet...)
            ref = read_reference_3d(name)
            @test r.t ≈ ref.t rtol = 1e-10
            for field in REF_FIELDS_3D
                A, A_ref = getfield(r, field), getfield(ref, field)
                @test size(A) == size(A_ref)
                # theta cancels down to the solver tolerance: on the scale of the velocities
                scale = field === :theta ? maximum(abs, ref.Vx) : maximum(abs, A_ref)
                @test maximum(abs, A .- A_ref) / scale < 1e-10
            end
        end
    end

    # every performance switch must give the bits of the default run (checks the GPU path)
    @testset "performance switches" begin
        case = (; REF_CASES_3D.ball..., quiet...)
        r_default = navier_stokes_3d(; case...)
        @test !CutCellNavierStokes.SYNC_KERNELS[]

        switches = (; sync_kernels = true, fuse_kernels = false, fuse_update = false)
        @testset "$name = $value" for (name, value) in pairs(switches)
            r = navier_stokes_3d(; case..., name => value)
            for field in REF_FIELDS_3D
                @test getfield(r, field) == getfield(r_default, field)
            end
            @test r.t == r_default.t
            @test !CutCellNavierStokes.SYNC_KERNELS[]
        end

        # fixed iteration count that ends on a fused iteration, no convergence check
        fixed = (; case..., nt = 3, niter = 57, eps_tol = 0.0, nchck = 58)
        r_fused = navier_stokes_3d(; fixed..., fuse_update = true)
        r_plain = navier_stokes_3d(; fixed..., fuse_update = false)
        for field in REF_FIELDS_3D
            @test getfield(r_fused, field) == getfield(r_plain, field)
        end
    end

    # timer of the time loop (src/timing.jl): the first step is the warm-up
    @testset "timer" begin
        nx, ny, nz, nt, niter = 16, 8, 6, 3, 20
        fixed = (; niter, eps_tol = 0.0, nchck = niter + 1)
        (; perf) = navier_stokes_3d(; nx, ny, nz, nt, fixed..., quiet...)
        @test perf.nt_timed == nt - 1
        @test perf.niter_timed == (nt - 1) * niter
        @test perf.t_it > 0 && perf.t_out > 0
        @test perf.A_eff ≈ (2 * 2 + 1 + 3) * nx * ny * nz * 8 / 1e9
        @test perf.T_eff ≈ perf.A_eff / perf.t_it
        p = navier_stokes_3d(; nx, ny, nz, nt = 1, quiet...).perf
        @test p.niter_timed == 0 && isnan(p.t_it)
    end
end
