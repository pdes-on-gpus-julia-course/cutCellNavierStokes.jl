# Tests of the 2D solver, included by runtests.jl (which defines `quiet`).

include("broadcast_reference_2d.jl")
using .BroadcastReference2D

@testset "2D" begin
    @testset "interface" begin
        nx, ny = 32, 16
        r = navier_stokes_2d(; nx, ny, nt = 2, quiet...)
        @test size(r.Vx) == size(r.omega_x) == (nx + 1, ny)
        @test size(r.Vy) == size(r.omega_y) == (nx, ny + 1)
        @test size(r.P) == size(r.theta) == (nx, ny)
        @test length(r.xc) == nx && length(r.yc) == ny
        @test length(r.xv) == nx + 1 && length(r.yv) == ny + 1
        @test r.t > 0
        # nothing is written without visualisation
        mktempdir() do dir
            cd(dir) do
                navier_stokes_2d(; nx, ny, nt = 2, quiet...)
                @test isempty(readdir(dir))
            end
        end
    end

    @testset "cut-cell face fractions" begin
        lx, ly, ri, xi, yi = 20.0, 10.0, 1.0, -5.0, 0.05
        (; omega_x, omega_y, xc, yc, xv, yv) = navier_stokes_2d(;
            lx,
            ly,
            potential = cylinder(xi, yi, ri),
            nx = 64,
            ny = 32,
            nt = 1,
            quiet...,
        )
        dx, dy = lx / 64, ly / 32
        @test all(0 .<= omega_x .<= 1) && all(0 .<= omega_y .<= 1)
        # walls are closed
        @test all(iszero, omega_y[:, 1]) && all(iszero, omega_y[:, end])
        # faces far from the cylinder are fully open, the face at the cylinder centre is closed
        far_x = [hypot(x - xi, y - yi) > ri + hypot(dx, dy) for x in xv, y in yc]
        @test all(omega_x[far_x] .== 1)
        @test omega_x[argmin(abs.(xv .- xi)), argmin(abs.(yc .- yi))] == 0
        # the closed length of the x-faces along a vertical line is the chord of the circle
        for i in axes(omega_x, 1)
            chord = 2 * sqrt(max(ri^2 - (xv[i] - xi)^2, 0))
            @test sum(1 .- omega_x[i, :]) * dy ≈ chord atol = 1e-12
        end
        for j = 2:(size(omega_y, 2)-1)
            chord = 2 * sqrt(max(ri^2 - (yv[j] - yi)^2, 0))
            @test sum(1 .- omega_y[:, j]) * dx ≈ chord atol = 1e-12
        end
        # no cylinder: everything open except the walls
        r0 = navier_stokes_2d(; potential = no_body(), nx = 32, ny = 16, nt = 1, quiet...)
        @test all(r0.omega_x .== 1) && all(r0.omega_y[:, 2:(end-1)] .== 1)
    end

    @testset "potentials" begin
        # sign convention: fluid > 0, solid <= 0
        @test cylinder(0.0, 0.0, 1.0)(0.0, 0.0) < 0 && cylinder(0.0, 0.0, 1.0)(2.0, 0.0) > 0
        @test ellipse(0.0, 0.0, 2.0, 1.0)(1.5, 0.0) < 0 &&
              ellipse(0.0, 0.0, 2.0, 1.0)(0.0, 1.5) > 0
        @test rectangle(0.0, 0.0, 2.0, 1.0)(0.9, 0.4) < 0
        @test rectangle(0.0, 0.0, 2.0, 1.0)(4.0, 0.0) ≈ 3.0  # signed distance
        @test no_body()(0.3, -0.7) > 0
        for tri in
            (triangle(0.0, 0.0, 2.0, 0.0, 0.0, 2.0), triangle(0.0, 0.0, 0.0, 2.0, 2.0, 0.0))
            @test tri(0.5, 0.5) < 0 && tri(1.5, 1.5) > 0 && tri(-1.0, 0.5) ≈ 1.0
        end
        u = body_union(cylinder(-1.0, 0.0, 0.5), cylinder(1.0, 0.0, 0.5))
        @test u(-1.0, 0.0) < 0 && u(1.0, 0.0) < 0 && u(0.0, 0.0) > 0
        n = body_intersection(cylinder(-0.5, 0.0, 1.0), cylinder(0.5, 0.0, 1.0))
        @test n(0.0, 0.0) < 0 && n(-1.2, 0.0) > 0
        @test complement(no_body())(0.0, 0.0) < 0

        # face fractions of a rectangle equal its exact overlap with each face
        lx, ly, nx, ny = 20.0, 10.0, 64, 32
        rx, ry, wx, wy = -3.1, 0.37, 2.3, 1.7
        (; omega_x, omega_y, xv, yv) = navier_stokes_2d(;
            lx,
            ly,
            potential = rectangle(rx, ry, wx, wy),
            nx,
            ny,
            nt = 1,
            quiet...,
        )
        dx, dy = lx / nx, ly / ny
        overlap(a, b, c, d) = max(min(b, d) - max(a, c), 0)
        for i = 1:(nx+1), j = 1:ny
            closed =
                abs(xv[i] - rx) < wx / 2 ?
                overlap(yv[j], yv[j+1], ry - wy / 2, ry + wy / 2) / dy : 0.0
            @test omega_x[i, j] ≈ 1 - closed atol = 1e-12
        end
        for i = 1:nx, j = 2:ny
            closed =
                abs(yv[j] - ry) < wy / 2 ?
                overlap(xv[i], xv[i+1], rx - wx / 2, rx + wx / 2) / dx : 0.0
            @test omega_y[i, j] ≈ 1 - closed atol = 1e-12
        end

        # two bodies: flow runs, is divergence-free and conserves mass
        two = body_union(cylinder(-5.0, 1.5, 0.8), rectangle(-2.0, -1.5, 1.0, 1.0))
        r = navier_stokes_2d(; potential = two, nx, ny, nt = 20, quiet...)
        @test all(isfinite, r.Vx) && all(isfinite, r.P)
        @test all(0 .<= r.omega_x .<= 1) && all(0 .<= r.omega_y .<= 1)
        @test maximum(abs, r.theta) < 1e-5
        Q = vec(sum(r.omega_x .* r.Vx; dims = 2)) .* dy
        @test maximum(abs, Q .- Q[1]) / Q[1] < 1e-3
    end

    @testset "probes and flow rate history" begin
        nx, ny, nt = 32, 16, 6
        @test navier_stokes_2d(; nx, ny, nt = 2, quiet...).history === nothing
        # the first probe lies in cell (20, 9), the second outside the channel: nearest cell
        probes = [(2.0, 0.1), (100.0, -100.0)]
        r = navier_stokes_2d(; nx, ny, nt, probes, quiet...)
        h = r.history
        @test size(h.Vx) == size(h.Vy) == (nt, 2)
        @test length(h.t) == length(h.Q) == nt
        @test issorted(h.t) && h.t[end] == r.t
        # the last entries are the final fields
        dy = step(r.yv)
        @test h.Q[end] ≈ dy * sum(r.omega_x[1, :] .* r.Vx[1, :])
        for (k, (i, j)) in enumerate(((20, 9), (nx, 1)))
            @test r.xv[i] <= clamp(probes[k][1], -10, 10) <= r.xv[i+1]
            @test r.yv[j] <= clamp(probes[k][2], -5, 5) <= r.yv[j+1]
            @test h.Vx[end, k] ≈ (r.Vx[i, j] + r.Vx[i+1, j]) / 2
            @test h.Vy[end, k] ≈ (r.Vy[i, j] + r.Vy[i, j+1]) / 2
        end
        # the fields do not depend on the recording
        r0 = navier_stokes_2d(; nx, ny, nt, quiet...)
        @test r.Vx == r0.Vx && r.Vy == r0.Vy && r.P == r0.P
    end

    @testset "fluid at rest without forcing" begin
        (; Vx, Vy, P, theta) =
            navier_stokes_2d(; f = 0.0, nx = 32, ny = 16, nt = 5, quiet...)
        @test all(iszero, Vx) && all(iszero, Vy)
        @test all(iszero, P) && all(iszero, theta)
    end

    @testset "plane Poiseuille flow" begin
        lx, ly, eta, f = 20.0, 10.0, 1.0, 0.1
        Vx_ana(y) = f / (2 * eta) * (ly^2 / 4 - y^2)
        Vmax = f * ly^2 / (8 * eta)

        @testset "start-up" begin
            # early on the viscous boundary layers have not reached the centreline: Vx = f t there
            (; Vx, Vy, yc, t) = navier_stokes_2d(;
                potential = no_body(),
                lx,
                ly,
                eta,
                f,
                nx = 64,
                ny = 32,
                nt = 20,
                quiet...,
            )
            @test all(isfinite, Vx)
            @test maximum(Vx) ≈ f * t rtol = 1e-3
            @test maximum(abs, Vy) < 1e-6
        end

        @testset "steady state" begin
            (; Vx, Vy, P, theta, xc, yc, t) = navier_stokes_2d(;
                potential = no_body(),
                lx,
                ly,
                eta,
                f,
                nx = 64,
                ny = 32,
                nt = 4200,
                quiet...,
            )
            P_ana = @. f * lx * (1 - (xc + lx / 2) / lx)
            @test t ≈ 100 rtol = 0.05
            # parabolic profile on every x-face, uniform in x
            @test maximum(abs, Vx .- Vx_ana.(yc)') / Vmax < 1e-2
            @test maximum(Vx) ≈ Vmax rtol = 1e-2
            @test maximum(abs, Vx .- Vx[1:1, :]) / Vmax < 1e-4
            # no cross flow, linear pressure, divergence-free
            @test maximum(abs, Vy) / Vmax < 1e-4
            @test maximum(abs, P .- P_ana) / (f * lx) < 1e-3
            @test maximum(abs, theta) < 1e-4
        end
    end

    @testset "flow past the cylinder" begin
        lx, ly, eps_tol = 20.0, 10.0, 1e-6
        nx, ny = 64, 32
        dy = ly / ny

        @testset "projection" begin
            (; Vx, Vy, P, theta, omega_x, omega_y) =
                navier_stokes_2d(; lx, ly, nx, ny, nt = 50, eps_tol, quiet...)
            @test all(isfinite, Vx) && all(isfinite, Vy) && all(isfinite, P)
            @test maximum(abs, Vx) > 0
            # the fluid flux is divergence-free to the solver tolerance
            @test maximum(abs, theta) < 10 * eps_tol
            # no flow on the walls and on the faces covered by the cylinder
            @test all(iszero, Vy[:, 1]) && all(iszero, Vy[:, end])
            @test any(iszero, omega_x) && all(iszero, Vx[omega_x .== 0])
            @test all(iszero, Vy[omega_y .== 0])
            # mass conservation: the same flow rate through every cross-section, cylinder included
            Q = vec(sum(omega_x .* Vx; dims = 2)) .* dy
            @test Q[1] > 0
            @test maximum(abs, Q .- Q[1]) / Q[1] < 1e-3
        end

        @testset "mirror symmetry" begin
            # a centred cylinder keeps the flow symmetric about the channel axis
            (; Vx, Vy, P) = navier_stokes_2d(;
                lx,
                ly,
                potential = cylinder(-5.0, 0.0, 1.0),
                nx,
                ny,
                nt = 50,
                eps_tol,
                quiet...,
            )
            scale = maximum(abs, Vx)
            @test maximum(abs, Vx .- reverse(Vx; dims = 2)) / scale < 1e-4
            @test maximum(abs, Vy .+ reverse(Vy; dims = 2)) / scale < 1e-4
            @test maximum(abs, P .- reverse(P; dims = 2)) / maximum(abs, P) < 1e-4
        end
    end

    @testset "kernels vs broadcasting reference" begin
        # The kernels repeat the arithmetic of the broadcasts element by element and the
        # reductions (maximum, dot) are the same calls on the same Arrays, so on Threads the
        # fields agree exactly, for any number of threads. On a GPU the reductions run in a
        # different order and the compiler may contract a * b + c into an FMA: differences
        # at rounding level, which are allowed up to the 1e-10 relative tolerance of the
        # regression test below. The two velocity components share one scale, and the
        # divergence theta is compared on the scale max|V| / h of the velocity differences
        # it is made of: theta itself cancels down to the solver tolerance, so that rounding
        # differences of the velocities are far more than 1e-10 of it.
        tol = CutCellNavierStokes.BACKEND == "Threads" ? 0.0 : 1e-10
        cases = (
            # the regression case: converged pressure solves
            REF_CASE_2D,
            # non-default physics and numerics, nchck and ndrel not dividing niter
            (;
                lx = 8.0,
                ly = 3.0,
                eta = 5e-3,
                f = 0.5,
                Pout = 2.0,
                potential = ellipse(-1.0, 0.3, 1.0, 0.5),
                nx = 40,
                ny = 15,
                nt = 15,
                niter = 300,
                nchck = 13,
                ndrel = 7,
                eps_tol = 1e-7,
            ),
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
            # odd grid, fixed number of pressure iterations (eps_tol = 0)
            (; nx = 37, ny = 23, nt = 15, eps_tol = 0.0, niter = 55, nchck = 1000),
            # tiny grids, ny = 1 has no interior y-faces
            (; nx = 3, ny = 2, nt = 10),
            (; nx = 2, ny = 1, nt = 5),
        )
        for case in cases
            r = navier_stokes_2d(; case..., quiet...)
            ref = navier_stokes_2d_broadcast(; case..., quiet...)
            @test r.omega_x == ref.omega_x && r.omega_y == ref.omega_y
            @test abs(r.t - ref.t) <= tol * ref.t
            V_scale = max(maximum(abs, ref.Vx), maximum(abs, ref.Vy))
            h = min(step(ref.xv), step(ref.yv))
            scales =
                (; Vx = V_scale, Vy = V_scale, P = maximum(abs, ref.P), theta = V_scale / h)
            for name in (:Vx, :Vy, :P, :theta)
                field, field_ref = getfield(r, name), getfield(ref, name)
                @test field isa Array{Float64,2} && size(field) == size(field_ref)
                @test all(isfinite, field)
                @test maximum(abs, field .- field_ref) <= tol * scales[name]
            end
        end
        # visualisation kernels against the broadcasts they replace, on random fields
        nx, ny, dx, dy = 7, 5, 0.3, 0.2
        Vx, Vy = rand(nx + 3, ny + 2), rand(nx + 2, ny + 3)
        Vc, vort_z = zeros(nx, ny), zeros(nx - 1, ny - 1)
        Data = CutCellNavierStokes.Data
        Vc_d, vort_z_d = Data.Array(Vc), Data.Array(vort_z)
        CutCellNavierStokes.vis_fields_2d!(
            Vc_d,
            vort_z_d,
            Data.Array(Vx),
            Data.Array(Vy),
            dx,
            dy,
        )
        @views @. Vc = sqrt(
            (0.5 * (Vx[2:(end-2), 2:(end-1)] + Vx[3:(end-1), 2:(end-1)]))^2 +
            (0.5 * (Vy[2:(end-1), 2:(end-2)] + Vy[2:(end-1), 3:(end-1)]))^2,
        )
        @views @. vort_z =
            (Vy[3:(end-1), 3:(end-2)] - Vy[2:(end-2), 3:(end-2)]) / dx -
            (Vx[3:(end-2), 3:(end-1)] - Vx[3:(end-2), 2:(end-2)]) / dy
        @test maximum(abs, Array(Vc_d) .- Vc) <= tol * maximum(abs, Vc)
        @test maximum(abs, Array(vort_z_d) .- vort_z) <= tol * maximum(abs, vort_z)
    end

    @testset "regression: full fields" begin
        # compares against stored fields, regenerate with test/generate_reference.jl
        (; Vx, Vy, P) = navier_stokes_2d(; REF_CASE_2D...)
        refdir = REF_DIR_2D
        for (name, field) in (("Vx", Vx), ("Vy", Vy), ("P", P))
            ref = readdlm(joinpath(refdir, "$name.txt"), Float64)
            @test size(field) == size(ref)
            @test maximum(abs, field .- ref) / maximum(abs, ref) < 1e-10
        end
    end

    # waiting or not for each kernel must give identical bits (checks the GPU path)
    @testset "asynchronous kernel launches" begin
        case = (; REF_CASE_2D..., quiet..., probes = [(-2.0, 0.05)])
        r_async = navier_stokes_2d(; case..., sync_kernels = false)
        r_sync = navier_stokes_2d(; case..., sync_kernels = true)
        for name in (:Vx, :Vy, :P, :theta)
            @test getfield(r_async, name) == getfield(r_sync, name)
        end
        @test r_async.t == r_sync.t
        @test r_async.history == r_sync.history
        @test !CutCellNavierStokes.SYNC_KERNELS[]
    end

    # the fused residual kernel must give the bits of separate flux and residual kernels
    @testset "fused pressure kernels" begin
        case = (; REF_CASE_2D..., quiet..., probes = [(-2.0, 0.05)])
        r_fused = navier_stokes_2d(; case..., fuse_kernels = true)
        r_plain = navier_stokes_2d(; case..., fuse_kernels = false)
        for name in (:Vx, :Vy, :P, :theta)
            @test getfield(r_fused, name) == getfield(r_plain, name)
        end
        @test r_fused.t == r_plain.t
        @test r_fused.history == r_plain.history
    end

    # timer of the time loop (src/timing.jl): the first step is the warm-up
    @testset "timer" begin
        nx, ny, nt, niter = 32, 16, 4, 20
        fixed = (; niter, eps_tol = 0.0, nchck = niter + 1)
        (; perf) = navier_stokes_2d(; nx, ny, nt, fixed..., quiet...)
        @test perf.nt_timed == nt - 1
        @test perf.niter_timed == (nt - 1) * niter
        @test perf.t_it > 0 && perf.t_out > 0
        @test perf.t_it ≈ perf.t_pressure / perf.niter_timed
        @test perf.A_eff ≈ (2 * 2 + 3) * nx * ny * 8 / 1e9
        @test perf.T_eff ≈ perf.A_eff / perf.t_it
        @test perf.t_out ≈ (perf.t_loop - perf.t_pressure) / perf.nt_timed

        # with convergence, every timed step counts its iterations, up to niter = 50 nx
        p = navier_stokes_2d(; nx, ny, nt = 3, quiet...).perf
        @test 2 <= p.niter_timed <= 2 * 50nx

        # no timed step
        p = navier_stokes_2d(; nx, ny, nt = 1, quiet...).perf
        @test p.niter_timed == p.nt_timed == 0
        @test isnan(p.t_it) && isnan(p.T_eff) && isnan(p.t_out)

        # the course's summary line with verbose output
        log = tempname()
        open(log, "w") do io
            redirect_stdout(io) do
                navier_stokes_2d(; nx, ny, nt = 2, fixed..., do_vis = false, verbose = true)
            end
        end
        @test occursin(r"Time = \S+ s, T_eff = \S+ GB/s \(niter = 20\)", read(log, String))
        rm(log)
    end
end
