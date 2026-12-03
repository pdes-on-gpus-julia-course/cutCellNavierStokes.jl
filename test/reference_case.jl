using CutCellNavierStokes: cylinder, ball, body_union
using DelimitedFiles

# parameters of the 2D full-field regression test, shared by test_2d.jl, test_mpi.jl and
# generate_reference.jl; the stored fields are in reference/2d
const REF_DIR_2D = joinpath(@__DIR__, "reference", "2d")
const REF_CASE_2D = (;
    lx = 20.0,
    ly = 10.0,
    potential = cylinder(-5.0, 0.05, 1.0),
    eta = 1e-3,
    f = 1.0,
    nx = 32,
    ny = 16,
    nt = 20,
    eps_tol = 1e-8,
    do_vis = false,
    verbose = false,
)

# 3D regression cases, shared by test_3d.jl, test_mpi.jl and generate_reference.jl: the
# stored fields are those of the serial run, and test_mpi.jl compares decompositions of the
# grid on 4 processes with them (the layouts of each case are in LAYOUTS_3D of test_mpi.jl)
const REF_CASES_3D = (;
    # ball at the corner of the blocks of the layouts of 4 processes, eps_tol reached
    ball = (;
        lx = 8.0,
        ly = 4.0,
        lz = 4.0,
        potential = ball(0.1, -0.1, 0.15, 1.1),
        nx = 16,
        ny = 8,
        nz = 8,
        nt = 8,
        eps_tol = 1e-8,
    ),
    # bodies touching the inlet, the walls and the outlet; fixed number of pressure
    # iterations (eps_tol = 0), non-default physics, nchck and ndrel not dividing niter
    walls = (;
        lx = 8.0,
        ly = 4.0,
        lz = 4.0,
        eta = 5e-3,
        f = 0.5,
        Pout = 2.0,
        potential = body_union(
            ball(-4.0, -2.0, -2.0, 1.2),
            ball(0.5, 2.0, 2.0, 1.0),
            ball(4.0, 0.0, 0.5, 0.7),
        ),
        nx = 16,
        ny = 8,
        nz = 8,
        nt = 8,
        eps_tol = 0.0,
        niter = 55,
        nchck = 13,
        ndrel = 7,
    ),
    # one cell per process in y with 1 × 4 × 1 and in z with 1 × 1 × 4: every Vy (Vz) face
    # is on a process boundary or a wall
    thin = (; nx = 8, ny = 4, nz = 4, nt = 6),
)

const REF_DIR_3D = joinpath(@__DIR__, "reference", "3d")
const REF_FIELDS_3D = (:Vx, :Vy, :Vz, :P, :theta)

# the 3D fields are stored as text, each (n1, n2, n3) array as an n1 × (n2 n3) matrix, in
# reference/3d/<case>/; t.txt holds the simulated time
function write_reference_3d(name, r)
    dir = joinpath(REF_DIR_3D, String(name))
    mkpath(dir)
    for field in REF_FIELDS_3D
        A = getfield(r, field)
        writedlm(joinpath(dir, "$field.txt"), reshape(A, size(A, 1), :))
    end
    writedlm(joinpath(dir, "t.txt"), r.t)
    return dir
end

# the stored fields of case `name`, as a named tuple like the result of navier_stokes_3d;
# the sizes of the arrays follow from the grid of the case
function read_reference_3d(name)
    case = REF_CASES_3D[name]
    nx, ny, nz = case.nx, case.ny, case.nz
    sizes = (;
        Vx = (nx + 1, ny, nz),
        Vy = (nx, ny + 1, nz),
        Vz = (nx, ny, nz + 1),
        P = (nx, ny, nz),
        theta = (nx, ny, nz),
    )
    dir = joinpath(REF_DIR_3D, String(name))
    fields = map(REF_FIELDS_3D) do field
        reshape(readdlm(joinpath(dir, "$field.txt"), Float64), sizes[field])
    end
    t = readdlm(joinpath(dir, "t.txt"), Float64)[1]
    return (; zip(REF_FIELDS_3D, fields)..., t)
end
