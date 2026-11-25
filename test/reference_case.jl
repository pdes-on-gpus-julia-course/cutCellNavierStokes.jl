using CutCellNavierStokes: cylinder

# parameters of the full-field regression test, shared by runtests.jl and generate_reference.jl
const REF_CASE = (;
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
