# Simulations of the high-fidelity 3D videos of the flow past a ball, a gear, a monster and a
# TIE fighter, one run per body:
#
#     srun ... julia --project=. scripts/generate_videos_3d.jl [ball] [gear] [mike] [tie] [options]
#
# Runs on all MPI processes (on daint: scripts/sbatch_daint_videos_3d.sh, 16 GPUs) and writes
# the ParaView frames of each case into its own directory. Without case names all cases are
# run. The frames are rendered with the ParaView state scripts/paraview/vis_state.pvsm, on
# daint by scripts/sbatch_daint_render_3d.sh, elsewhere by scripts/make_video_3d.sh.
#
# The state fixes the duct (20 × 10 × 10), the file name navier_stokes_3d.pvd, the
# streamtube seeds and the camera for a body at x = -5 of about unit size: both bodies sit
# there, the gear (axis along the flow) with a disc of about the radius of the ball.
#
# Options:
#   --outroot=DIR   where the frames of the cases go, one directory per case. Default
#                   $SCRATCH/cutcell_videos (a run writes about 170 GB), or results/videos_3d
#                   without $SCRATCH.
#   --nt=N          number of time steps (default 20000), e.g. --nt=50 to time a step
#   --nvis=N        a frame every N steps (default 80: 250 frames, 25 s of video at 10 fps)
#   --grid=NXxNYxNZ number of cells (default 512x256x256); each must be divisible by the
#                   process layout. Below about 128 × 64 × 64 the gear's disc (0.3 thick)
#                   is thinner than a cell and does not show in the video, and neither do
#                   the wing plates of the TIE fighter (0.1 thick).
#   --small         64 × 32 × 32 grid, 40 steps, a frame every 10, frames under
#                   results/videos_3d_small: a quick local check, e.g.
#                   mpiexecjl -n 4 julia --project=. scripts/generate_videos_3d.jl ball --small
#                   scripts/make_video_3d.sh results/videos_3d_small/ball ball_small.mp4
using CutCellNavierStokes

const CASES = Dict(
    "ball" => ball(-5.0, 0.05, 0.05, 1.0),
    # disc radius 0.84 × 1.25 ≈ 1.05, teeth and holes facing the flow
    "gear" => gear(-5.0, 0.05, 0.05, 3; axis = :x),
    "mike" => monster(-5.0, 0.05, 0.05, 4.0),
    # 7 high, 4.9 wide, 5.6 long; wings edge-on to the flow
    "tie" => tie_fighter(-5.0, 0.05, 0.05, 3.5),
)

const ROOT = normpath(joinpath(@__DIR__, ".."))

function parse_args(args)
    cases = String[]
    opts = Dict{String,String}()
    for a in args
        if startswith(a, "--")
            key, val = occursin('=', a) ? split(a[3:end], '='; limit = 2) : (a[3:end], "")
            opts[key] = val
        else
            haskey(CASES, a) ||
                error("unknown case $a, choose from $(sort(collect(keys(CASES))))")
            push!(cases, a)
        end
    end
    isempty(cases) && (cases = sort(collect(keys(CASES))))
    small = haskey(opts, "small")
    default_root =
        small ? joinpath(ROOT, "results", "videos_3d_small") :
        haskey(ENV, "SCRATCH") ? joinpath(ENV["SCRATCH"], "cutcell_videos") :
        joinpath(ROOT, "results", "videos_3d")
    return (;
        cases,
        small,
        outroot = get(opts, "outroot", default_root),
        grid = haskey(opts, "grid") ? Tuple(parse.(Int, split(opts["grid"], 'x'))) :
               small ? (64, 32, 32) : (512, 256, 256),
        nt = parse(Int, get(opts, "nt", small ? "40" : "10000")),
        nvis = parse(Int, get(opts, "nvis", small ? "10" : "80")),
    )
end

function simulate(name, cfg)
    nx, ny, nz = cfg.grid
    outdir = joinpath(cfg.outroot, name)
    t0 = time()
    r = navier_stokes_3d(;
        potential = CASES[name],
        nx,
        ny,
        nz,
        nt = cfg.nt,
        nvis = cfg.nvis,
        outdir,
        verbose = !cfg.small,
    )
    # process 0 gets the fields, the others `nothing`
    r === nothing || println(
        "$name: $(cfg.nt) steps on $nx × $ny × $nz in $(round(time() - t0; digits = 1)) s, ",
        "t = $(round(r.t; digits = 3)), frames in $outdir",
    )
    return
end

cfg = parse_args(ARGS)
for name in cfg.cases
    simulate(name, cfg)
end
