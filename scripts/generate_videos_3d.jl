# Simulations of the 3D videos (ball, gear, monster, TIE fighter), one run per body, on all
# MPI processes; on daint via scripts/sbatch_daint_videos_3d.sh. Without case names all run.
#
#     srun ... julia --project=. scripts/generate_videos_3d.jl [ball] [gear] [mike] [tie] [options]
#
#   --outroot=DIR    frames, one directory per case (default $SCRATCH/cutcell_videos, about
#                    85 GB per run, or results/videos_3d without $SCRATCH)
#   --nt=N           time steps (default 10000)
#   --nvis=N         a frame every N steps (default 80)
#   --grid=NXxNYxNZ  cells (default 512x256x256), divisible by the process layout; below
#                    about 256x128x128 the TIE fighter's wings are thinner than a cell
#   --small          64x32x32, 40 steps, a frame every 10, under results/videos_3d_small
#
# Rendering: scripts/sbatch_daint_render_3d.sh on daint, scripts/make_video_3d.sh elsewhere.
# Their ParaView state assumes the default duct and a body at x = -5. See docs/src/daint.md.
using CutCellNavierStokes

const CASES = Dict(
    "ball" => ball(-5.0, 0.05, 0.05, 1.0),
    # disc radius 0.84 × 3 ≈ 2.5, teeth and holes facing the flow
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
