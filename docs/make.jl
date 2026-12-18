# Builds the documentation into docs/build and, on GitHub Actions, deploys it to GitHub Pages.
#
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
using Documenter
using CutCellNavierStokes

# The animations and benchmark plots live in results/ and are only copied here for the build
# (docs/src/assets/results is not committed).
const RESULTS = joinpath(@__DIR__, "..", "results")
const ASSETS = joinpath(@__DIR__, "src", "assets", "results")
mkpath(ASSETS)
for file in readdir(RESULTS)
    endswith(file, r"\.(gif|png|mp4)") &&
        cp(joinpath(RESULTS, file), joinpath(ASSETS, file); force = true)
end

makedocs(;
    sitename = "CutCellNavierStokes.jl",
    modules = [CutCellNavierStokes],
    authors = "Clemens Herfarth, Henry Schrader",
    repo = Remotes.GitHub("pdes-on-gpus-julia-course", "cutCellNavierStokes.jl"),
    format = Documenter.HTML(;
        canonical = "https://pdes-on-gpus-julia-course.github.io/cutCellNavierStokes.jl",
        edit_link = "main",
        prettyurls = get(ENV, "CI", "false") == "true",
        # visual identity: assets/logo.svg is picked up as the sidebar logo automatically,
        # the colours, fonts and layout are in assets/brand.css
        assets = [
            asset(
                "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap";
                class = :css,
            ),
            "assets/favicon.ico",
            "assets/brand.css",
        ],
        footer = "CutCellNavierStokes.jl · a final project of the ETH Zurich course *Solving partial differential equations in parallel on GPUs* · built with [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl)",
    ),
    # each section has its own colour in assets/brand.css, matched by its position here
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "Usage" => "usage.md",
            "Examples" => "examples.md",
            "Backends and MPI" => "backends.md",
        ],
        "Theory" => [
            "Method" => "method.md",
            "Onset of vortex shedding" => "shedding.md",
            "Flow checks" => "flow_checks.md",
        ],
        "HPC" => [
            "Performance" => [
                "Overview" => "performance/index.md",
                "One device" => "performance/single_device.md",
                "Multi-GPU scaling" => "performance/gpu.md",
                "3D solver" => "performance/three_d.md",
            ],
            "Running on a cluster (daint)" => "daint.md",
        ],
        "Reference" => [
            "API reference" => "api.md",
            "References" => "references.md",
            "Development" => "development.md",
        ],
    ],
    checkdocs = :exports,
    # ParallelStencil generates a documented `Data` module inside the package, which does
    # not belong in the manual; missing docstrings are therefore reported but not fatal
    warnonly = [:missing_docs],
)

deploydocs(;
    repo = "github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl.git",
    devbranch = "main",
    push_preview = true,
)
