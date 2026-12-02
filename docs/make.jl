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
    endswith(file, r"\.(gif|png)") &&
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
    ),
    pages = [
        "Home" => "index.md",
        "Usage" => "usage.md",
        "Backends and MPI" => "backends.md",
        "Method" => "method.md",
        "Examples" => "examples.md",
        "Onset of vortex shedding" => "shedding.md",
        "Performance" => "performance.md",
        "Running on daint" => "daint.md",
        "Development" => "development.md",
        "API reference" => "api.md",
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
