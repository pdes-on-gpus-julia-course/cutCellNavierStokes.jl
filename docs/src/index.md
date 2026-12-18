# CutCellNavierStokes.jl

```@raw html
<div class="ccns-hero">
  <div>
    <p class="ccns-hero-title">CutCellNavierStokes.jl</p>
    <p class="ccns-hero-text">2D and 3D incompressible flow past rigid bodies in a channel or duct, on CPU threads, on one Nvidia GPU, or on many GPUs with MPI, from the same code.</p>
    <p class="ccns-hero-links"><a href="#Installation">Installation</a><a href="#Quick-start">Quick start</a><a href="https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl">Source on GitHub</a></p>
  </div>
</div>
```

![Flow past a cylinder: velocity magnitude, vorticity and pressure](assets/results/navier_stokes_2d.gif)

A pressure drop drives the fluid through the channel from rest. Behind the slightly off-centre cylinder the wake sheds a von Kármán vortex street. Panels: velocity magnitude, vorticity, pressure.

A body is a function `potential(x, y)`, positive in the fluid and zero or negative in the solid. It cuts through a regular Cartesian grid, and the solver uses the open fraction of each cell face; see [Method](@ref).

## Installation

The package is not registered. Clone it and instantiate (Julia 1.12 or newer):

```
git clone https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl.git
cd cutCellNavierStokes.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then start Julia in that directory with `julia --project=.`.

## Quick start

```julia
using CutCellNavierStokes

# the default case shown above; the animation goes to outfile
navier_stokes_2d(; outfile = "cylinder.mp4")

# a different body, no animation, and the final fields returned
r = navier_stokes_2d(; potential = rectangle(-5.0, 0.05, 1.0, 2.0), nt = 1000, do_vis = false)
r.Vx, r.Vy, r.P

# 3D flow past a ball in a duct, with VTK frames for ParaView in results/navier_stokes_3d
navier_stokes_3d(; nt = 1000)
```

## Where to go next

```@raw html
<div class="ccns-index">
<div class="ccns-index-col is-guide">
<p class="ccns-index-label">Guide</p>
```

- [Usage](usage.md): keywords, returned fields, bodies
- [Examples](examples.md): more bodies, check against an analytical solution
- [Backends and MPI](backends.md): GPU and several processes

```@raw html
</div>
<div class="ccns-index-col is-theory">
<p class="ccns-index-label">Theory</p>
```

- [Method](method.md): equations and numerical scheme
- [Onset of vortex shedding](shedding.md): when the wake starts to oscillate
- [Flow checks](flow_checks.md): wall, tandem cylinders, jet, porous medium

```@raw html
</div>
<div class="ccns-index-col is-hpc">
<p class="ccns-index-label">HPC</p>
```

- [Performance](performance/index.md): CPU and GPU benchmarks, scaling to 16 GPUs
- [Running on a cluster (daint)](daint.md): setup and job scripts

```@raw html
</div>
<div class="ccns-index-col is-ref">
<p class="ccns-index-label">Reference</p>
```

- [API reference](api.md): all docstrings
- [References](references.md): papers, shaders and libraries
- [Development](development.md): code layout, tests, docs

```@raw html
</div>
</div>
```

## Authors and citation

CutCellNavierStokes.jl is written by Clemens Herfarth ([@CHerfarth](https://github.com/CHerfarth)) and Henry Schrader ([@henry-schrader](https://github.com/henry-schrader)) as the final project of the ETH Zurich course *Solving partial differential equations in parallel on GPUs* (101-0250-01L). It builds on [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) (Omlin and Räss, 2024) and [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) (Omlin et al., 2024), and is released under the MIT license.

Please cite it as

```bibtex
@software{CutCellNavierStokes,
  author = {Herfarth, Clemens and Schrader, Henry},
  title  = {{CutCellNavierStokes.jl}: incompressible flow past bodies with cut cells on CPUs and GPUs},
  version = {2.0.0},
  year   = {2026},
  url    = {https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl},
}
```

together with Chorin (1968), Batty et al. (2007) and Räss et al. (2022); see [References](references.md).
