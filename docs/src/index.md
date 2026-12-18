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

The fluid starts at rest and is pushed through the channel by a pressure drop between inlet and outlet. Behind the cylinder, which sits slightly off the centreline, the wake becomes unstable and sheds a von Kármán vortex street. The three panels show the velocity magnitude, the vorticity and the pressure.

You describe a body by a function `potential(x, y)` that is positive in the fluid and zero or negative in the solid. The grid stays a regular Cartesian one: the body cuts through the cells, and the solver accounts for the part of each cell face that is still open to the fluid. See [Method](@ref) for how this works.

## Installation

The package is not registered. Clone the repository and instantiate its environment:

```
git clone https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl.git
cd cutCellNavierStokes.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

It needs Julia 1.12 or newer. Start Julia in the cloned directory with `julia --project=.` to use the package.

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

- [Usage](usage.md): keywords, returned fields and how to build bodies
- [Examples](examples.md): more bodies and a check against an analytical solution
- [Backends and MPI](backends.md): switching to the GPU and running on several processes

```@raw html
</div>
<div class="ccns-index-col is-theory">
<p class="ccns-index-label">Theory</p>
```

- [Method](method.md): the equations and the numerical scheme
- [Onset of vortex shedding](shedding.md): the Reynolds number at which the wake starts to oscillate
- [Flow checks](flow_checks.md): a cylinder near a wall, two cylinders in tandem, a jet that leaves the axis and flow through a porous medium

```@raw html
</div>
<div class="ccns-index-col is-hpc">
<p class="ccns-index-label">HPC</p>
```

- [Performance](performance/index.md): benchmarks on CPU and GPU, weak and strong scaling on up to 16 GPUs
- [Running on a cluster (daint)](daint.md): setup and job scripts for the CSCS cluster

```@raw html
</div>
<div class="ccns-index-col is-ref">
<p class="ccns-index-label">Reference</p>
```

- [API reference](api.md): all docstrings
- [References](references.md): the papers, shaders and libraries the solver builds on
- [Development](development.md): code layout, tests and building these pages

```@raw html
</div>
</div>
```

## Authors and citation

CutCellNavierStokes.jl is written by Clemens Herfarth ([@CHerfarth](https://github.com/CHerfarth)) and Henry Schrader ([@henry-schrader](https://github.com/henry-schrader)) as the final project of the ETH Zurich course *Solving partial differential equations in parallel on GPUs* (101-0250-01L). It builds on [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) (Omlin and Räss, 2024) and [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) (Omlin et al., 2024), and is released under the MIT license.

If you use it in your work, please cite it as

```bibtex
@software{CutCellNavierStokes,
  author = {Herfarth, Clemens and Schrader, Henry},
  title  = {{CutCellNavierStokes.jl}: incompressible flow past bodies with cut cells on CPUs and GPUs},
  version = {1.0.0},
  year   = {2026},
  url    = {https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl},
}
```

together with the methods it implements: Chorin (1968) for the projection method, Batty et al. (2007) for the cut cells and Räss et al. (2022) for the pressure solver. [References](references.md) lists these and all other sources, among them the shaders behind the 3D bodies.
