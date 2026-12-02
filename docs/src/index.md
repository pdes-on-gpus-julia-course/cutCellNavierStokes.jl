# CutCellNavierStokes.jl

```@raw html
<div class="ccns-hero">
  <img class="ccns-hero-mark" src="assets/logo.svg" alt="CutCellNavierStokes.jl logo"/>
  <div>
    <p class="ccns-hero-title">CutCellNavierStokes.jl</p>
    <p class="ccns-hero-tagline">Accelerated fluid simulations for everyone</p>
    <p class="ccns-hero-text">2D incompressible flow past rigid bodies in a channel, on CPU threads, on one Nvidia GPU, or on many GPUs with MPI, from the same code.</p>
    <div class="ccns-hero-actions">
      <a class="ccns-btn ccns-btn-primary" href="#Quick-start">Get started</a>
      <a class="ccns-btn" href="https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl">View on GitHub</a>
    </div>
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
```

## Where to go next

```@raw html
<div class="ccns-index">
<div class="ccns-index-col is-guide">
<p class="ccns-index-label">Guide</p>
```

- [Usage](usage.md): keywords, returned fields and how to build bodies
- [Backends and MPI](backends.md): switching to the GPU and running on several processes

```@raw html
</div>
<div class="ccns-index-col is-science">
<p class="ccns-index-label">Science</p>
```

- [Method](method.md): the equations and the numerical scheme
- [Examples](examples.md): more bodies and a check against an analytical solution
- [Onset of vortex shedding](shedding.md): the Reynolds number at which the wake starts to oscillate

```@raw html
</div>
<div class="ccns-index-col is-hpc">
<p class="ccns-index-label">HPC</p>
```

- [Performance](performance.md): benchmarks on CPU and GPU, weak scaling on up to 16 GPUs
- [Running on daint](daint.md): setup and job scripts for the CSCS cluster

```@raw html
</div>
<div class="ccns-index-col is-ref">
<p class="ccns-index-label">Reference</p>
```

- [Development](development.md): code layout, tests and building these pages
- [API reference](api.md): all docstrings

```@raw html
</div>
</div>
```

This package is a final project of the ETH Zurich course *Solving partial differential equations in parallel on GPUs* (101-0250-01L).
