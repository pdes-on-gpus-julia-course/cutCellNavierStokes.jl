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

<div class="ccns-features">
  <div class="ccns-feature is-guide">
    <p class="ccns-feature-label">Guide</p>
    <p class="ccns-feature-title">Any body, one function</p>
    <p class="ccns-feature-text">Describe a body by a potential that is positive in the fluid. The grid stays regular.</p>
  </div>
  <div class="ccns-feature is-science">
    <p class="ccns-feature-label">Science</p>
    <p class="ccns-feature-title">Cut cells and projection</p>
    <p class="ccns-feature-text">Chorin's projection method with the variational cut-cell approach of Batty et al.</p>
  </div>
  <div class="ccns-feature is-hpc">
    <p class="ccns-feature-label">HPC</p>
    <p class="ccns-feature-title">CPU, GPU and MPI</p>
    <p class="ccns-feature-text">ParallelStencil kernels and ImplicitGlobalGrid, weak scaling on up to 16 GH200.</p>
  </div>
  <div class="ccns-feature is-ref">
    <p class="ccns-feature-label">Reference</p>
    <p class="ccns-feature-title">Tested and documented</p>
    <p class="ccns-feature-text">Analytical solutions, stored references and MPI runs against the serial solver.</p>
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

- [Usage](@ref) covers the keywords of `navier_stokes_2d`, what it returns, and how to build bodies.
- [Backends and MPI](@ref) explains how to switch to the GPU and how to run on several processes.
- [Method](@ref) describes the equations and the numerical scheme.
- [Examples](@ref) shows more bodies and a check against an analytical solution.
- [Onset of vortex shedding](@ref) finds the Reynolds number at which the wake starts to oscillate.
- [Performance](@ref) has the benchmarks on CPU and GPU and the weak scaling on up to 16 GPUs.
- [Running on daint](@ref) has the setup and job scripts for the CSCS cluster.
- [Development](@ref) describes the code layout, the tests and how to build these pages.
- [API reference](@ref) lists all docstrings.

This package is a final project of the ETH Zurich course *Solving partial differential equations in parallel on GPUs* (101-0250-01L).
