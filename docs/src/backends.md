# Backends and MPI

The kernels are written once with [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) and run on CPU threads or an Nvidia GPU. [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) splits the grid over MPI processes, each with its own threads or GPU.

## Choosing the backend

The backend is `"Threads"` (CPU, the default) or `"CUDA"`. It is a package preference read at precompilation, so set it once and restart Julia:

```julia
using CutCellNavierStokes
CutCellNavierStokes.set_backend("CUDA")   # then restart Julia
```

`CutCellNavierStokes.backend_info()` shows the active backend. [`set_backend`](@ref CutCellNavierStokes.set_backend) writes to `LocalPreferences.toml` next to the active `Project.toml`; the file is not committed, so each machine keeps its own setting. Scripts need no other change, and the returned fields are always host `Array`s.

## Running on CPU threads

Start Julia with zero interactive threads:

```
julia --project=. --threads=8,0
```

With plain `--threads=8`, Julia 1.12 runs the script on an extra interactive thread, and every kernel launch has to wake the workers first, which makes it several times slower.

The Threads backend also sets BLAS to one thread for the session on loading. Otherwise BLAS threads compete with the kernels: on an Apple M1 Pro the default case ran 2 to 17 times slower with 8 OpenBLAS threads.

## Several processes and GPUs

The same script runs under MPI; only code using the returned fields needs a guard (see below):

```
mpiexecjl -n 4 julia --project=. script.jl      # on your machine
srun -n 4 julia --project=. script.jl           # on a cluster
```

Install `mpiexecjl` once with `MPI.install_mpiexecjl()` and add `~/.julia/bin` to your `PATH`.

`nx` and `ny` remain the size of the whole grid, split into `dimx × dimy` equal blocks, one per process. MPI chooses the layout by default (2 × 2 for four processes); set e.g. `dimx = 4, dimy = 1` to choose it yourself. `nx` must be divisible by `dimx` and `ny` by `dimy`, otherwise the solver stops with an error.

[`navier_stokes_3d`](@ref) splits into `dimx × dimy × dimz` blocks, with `nz` divisible by `dimz`. Each process writes its own block of each VTK frame, so nothing is gathered for output.

Process 0 prints the log, writes the animation and returns the whole-grid fields; the others return `nothing`:

```julia
r = navier_stokes_2d(; nx = 1024, ny = 512, do_vis = false)
if r !== nothing
    # only on process 0
end
```

With CUDA each process uses one GPU: the only one it sees (Slurm's `--gpus-per-task=1`), or otherwise one chosen by its rank on the node.

## The halo exchange

Every pressure iteration exchanges the pressure next to the block boundaries (the halo). The optimisations below each have a keyword to switch them off for comparison; the results are bit for bit the same, and [Multi-GPU scaling](@ref performance-gpu) shows what each is worth.

- **Hidden exchange** (`hide_comm`). Boundary cells are updated first, and the exchange runs while the GPU updates the inner cells. This is the split of ParallelStencil's `@hide_communication`, but ordered by CUDA events so the CPU need not wait for the GPU; `event_wait = false` uses `@hide_communication` itself. Only active with more than one process and blocks larger than 32 × 4 cells (32 × 4 × 4 in 3D).
- **One message per side** (`direct_halo`). All four sides (six in 3D) are exchanged at once (`src/halo_2d.jl`, `src/halo_3d.jl`). On the GPU this needs CUDA-aware MPI (`IGG_CUDAAWARE_MPI=1`); otherwise, or with `direct_halo = false`, ImplicitGlobalGrid's `update_halo!` is used.
- **Asynchronous launches.** Kernels run in launch order on one stream, and the solver waits only before a halo exchange. `sync_kernels = true` waits after every kernel instead, which is slower.
- **Fused kernels** (`fuse_kernels`, `fuse_update`). These also apply on one device: the residual kernel computes the fluxes instead of reading them from memory, and most iterations do residual, search direction and pressure update in one kernel. See [One device](@ref performance-single).

The number of processes changes the results only by rounding: on the test cases, four processes agree with a serial run to a relative 10⁻¹⁰. In long runs with vortex shedding such differences grow, as in any chaotic flow.
