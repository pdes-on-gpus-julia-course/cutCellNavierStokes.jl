# Backends and MPI

The solver's loops are written once as [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) kernels. They run either on CPU threads or on an Nvidia GPU. On top of that, [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) can split the grid over several MPI processes, each with its own CPU threads or its own GPU.

## Choosing the backend

The backend is `"Threads"` (CPU, the default) or `"CUDA"`. It is a package preference, read when the package is precompiled, so you set it once and restart Julia:

```julia
using CutCellNavierStokes
CutCellNavierStokes.set_backend("CUDA")   # then restart Julia
```

After the restart, check what is running:

```julia
CutCellNavierStokes.backend_info()
```

[`set_backend`](@ref CutCellNavierStokes.set_backend) writes the choice to `LocalPreferences.toml` next to the active `Project.toml`. That file is not committed, so each machine keeps its own setting.

Nothing else changes in your script. In particular, `navier_stokes_2d` always returns host `Array`s.

## Running on CPU threads

Start Julia with the number of threads and with zero interactive threads:

```
julia --project=. --threads=8,0
```

The `,0` matters. With plain `--threads=8`, Julia 1.12 adds an interactive thread and runs your script on it. Every kernel then has to wake the worker threads first, which makes each launch several times slower.

With the Threads backend the package also sets BLAS to a single thread when it is loaded, for the whole Julia session. The BLAS threads otherwise compete with the kernel threads: on an Apple M1 Pro the default case ran 2 to 17 times slower with the default 8 OpenBLAS threads.

## Several processes and GPUs

The same script runs under MPI. Only code that uses the returned fields needs a guard (see below):

```
mpiexecjl -n 4 julia --project=. script.jl      # on your machine
srun -n 4 julia --project=. script.jl           # on a cluster
```

`mpiexecjl` comes with MPI.jl. Install it once with `MPI.install_mpiexecjl()`, which puts it into `~/.julia/bin`, and add that directory to your `PATH`.

`nx` and `ny` remain the size of the whole grid. The solver splits it into `dimx × dimy` equal blocks, one per process:

- By default MPI chooses the layout, for example 2 × 2 for four processes.
- Set `dimx` and `dimy` to choose it yourself, for example `dimx = 4, dimy = 1` for four blocks side by side.
- `nx` must be divisible by `dimx` and `ny` by `dimy`. Otherwise the solver stops with an error.

[`navier_stokes_3d`](@ref) works the same way, with a third dimension: the grid is split into `dimx × dimy × dimz` blocks, and `nz` must be divisible by `dimz`. In 3D every process writes its own block of each VTK frame, so nothing is gathered for the output.

Process 0 prints the log, writes the animation and returns the fields of the whole grid. The other processes return `nothing`, so guard any post-processing:

```julia
r = navier_stokes_2d(; nx = 1024, ny = 512, do_vis = false)
if r !== nothing
    # only on process 0
end
```

With the CUDA backend each process uses one GPU. If the job scheduler shows each process a single GPU (Slurm's `--gpus-per-task=1`), that one is used. If a process sees several, it picks one by its rank on the node.

## The halo exchange

In every pressure iteration the processes exchange the pressure values next to their block boundaries (the halo). Three things keep this cheap on the GPU. Each has a keyword that switches it off, for comparison; the results are the same bit for bit either way, and [Multi-GPU scaling](@ref performance-gpu) shows what each is worth.

- **The exchange is hidden behind the pressure update** (`hide_comm`). The cells near the block boundaries are updated first, and the exchange runs while the GPU updates the inner cells. This is the split of ParallelStencil's `@hide_communication`, but the streams are ordered by CUDA events, so the CPU does not have to wait for the GPU; `event_wait = false` uses `@hide_communication` itself. The exchange is only hidden when the blocks have more than 32 × 4 cells (32 × 4 × 4 in 3D) and there is more than one process.
- **One message per side** (`direct_halo`). All four sides are exchanged at once (`src/halo_2d.jl`; all six in 3D, `src/halo_3d.jl`). On the GPU this needs CUDA-aware MPI (`IGG_CUDAAWARE_MPI=1`); without it, and with `direct_halo = false`, ImplicitGlobalGrid's `update_halo!` is used.
- **Kernels are launched without waiting for each other.** They run in launch order on one stream, and the solver waits only before a halo exchange. `sync_kernels = true` waits after every kernel instead, which is slower.

The number of processes changes the results only by rounding. On the short cases of the test suite, runs on four processes agree with a serial run to a relative 10⁻¹⁰. In a long run with vortex shedding such differences grow, as they do for any chaotic flow.
