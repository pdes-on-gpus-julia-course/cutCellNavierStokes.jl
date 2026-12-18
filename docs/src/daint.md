# Running on a cluster (daint)

The tests and benchmarks run on the GH200 nodes of CSCS daint with the CUDA backend. The job scripts are in [scripts](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/scripts).

## One-time setup

Start a session with the Julia uenv and, in the repository, install the packages and select the GPU backend:

```
uenv start --view=juliaup julia/26.3:v1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using CutCellNavierStokes; CutCellNavierStokes.set_backend("CUDA")'
```

`CutCellNavierStokes.set_backend("Threads")` switches back to the CPU.

## Tests

From the repository root:

```
sbatch scripts/sbatch_daint.sh test
```

The output goes to `cutcell.<jobid>.o`; its first lines name the backend and device. The MPI test runs separately, see [The MPI test](@ref).

## [Benchmarks](@id daint-benchmarks)

All benchmarks of the [Performance](@ref) pages are submitted with one command from the repository root on a login node (`--3d` for the 3D solver):

```
scripts/benchmark_daint.sh [--3d] [--quick] [--repeats=N] [--jobs="..."] [--account=A] [--rundir=DIR] [--no-copy] [--dry-run]
```

The jobs read the code from this checkout when they start, so leave it alone until they finish. Each result records its commit (marked `+changes` if tracked files were modified), so commit first.

Since the backend is fixed at precompilation (see [Backends and MPI](@ref)), the CPU jobs run before the GPU jobs. The command

1. saves `LocalPreferences.toml` and creates the run directory `bench-runs/<date>-<commit>` (not committed; `--rundir` sets another) for the logs and the raw data;
2. submits the CPU phase: a job `prep-cpu` that sets the backend to Threads, instantiates and precompiles, then the CPU jobs, each `--repeats` times (default 3) as separate jobs;
3. submits the GPU phase, to start when all CPU jobs have ended: `prep-gpu` sets the backend to CUDA and precompiles, then the GPU jobs, again each `--repeats` times;

   | Job | Nodes | Measures | Raw data |
   | :--- | :--- | :--- | :--- |
   | `cpu-sweep` | 1 | memory copy and grid sweep on one Grace CPU, at 1 to 72 threads | `cpu-memcopy`, `cpu-sweep` |
   | `gpu-single` | 1 | memory copy and grid sweep on one GH200 | `gpu-memcopy`, `gpu-sweep` |
   | `gpu-weak`, `gpu-weak-large` | 4 | 1 to 16 GH200, 4096 × 4096 and 8192 × 8192 per GPU | `gpu-weak`, `gpu-weak-large` |
   | `gpu-strong`, `gpu-strong-small` | 4 | 1 to 16 GH200, 16384 × 16384 and 4096 × 4096 in total | `gpu-strong`, `gpu-strong-small` |

   With `--3d` the 3D jobs run instead. They measure no memory copy; the 3D figures use that of the 2D jobs.

   | Job | Nodes | Measures | Raw data |
   | :--- | :--- | :--- | :--- |
   | `cpu-sweep-3d` | 1 | grid sweep on one Grace CPU, at 1 to 72 threads | `cpu-sweep-3d` |
   | `gpu-single-3d` | 1 | grid sweep on one GH200, up to 512 × 512 × 512 | `gpu-sweep-3d` |
   | `gpu-weak-3d` | 4 | 1 to 16 GH200, 256 × 256 × 256 per GPU | `gpu-weak-3d` |
   | `gpu-strong-3d` | 4 | 1 to 16 GH200, 512 × 256 × 256 in total (the grid of the 3D videos) | `gpu-strong-3d` |

4. submits a job `collect` that runs after all others. It merges each experiment's raw data into `docs/benchmarks/<experiment>.txt` (other experiments keep their files), plots the figures into `results/` (3D ones end in `_3d` or `-3d`), writes the tables to `docs/benchmarks/summary.md` (`scripts/plot_benchmark.jl`) and restores `LocalPreferences.toml`. Commit the results to publish them; `--no-copy` writes to `<rundir>/collected` instead.

During the campaign the checkout's backend is that of the current phase, also for any Julia session started there. Each job checks the backend first; if a `prep` job fails, its phase is cancelled.

Grid sizes, solver variants and process and thread counts are at the top of `scripts/sbatch_daint_bench.sh`. `--jobs` submits a subset, e.g. `--jobs="gpu-weak gpu-strong-3d"`; `collect` merges whatever is in the run directory. Logs are in `<rundir>/logs/<job>.<jobid>.o`.

`--quick` runs a few-minute version on one node (small grids, 1 to 4 processes or threads, one repeat), with results always in `<rundir>/collected`; use it after changing the benchmark scripts. `--dry-run` only prints the commands.

For a quick look outside the campaign, one GPU:

```
sbatch scripts/sbatch_daint.sh benchmark [nx ...] [--variants=default,sync] [--niter=N] [--nt=N] [--time=S]
sbatch scripts/sbatch_daint.sh memcopy [nx ...]
```

Several GPUs, from inside an allocation with one task per GPU, with `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1` set as in `scripts/sbatch_daint_bench.sh`:

```
srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l | --global nxXny] [--variants=...] [--out=FILE]
```

With `--3d` both scripts benchmark the 3D solver, with sizes `nxXnyXnz`. The scaling jobs use GPU-aware MPI (Cray MPICH of the uenv), so halos go directly from GPU to GPU.

## High-fidelity 3D videos

```
jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh gear)
sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh gear
```

The first job runs one case (`ball`, `gear`, `mike` or `tie`, see [Examples](@ref)) of [scripts/generate_videos_3d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_3d.jl) on 8 GPUs (2 nodes): 512 × 256 × 256 cells, 10000 steps, a frame every 80. Each frame is about 670 MB, so the 125 frames go to `$SCRATCH/cutcell_videos/<case>`. Check first with a short job (e.g. `sbatch scripts/sbatch_daint_videos_3d.sh ball --nt=50`) that 10000 steps fit into 24 h.

The second job renders every frame with ParaView's `pvbatch`. The state `scripts/paraview/vis_state.pvsm` fixes the body contour, streamtube seeds, colour range and camera for a body at ``x = -5`` in the default duct; other setups may need their own state.

The script lists further options (grid, steps, frame interval, output directory). `--small` runs a 64 × 32 × 32 grid for 40 steps, a quick local check of the pipeline wherever ParaView and ffmpeg are installed (the TIE fighter's wings are then thinner than a cell and do not show):

```
mpiexecjl -n 4 julia --project=. scripts/generate_videos_3d.jl ball --small
bash scripts/make_video_3d.sh results/videos_3d_small/ball results/navier_stokes_3d_ball_small.mp4
```

Rendering needs a ParaView uenv with a headless (EGL) `pvbatch`, by default `paraview`; set `PARAVIEW_UENV` for another, e.g. `PARAVIEW_UENV=paraview/6.0:v1 sbatch scripts/sbatch_daint_render_3d.sh gear`.

## Reproducing the example videos

The [Examples](@ref) animations are GIFs made from the scripts' MP4 videos:

| Animation | Simulation | Video |
| :--- | :--- | :--- |
| all 2D examples | `julia --project=. scripts/generate_videos_2d.jl` (or with the names of some cases, e.g. `array nozzle`) | written directly by the script |
| 3D ball, gear, Mike, TIE fighter | `sbatch scripts/sbatch_daint_videos_3d.sh <case>` with `<case>` = `ball`, `gear`, `mike`, `tie` | `sbatch scripts/sbatch_daint_render_3d.sh <case>`, then the `ffmpeg` command it prints |

A video becomes a 720-pixel GIF with its own palette (2D: 480 pixels, 8 fps, 128 colours):

```
ffmpeg -i results/navier_stokes_3d_gear.mp4 \
    -vf "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
    results/navier_stokes_3d_gear.gif
```

The GIFs in `results/` are committed and copied into the docs by `docs/make.jl`; of the MP4s only `results/navier_stokes_2d.mp4` is committed.

## Profiling with Nsight Systems

```
sbatch scripts/sbatch_nsys.sh <variant> [nx_lXny_l]   # a variant of the solver, e.g. default or no-hide
```

Each job runs a short case of one variant on 4 GPUs under `nsys`, writing `nsys_<variant>.<rank>.nsys-rep` per process. Open it in the Nsight Systems GUI, or summarise one pressure iteration:

```
nsys export --type sqlite nsys_default.0.nsys-rep
python3 scripts/nsys_iteration.py nsys_default.0.sqlite
```

[Multi-GPU scaling](@ref performance-gpu) describes what each variant changes.

## The MPI test

`Pkg.test()` runs the MPI test only with MPI.jl's bundled MPI. With the system MPI on daint, run it as its own job on 4 GPUs:

```
sbatch --ntasks-per-node=4 scripts/sbatch_daint.sh test-mpi
```
