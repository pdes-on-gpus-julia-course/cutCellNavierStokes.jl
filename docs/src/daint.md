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

The output goes to `cutcell.<jobid>.o`. Its first lines name the backend and the device, which is a quick way to confirm the job really ran on the GPU. The MPI test runs separately, see [The MPI test](@ref).

## [Benchmarks](@id daint-benchmarks)

All benchmarks of the [Performance](@ref) pages are submitted with one command on a login node, from the repository root, those of the 3D solver with `--3d`:

```
scripts/benchmark_daint.sh [--3d] [--quick] [--repeats=N] [--jobs="..."] [--account=A] [--rundir=DIR] [--no-copy] [--dry-run]
```

The jobs run in this checkout, in the project of the repository, and read the code when they start, not when they are submitted, so leave the checkout alone until they have finished. Every result records the commit it ran with, marked `+changes` if tracked files were modified, so commit before submitting.

The backend is a preference of the package, fixed when it is precompiled (see [Backends and MPI](@ref)), so the CPU jobs run first and the GPU jobs after them. The command

1. saves `LocalPreferences.toml` and creates the run directory `bench-runs/<date>-<commit>` (not committed; `--rundir` sets another) for the logs and the raw data;
2. submits the CPU phase: a job `prep-cpu` that sets the backend to Threads, instantiates and precompiles, then the CPU jobs, each `--repeats` times (default 3) as separate jobs;
3. submits the GPU phase, to start when all CPU jobs have ended: `prep-gpu` sets the backend to CUDA and precompiles, then the GPU jobs, again each `--repeats` times;

   | Job | Nodes | Measures | Raw data |
   | :--- | :--- | :--- | :--- |
   | `cpu-sweep` | 1 | memory copy and grid sweep on one Grace CPU, at 1 to 72 threads | `cpu-memcopy`, `cpu-sweep` |
   | `gpu-single` | 1 | memory copy and grid sweep on one GH200 | `gpu-memcopy`, `gpu-sweep` |
   | `gpu-weak`, `gpu-weak-large` | 4 | 1 to 16 GH200, 4096 × 4096 and 8192 × 8192 per GPU | `gpu-weak`, `gpu-weak-large` |
   | `gpu-strong`, `gpu-strong-small` | 4 | 1 to 16 GH200, 16384 × 16384 and 4096 × 4096 in total | `gpu-strong`, `gpu-strong-small` |

   With `--3d` the jobs are those of the 3D solver. They measure no memory copy, since it does not depend on the solver; the figures of the 3D solver use that of the 2D jobs.

   | Job | Nodes | Measures | Raw data |
   | :--- | :--- | :--- | :--- |
   | `cpu-sweep-3d` | 1 | grid sweep on one Grace CPU, at 1 to 72 threads | `cpu-sweep-3d` |
   | `gpu-single-3d` | 1 | grid sweep on one GH200, up to 512 × 512 × 512 | `gpu-sweep-3d` |
   | `gpu-weak-3d` | 4 | 1 to 16 GH200, 256 × 256 × 256 per GPU | `gpu-weak-3d` |
   | `gpu-strong-3d` | 4 | 1 to 16 GH200, 512 × 256 × 256 in total (the grid of the 3D videos) | `gpu-strong-3d` |

4. submits a job `collect` that starts when all jobs have ended. It merges the raw data of each experiment of the campaign into `docs/benchmarks/<experiment>.txt` of your repository (the other experiments keep their files), plots the figures of the 2D and the 3D solver into `results/` (those of the 3D solver end in `_3d` or `-3d`), writes the tables to `docs/benchmarks/summary.md` (`scripts/plot_benchmark.jl`) and restores `LocalPreferences.toml`. Commit the results to publish them. With `--no-copy` they go to `<rundir>/collected` instead.

While the campaign runs, the backend of the checkout is that of the current phase, so a Julia session started in it meanwhile uses that backend. Every benchmark job checks the backend before it starts; if a `prep` job fails, the jobs of its phase are cancelled.

The grid sizes, the variants of the solver and the process and thread counts of every job are at the top of `scripts/sbatch_daint_bench.sh`. `--jobs` submits only some of the benchmark jobs, 2D and 3D, e.g. `--jobs="gpu-weak gpu-strong-3d"`; `collect` merges whatever is in the run directory. The logs are in `<rundir>/logs/<job>.<jobid>.o`, and `squeue --me` shows the jobs.

`--quick` runs a short version on one node (small grids, 1 to 4 processes or threads, one repeat), whose jobs take a few minutes each. Run it first after changing the benchmark scripts; its results always go to `<rundir>/collected`. `--dry-run` prints the commands without submitting anything.

For a quick look outside the campaign, one GPU:

```
sbatch scripts/sbatch_daint.sh benchmark [nx ...] [--variants=default,sync] [--niter=N] [--nt=N] [--time=S]
sbatch scripts/sbatch_daint.sh memcopy [nx ...]
```

Several GPUs, from inside an allocation with one task per GPU, with `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1` set as in `scripts/sbatch_daint_bench.sh`:

```
srun -n N julia --project=. scripts/benchmark_scaling.jl [nx_lXny_l | --global nxXny] [--variants=...] [--out=FILE]
```

Both scripts benchmark the 3D solver with `--3d`, the sizes then given as `nxXnyXnz`; the campaign runs them that way with `scripts/benchmark_daint.sh --3d`.

The scaling jobs use GPU-aware MPI, so halo values go from GPU to GPU without a detour through host memory. MPI.jl uses the Cray MPICH of the uenv.

## High-fidelity 3D videos

```
jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh gear)
sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh gear
```

Each job runs one case of [scripts/generate_videos_3d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_3d.jl) on 8 GPUs (2 nodes): 512 × 256 × 256 cells and 20000 time steps, with a frame every 80 steps. The bodies are the default ball, a gear (`gear(-5.0, 0.05, 0.05, 1.25; axis = :x)`, teeth and holes facing the flow), Mike Wazowski from Monsters Inc. and a TIE fighter (`tie`). The saved paraview state fits all cases. The level-set functions of the gear, Mike and the TIE fighter are ports of Shadertoy shaders from [the SDF explorer dataset](https://tovacinni.github.io/sdf-explorer/), listed under [References](@ref references-shapes). A frame of this grid takes about 670 MB, so the 250 frames of a case go to `$SCRATCH/cutcell_videos/<case>`. Time the steps first with a short job, e.g. `sbatch scripts/sbatch_daint_videos_3d.sh ball --nt=50`, to check that 20000 steps fit into the 24 h of the job.

The second job starts once the simulation has finished. This renders every frame of a 3D run with ParaView's `pvbatch`. The paraview state is loaded from `scripts/paraview/vis_state.pvsm`, and sets the object contour, the starting point of the streamtubes, the color range and the camera settings. Since the seed line of the streamlines is set, different domains or different objects might require using a different saved paraview state for a good visualization. 

The script lists further options (grid, number of steps, frame interval, output directory). With `--small` it runs a 64 × 32 × 32 grid for 40 steps, a quick local check of the whole pipeline wherever ParaView and ffmpeg are installed (the gear's disc is then thinner than a cell and does not show):

```
mpiexecjl -n 4 julia --project=. scripts/generate_videos_3d.jl ball --small
bash scripts/make_video_3d.sh results/videos_3d_small/ball results/navier_stokes_3d_ball_small.mp4
```

The rendering job needs a ParaView uenv with a headless (EGL) `pvbatch`. It uses the uenv `paraview` by default; set `PARAVIEW_UENV` to use another one, e.g. `PARAVIEW_UENV=paraview/6.0:v1 sbatch scripts/sbatch_daint_render_3d.sh gear`.

## Reproducing the example videos

The animations on the [Examples](@ref) page are GIFs made from the MP4 videos of the scripts:

| Animation | Simulation | Video |
| :--- | :--- | :--- |
| all 2D examples | `julia --project=. scripts/generate_videos_2d.jl` (or with the names of some cases, e.g. `array nozzle`) | written directly by the script |
| 3D ball | `sbatch scripts/sbatch_daint_videos_3d.sh ball` | `sbatch scripts/sbatch_daint_render_3d.sh ball`, then the `ffmpeg` command it prints |
| 3D gear | `sbatch scripts/sbatch_daint_videos_3d.sh gear` | `sbatch scripts/sbatch_daint_render_3d.sh gear`, then the `ffmpeg` command it prints |
| 3D TIE fighter | `sbatch scripts/sbatch_daint_videos_3d.sh tie` | `sbatch scripts/sbatch_daint_render_3d.sh tie`, then the `ffmpeg` command it prints |

A video becomes a GIF 720 pixels wide (the 2D ones 480 pixels, at 12 frames per second) with a palette computed from the video itself:

```
ffmpeg -i results/navier_stokes_3d_gear.mp4 \
    -vf "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
    results/navier_stokes_3d_gear.gif
```

The GIFs in `results/` are committed and copied into the documentation by `docs/make.jl`; the MP4 videos are not committed.

## Profiling with Nsight Systems

```
sbatch scripts/sbatch_nsys.sh <variant> [nx_lXny_l]   # a variant of the solver, e.g. default or no-hide
```

Each job runs a short case of one variant on 4 GPUs under `nsys` and writes one report per process, `nsys_<variant>.<rank>.nsys-rep`. Open a report in the Nsight Systems GUI to see the timeline, or summarise one pressure iteration on the command line:

```
nsys export --type sqlite nsys_default.0.nsys-rep
python3 scripts/nsys_iteration.py nsys_default.0.sqlite
```

[Multi-GPU scaling](@ref performance-gpu) describes what each variant changes.

## The MPI test

`Pkg.test()` starts the MPI test only with the MPI library that ships with MPI.jl. With the system MPI on daint, run it as its own job on 4 GPUs:

```
sbatch --ntasks-per-node=4 scripts/sbatch_daint.sh test-mpi
```
