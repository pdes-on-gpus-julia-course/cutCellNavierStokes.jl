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

## Tests and benchmark on one GPU

From the repository root:

```
sbatch scripts/sbatch_daint.sh test
sbatch scripts/sbatch_daint.sh benchmark [nx ...]
```

The output goes to `cutcell.<jobid>.o`. Its first lines name the backend and the device, which is a quick way to confirm the job really ran on the GPU.

## Weak scaling on up to 16 GPUs

```
sbatch scripts/sbatch_daint_weak.sh [nx_lXny_l] [--n2=N] [--nt2=N]
```

This runs the weak-scaling benchmark on 1, 4, 8 and 16 GPUs in one job, on up to 4 nodes with one MPI process per GPU. The results are printed to `cutcell.<jobid>.o` and the raw times are written to `weak_scaling.<jobid>.txt`, which `scripts/plot_benchmark.jl` can plot.

To compare the optimisation stages of the solver on the same nodes, run all of them in one job:

```
sbatch scripts/sbatch_daint_stages.sh [nx_lXny_l] [--procs="1 4 8 16"] [--stages="..."]
```

Each process count runs the stages back to back, each one step of [Performance](@ref): kernels with and without a wait after each launch (`--sync-kernels`), the halo exchange exposed or hidden (`--no-hide-comm`), a full GPU wait before the hidden update (`--no-event-wait`), ImplicitGlobalGrid's or the direct pressure halo exchange (`--igg-halo`), separate or fused flux and residual kernels (`--no-fuse`; stage `fused-hidden`), and the pressure update fused into the residual kernel or not (`--no-fuse-update`; the last stage, `update-hidden`, is the solver default). The stages and their flags are listed at the top of the script; `--stages` runs only some of them. The raw times go to `stages.<jobid>/<stage>.txt`. On one GPU, `sbatch scripts/sbatch_daint.sh benchmark-stages` runs the size sweep as four stages: waits with separate kernels, no waits with separate kernels (`--no-fuse`), no waits with the fused residual kernel (`--no-fuse-update`), and the default.

## Strong scaling on up to 16 GPUs

```
sbatch scripts/sbatch_daint_strong.sh [nxXny] [--n2=N] [--nt2=N] [--procs="1 2 4 8 16"]
```

This runs the strong-scaling benchmark (`scripts/benchmark_scaling.jl --global`) on 1, 2, 4, 8 and 16 GPUs in one job, with one global grid (default 16384 × 16384) split into one block per GPU. The grid must be divisible by the process layout (1 × 1, 2 × 1, 2 × 2, 4 × 2, 4 × 4). By default the iteration counts grow with the number of GPUs, so the measured time differences stay at several seconds. The results are printed to `cutcell.<jobid>.o` and the raw times are written to `strong_scaling.<jobid>.txt`. To plot them:

```
julia --project=. scripts/plot_benchmark.jl --strong strong_scaling.<jobid>.txt --out=strong_scaling.png
```

The scaling jobs use GPU-aware MPI, so halo values go from GPU to GPU without a detour through host memory. The script sets `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1` for this, and MPI.jl uses the Cray MPICH of the uenv.

## High-fidelity 3D videos

```
jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh gear)
sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh gear
```

Each job runs one case of [scripts/generate_videos_3d.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/generate_videos_3d.jl) on 8 GPUs (2 nodes): 512 × 256 × 256 cells and 20000 time steps, with a frame every 80 steps. The bodies are the default ball a gear (`gear(-5.0, 0.05, 0.05, 1.25; axis = :x)`, teeth and holes facing the flow) Mike Wazowski from Monsters Inc. and a TIE fighter (`tie`). The saved paraview state fits all cases. The level-set functions were adapted from [the SDF explorer dataset](https://tovacinni.github.io/sdf-explorer/). A frame of this grid takes about 670 MB, so the 250 frames of a case go to `$SCRATCH/cutcell_videos/<case>`. Time the steps first with a short job, e.g. `sbatch scripts/sbatch_daint_videos_3d.sh ball --nt=50`, to check that 20000 steps fit into the 24 h of the job.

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
| 2D cylinder, rectangle, triangle | `julia --project=. scripts/generate_videos_2d.jl` | written directly by the script |
| 3D ball | `sbatch scripts/sbatch_daint_videos_3d.sh ball` | `sbatch scripts/sbatch_daint_render_3d.sh ball`, then the `ffmpeg` command it prints |
| 3D gear | `sbatch scripts/sbatch_daint_videos_3d.sh gear` | `sbatch scripts/sbatch_daint_render_3d.sh gear`, then the `ffmpeg` command it prints |
| 3D TIE fighter | `sbatch scripts/sbatch_daint_videos_3d.sh tie` | `sbatch scripts/sbatch_daint_render_3d.sh tie`, then the `ffmpeg` command it prints |

A video becomes a GIF 720 pixels wide with a palette computed from the video itself:

```
ffmpeg -i results/navier_stokes_3d_gear.mp4 \
    -vf "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
    results/navier_stokes_3d_gear.gif
```

The GIFs in `results/` are committed and copied into the documentation by `docs/make.jl`; the MP4 videos are not committed.

## Profiling with Nsight Systems

```
sbatch scripts/sbatch_nsys.sh <stage> [nx_lXny_l]   # a stage of sbatch_daint_stages.sh, e.g. direct-hidden
```

Each job runs a short case of one stage on 4 GPUs under `nsys` and writes one report per process, `nsys_<stage>.<rank>.nsys-rep`. Open a report in the Nsight Systems GUI to see the timeline, or summarise one pressure iteration on the command line:

```
nsys export --type sqlite nsys_async-hidden.0.nsys-rep
python3 scripts/nsys_iteration.py nsys_async-hidden.0.sqlite
```

[Performance](@ref) discusses the result.

## The MPI test

`Pkg.test()` starts the MPI test only with the MPI library that ships with MPI.jl. With the system MPI on daint, run it as its own job on 4 GPUs:

```
sbatch --ntasks-per-node=4 scripts/sbatch_daint.sh test-mpi
```
