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
sbatch scripts/sbatch_daint_2d.sh test
sbatch scripts/sbatch_daint_2d.sh benchmark [nx ...]
```

The output goes to `cutcell.<jobid>.o`. Its first lines name the backend and the device, which is a quick way to confirm the job really ran on the GPU.

## Weak scaling on up to 16 GPUs

```
sbatch scripts/sbatch_daint_weak.sh [nx_lXny_l] [--n2=N] [--nt2=N]
```

This runs the weak-scaling benchmark on 1, 4, 8 and 16 GPUs in one job, on up to 4 nodes with one MPI process per GPU. The results are printed to `cutcell.<jobid>.o` and the raw times are written to `weak_scaling.<jobid>.txt`, which `scripts/plot_benchmark.jl` can plot.

The job uses GPU-aware MPI, so halo values go from GPU to GPU without a detour through host memory. The script sets `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1` for this, and MPI.jl uses the Cray MPICH of the uenv.

## 3D run for ParaView

```
sbatch scripts/sbatch_daint_3d.sh [nx ny nz]
```

This runs [`navier_stokes_3d`](@ref) with its default body (a ball slightly off the centreline) for 5000 time steps on the 4 GPUs of one node, on a 256×128×128 grid by default. Every 100 steps a frame is written to `results/navier_stokes_3d/`; open `navier_stokes_3d.pvd` in ParaView. The grid sizes must be divisible by the 2×2×1 process layout. Like the weak-scaling job, it uses GPU-aware MPI.

### Making a video

```
scripts/make_video_3d.sh results/navier_stokes_3d results/navier_stokes_3d.mp4
```

This renders every frame of a 3D run with ParaView's `pvbatch` and joins the frames into an MP4 with `ffmpeg`, so both have to be installed. The script can be started from any directory and needs no display, so it also runs on a compute node if ParaView there is a headless (EGL or OSMesa) build. The frames go to a temporary directory that is deleted afterwards.

What is shown is not set in the script but in the ParaView state file `scripts/paraview/vis_state.pvsm`: the ball as the contour `phi = 0`, a slice and streamtubes coloured by the speed, the colour range and the camera. To change the look, open a run in ParaView, load the state with **File → Load State**, adjust it and save it again with **File → Save State**. The next video uses the new state.

The state looks for a file called `navier_stokes_3d.pvd` with the fields `P`, `V` and `phi`; only the directory is replaced by the one given to the script. The seed line of the streamtubes and the camera are fixed in the state as well, so a run on a domain of a different size needs its own state.

## Profiling with Nsight Systems

```
sbatch scripts/sbatch_nsys.sh hide      # halo exchange hidden
sbatch scripts/sbatch_nsys.sh nohide    # halo exchange exposed
```

Each job runs a short case on 4 GPUs under `nsys` and writes one report per process, `nsys_<hide|nohide>.<rank>.nsys-rep`. Open a report in the Nsight Systems GUI to see the timeline, or summarise one pressure iteration on the command line:

```
nsys export --type sqlite nsys_hide.0.nsys-rep
python3 scripts/nsys_iteration.py nsys_hide.0.sqlite
```

[Performance](@ref) discusses the result.

## The MPI test

`Pkg.test()` starts the MPI test only with the MPI library that ships with MPI.jl. With the system MPI on daint, run it by hand inside a job:

```
srun -n 4 julia --project=. test/test_mpi.jl
```
