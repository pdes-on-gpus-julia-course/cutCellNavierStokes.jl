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
sbatch scripts/sbatch_daint_stages.sh [nx_lXny_l] [--procs="1 4 8 16"]
```

Each process count runs four stages back to back: kernels with and without a wait after each launch (`--sync-kernels`), and the halo exchange exposed or hidden (`--no-hide-comm`). The raw times go to `stages.<jobid>/<stage>.txt`. On one GPU, `sbatch scripts/sbatch_daint.sh benchmark-stages` runs the size sweep with and without the waits.

The job uses GPU-aware MPI, so halo values go from GPU to GPU without a detour through host memory. The script sets `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1` for this, and MPI.jl uses the Cray MPICH of the uenv.

## Profiling with Nsight Systems

```
sbatch scripts/sbatch_nsys.sh <stage>   # sync-exposed, sync-hidden, async-exposed, async-hidden
```

Each job runs a short case of one stage on 4 GPUs under `nsys` and writes one report per process, `nsys_<stage>.<rank>.nsys-rep`. Open a report in the Nsight Systems GUI to see the timeline, or summarise one pressure iteration on the command line:

```
nsys export --type sqlite nsys_async-hidden.0.nsys-rep
python3 scripts/nsys_iteration.py nsys_async-hidden.0.sqlite
```

[Performance](@ref) discusses the result.

## The MPI test

`Pkg.test()` starts the MPI test only with the MPI library that ships with MPI.jl. With the system MPI on daint, run it by hand inside a job:

```
srun -n 4 julia --project=. test/test_mpi.jl
```
