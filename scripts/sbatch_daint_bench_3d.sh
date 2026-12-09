#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-bench-3d"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=01:30:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# 3D benchmark of CutCellNavierStokes on 1, 8 and 16 GH200 of daint (up to 4 nodes with 4
# GPUs each, one MPI process per GPU): the time per pressure iteration and per time step
# of the flow past a ball on the grid of the 3D videos, 512 x 256 x 256 cells. Submitted
# from the repository root:
#
#     sbatch scripts/sbatch_daint_bench_3d.sh [nxXnyXnz] [--niter=N] [--nt=N] [--time=S]
#          [--k=K] [--no-steps] [--procs="1 8 16"] [--outdir=DIR]
#
# Time limit: per process count, a calibration run, about 20 s of timed pressure iterations
# (--time) plus the warm-up step, and the real run of 1 + K steps (about 30 s for K = 20 on
# one GPU), with the set-up of every call (host geometry, gathering of the fields) and the
# Julia start-up and compilation. 1.5 h leaves a wide margin; pass --no-steps for a
# shorter job.
#
# The arguments other than --procs are passed to `scripts/benchmark_3d.jl` (see there). The
# backend is the one set in LocalPreferences.toml (CUDA, see "Running on daint" in the
# documentation). The output is written to cutcell.<jobid>.o and cutcell.<jobid>.e, the raw
# times to bench_3d.<jobid>.txt, both in the submission directory (the latter in DIR with
# --outdir=DIR).

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory

procs="1 8 16"
outdir="."
args=()
for a in "$@"; do
    case "$a" in
    --procs=*) procs="${a#--procs=}" ;;
    --outdir=*) outdir="${a#--outdir=}" ;;
    *) args+=("$a") ;;
    esac
done

mkdir -p "$outdir"
out="$outdir/bench_3d.${SLURM_JOB_ID}.txt"
for n in $procs; do
    nodes=$(((n + 3) / 4))
    echo "===== $n processes"
    srun --nodes=$nodes --ntasks=$n --uenv julia/26.3:v1 --view=juliaup \
        julia --project=. scripts/benchmark_3d.jl "${args[@]}" --out="$out"
done
