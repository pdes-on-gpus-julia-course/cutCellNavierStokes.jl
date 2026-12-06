#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-strong"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=02:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Strong-scaling benchmark of CutCellNavierStokes on 1, 2, 4, 8 and 16 GH200 of daint (up to
# 4 nodes with 4 GPUs each, one MPI process per GPU): one global grid, split into ever
# smaller blocks. Submitted from the repository root:
#
#     sbatch scripts/sbatch_daint_strong.sh [nxXny] [--n2=N] [--nt2=N] [--procs="1 2 4 8 16"]
#
# The arguments other than --procs are passed to `scripts/benchmark_scaling.jl --global`
# (default global grid 16384x16384, iteration counts growing with the number of processes,
# see there). The backend is the one set in LocalPreferences.toml (CUDA, see "Running on
# daint" in the documentation). The output is written to cutcell.<jobid>.o and
# cutcell.<jobid>.e, the raw times to strong_scaling.<jobid>.txt in the submission
# directory, which scripts/plot_benchmark.jl plots with --strong.

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory

procs="1 2 4 8 16"
args=()
for a in "$@"; do
    case "$a" in
    --procs=*) procs="${a#--procs=}" ;;
    *) args+=("$a") ;;
    esac
done

out="strong_scaling.${SLURM_JOB_ID}.txt"
for n in $procs; do
    nodes=$(((n + 3) / 4))
    echo "===== $n processes"
    srun --nodes=$nodes --ntasks=$n --uenv julia/26.3:v1 --view=juliaup \
        julia --project=. scripts/benchmark_scaling.jl --global "${args[@]}" --out="$out"
done
