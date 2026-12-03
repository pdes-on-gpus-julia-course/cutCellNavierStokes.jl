#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-stages"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=02:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session

# Weak scaling of every optimisation stage of the solver, in one job on the same nodes.
# Submit from the repository root (backend CUDA):
#
#     sbatch scripts/sbatch_daint_stages.sh [nx_lXny_l] [--n2=N] [--nt2=N] [--procs="1 4 8 16"]
#
# Stages (flags of scripts/benchmark_weak_scaling.jl):
#     sync-exposed    --sync-kernels --no-hide-comm   wait for every kernel, exchange exposed
#     sync-hidden     --sync-kernels                  wait for every kernel, exchange hidden
#     async-exposed   --no-hide-comm                  no waits, exchange exposed
#     async-hidden                                    no waits, exchange hidden (default)
#
# The stages alternate within each process count, so drifts of the machine hit all equally.
# Raw times go to stages.<jobid>/<stage>.txt.

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange from device memory

procs="1 4 8 16"
args=()
for a in "$@"; do
    case "$a" in
    --procs=*) procs="${a#--procs=}" ;;
    *) args+=("$a") ;;
    esac
done

declare -A flags=(
    [sync-exposed]="--sync-kernels --no-hide-comm"
    [sync-hidden]="--sync-kernels"
    [async-exposed]="--no-hide-comm"
    [async-hidden]=""
)
dir="stages.${SLURM_JOB_ID}"
mkdir -p "$dir"
for n in $procs; do
    nodes=$(((n + 3) / 4))
    for stage in sync-exposed sync-hidden async-exposed async-hidden; do
        echo "===== $n processes, $stage"
        srun --nodes=$nodes --ntasks=$n --uenv julia/26.3:v1 --view=juliaup \
            julia --project=. scripts/benchmark_weak_scaling.jl "${args[@]}" \
            ${flags[$stage]} --out="$dir/$stage.txt"
    done
done
