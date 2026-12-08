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
#         [--stages="async-hidden event-hidden direct-hidden"]
#
# Stages (flags of scripts/benchmark_scaling.jl), in the order of the optimisation steps:
#     sync-exposed    wait for every kernel, exchange exposed
#     sync-hidden     + exchange hidden behind the inner pressure update
#     async-exposed   no waits for kernels, exchange exposed
#     async-hidden    no waits for kernels, exchange hidden
#     event-hidden    + no full GPU wait before the hidden update (CUDA events)
#     direct-exposed  direct halo exchange instead of update_halo!, exposed
#     direct-hidden   direct halo exchange, hidden
#     fused-hidden    + fused residual kernel (step 10)
#     update-hidden   + pressure update fused into the residual kernel (default of the solver)
# The flags of each stage are in `flags` below; default: all stages.
#
# The stages alternate within each process count, so drifts of the machine hit all equally.
# Raw times go to stages.<jobid>/<stage>.txt.

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange from device memory

procs="1 4 8 16"
stages="sync-exposed sync-hidden async-exposed async-hidden event-hidden direct-exposed direct-hidden fused-hidden update-hidden"
args=()
for a in "$@"; do
    case "$a" in
    --procs=*) procs="${a#--procs=}" ;;
    --stages=*) stages="${a#--stages=}" ;;
    *) args+=("$a") ;;
    esac
done

declare -A flags=(
    [sync-exposed]="--sync-kernels --no-hide-comm --no-event-wait --igg-halo --no-fuse"
    [sync-hidden]="--sync-kernels --no-event-wait --igg-halo --no-fuse"
    [async-exposed]="--no-hide-comm --no-event-wait --igg-halo --no-fuse"
    [async-hidden]="--no-event-wait --igg-halo --no-fuse"
    [event-hidden]="--igg-halo --no-fuse"
    [direct-exposed]="--no-hide-comm --no-fuse"
    [direct-hidden]="--no-fuse"
    [fused-hidden]="--no-fuse-update"
    [update-hidden]=""
)
dir="stages.${SLURM_JOB_ID}"
mkdir -p "$dir"
for n in $procs; do
    nodes=$(((n + 3) / 4))
    for stage in $stages; do
        echo "===== $n processes, $stage"
        srun --nodes=$nodes --ntasks=$n --uenv julia/26.3:v1 --view=juliaup \
            julia --project=. scripts/benchmark_scaling.jl "${args[@]}" \
            ${flags[$stage]} --out="$dir/$stage.txt"
    done
done
