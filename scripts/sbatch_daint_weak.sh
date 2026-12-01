#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-weak"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=04:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Weak-scaling benchmark of CutCellNavierStokes on 1, 4, 8 and 16 GH200 of daint (up to
# 4 nodes with 4 GPUs each, one MPI process per GPU), submitted from the repository root:
#
#     sbatch scripts/sbatch_daint_weak.sh [nx_lXny_l] [--n2=N] [--nt2=N]
#
# The arguments are passed to scripts/benchmark_weak_scaling.jl (default block 4096x4096
# per GPU). The backend is the one set in LocalPreferences.toml (CUDA, see "Running on
# daint" in the documentation). The output is written to cutcell.<jobid>.o and cutcell.<jobid>.e,
# the raw times to weak_scaling.<jobid>.txt in the submission directory.

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory

out="weak_scaling.${SLURM_JOB_ID}.txt"
for n in 1 4 8 16; do
    nodes=$(((n + 3) / 4))
    srun --nodes=$nodes --ntasks=$n --uenv julia/26.3:v1 --view=juliaup \
        julia --project=. scripts/benchmark_weak_scaling.jl "$@" --out="$out"
done
