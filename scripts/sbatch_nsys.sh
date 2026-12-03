#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-nsys"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Nsight Systems timeline of scripts/profile_nsys.jl on 4 GH200 of daint (2 x 2 layout, one
# MPI process per GPU), submitted from the repository root:
#
#     sbatch scripts/sbatch_nsys.sh <stage> [nx_lXny_l]   # e.g. async-hidden, see profile_nsys.jl
#
# Writes one report per process, nsys_<stage>[_<block>].<rank>.nsys-rep, in the submission
# directory; nsys records only between CUDA.Profile.start() and CUDA.Profile.stop(). The
# backend must be CUDA (LocalPreferences.toml). Summary of a report:
#
#     nsys stats --report cuda_gpu_kern_sum,mpi_event_sum nsys_async-hidden.0.nsys-rep
#
# Timeline of one pressure iteration:
#
#     nsys export --type sqlite nsys_async-hidden.0.nsys-rep
#     python3 scripts/nsys_iteration.py nsys_async-hidden.0.sqlite

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory
export JULIA_CUDA_USE_COMPAT=false # CUDA driver of the system, which nsys supports

# nsys makes Julia load the libcrypto of the system, which is too old for Julia 1.13: the
# libcrypto that comes with Julia is preloaded
srun --uenv julia/26.3:v1 --view=juliaup \
    nsys profile --trace=nvtx,cuda,mpi --mpi-impl=mpich \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite=true --output="nsys_$1${2:+_$2}.%q{SLURM_PROCID}" \
    bash -c 'LD_PRELOAD="$(julia -e "print(Sys.BINDIR)")/../lib/julia/libcrypto.so.3:$LD_PRELOAD" exec julia --project=. "$@"' \
    bash scripts/profile_nsys.jl "$@"
