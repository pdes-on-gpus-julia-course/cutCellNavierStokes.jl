#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Tests or benchmark of CutCellNavierStokes on one GH200 of daint, submitted from the
# repository root:
#
#     sbatch scripts/sbatch_daint.sh test
#     sbatch scripts/sbatch_daint.sh benchmark [nx ...]   # scripts/benchmark.jl
#     sbatch scripts/sbatch_daint.sh memcopy [nx ...]     # peak memory throughput
#
# The arguments after the mode are passed to the script (e.g. --variants=default,sync,
# --niter=N, --nt=N, --time=S of scripts/benchmark.jl). These are single runs for a quick
# look; the full benchmark campaign is scripts/benchmark_daint.sh.
#
# The backend is the one set in LocalPreferences.toml (CUDA, see "Running on daint" in the
# documentation); the first lines of the output name the backend and the device. The output is
# written to cutcell.<jobid>.o and cutcell.<jobid>.e in the submission directory.

case "$1" in
test)
    srun --uenv julia/26.3:v1 --view=juliaup julia --project=. -e 'using Pkg; Pkg.test()'
    ;;
benchmark)
    shift
    srun --uenv julia/26.3:v1 --view=juliaup julia --project=. scripts/benchmark.jl "$@"
    ;;
memcopy)
    shift
    srun --uenv julia/26.3:v1 --view=juliaup julia --project=. scripts/benchmark_memcopy.jl "$@"
    ;;
*)
    echo "usage: sbatch scripts/sbatch_daint.sh test | benchmark [nx ...] | memcopy [nx ...]"
    exit 1
    ;;
esac
