#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-shedding"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=02:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Runs of the vortex-shedding study on daint, one GH200 per viscosity and up to 8 at a time,
# submitted from the repository root:
#
#     sbatch scripts/sbatch_daint_shedding.sh "eta1 eta2 ..." [--nx=N] [--nt=N] [--f=F]
#
# The options are passed to scripts/shedding_onset.jl, which writes one file per run to
# docs/shedding. The backend is the one set in LocalPreferences.toml (CUDA, see "Running
# on daint" in the documentation).

etas=$1
shift
for eta in $etas; do
    srun --exact --nodes=1 --ntasks=1 --gpus-per-task=1 --uenv julia/26.3:v1 --view=juliaup \
        julia --project=. scripts/shedding_onset.jl "$eta" "$@" &
done
wait
