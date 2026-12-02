#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-video-3d"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=24:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Simulation stage of the high-fidelity 3D videos (scripts/generate_videos_3d.jl): one case
# on 16 GH200 of 4 daint nodes (one MPI process per GPU, layout 4 × 2 × 2), 512 × 256 × 256
# cells, 20000 time steps, a frame every 80. Submitted from the repository root, one job per
# case, followed by the one-node rendering job scripts/sbatch_daint_render_3d.sh:
#
#     jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh ball)
#     sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh ball
#
# Further arguments go to the script, e.g. `gear --nt=50` to time the steps first. The
# frames are written to $SCRATCH/cutcell_videos/<case> (about 170 GB), or <dir>/<case> with
# --outroot=<dir> (pass the same option to the rendering job). The backend is the one set in
# LocalPreferences.toml (CUDA, see "Running on daint" in the documentation).

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch scripts/sbatch_daint_videos_3d.sh ball|gear [options]"
    exit 1
fi
case_name=$1
shift

outroot=$SCRATCH/cutcell_videos
sim_args=()
for arg in "$@"; do
    case $arg in
        --outroot=*) outroot=${arg#*=} ;;
        *) sim_args+=("$arg") ;;
    esac
done
set -euo pipefail

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory
srun --uenv julia/26.3:v1 --view=juliaup julia --project=. scripts/generate_videos_3d.jl \
    simulate "$case_name" --outroot="$outroot" "${sim_args[@]}"
