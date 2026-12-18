#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-video-3d"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=24:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# Simulation of one 3D video case (scripts/generate_videos_3d.jl) on 8 GH200 of 2 daint
# nodes, from the repository root, followed by scripts/sbatch_daint_render_3d.sh:
#
#     jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh ball [args])
#     sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh ball
#
# Further arguments go to the script (e.g. `--nt=50` to time the steps first). The frames
# (about 85 GB) go to $SCRATCH/cutcell_videos/<case>, or <dir>/<case> with --outroot=<dir>,
# which the rendering job then needs too. See docs/src/daint.md.

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch scripts/sbatch_daint_videos_3d.sh ball|gear|mike|tie [options]"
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
    "$case_name" --outroot="$outroot" "${sim_args[@]}"
