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
# case:
#
#     sbatch scripts/sbatch_daint_videos_3d.sh ball
#     sbatch scripts/sbatch_daint_videos_3d.sh gear
#
# Further arguments go to the script, e.g. `gear --nt=50` to time the steps first. The
# frames are written to $SCRATCH/cutcell_videos/<case> (about 170 GB); render them with
#
#     julia --project=. scripts/generate_videos_3d.jl render <case>
#
# where ParaView and ffmpeg are installed. The backend is the one set in
# LocalPreferences.toml (CUDA, see "Running on daint" in the documentation).

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch scripts/sbatch_daint_videos_3d.sh ball|gear [options]"
    exit 1
fi
case_name=$1
shift

fps=15
simulate=1
render=1
clean=0
outroot=$SCRATCH/cutcell_videos
sim_args=()
for arg in "$@"; do
    case $arg in
        --fps=*) fps=${arg#*=} ;;
        --no-render) render=0 ;;
        --render-only) simulate=0 ;;
        --clean) clean=1 ;;
        --outroot=*) outroot=${arg#*=} ;;
        *) sim_args+=("$arg") ;;
    esac
done

data=$outroot/$case_name
frames=$outroot/${case_name}_frames
video=results/navier_stokes_3d_$case_name.mp4
set -euo pipefail


if ((simulate)); then
    export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
    export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory
    srun --uenv julia/26.3:v1 --view=juliaup julia --project=. scripts/generate_videos_3d.jl \
        simulate "$case_name" --outroot="$outroot" "${sim_args[@]}"
fi


((render)) || exit 0
[[ -f $data/navier_stokes_3d.pvd ]] || { echo "no frames in $data" >&2; exit 1; }

rm -rf "$frames"
mkdir -p "$frames"


renderer=(scripts/make_video_3d.py -d "$data" -o "$frames")
pattern=frame.%04d.png

srun --uenv="${PARAVIEW_UENV:-paraview}" --view=default --cpus-per-task=72 \
    bind-gpu-vtk-egl pvbatch "${renderer[@]}"
