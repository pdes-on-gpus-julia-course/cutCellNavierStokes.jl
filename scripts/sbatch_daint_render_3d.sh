#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-render-3d"
#SBATCH --output=cutcell-render.%j.o
#SBATCH --error=cutcell-render.%j.e
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=8
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below
#loads its own uenv

# Rendering of the 3D videos, a one-node job so that the simulation nodes of
# scripts/sbatch_daint_videos_3d.sh are freed early. From the repository root:
#
#     jid=$(sbatch --parsable scripts/sbatch_daint_videos_3d.sh ball)
#     sbatch --dependency=afterok:$jid scripts/sbatch_daint_render_3d.sh ball [--outroot=<dir>]
#
# Reads <outroot>/<case> (default outroot $SCRATCH/cutcell_videos) and writes PNG frames to
# <outroot>/<case>_frames. Each of the 32 tasks is a pvbatch rendering every 32nd frame.
# Needs a headless (EGL) ParaView uenv: `paraview`, or set PARAVIEW_UENV.

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch scripts/sbatch_daint_render_3d.sh ball|gear|mike|tie [--outroot=<dir>]"
    exit 1
fi
case_name=$1
shift

outroot=$SCRATCH/cutcell_videos
for arg in "$@"; do
    case $arg in
        --outroot=*) outroot=${arg#*=} ;;
        *) echo "unknown option $arg" >&2; exit 1 ;;
    esac
done

data=$outroot/$case_name
frames=$outroot/${case_name}_frames
set -euo pipefail

[[ -f $data/navier_stokes_3d.pvd ]] || { echo "no frames in $data" >&2; exit 1; }
rm -rf "$frames"
mkdir -p "$frames"

srun --uenv="${PARAVIEW_UENV:-paraview}" --view=default \
    bash -c 'export VTK_DEFAULT_EGL_DEVICE_INDEX=$((SLURM_LOCALID % 4)); exec pvbatch --no-mpi "$@"' \
    pvbatch scripts/make_video_3d.py -d "$data" -o "$frames"

echo "frames in $frames; join them with"
echo "    ffmpeg -y -framerate 10 -i $frames/frame.%04d.png -pix_fmt yuv420p -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' results/navier_stokes_3d_$case_name.mp4"
