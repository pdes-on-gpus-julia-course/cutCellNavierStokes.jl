#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="cutcell-3d"
#SBATCH --output=cutcell.%j.o
#SBATCH --error=cutcell.%j.e
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# 3D flow past the default body (a ball slightly off the centreline) for 5000 time steps on
# 4 GH200 of one daint node (one MPI process per GPU), with ParaView output. Submitted from
# the repository root:
#
#     sbatch scripts/sbatch_daint_3d.sh [nx ny nz]
#
# Default grid 256x128x128; nx, ny and nz must be divisible by the process layout
# (2x2x1 for 4 processes). A frame is written every 100 steps to results/navier_stokes_3d/;
# open navier_stokes_3d.pvd in ParaView. The backend is the one set in LocalPreferences.toml
# (CUDA, see "Running on daint" in the documentation). The log is written to
# cutcell.<jobid>.o and cutcell.<jobid>.e in the submission directory.

export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1         # halo exchange of ImplicitGlobalGrid from device memory

nx=${1:-256}
ny=${2:-128}
nz=${3:-128}

srun --uenv julia/26.3:v1 --view=juliaup julia --project=. -e "
    using CutCellNavierStokes
    navier_stokes_3d(; nx = $nx, ny = $ny, nz = $nz, nt = 5000,
                     outdir = joinpath(\"results\", \"navier_stokes_3d\"))"
