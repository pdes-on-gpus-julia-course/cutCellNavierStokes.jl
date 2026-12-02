from paraview.simple import *
import argparse
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--data_dir", required=True,
                    help="Directory containing the .pvd/.pvtr files")
parser.add_argument("-o", "--out_dir", default="frames",
                    help="Directory to write PNG frames to")
# Frame-parallel rendering: process `rank` of `nranks` renders frames rank, rank + nranks, ...
# Under srun both default to the task's place in the job step.
parser.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
parser.add_argument("--nranks", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

LoadState(os.path.join(here, "paraview", "vis_state.pvsm"),
          data_directory=os.path.abspath(args.data_dir),
          restrict_to_data_directory=True)
view = GetActiveViewOrCreate("RenderView")
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()

times = GetTimeKeeper().TimestepValues
if not hasattr(times, "__len__"):
    times = [times]
mine = range(args.rank, len(times), args.nranks)
print(f"rank {args.rank}/{args.nranks}: {len(mine)} of {len(times)} frames", flush=True)

for i in mine:
    start = time.time()
    scene.AnimationTime = times[i]
    SaveScreenshot(os.path.join(args.out_dir, f"frame.{i:04d}.png"), view,
                   ImageResolution=[1920, 1080])
    print(f"rank {args.rank}: frame {i} (t = {times[i]:g}) in {time.time() - start:.1f} s",
          flush=True)
