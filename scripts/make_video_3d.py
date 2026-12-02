from paraview.simple import *
import argparse
import os

here = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--data_dir", required=True,
                    help="Directory containing the .pvd/.pvtr files")
parser.add_argument("-o", "--out_dir", default="frames",
                    help="Directory to write PNG frames to")
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

LoadState(os.path.join(here, "paraview", "vis_state.pvsm"),
          data_directory=os.path.abspath(args.data_dir),
          restrict_to_data_directory=True)
view = GetActiveViewOrCreate("RenderView")
GetAnimationScene().UpdateAnimationUsingDataTimeSteps()

SaveAnimation(os.path.join(args.out_dir, "frame.png"), view,
              ImageResolution=[1920, 1080])
