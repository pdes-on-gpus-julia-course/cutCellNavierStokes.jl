"""Renders the frames of a 3D run of CutCellNavierStokes into PNG images, with a ParaView
pipeline built in code (the alternative to the hand-made state of make_video_3d.py).

    pvbatch scripts/render_3d.py --data <dir with navier_stokes_3d.pvd> --out <frame dir>

Called by scripts/generate_videos_3d.jl (render --pipeline=own), which joins the frames
into a video. Everything is derived from the data, so the pipeline works for any duct and
body: the duct from the bounds of the grid, the body from the contour phi = 0.

Layers, all coloured by the speed |V| with one fixed range for the whole video:
- the body surface (phi = 0), computed once (the body does not move);
- the speed on the plane z = z_body, the camera looks at it from +z, so the half of the
  body on the camera's side stands out of the plane;
- vortex surfaces: an isosurface of the Q-criterion (Q > 0: rotation dominates strain) in
  a box around the body and its wake, half transparent;
- streamtubes started in a ball of points upstream of the body;
- the outline of the duct and the time.
"""
import argparse
import math
import os

from paraview.simple import *

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="directory with navier_stokes_3d.pvd")
parser.add_argument("--out", required=True, help="directory for the PNG frames")
parser.add_argument("--resolution", type=int, nargs=2, default=[1920, 1080])
parser.add_argument("--vmax", type=float, default=None,
                    help="upper end of the speed colour range (default: from the last frame)")
parser.add_argument("--qfrac", type=float, default=0.02,
                    help="Q isosurface at this fraction of the largest Q of the last frame")
parser.add_argument("--seeds", type=int, default=80, help="number of streamlines")
parser.add_argument("--raytrace", action="store_true", help="OSPRay ray tracing")
parser.add_argument("--layers", default="body,plane,vortices,tubes",
                    help="comma-separated layers to draw, from body, plane, vortices, tubes")
parser.add_argument("--qopacity", type=float, default=None,
                    help="opacity of the vortex surfaces (default 0.3 with the plane or the "
                         "tubes, 1 without)")
parser.add_argument("--frames", type=int, nargs="*", default=None,
                    help="render only these frames (0-based), e.g. to try the look")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
layers = set(args.layers.split(","))
unknown = layers - {"body", "plane", "vortices", "tubes"}
if unknown:
    raise SystemExit("unknown layers: %s" % ", ".join(sorted(unknown)))
if args.qopacity is None:
    args.qopacity = 0.3 if layers & {"plane", "tubes"} else 1.0

# --- data -----------------------------------------------------------------------------------
reader = PVDReader(FileName=os.path.join(os.path.abspath(args.data), "navier_stokes_3d.pvd"))
reader.CellArrays = ["P", "V", "phi"]
times = list(reader.TimestepValues) if len(reader.TimestepValues) > 0 else [0.0]
t_last = times[-1]

reader.UpdatePipeline(t_last)
xmin, xmax, ymin, ymax, zmin, zmax = reader.GetDataInformation().GetBounds()
extent = reader.GetDataInformation().GetExtent()
nx, ny, nz = extent[1] - extent[0], extent[3] - extent[2], extent[5] - extent[4]
hx, hy, hz = (xmax - xmin) / nx, (ymax - ymin) / ny, (zmax - zmin) / nz

# --- body: contour phi = 0 of the first frame, held fixed --------------------------------------
body_points = CellDatatoPointData(Input=ForceTime(Input=reader, ForcedTime=times[0],
                                                  IgnorePipelineTime=1))
body = Contour(Input=body_points, ContourBy=["POINTS", "phi"], Isosurfaces=[0.0],
               ComputeScalars=0)
body = SurfaceNormals(Input=body)
body.UpdatePipeline(times[0])
bxmin, bxmax, bymin, bymax, bzmin, bzmax = body.GetDataInformation().GetBounds()
if bxmax < bxmin:
    raise SystemExit("no body (phi <= 0) in the data")
centre = [(bxmin + bxmax) / 2, (bymin + bymax) / 2, (bzmin + bzmax) / 2]
size = max(bxmax - bxmin, bymax - bymin, bzmax - bzmin) / 2  # half the largest extent

# --- region of the wake: from just upstream of the body to the outlet ---------------------------
def index_range(lo, hi, origin, h, n):
    return max(0, int((lo - origin) / h)), min(n, int(math.ceil((hi - origin) / h)))

i0, i1 = index_range(centre[0] - 2.0 * size, xmax, xmin, hx, nx)
j0, j1 = index_range(centre[1] - 3.0 * size, centre[1] + 3.0 * size, ymin, hy, ny)
k0, k1 = index_range(centre[2] - 3.0 * size, centre[2] + 3.0 * size, zmin, hz, nz)
wake = ExtractSubset(Input=reader, VOI=[i0, i1, j0, j1, k0, k1])

points = CellDatatoPointData(Input=reader)
speed = Calculator(Input=points, ResultArrayName="speed", Function="mag(V)")
wake_points = CellDatatoPointData(Input=wake)
wake_speed = Calculator(Input=wake_points, ResultArrayName="speed", Function="mag(V)")

# speed plane through the body
plane = Slice(Input=speed)
plane.SliceType = "Plane"
plane.SliceType.Origin = centre
plane.SliceType.Normal = [0.0, 0.0, 1.0]

# vortex surfaces
gradient = Gradient(Input=wake_speed)
gradient.ScalarArray = ["POINTS", "V"]
gradient.ComputeQCriterion = 1
gradient.QCriterionArrayName = "Q"
gradient.ResultArrayName = "gradV"
gradient.UpdatePipeline(t_last)
q_max = gradient.PointData["Q"].GetRange()[1]
vortices = Contour(Input=gradient, ContourBy=["POINTS", "Q"],
                   Isosurfaces=[args.qfrac * q_max], ComputeScalars=0)
vortices.PointMergeMethod = "Uniform Binning"

# streamtubes from a ball of seeds upstream of the body
lines = StreamTracer(Input=wake_speed, SeedType="Point Cloud")
lines.Vectors = ["POINTS", "V"]
lines.SeedType.Center = [centre[0] - 1.6 * size, centre[1], centre[2]]
lines.SeedType.Radius = 1.1 * size
lines.SeedType.NumberOfPoints = args.seeds
lines.MaximumStreamlineLength = xmax - xmin
tubes = Tube(Input=lines, Radius=0.013 * size, NumberofSides=12)

# --- look ---------------------------------------------------------------------------------------
view = CreateView("RenderView")
view.ViewSize = args.resolution
view.OrientationAxesVisibility = 0
view.UseColorPaletteForBackground = 0
view.BackgroundColorMode = "Gradient"
view.Background = [0.11, 0.12, 0.15]
view.Background2 = [0.30, 0.32, 0.38]
view.UseFXAA = 1
if args.raytrace:
    view.EnableRayTracing = 1
    view.BackEnd = "OSPRay raycaster"
    view.Shadows = 1
    view.AmbientSamples = 2
    view.SamplesPerPixel = 4

speed.UpdatePipeline(t_last)
vmax = args.vmax or 0.9 * speed.PointData["speed"].GetRange()[1]
lut = GetColorTransferFunction("speed")
lut.ApplyPreset("Inferno (matplotlib)", True)
lut.AutomaticRescaleRangeMode = "Never"

def show(source, color_by=None, **props):
    rep = Show(source, view)
    if color_by:
        ColorBy(rep, ("POINTS", color_by))
        rep.LookupTable = lut
    else:
        rep.ColorArrayName = ["POINTS", ""]
    for key, value in props.items():
        setattr(rep, key, value)
    return rep

"body" in layers and show(body, AmbientColor=[0.78, 0.79, 0.82], DiffuseColor=[0.78, 0.79, 0.82],
     Specular=0.5, SpecularPower=40.0)
"plane" in layers and show(plane, "speed", Opacity=1.0)
"vortices" in layers and show(vortices, "speed", Opacity=args.qopacity, Specular=0.3)
"tubes" in layers and show(tubes, "speed", Specular=0.3)
outline = show(Outline(Input=reader), AmbientColor=[0.75, 0.75, 0.8],
               DiffuseColor=[0.75, 0.75, 0.8], Opacity=0.5)

# one colour range for all frames; set after the layers are shown, as colouring a layer by
# the speed rescales the map to the data of the current time
lut.RescaleTransferFunction(0.0, vmax)
GetOpacityTransferFunction("speed").RescaleTransferFunction(0.0, vmax)

bar = GetScalarBar(lut, view)
bar.Title = "|V|"
bar.ComponentTitle = ""
bar.Visibility = 1
bar.WindowLocation = "Any Location"
bar.Position = [0.9, 0.12]
bar.ScalarBarLength = 0.35
bar.TitleColor = bar.LabelColor = [0.9, 0.9, 0.9]
bar.RangeLabelFormat = "%.1f"

clock = AnnotateTime(Format="t = {time:.2f}")
clock_rep = Show(clock, view)
clock_rep.WindowLocation = "Upper Left Corner"
clock_rep.FontSize = 22
clock_rep.Color = [0.9, 0.9, 0.9]

# camera: three-quarter view from upstream, above the plane, looking at the near wake
focal = [centre[0] + 2.5 * size, centre[1], centre[2]]
direction = [-0.55, 0.45, 0.70]
norm = math.sqrt(sum(d * d for d in direction))
distance = 7.5 * size / (2.0 * math.tan(math.radians(15.0)))
Render(view)  # the first render resets the camera: place it afterwards
camera = view.GetActiveCamera()
camera.SetFocalPoint(focal)
camera.SetPosition([f + distance * d / norm for f, d in zip(focal, direction)])
camera.SetViewUp([0.0, 1.0, 0.0])
camera.SetViewAngle(30.0)

# --- frames -------------------------------------------------------------------------------------
frames = args.frames if args.frames is not None else range(len(times))
for n in frames:
    view.ViewTime = times[n]
    Render(view)
    SaveScreenshot(os.path.join(args.out, "frame.%04d.png" % n), view,
                   ImageResolution=args.resolution)
    print("frame %d/%d, t = %.3f" % (n + 1, len(times), times[n]), flush=True)
