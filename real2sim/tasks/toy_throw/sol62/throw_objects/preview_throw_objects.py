"""Render the yellow block and the blue bowl (data_local/throw_objects) on a grey table from three views -> PNGs.

    python preview_throw_objects.py <asset dir> <out dir>        (Isaac Sim python, GPU)
"""
import os
import sys

ASSETS, OUT = sys.argv[1], sys.argv[2]
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402

os.makedirs(OUT, exist_ok=True)
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
table = UsdGeom.Cube.Define(stage, "/World/table")
table.CreateSizeAttr(1.0)
xf = UsdGeom.Xformable(table.GetPrim())
xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.01))
xf.AddScaleOp().Set(Gf.Vec3f(1.2, 1.0, 0.02))
table.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.30, 0.31)])
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(900.0)
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateIntensityAttr(2500.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(35.0, 25.0, 0.0))


def place(path, usd, pos, yaw=0.0):
    p = stage.DefinePrim(path, "Xform")
    p.GetReferences().AddReference(usd)
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddRotateZOp().Set(float(yaw))


place("/World/bowl", os.path.join(ASSETS, "blue_bowl.usda"), (0.05, 0.0, 0.0), yaw=0.0)
place("/World/block", os.path.join(ASSETS, "yellow_block.usda"), (-0.14, -0.12, 0.01905), yaw=20.0)
place("/World/block2", os.path.join(ASSETS, "yellow_block.usda"), (-0.17, 0.13, 0.0238), yaw=-15.0)
# block2 on its long side face (shows the side hole): rotate 90 deg about x
b2 = UsdGeom.Xformable(stage.GetPrimAtPath("/World/block2"))
b2.AddRotateXOp().Set(90.0)
views = {"front": ((-0.75, 0.0, 0.35), (0.0, 0.0, 0.08)), "side": ((0.05, -0.75, 0.30), (0.0, 0.0, 0.08)),
         "top": ((-0.25, 0.0, 0.80), (0.0, 0.0, 0.0))}
annot = {}
for name, (eye, tgt) in views.items():          # one fixed camera per view, posed before its render product exists
    cam = UsdGeom.Camera.Define(stage, f"/World/cam_{name}")
    cam.CreateFocalLengthAttr(24.0)
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(m.GetInverse())
    rp = rep.create.render_product(f"/World/cam_{name}", (960, 720))
    a_ = rep.AnnotatorRegistry.get_annotator("rgb")
    a_.attach([rp])
    annot[name] = a_
kit = omni.kit.app.get_app()
for _ in range(20):
    kit.update()
for _ in range(6):
    rep.orchestrator.step(rt_subframes=8)
for name, a_ in annot.items():
    img = np.asarray(a_.get_data())[..., :3].astype(np.uint8)
    Image.fromarray(img).save(os.path.join(OUT, f"objects_{name}.png"))
    print(f"[PREVIEW] {name}: mean {img.mean():.1f}", flush=True)
print("[PREVIEW] done", flush=True)
os._exit(0)
