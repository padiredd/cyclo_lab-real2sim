"""Which prims the scene randomizers need: the table's meshes (instanceable? UV primvars? bound material), and the
light prims with their attributes. Two envs, so per-env paths show.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/analysis/probe_scene_prims.py probe_scene_prims'
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import omni.usd
from pxr import Usd, UsdGeom, UsdLux, UsdShade
from collect_config import BoardConfig, CollectConfig
from scene import PickCubeScene

cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
scene = PickCubeScene(2, "cuda:0", cfg.cube, cfg.scene)
stage = omni.usd.get_context().get_stage()
for env in scene.unwrapped.scene.env_prim_paths:
    root = stage.GetPrimAtPath(f"{env}/Table")
    b = UsdShade.MaterialBindingAPI(root).GetDirectBinding()
    print(f"[PROBE] {root.GetPath()} instanceable={root.IsInstanceable()} bound={b.GetMaterialPath()} "
          f"strength={UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(b.GetBindingRel())}")
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            pvs = [(pv.GetName(), str(pv.GetInterpolation())) for pv in UsdGeom.PrimvarsAPI(m).GetPrimvars()]
            print(f"[PROBE]   mesh {prim.GetPath()} proxy={prim.IsInstanceProxy()} points={len(m.GetPointsAttr().Get())} "
                  f"faces={len(m.GetFaceVertexCountsAttr().Get())} primvars={pvs}")
for prim in stage.Traverse():
    if prim.HasAPI(UsdLux.LightAPI) or "Light" in prim.GetTypeName():
        xf = UsdGeom.Xformable(prim)
        ops = [(op.GetOpName(), op.Get()) for op in xf.GetOrderedXformOps()] if xf else []
        attrs = {a.GetName(): a.Get() for a in prim.GetAttributes() if a.GetName().startswith("inputs:")}
        print(f"[PROBE] light {prim.GetPath()} {prim.GetTypeName()} ops={ops} attrs={attrs}")
print("[PROBE] done")
