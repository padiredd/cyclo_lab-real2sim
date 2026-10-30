"""List the prims (and mesh sizes) under the left wrist link in the sim robot, to find the wrist camera housing mesh.
Run: data_collection/analysis/run_probe.sh 4 data_collection/can_tray/analysis/list_link7_prims.py list_link7"""
import os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True).app
from pxr import Usd, UsdGeom
from scene import PickCubeScene
scene = PickCubeScene(1, "cuda:0")
stage = scene.unwrapped.sim.stage
root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
    path = str(p.GetPath())
    if "arm_l_link7" in path or "gripper_l" in path:
        extra = f" mesh {len(UsdGeom.Mesh(p).GetPointsAttr().Get() or [])} pts" if p.IsA(UsdGeom.Mesh) else ""
        if p.IsA(UsdGeom.Mesh) or path.count("/") <= 9:
            print(f"[PROBE] {path.split('Robot/')[-1]} [{p.GetTypeName()}]{' (instance)' if p.IsInstance() else ''}{extra}")
print("[PROBE] done", flush=True); os._exit(0)
