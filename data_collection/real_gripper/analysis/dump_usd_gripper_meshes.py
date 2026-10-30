"""Dump the left gripper's visual/collision mesh points from FFW_SG2.usd (what Isaac renders) to compare with the
ROBOTIS rh_p12_rn_a STL meshes. Run (container): /isaac-sim/python.sh data_collection/real_gripper/analysis/dump_usd_gripper_meshes.py
Output: analysis/usd_meshes/<link>__<prim>.npz (points in the link frame, metres, triangle indices), printed summary."""
import os
import numpy as np
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom  # noqa: E402
HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.path.join(HERE, "usd_meshes")
stage = Usd.Stage.Open(os.path.join(HERE, "..", "..", "..", "source/cyclo_lab/data/robots/FFW/FFW_SG2.usd"))
cache = UsdGeom.XformCache()
for prim in stage.Traverse():
    path = str(prim.GetPath())
    if "gripper_l" not in path or not prim.IsA(UsdGeom.Mesh):
        continue
    link = next(p for p in path.split("/") if p.startswith("gripper_l"))
    link_prim = next(a for a in prim.GetPath().GetAncestorsRange() if a.name == link)
    m = UsdGeom.Mesh(prim)
    pts = np.array(m.GetPointsAttr().Get() or [], float)
    if not len(pts):
        continue
    T = np.array(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(link_prim))))
    P = np.c_[pts, np.ones(len(pts))] @ T          # row-vector convention: point in the link frame
    counts = np.array(m.GetFaceVertexCountsAttr().Get()); idx = np.array(m.GetFaceVertexIndicesAttr().Get())
    tris, k = [], 0
    for c in counts:
        tris += [[idx[k], idx[k + i], idx[k + i + 1]] for i in range(1, c - 1)]
        k += c
    name = path.split("/")[-1]
    np.savez(os.path.join(OUT, f"{link}__{name}.npz"), pts=P[:, :3], tris=np.array(tris))
    e = P[:, :3].max(0) - P[:, :3].min(0)
    print(f"[USD] {path}  pts {len(pts)}  tris {len(tris)}  extent mm {np.round(e * 1000, 1)}  purpose {UsdGeom.Imageable(prim).GetPurposeAttr().Get()}")
print("[PROBE] done")
app.close()
