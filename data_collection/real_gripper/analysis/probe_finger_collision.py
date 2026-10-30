"""Finger link collision setup in FFW_SG2.usd / FFW_BG2.usd: collision approximation, mesh points (local, as stored),
the finger mesh prim's transform, and the tip vertices on the inner face.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/real_gripper/analysis/probe_finger_collision.py finger_coll'"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

for name in ("FFW_SG2.usd", "FFW_BG2.usd"):
    st = Usd.Stage.Open("/workspace/cyclo_lab/source/cyclo_lab/data/robots/FFW/" + name)
    print(f"[PROBE] ===== {name}")
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        s = str(p.GetPath())
        if not (p.IsA(UsdGeom.Mesh) and "gripper_l_rh_p12_rn_" in s and s.split("/")[-4][-2:] in ("r2", "l2", "r1")):
            continue
        attrs = {a.GetName(): a.Get() for a in p.GetAttributes() if "physics" in a.GetName().lower() or "approx" in a.GetName().lower()}
        m = UsdGeom.Mesh(p); pts = np.array(m.GetPointsAttr().Get())
        xf = UsdGeom.Xformable(p).GetLocalTransformation()
        par = UsdGeom.Xformable(p.GetParent()).GetLocalTransformation()
        print(f"[PROBE] {s}  n_pts {len(pts)}  apis {p.GetAppliedSchemas()}  {attrs}")
        print(f"[PROBE]    mesh xf scale {np.round(np.linalg.norm(np.array(xf)[:3, :3], axis=1), 5)}  parent xf {np.round(np.array(par)[3, :3], 5)} scale {np.round(np.linalg.norm(np.array(par)[:3, :3], axis=1), 5)}  "
              f"instanceable parent {p.GetParent().IsInstanceable()} proxy {p.IsInstanceProxy()}")
        if s.split("/")[-4].endswith("r2") and "/visuals/" in s:
            tip = pts[pts[:, 2] > 19]
            print(f"[PROBE]    tip pts (z>19): unique y {np.unique(np.round(tip[:, 1], 3))}  z {np.unique(np.round(tip[:, 2], 3))}")
print("[PROBE] done")
