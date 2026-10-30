"""Print the prim layout that matters for the pick-cube scene in FFW_BG2.usd and FFW_SG2.usd: root/arm scopes, the
wrist-camera and head links, finger links (and which side faces the other finger), mimic joints, wheel joints, the
articulation root, and world positions of key links at the authored pose.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/real_gripper/analysis/probe_usd_layout.py usd_layout'"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

ROOT = "/workspace/cyclo_lab/source/cyclo_lab/data/robots/FFW/"
KEY = ("arm_l_link1", "arm_l_link7", "camera_l_link", "camera_r_link", "head_link2", "base_link", "arm_base_link",
       "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l2", "gripper_r_rh_p12_rn_r2", "gripper_r_rh_p12_rn_l2")
for name in ("FFW_BG2.usd", "FFW_SG2.usd"):
    st = Usd.Stage.Open(ROOT + name); xc = UsdGeom.XformCache()
    print(f"===== {name}  defaultPrim {st.GetDefaultPrim().GetPath()}")
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        n, path = p.GetName(), str(p.GetPath())
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            print("  articulation root", path, "type", p.GetTypeName())
        if n in KEY:
            t = np.array(xc.GetLocalToWorldTransform(p)).T[:3, 3]
            print(f"  {n:26s} {path:80s} world {np.round(t, 4)}")
        if p.IsA(UsdPhysics.Joint) and ("gripper_l_joint" in n or "wheel" in n or n in ("lift_joint", "head_joint1")):
            mim = {a.GetName().split(":")[-1]: a.Get() for a in p.GetAttributes() if "physxMimicJoint" in a.GetName()}
            print(f"  joint {path}  {p.GetTypeName()}  mimic {mim}")
        if p.IsA(UsdPhysics.FixedJoint) and "world" in n.lower():
            print("  fixed-to-world joint", path)
    # finger links: mesh extent and the other finger's direction in the link frame
    links = {p.GetName(): p for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies())
             if p.GetName().startswith("gripper_") and p.GetName()[-2:] in ("r2", "l2") and p.IsA(UsdGeom.Xform)
             and p.GetParent().GetName() in ("left_arm", "right_arm", "left_gripper", "right_gripper")}
    for n, lp in sorted(links.items()):
        Ml = np.array(xc.GetLocalToWorldTransform(lp)).T
        other = links[n[:-2] + ("l2" if n.endswith("r2") else "r2")]
        rel = (np.linalg.inv(Ml) @ np.array(xc.GetLocalToWorldTransform(other)).T)[:3, 3]
        pts = []
        for m in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
            if m.IsA(UsdGeom.Mesh) and "/visuals/" in str(m.GetPath()):
                v = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get(), float)
                M = np.linalg.inv(Ml) @ np.array(xc.GetLocalToWorldTransform(m)).T
                pts.append((M @ np.c_[v, np.ones(len(v))].T).T[:, :3])
        v = np.concatenate(pts); tip = v[v[:, 2] > 0.025]
        print(f"  finger {lp.GetPath()}  other finger at {np.round(rel, 4)}  mesh min {np.round(v.min(0), 4)} max {np.round(v.max(0), 4)}"
              f"  tip (z>25mm) y {tip[:, 1].min():.4f}..{tip[:, 1].max():.4f}")
print("[PROBE] done")
