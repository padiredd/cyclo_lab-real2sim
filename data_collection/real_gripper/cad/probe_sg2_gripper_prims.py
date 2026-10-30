"""Print the SG2 USD prims around the left gripper (bodies, visuals, joints) for the CAD visual layer.
Run (container): data_collection/analysis/run_probe.sh 4 data_collection/real_gripper/cad/probe_sg2_gripper_prims.py rg_prims"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
stage = Usd.Stage.Open("data_collection/real_gripper/FFW_SG2_rigid_mimic.usda")
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if ("left_gripper" in p or "gripper_l" in p or "arm_l_link7" in p) and p.count("/") <= 7:
        xf = UsdGeom.Xformable(prim)
        ops = [(o.GetOpName(), o.Get()) for o in xf.GetOrderedXformOps()] if xf else []
        extra = ""
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(prim)
            extra = f" body0 {j.GetBody0Rel().GetTargets()} body1 {j.GetBody1Rel().GetTargets()} pos0 {j.GetLocalPos0Attr().Get()} rot0 {j.GetLocalRot0Attr().Get()} pos1 {j.GetLocalPos1Attr().Get()} rot1 {j.GetLocalRot1Attr().Get()}"
        print(f"[PRIM] {p} {prim.GetTypeName()} {ops}{extra}")
print("[PROBE] done")
app.close()
