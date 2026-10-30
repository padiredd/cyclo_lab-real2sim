"""Print every authored attribute/relationship/schema of the SG2 gripper joints (to clone joint3 for the outer bars).
Run (container): data_collection/analysis/run_probe.sh 4 data_collection/real_gripper/cad/probe_mimic_joints.py rg_mimic"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd  # noqa: E402
stage = Usd.Stage.Open("data_collection/real_gripper/FFW_SG2_rigid_mimic.usda")
for side in "lr":
    for j in (1, 3):
        prim = stage.GetPrimAtPath(f"/Root/ffw_sg2_follower/joints/gripper_{side}_joint{j}")
        print(f"[J] {prim.GetPath()} type {prim.GetTypeName()} schemas {prim.GetAppliedSchemas()}")
        for a in prim.GetAttributes():
            if a.HasAuthoredValue():
                print(f"[J]   {a.GetName()} = {a.Get()}")
        for r in prim.GetRelationships():
            print(f"[J]   rel {r.GetName()} -> {r.GetTargets()}")
for p in ("/Root/ffw_sg2_follower/left_gripper/gripper_l_rh_p12_rn_l1", "/Root/ffw_sg2_follower/right_gripper/gripper_r_rh_p12_rn_r1"):
    prim = stage.GetPrimAtPath(p)
    print(f"[B] {p} schemas {prim.GetAppliedSchemas()}")
    for a in prim.GetAttributes():
        if a.HasAuthoredValue():
            print(f"[B]   {a.GetName()} = {a.Get()}")
print("[PROBE] done")
app.close()
