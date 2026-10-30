"""Print both wrist camera mount chains (xformOps) in FFW_SG2.usd. Run: run_probe.sh 4 <this> rg_rcam"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom  # noqa: E402
stage = Usd.Stage.Open("source/cyclo_lab/data/robots/FFW/FFW_SG2.usd")
for side in "lr":
    for p in (f"/Root/ffw_sg2_follower/arm_{side}_link7", f"/Root/ffw_sg2_follower/arm_{side}_link7/camera_{side}_bottom_screw_frame",
              f"/Root/ffw_sg2_follower/arm_{side}_link7/camera_{side}_bottom_screw_frame/camera_{side}_link",
              f"/Root/ffw_sg2_follower/arm_{side}_link7/camera_{side}_bottom_screw_frame/camera_{side}_link/cam_wrist_{'left' if side == 'l' else 'right'}",
              f"/Root/ffw_sg2_follower/arm_{side}_link7/gripper_{side}_rh_p12_rn_base"):
        prim = stage.GetPrimAtPath(p)
        ops = [(o.GetOpName(), o.Get()) for o in UsdGeom.Xformable(prim).GetOrderedXformOps()] if prim and prim.IsValid() else "MISSING"
        print(f"[P] {p} {ops}")
print("[PROBE] done")
app.close()
