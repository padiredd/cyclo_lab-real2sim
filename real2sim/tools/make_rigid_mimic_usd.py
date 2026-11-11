"""Write FFW_BG2_rigid_mimic.usda: FFW_BG2.usd with its gripper mimic joints made rigid.

FFW_BG2.usd couples gripper finger joints 2-4 to joint1 with PhysX mimic joints whose naturalFrequency (1500) and
dampingRatio (5) make the coupling a soft spring; on the light finger links it yields under contact, so the fingers
close unevenly. naturalFrequency = 0 makes PhysX treat the mimic joint as a hard constraint, like the real
RH-P12-RN linkage. The output layer only sublayers FFW_BG2.usd and overrides those attributes.

Also writes FFW_BG2_rigid_mimic_no_finger_collision.usda: the rigid mimic layer plus filtered collision pairs between
the 4 finger links of each gripper, so fingers pushed past each other cannot lock together.
"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import os

from pxr import Sdf, Usd, UsdPhysics

FFW_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "source", "cyclo_lab", "data", "robots", "FFW")
SRC = os.path.abspath(os.path.join(FFW_DIR, "FFW_BG2.usd"))
DST = os.path.abspath(os.path.join(FFW_DIR, "FFW_BG2_rigid_mimic.usda"))
DST_NO_FINGER_COL = os.path.abspath(os.path.join(FFW_DIR, "FFW_BG2_rigid_mimic_no_finger_collision.usda"))
FINGER_LINKS = ("r1", "r2", "l1", "l2")

src_layer = Sdf.Layer.FindOrOpen(SRC)
if os.path.exists(DST):
    os.remove(DST)
stage = Usd.Stage.CreateNew(DST)
stage.GetRootLayer().subLayerPaths.append("./FFW_BG2.usd")
stage.GetRootLayer().defaultPrim = src_layer.defaultPrim
for side in ("l", "r"):
    for j in (2, 3, 4):
        prim = stage.GetPrimAtPath(f"/Root/ffw_bg2_follower/joints/gripper_{side}_joint{j}")
        assert prim.IsValid(), prim
        prim.GetAttribute("physxMimicJoint:rotX:naturalFrequency").Set(0.0)
        prim.GetAttribute("physxMimicJoint:rotX:dampingRatio").Set(0.0)
stage.GetRootLayer().Save()
print("WROTE", DST)
print(open(DST).read())

if os.path.exists(DST_NO_FINGER_COL):
    os.remove(DST_NO_FINGER_COL)
stage = Usd.Stage.CreateNew(DST_NO_FINGER_COL)
stage.GetRootLayer().subLayerPaths.append("./FFW_BG2_rigid_mimic.usda")
stage.GetRootLayer().defaultPrim = src_layer.defaultPrim
for side in ("l", "r"):
    arm = "left_arm" if side == "l" else "right_arm"
    links = [f"/Root/ffw_bg2_follower/{arm}/gripper_{side}_rh_p12_rn_{n}" for n in FINGER_LINKS]
    for i, link in enumerate(links):
        prim = stage.GetPrimAtPath(link)
        assert prim.IsValid(), link
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(links[i + 1:])
stage.GetRootLayer().Save()
print("WROTE", DST_NO_FINGER_COL)
print(open(DST_NO_FINGER_COL).read())
app.close()
