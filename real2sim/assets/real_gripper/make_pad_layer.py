"""Write the robot layers for the real-gripper scene (all next to this script):
    FFW_BG2_rev1_pads.usda    FFW_BG2_rigid_mimic.usda (the env's BG2) + RH-P12-RN(A) Rev 1 fingertip pads
    FFW_SG2_rigid_mimic.usda  FFW_SG2.usd (the real robot, ffw_sg2_follower) with the same rigid mimic joints as BG2's:
                              joints 2-4 follow joint1 exactly (naturalFrequency 0), only joint1 is driven
    FFW_SG2_rev1_pads.usda    FFW_SG2_rigid_mimic.usda + the pads

The finger mesh in the robot USD (ROBOTIS ffw_description rh_p12_rn_a/r2.stl, l2.stl) is the Rev 0 finger. The real
gripper is Rev 1: the same finger with a pad bonded to the inner face of the tip, a metal plate (silver edge) under a dark
grip face (docs.robotis.com/docs/systems/rh_p12_rn, Hardware Revision History). The stroke went from 109 to 106 mm, so
each pad stands 1.5 mm proud of the Rev 0 inner face.

Finger link frame (measured from the meshes in both USDs, analysis/probe_usd_layout.py; the same for r2/l2 of both
arms and both robots up to the sign of y): the origin is the
pivot to link 1, +z runs to the fingertip (z 0.040), the tip's inner face is flat at |y| = 3.9 mm for z 20-40 mm and
faces the other finger (-y on r2, +y on l2), the finger is 26 mm wide along x.

Each pad = two boxes with collision, children of the finger link (so they move and collide with it):
  plate: starts inside the finger (hidden) and stands PLATE_PROUD past the inner face; silver
  face:  FACE_THICK on top of the plate; dark grey
Sizes are estimates from the ROBOTIS stroke change and the user's photo; measure a real pad and edit the constants.

Run (host python, no dependencies), then use with collect.py / rollout_policy.py --rev1_pads [--robot sg2]:
    python3 real2sim/assets/real_gripper/make_pad_layer.py
"""
import math
import os

HERE = os.path.dirname(os.path.realpath(__file__))
FFW = "../../../source/cyclo_lab/data/robots/FFW"   # relative to HERE (real2sim/assets/real_gripper)

INNER_FACE = 0.0039   # m, |y| of the Rev 0 tip's inner face in the finger link frame
EMBED = 0.0029        # m, how far the plate reaches back into the finger (hidden; keeps the box one solid piece)
PLATE_PROUD = 0.0010  # m, silver plate past the inner face
FACE_THICK = 0.0005   # m, dark grip face on the plate; PLATE_PROUD + FACE_THICK = 1.5 mm (stroke 109 -> 106 mm)
WIDTH = 0.024         # m along x (finger 26 mm)
Z0, Z1 = 0.020, 0.0405  # m along the finger: from the notch step to 0.5 mm past the tip
SILVER = dict(color=(0.55, 0.55, 0.57), metallic=0.9, roughness=0.35)
DARK = dict(color=(0.03, 0.03, 0.03), metallic=0.0, roughness=0.7)

# robot -> (articulation prim under /Root, scope holding each gripper's finger links)
ROBOTS = {"bg2": ("ffw_bg2_follower", {"l": "left_arm", "r": "right_arm"}),
          "sg2": ("ffw_sg2_follower", {"l": "left_gripper", "r": "right_gripper"})}
# finger link -> sign of y toward the other finger (same in both robots)
FINGERS = {"rh_p12_rn_r2": -1, "rh_p12_rn_l2": 1}


def box(name, look, y0, y1, indent):
    """A unit cube scaled to the box spanning |y| y0..y1 (toward the other finger), WIDTH x (Z1 - Z0)."""
    p = " " * indent
    return (f'{p}def Cube "{name}" (\n{p}    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n{p})\n'
            f"{p}{{\n{p}    double size = 1\n{p}    float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]\n"
            f"{p}    rel material:binding = </Root/Rev1PadLooks/{look}>\n"
            f"{p}    double3 xformOp:translate = (0, {(y0 + y1) / 2:.5f}, {(Z0 + Z1) / 2:.5f})\n"
            f"{p}    float3 xformOp:scale = ({WIDTH:.5f}, {abs(y1 - y0):.5f}, {Z1 - Z0:.5f})\n"
            f'{p}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n{p}}}\n')


def material(name, m):
    c = m["color"]
    return f'''        def Material "{name}"
        {{
            token outputs:surface.connect = </Root/Rev1PadLooks/{name}/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({c[0]}, {c[1]}, {c[2]})
                float inputs:metallic = {m["metallic"]}
                float inputs:roughness = {m["roughness"]}
                token outputs:surface
            }}
        }}
'''


def pads(robot):
    art, scopes = ROBOTS[robot]
    body = ""
    for side, scope in scopes.items():
        body += f'        over "{scope}"\n        {{\n'
        for finger, s in FINGERS.items():
            face0 = s * INNER_FACE
            plate = box("plate", "Silver", face0 - s * EMBED, face0 + s * PLATE_PROUD, 20)
            face = box("face", "Dark", face0 + s * PLATE_PROUD, face0 + s * (PLATE_PROUD + FACE_THICK), 20)
            body += (f'            over "gripper_{side}_{finger}"\n            {{\n                def Xform "rev1_pad"\n'
                     f"                {{\n{plate}{face}                }}\n            }}\n")
        body += "        }\n"
    return (f'over "Root"\n{{\n    over "{art}"\n    {{\n{body}    }}\n\n'
            f'    def Scope "Rev1PadLooks"\n    {{\n' + material("Silver", SILVER) + material("Dark", DARK) + "    }\n}\n")


# The real gripper closes to 1.135 rad (joint1 in the real recordings; the ROBOTIS URDF and FFW_SG2.usd stop it at 1.10,
# which left the sim's rim pinch on the cup sitting on the joint stop: replay_test, 2026-11-17). 2026-11-18: the SG2
# layer moves the closing limit of finger joints 1-4 (all follow joint1 1:1) to this value. None = the USD's 1.10.
SG2_GRIPPER_UPPER_RAD = 1.135


def rigid_mimic(robot, upper_rad=None):
    """Joints 2-4 of each gripper follow joint1 rigidly (the env's FFW_BG2_rigid_mimic.usda does this for BG2);
    upper_rad: closing limit of finger joints 1-4 (USD limits are in degrees)."""
    art = ROBOTS[robot][0]
    lim = "" if upper_rad is None else f"                float physics:upperLimit = {math.degrees(upper_rad):.4f}\n"
    joints = "".join(f'            over "gripper_{side}_joint{j}"\n            {{\n'
                     + ("" if j == 1 else f"                float physxMimicJoint:rotX:dampingRatio = 0\n"
                                          f"                float physxMimicJoint:rotX:naturalFrequency = 0\n")
                     + lim + "            }\n"
                     for side in "lr" for j in ((1, 2, 3, 4) if upper_rad is not None else (2, 3, 4)))
    return f'over "Root"\n{{\n    over "{art}"\n    {{\n        over "joints"\n        {{\n{joints}        }}\n    }}\n}}\n'


def write(name, sublayer, note, body):
    text = (f'#usda 1.0\n(\n    defaultPrim = "Root"\n    subLayers = [\n        @{sublayer}@\n    ]\n)\n\n'
            f"# Generated by make_pad_layer.py: {note}\n{body}")
    with open(os.path.join(HERE, name), "w") as f:
        f.write(text)
    print("wrote", os.path.join(HERE, name))


def main():
    note = "RH-P12-RN(A) Rev 1 fingertip pads on the Rev 0 finger meshes."
    write("FFW_BG2_rev1_pads.usda", f"{FFW}/FFW_BG2_rigid_mimic.usda", note, pads("bg2"))
    write("FFW_SG2_rigid_mimic.usda", f"{FFW}/FFW_SG2.usd", "rigid gripper mimic joints, as FFW_BG2_rigid_mimic.usda; "
          f"finger joints 1-4 close to {SG2_GRIPPER_UPPER_RAD} rad (the real gripper).",
          rigid_mimic("sg2", SG2_GRIPPER_UPPER_RAD))
    write("FFW_SG2_rev1_pads.usda", "./FFW_SG2_rigid_mimic.usda", note, pads("sg2"))


if __name__ == "__main__":
    main()
