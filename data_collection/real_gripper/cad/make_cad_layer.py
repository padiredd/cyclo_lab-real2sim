"""Put ROBOTIS's official RH-P12-RN CAD (step_meshes/, from step_to_meshes.py) on the SG2's grippers as their visuals.

FFW_SG2.usd's gripper visuals are ROBOTIS's simplified meshes (each side's linkage one filled plate). This writes
    rh_p12_rn_cad.usda           the CAD solids merged per sim link and look: /cad_base, /cad_r1, /cad_r2, /cad_l1, /cad_l2
                                 (millimetres, in each link's frame, so they sit under the USD's 0.001-scaled visuals Xforms)
    FFW_SG2_cad_gripper.usda     ../FFW_SG2_rigid_mimic.usda with every gripper visual mesh hidden and the CAD referenced in
                                 its place (collisions, joints and drives unchanged; no separate pads: the CAD has them)

STEP frame (Creo, fully open): X across the fingers, Y up the fingers (tips at 68.3), Z through the 26 mm finger
width; the plate with two screws is on -Z. Gripper base frame: x = -Z (plate toward the wrist camera, as in the user's
photo), y = -X (the r fingers at +y), z = Y + 48 (flange bottom at 0). The URDF pivots land on the CAD's pins: r1 at
(y 8, z 48) = STEP (-8, 0), r2 at (57.36, 76.5) = STEP pin (-57.4, 28.5).

Part -> link (STEP coordinates, per side by the sign of X):
  base: the body, the internal crank and its pins (bbox centre Y < -10)
  r1/l1: the two collinear driving-bar pieces and their pin
  r2/l2: everything at |X| >= 53 (finger, finger block, rubber face, plate, pins, screws)
  rbar/lbar: the outer bar, its own link hinged on the finger's lower pin C (STEP (|X| 68.1, Y 17.66)) by a new
         revolute joint (gripper_<side>_joint5 on the r finger, joint6 on the l finger) that mimics joint1 with gearing
         OUTER_BAR_GEARING, fitted so the bar's lower end stays on the housing's lower pin B (|X| 42.65, Y -24.96) to
         within 2 deg over the stroke. (The real lower end rides a hidden crank; the CAD alone does not fix its pivot,
         and a bar pinned to the housing would jam the finger, so this is the closest rigid model.)
Looks: pins/screws and the pad plate silver, the 2 mm rubber face matte black, the rest black anodised.
Run (host): python3 data_collection/real_gripper/cad/make_cad_layer.py   (then use --robot sg2 --cad_gripper)
"""
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
MESHES = os.path.join(HERE, "step_meshes")
LINKS = {"base": (0.0, 0.0, 0.0), "r1": (0.0, 8.0, 48.0), "r2": (0.0, 57.3634, 76.5),
         "l1": (0.0, -8.0, 48.0), "l2": (0.0, -57.3634, 76.5),
         "rbar": (0.0, 68.1, 65.66), "lbar": (0.0, -68.1, 65.66)}   # link origins in the base frame, mm (robot.urdf; bars at pin C)
OUTER_BAR_GEARING = 0.8488   # outer bar angle about C per rad of joint1 (least-squares fit, max error 1.95 deg over 0..1.1)
BAR_C_IN_FINGER = (0.0, 0.010737, -0.010840)   # pin C in the r finger link frame, m (mirror y for the l finger)
# world poses of the finger links (FFW_SG2.usd) and of link7, for the new bar bodies: {gripper side: (link7 y, finger r2 y, l2 y)}
LINK7_WORLD = {"l": (-0.0199, 0.2275, 0.7901), "r": (-0.0199, -0.2275, 0.7901)}
FINGER_Z, FINGER_DY = 0.6356, 0.0573634
LOOKS = {"Black": dict(color=(0.02, 0.02, 0.02), metallic=0.2, roughness=0.45),
         "Rubber": dict(color=(0.015, 0.015, 0.015), metallic=0.0, roughness=0.9),
         "Silver": dict(color=(0.62, 0.62, 0.64), metallic=0.9, roughness=0.3)}
# robot side -> (link7, gripper scope)
SIDES = {"l": ("arm_l_link7", "left_gripper"), "r": ("arm_r_link7", "right_gripper")}


def load(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def to_base(v):
    """STEP mm -> gripper base frame mm."""
    return np.stack([-v[..., 2], -v[..., 0], v[..., 1] + 48.0], -1)


def classify(p, body_file):
    lo, hi = np.array(p["bbox_min"]), np.array(p["bbox_max"])
    c, size = (lo + hi) / 2, hi - lo
    side = "r" if c[0] < 0 else "l"   # base y = -X
    if p["file"] == body_file or c[1] < -10:
        link = "base"
    elif abs(size[0] - 33.5) < 1.0 and lo[1] < -25:
        link = side + "bar"
    elif min(abs(lo[0]), abs(hi[0])) >= 53:
        link = side + "2"
    else:
        link = side + "1"
    if p["triangles"] in (532, 2012) or (abs(size[0] - 4.0) < 0.1 and lo[1] > 48):
        look = "Silver"     # pins, screws, the pad's metal plate
    elif abs(size[0] - 2.0) < 0.1 and lo[1] > 48:
        look = "Rubber"     # the pad's grip face
    else:
        look = "Black"
    return link, look


def mesh_prim(name, look, tris, indent):
    p = " " * indent
    pts = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in tris.reshape(-1, 3))
    n = len(tris)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    return (f'{p}def Mesh "{name}" (\n{p}    prepend apiSchemas = ["MaterialBindingAPI"]\n{p})\n{p}{{\n'
            f"{p}    uniform bool doubleSided = 1\n"
            f"{p}    float3[] extent = [({lo[0]:.4f}, {lo[1]:.4f}, {lo[2]:.4f}), ({hi[0]:.4f}, {hi[1]:.4f}, {hi[2]:.4f})]\n"
            f"{p}    int[] faceVertexCounts = [{', '.join(['3'] * n)}]\n"
            f"{p}    int[] faceVertexIndices = [{', '.join(str(i) for i in range(3 * n))}]\n"
            f"{p}    point3f[] points = [{pts}]\n"
            f'{p}    uniform token subdivisionScheme = "none"\n'
            f"{p}    rel material:binding = <../Looks/{look}>\n{p}}}\n")


def material(root, name, m, indent):
    p = " " * indent
    c = m["color"]
    return (f'{p}def Material "{name}"\n{p}{{\n'
            f"{p}    token outputs:surface.connect = </{root}/Looks/{name}/Shader.outputs:surface>\n"
            f'{p}    def Shader "Shader"\n{p}    {{\n{p}        uniform token info:id = "UsdPreviewSurface"\n'
            f"{p}        color3f inputs:diffuseColor = ({c[0]}, {c[1]}, {c[2]})\n"
            f'{p}        float inputs:metallic = {m["metallic"]}\n{p}        float inputs:roughness = {m["roughness"]}\n'
            f"{p}        token outputs:surface\n{p}    }}\n{p}}}\n")


def main():
    parts = json.load(open(os.path.join(MESHES, "parts.json")))
    body_file = max(parts, key=lambda p: p["triangles"])["file"]
    groups = {}
    for p in parts:
        link, look = classify(p, body_file)
        tris = to_base(load(os.path.join(MESHES, p["file"]))) - np.array(LINKS[link])
        groups.setdefault(link, {}).setdefault(look, []).append(tris)
        print(f"{p['file']:18s} -> {link:4s} {look}")

    out = ['#usda 1.0\n(\n    doc = "ROBOTIS RH-P12-RN CAD (RH-P12-RN.stp, 2021-09-01) per sim link, mm, link frames; '
           'generated by make_cad_layer.py"\n)\n']
    for link, looks in groups.items():
        root = f"cad_{link}"
        body = "".join(mesh_prim(look.lower(), look, np.concatenate(t), 4) for look, t in looks.items())
        mats = "".join(material(root, n, m, 8) for n, m in LOOKS.items() if n in looks)
        out.append(f'def Xform "{root}"\n{{\n{body}    def Scope "Looks"\n    {{\n{mats}    }}\n}}\n\n')
        all_t = np.concatenate([np.concatenate(t) for t in looks.values()]).reshape(-1, 3)
        print(f"{root}: {sum(len(np.concatenate(t)) for t in looks.values())} tris, link-frame bbox mm "
              f"{all_t.min(0).round(1)} .. {all_t.max(0).round(1)}")
    with open(os.path.join(HERE, "rh_p12_rn_cad.usda"), "w") as f:
        f.write("".join(out))

    def bar_body(side, finger, name, jname, gearing, indent):
        """A rigid body for an outer bar at pin C of a finger, plus its mimic revolute joint to that finger."""
        p = " " * indent
        sgn = 1.0 if finger == "r2" else -1.0
        y = LINK7_WORLD[side][1] - sgn * FINGER_DY - sgn * BAR_C_IN_FINGER[1]
        z = FINGER_Z - BAR_C_IN_FINGER[2]
        body = (f'{p}def Xform "{name}" (\n{p}    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n{p})\n{p}{{\n'
                f"{p}    float3 physics:centerOfMass = (0, {-sgn * 0.0127:.4f}, -0.0213)\n"
                f"{p}    float3 physics:diagonalInertia = (0.000001, 0.000001, 0.000001)\n{p}    float physics:mass = 0.01\n"
                f'{p}    quatd xformOp:orient = (0, -1, 0, 0)\n{p}    double3 xformOp:scale = (1, 1, 1)\n'
                f"{p}    double3 xformOp:translate = ({LINK7_WORLD[side][0]}, {y:.7f}, {z:.7f})\n"
                f'{p}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n'
                f'{p}    def Xform "visuals"\n{p}    {{\n{p}        def Xform "cad" (\n'
                f'{p}            prepend references = @./rh_p12_rn_cad.usda@</cad_{"rbar" if finger == "r2" else "lbar"}>\n'
                f"{p}        )\n{p}        {{\n{p}            double3 xformOp:scale = (0.001, 0.001, 0.001)\n"
                f'{p}            uniform token[] xformOpOrder = ["xformOp:scale"]\n{p}        }}\n{p}    }}\n{p}}}\n')
        art = "/Root/ffw_sg2_follower"
        scope = SIDES[side][1]
        joint = (f'{p}def PhysicsRevoluteJoint "{jname}" (\n{p}    prepend apiSchemas = ["PhysxJointAPI", "PhysxMimicJointAPI:rotX"]\n'
                 f"{p})\n{p}{{\n{p}    uniform token physics:axis = \"X\"\n"
                 f"{p}    rel physics:body0 = <{art}/{scope}/gripper_{side}_rh_p12_rn_{finger}>\n"
                 f"{p}    rel physics:body1 = <{art}/{scope}/{name}>\n"
                 f"{p}    point3f physics:localPos0 = (0, {sgn * BAR_C_IN_FINGER[1]:.6f}, {BAR_C_IN_FINGER[2]:.6f})\n"
                 f"{p}    point3f physics:localPos1 = (0, 0, 0)\n{p}    quatf physics:localRot0 = (1, 0, 0, 0)\n"
                 f"{p}    quatf physics:localRot1 = (1, 0, 0, 0)\n{p}    float physics:lowerLimit = -70\n{p}    float physics:upperLimit = 70\n"
                 f"{p}    float physxMimicJoint:rotX:gearing = {gearing}\n{p}    float physxMimicJoint:rotX:offset = 0\n"
                 f"{p}    float physxMimicJoint:rotX:naturalFrequency = 0\n{p}    float physxMimicJoint:rotX:dampingRatio = 0\n"
                 f"{p}    rel physxMimicJoint:rotX:referenceJoint = <{art}/joints/gripper_{side}_joint1>\n{p}}}\n")
        return body, joint

    def cad_over(name, ref, indent):
        p = " " * indent
        return (f'{p}over "{name}"\n{p}{{\n{p}    over "mesh"\n{p}    {{\n{p}        token visibility = "invisible"\n'
                f'{p}    }}\n{p}    def Xform "cad" (\n{p}        prepend references = @./rh_p12_rn_cad.usda@</{ref}>\n'
                f"{p}    )\n{p}    {{\n{p}    }}\n{p}}}\n")

    body, joints = "", ""
    for side, (link7, scope) in SIDES.items():
        body += (f'    over "{link7}"\n    {{\n        over "visuals"\n        {{\n'
                 + cad_over("base", "cad_base", 12) + "        }\n    }\n")
        body += f'    over "{scope}"\n    {{\n'
        for lk in ("r1", "r2", "l1", "l2"):
            body += (f'        over "gripper_{side}_rh_p12_rn_{lk}"\n        {{\n            over "visuals"\n'
                     f"            {{\n" + cad_over(lk, f"cad_{lk}", 16) + "            }\n        }\n")
        # PhysX mimic: q_joint + gearing * q_ref = 0; the r bar turns +gearing*q1 about x, the l bar the mirror
        for finger, name, jname, g in (("r2", f"gripper_{side}_outer_bar_r", f"gripper_{side}_joint5", -OUTER_BAR_GEARING),
                                       ("l2", f"gripper_{side}_outer_bar_l", f"gripper_{side}_joint6", OUTER_BAR_GEARING)):
            b, j = bar_body(side, finger, name, jname, g, 8)
            body += b
            joints += j
        body += "    }\n"
    body += f'    over "joints"\n    {{\n{joints}    }}\n'
    text = ('#usda 1.0\n(\n    defaultPrim = "Root"\n    subLayers = [\n        @../FFW_SG2_rigid_mimic.usda@\n    ]\n)\n\n'
            "# Generated by cad/make_cad_layer.py: ROBOTIS RH-P12-RN CAD visuals on both SG2 grippers.\n"
            f'over "Root"\n{{\n    over "ffw_sg2_follower"\n    {{\n{body.replace(chr(10) + "    ", chr(10) + "        ")[4:]}'
            "    }\n}\n")
    with open(os.path.join(HERE, "FFW_SG2_cad_gripper.usda"), "w") as f:
        f.write(text)
    print("wrote rh_p12_rn_cad.usda, FFW_SG2_cad_gripper.usda")


if __name__ == "__main__":
    main()
