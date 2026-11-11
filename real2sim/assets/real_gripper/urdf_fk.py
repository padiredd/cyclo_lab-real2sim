"""Forward kinematics of the real robot's URDF (robot.urdf from a real ROBOTIS episode, ffw_sg2_follower) for the left
arm, to compare with Isaac's FFW_SG2 model (probe_wrist_fk.py) at the same joint angles.

For each joint configuration (wrist_fk_configs.json) prints, in the base_link frame:
  link7 position and rotation, the finger-link midpoint, the approach axis (link7 -> finger midpoint) tilt from straight
  down, and the finger axis (between the two finger links) angle from level.
Run (host): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/urdf_fk.py [robot.urdf]
"""
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
URDF = os.path.join(HERE, "..", "..", "..", "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, q):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


def load(path):
    joints = {}
    for j in ET.parse(path).getroot().findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis")
        mim = j.find("mimic")
        joints[j.find("child").get("link")] = dict(
            name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), xyz=np.array(xyz),
            R=rpy_matrix(*rpy), axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [1, 0, 0],
            mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None)
    return joints


def link_pose(joints, link, q, root="base_link"):
    """4x4 pose of link in the root frame for joint values q {name: value} (mimic joints follow their joint)."""
    T = np.eye(4)
    chain = []
    while link != root:
        j = joints[link]
        chain.append(j)
        link = j["parent"]
    for j in reversed(chain):
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = j["R"], j["xyz"]
        v = q.get(j["name"], 0.0)
        if j["mimic"] is not None:
            m, mult, off = j["mimic"]
            v = q.get(m, 0.0) * mult + off
        M = np.eye(4)
        if j["type"] in ("revolute", "continuous"):
            M[:3, :3] = axis_angle(j["axis"], v)
        elif j["type"] == "prismatic":
            M[:3, 3] = np.asarray(j["axis"], float) * v
        T = T @ A @ M
    return T


def metrics(T7, Tr, Tl):
    mid = (Tr[:3, 3] + Tl[:3, 3]) / 2
    a = mid - T7[:3, 3]
    a /= np.linalg.norm(a)
    f = Tr[:3, 3] - Tl[:3, 3]
    f /= np.linalg.norm(f)
    return dict(tilt_deg=round(math.degrees(math.acos(max(-1, min(1, -a[2])))), 2),
                finger_axis_from_level_deg=round(math.degrees(math.asin(abs(f[2]))), 2),
                approach=np.round(a, 4).tolist(), finger_axis=np.round(f, 4).tolist(), mid=np.round(mid, 4).tolist(),
                link7=np.round(T7[:3, 3], 4).tolist(), link7_R=np.round(T7[:3, :3], 4).tolist())


if __name__ == "__main__":
    joints = load(sys.argv[1] if len(sys.argv) > 1 else URDF)
    configs = json.load(open(os.path.join(HERE, "calibration", "wrist_fk_configs.json")))
    out = {}
    for name, c in configs.items():
        q = {f"arm_l_joint{i + 1}": v for i, v in enumerate(c["arm_l"])}
        q.update({"gripper_l_joint1": c.get("gripper", 0.2577), "lift_joint": c.get("lift", -0.0852)})
        m = metrics(*(link_pose(joints, l, q) for l in ("arm_l_link7", "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l2")))
        out[name] = m
        print(f"{name:28s} tilt {m['tilt_deg']:6.2f} deg  finger axis {m['finger_axis_from_level_deg']:6.2f} deg off level"
              f"  mid {m['mid']}  link7 {m['link7']}")
    json.dump(out, open(os.path.join(HERE, "calibration", "wrist_fk_urdf.json"), "w"), indent=1)
