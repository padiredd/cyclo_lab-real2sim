"""Isaac side of the wrist check: put the left arm of the pick-cube scene's robot at each configuration in
wrist_fk_configs.json (one env per configuration), read link7 and the finger links, and print the same metrics as
urdf_fk.py (base_link frame) plus the differences to the URDF result (wrist_fk_urdf.json, run urdf_fk.py first).
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/real_gripper/analysis/probe_wrist_fk.py wrist_fk --robot sg2'
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--robot", choices=("bg2", "sg2"), default="sg2")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as mu  # noqa: E402

from collect_config import CollectConfig  # noqa: E402
from scene import PickCubeScene  # noqa: E402

sys.path.insert(0, HERE)
from urdf_fk import metrics  # noqa: E402

configs = json.load(open(os.path.join(HERE, "wrist_fk_configs.json")))
urdf = json.load(open(os.path.join(HERE, "wrist_fk_urdf.json")))
cfg = CollectConfig(arm="l")
cfg.scene.robot = a.robot
cfg.scene.head_camera = False
scene = PickCubeScene(len(configs), "cuda:0", cfg.cube, cfg.scene)
r, dev = scene.robot, scene.device
arm = scene.arm_ids["l"]
q = r.data.default_joint_pos.clone()
for i, c in enumerate(configs.values()):
    q[i, arm] = torch.tensor(c["arm_l"], dtype=torch.float32, device=dev)
    q[i, scene.grip_ids["l"]] = c.get("gripper", 0.2577)
lo, hi = r.data.soft_joint_pos_limits[0, arm, 0], r.data.soft_joint_pos_limits[0, arm, 1]
r.write_joint_state_to_sim(q, torch.zeros_like(q))
scene.targets = q.clone()
for _ in range(10):
    scene.step()
bid = {n: r.find_bodies(n)[0][0] for n in ("arm_l_link7", "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l2")}
print("[PROBE] Isaac arm_l limits lo", np.round(lo.cpu().numpy(), 3), "hi", np.round(hi.cpu().numpy(), 3))
for i, (name, c) in enumerate(configs.items()):
    T = {}
    for n, b in bid.items():
        pb, qb = mu.subtract_frame_transforms(r.data.root_pos_w[i:i + 1], r.data.root_quat_w[i:i + 1],
                                              r.data.body_pos_w[i:i + 1, b], r.data.body_quat_w[i:i + 1, b])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = mu.matrix_from_quat(qb)[0].cpu().numpy(), pb[0].cpu().numpy()
        T[n] = M
    # the finger names are swapped on SG2 relative to the URDF's? compare both orders by position
    m = metrics(T["arm_l_link7"], T["gripper_l_rh_p12_rn_r2"], T["gripper_l_rh_p12_rn_l2"])
    u = urdf[name]
    q_now = r.data.joint_pos[i, arm].cpu().numpy()
    dR = np.array(u["link7_R"]).T @ np.array(m["link7_R"])
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    print(f"[PROBE] {name:26s} isaac tilt {m['tilt_deg']:6.2f} / urdf {u['tilt_deg']:6.2f}   finger axis off level isaac "
          f"{m['finger_axis_from_level_deg']:6.2f} / urdf {u['finger_axis_from_level_deg']:6.2f}   link7 pos diff "
          f"{np.linalg.norm(np.array(m['link7']) - np.array(u['link7'])) * 1000:6.1f} mm  rot diff {ang:6.2f} deg   "
          f"finger mid diff {np.linalg.norm(np.array(m['mid']) - np.array(u['mid'])) * 1000:6.1f} mm   "
          f"joint err {np.abs(q_now - np.array(c['arm_l'])).max():.3f}")
print("[PROBE] done")
