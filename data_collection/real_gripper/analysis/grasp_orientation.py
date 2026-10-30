"""Gripper orientation at the grasp in uploaded MCAP demos, by forward kinematics on the real robot's URDF (urdf_fk.py):
for each episode, the left-arm leader command at the first tick the gripper command reaches the close value, and the
tilt of the approach axis from straight down and the finger axis from level. Also prints arm joint5's range.
Run (host): data_local/.tools_venv/bin/python data_collection/real_gripper/analysis/grasp_orientation.py <dir with <i>/<i>_0.mcap> ...
"""
import os
import sys

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from urdf_fk import URDF, link_pose, load, metrics  # noqa: E402

joints = load(URDF)
for root in sys.argv[1:]:
    print(f"== {root}")
    for i in sorted(int(d) for d in os.listdir(root) if d.isdigit()):
        r = make_reader(open(f"{root}/{i}/{i}_0.mcap", "rb"), decoder_factories=[DecoderFactory()])
        L = np.array([m.points[0].positions for _, _, _, m in r.iter_decoded_messages(
            topics=["/leader/joint_trajectory_command_broadcaster_left/joint_trajectory"])])
        k = int(np.argmax(L[:, 7] > 0.78))
        q = {f"arm_l_joint{j + 1}": L[k, j] for j in range(7)}
        q.update({"gripper_l_joint1": 0.2577, "lift_joint": -0.0852})
        m = metrics(*(link_pose(joints, l, q) for l in ("arm_l_link7", "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l2")))
        print(f"  ep {i}: grasp joints {np.round(L[k, :7], 3)}  tilt {m['tilt_deg']:5.1f} deg  finger axis "
              f"{m['finger_axis_from_level_deg']:5.1f} deg off level  joint5 {L[:, 4].min():.2f}..{L[:, 4].max():.2f}")
