"""Resample the rod demos' joint_states.npz files (100 Hz /joint_states with joint names, one per episode folder) into the
15 fps 22-dim state layout of the put-blocks-in-bowl tables, so probe_real_grasp.py can measure them the same way.
Action = state (no leader commands in these files). Usage: python convert_joint_states_npz.py <episodes_dir> <out.npz>
"""
import glob
import os
import sys

import numpy as np

ORDER = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"] + [f"arm_r_joint{i + 1}" for i in range(7)]
         + ["gripper_r_joint1", "head_joint1", "head_joint2", "lift_joint"])
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "joint_states.npz"))):
    e = int(os.path.basename(os.path.dirname(f)))
    d = np.load(f)
    names = list(d["js_names"])
    cols = [names.index(n) for n in ORDER]
    t, q = d["js_t"], d["js_q"][:, cols]
    t15 = np.arange(0.0, t[-1], 1 / 15)
    s = np.stack([np.interp(t15, t, q[:, j]) for j in range(q.shape[1])], 1)
    s = np.concatenate([s, np.zeros((len(s), 3))], 1).astype(np.float32)
    out[f"state_{e:03d}"] = s
    out[f"action_{e:03d}"] = s.copy()
np.savez_compressed(sys.argv[2], **out)
print("wrote", sys.argv[2], len(out) // 2, "episodes")
