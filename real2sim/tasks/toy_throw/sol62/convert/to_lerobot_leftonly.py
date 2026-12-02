"""Convert one chunk of a Sol throw collection (episode_NNNNNN/{obs.npz, meta.json, cam_*.mp4}) to a LeRobot v3 dataset in
the LEFT-ARM-ONLY layout (user 2026-11-26/27: the real right arm has no power; train on the head + left wrist cameras, no
right-arm data):
    observation.state (14): arm_l_joint1-7, gripper_l_joint1, head_joint1-2, lift_joint, linear_x, linear_y, angular_z
    action (8):             arm_l_joint1-7, gripper_l_joint1
    observation.images.rgb.cam_left_head, observation.images.rgb.cam_left_wrist: video, stretched to 240 x 240, 15 fps
Episodes recorded with the full layout (state 22 / action 16, the panda right-arm-down set) are cut to these columns;
episodes recorded with --left_only_record (state 14 / action 8, the yellow-block set) are taken as they are.
Only successful episodes (meta.json success) are converted, in episode order.

    $LEROBOT_ENV/bin/python to_lerobot_leftonly.py --src <chunk dir> --out <dataset dir> --repo_id local/x --task "..."
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

STATE_NAMES = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1", "head_joint1", "head_joint2", "lift_joint",
               "linear_x", "linear_y", "angular_z"])
ACTION_NAMES = STATE_NAMES[:8]
FULL_STATE_IDX = list(range(8)) + list(range(16, 22))      # 22-dim layout: left 0-7, right 8-15, head/lift/base 16-21
CAMERAS = {"observation.images.rgb.cam_left_head": "cam_left_head.mp4",
           "observation.images.rgb.cam_left_wrist": "cam_left_wrist.mp4"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repo_id", required=True)
ap.add_argument("--task", required=True)
ap.add_argument("--resize", type=int, nargs=2, default=(240, 240))
a = ap.parse_args()
if os.path.exists(a.out):
    shutil.rmtree(a.out)
eps = []
for e in sorted(Path(a.src).glob("episode_*")):
    m = json.load(open(e / "meta.json"))
    if m.get("success"):
        eps.append(e)
h, w = a.resize
features = {"observation.state": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES}}
for key in CAMERAS:
    features[key] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
ds = LeRobotDataset.create(a.repo_id, 15, features=features, root=a.out, robot_type="ffw_sg2_rev1_sim", use_videos=True,
                           image_writer_threads=4)
for e in eps:
    d = np.load(e / "obs.npz")
    state, action = d["state"], d["action"]
    if state.shape[1] == 22:
        assert action.shape[1] == 16, action.shape
        state, action = state[:, FULL_STATE_IDX], action[:, :8]
    assert state.shape[1] == 14 and action.shape[1] == 8, (state.shape, action.shape)
    T = len(state)
    videos = {}
    for key, fname in CAMERAS.items():
        v = iio.imread(e / fname)
        assert len(v) >= T, f"{e}/{fname}: {len(v)} frames < {T}"
        videos[key] = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in v[:T]])
    for t in range(T):
        frame = {"observation.state": state[t].astype(np.float32), "action": action[t].astype(np.float32), "task": a.task}
        for key in CAMERAS:
            frame[key] = videos[key][t]
        ds.add_frame(frame)
    ds.save_episode()
    print(f"{e.name}: {T} frames", flush=True)
ds.finalize()
print(f"wrote {len(eps)} episodes to {a.out}", flush=True)
