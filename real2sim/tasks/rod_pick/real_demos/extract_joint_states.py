"""Extract the recorded joint positions (/joint_states) of ROBOTIS episodes into .npz files for replay_episode.py.

Only /joint_states is read (no leader commands). Times are in seconds from the first left-wrist video frame (its
header stamp), so a replay at time t lines up with the real videos; each camera's frame times are saved too.

Usage (host venv, from the repo root, with mcap, mcap-ros2-support, numpy, pyarrow):
    python real2sim/tasks/rod_pick/real_demos/extract_joint_states.py <episodes_dir>   # <episodes_dir>/<i>/<i>_0.mcap -> <episodes_dir>/<i>/joint_states.npz
"""
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_head", "cam_right_wrist")


def extract(ep_dir, index):
    # videos/ directly, or videos/<i>_0/ as downloaded from the hub
    vdir = os.path.join(ep_dir, "videos", f"{index}_0")
    vdir = vdir if os.path.isdir(vdir) else os.path.join(ep_dir, "videos")
    cam_stamps = {c: pq.read_table(os.path.join(vdir, f"{c}_timestamps.parquet"))
                  .column("header_stamp_ns").to_numpy() for c in CAMERAS}
    t0 = cam_stamps["cam_left_wrist"][0]
    stamps, positions, names = [], [], None
    with open(os.path.join(ep_dir, f"{index}_0.mcap"), "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, _, _, msg in reader.iter_decoded_messages(topics=["/joint_states"]):
            names = names or list(msg.name)
            assert list(msg.name) == names, "joint order changed within the episode"
            stamps.append(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec)
            positions.append(list(msg.position))
    order = np.argsort(stamps)
    js_t = (np.array(stamps)[order] - t0) * 1e-9
    js_q = np.array(positions)[order]
    out = os.path.join(ep_dir, "joint_states.npz")
    np.savez(out, js_t=js_t, js_q=js_q, js_names=np.array(names),
             **{f"{c}_t": (s - t0) * 1e-9 for c, s in cam_stamps.items()})
    g = js_q[:, names.index("gripper_l_joint1")]
    print(f"episode {index}: {len(js_t)} joint states, t {js_t[0]:.3f}..{js_t[-1]:.2f} s, "
          f"left wrist frames {len(cam_stamps['cam_left_wrist'])}, gripper_l max {g.max():.3f}")


if __name__ == "__main__":
    root = sys.argv[1]
    for index in sorted(int(d) for d in os.listdir(root) if d.isdigit()):
        extract(os.path.join(root, str(index)), index)
