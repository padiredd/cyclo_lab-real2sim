"""Turn ROBOTIS real recordings (Cyclo Intelligence MCAP episodes) into one episode.npz each for the replay test.

Every recorded stream goes onto one clock, seconds from the episode's first /joint_states message:
  js_t (N,)            /joint_states time (100 Hz)
  js_q, js_v, js_eff   (N, 19) measured position, velocity, effort of STATE_JOINTS (arms, grippers, head, lift);
                       gripper effort is the Dynamixel present current (~660 while squeezing an object)
  cmd_t (M,), cmd_q (M, 16)  leader commands (what the follower was told to do, 100 Hz) for ACTION_JOINTS
                       (arm_l 1-7, gripper_l, arm_r 1-7, gripper_r); the two leader topics are put on the left one's times
  <cam>_t (F,)         frame times of cam_left_head, cam_left_wrist, cam_right_wrist (30 fps)
plus the dataset/episode names and the per-camera video paths.

Clocks: /joint_states and the cameras carry robot header stamps; the leader topics carry none (stamp 0), so they are
placed by their recorder log time, shifted by the median (log time - header stamp) of /joint_states.

Usage (host, replay-tools venv: numpy pyarrow mcap mcap-ros2-support):
    python real2sim/replay_test/extract.py <dataset_dir> <out_dir> [episode ...]
    # <dataset_dir>/<i>/<i>_0.mcap + videos/<i>_0/*.mp4  ->  <out_dir>/ep<i>/episode.npz
"""
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

STATE_JOINTS = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
                + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
                + ["head_joint1", "head_joint2", "lift_joint"])
ACTION_JOINTS = STATE_JOINTS[:16]
CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
LEADER = {side: f"/leader/joint_trajectory_command_broadcaster_{side}/joint_trajectory" for side in ("left", "right")}


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def read_mcap(path):
    js = {"log": [], "stamp": [], "q": [], "v": [], "eff": []}
    cmd = {side: {"log": [], "q": []} for side in LEADER}
    js_names, cmd_names = None, {}
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, message, msg in reader.iter_decoded_messages(topics=["/joint_states", *LEADER.values()]):
            if channel.topic == "/joint_states":
                js_names = js_names or list(msg.name)
                assert list(msg.name) == js_names, "joint order changed within the episode"
                js["log"].append(message.log_time)
                js["stamp"].append(stamp_ns(msg.header))
                js["q"].append(msg.position)
                js["v"].append(msg.velocity)
                js["eff"].append(msg.effort)
            else:
                side = "left" if channel.topic == LEADER["left"] else "right"
                cmd_names[side] = list(msg.joint_names)
                cmd[side]["log"].append(message.log_time)
                cmd[side]["q"].append(msg.points[-1].positions)
    return js, js_names, cmd, cmd_names


def extract(ep_dir, index, out_dir, dataset):
    js, js_names, cmd, cmd_names = read_mcap(os.path.join(ep_dir, f"{index}_0.mcap"))
    order = np.argsort(js["stamp"])
    stamp = np.array(js["stamp"], dtype=np.int64)[order]
    log_minus_stamp = np.array(js["log"], dtype=np.int64)[order] - stamp
    offset = int(np.median(log_minus_stamp))           # recorder clock - robot clock (ns)
    t0 = stamp[0]
    cols = [js_names.index(n) for n in STATE_JOINTS]
    out = {
        "js_t": (stamp - t0) * 1e-9,
        "js_q": np.array(js["q"])[order][:, cols],
        "js_v": np.array(js["v"])[order][:, cols],
        "js_eff": np.array(js["eff"])[order][:, cols],
    }
    # leader commands: both sides onto the left side's times
    t_side, q_side = {}, {}
    for side in LEADER:
        o = np.argsort(cmd[side]["log"])
        t_side[side] = (np.array(cmd[side]["log"], dtype=np.int64)[o] - offset - t0) * 1e-9
        q = np.array(cmd[side]["q"])[o]
        names = cmd_names[side]
        short = side[0]
        q_side[side] = q[:, [names.index(n) for n in ACTION_JOINTS if n.startswith(("arm_" + short, "gripper_" + short))]]
    cmd_t = t_side["left"]
    right_on_left = np.stack([np.interp(cmd_t, t_side["right"], q_side["right"][:, k])
                              for k in range(q_side["right"].shape[1])], axis=1)
    out["cmd_t"], out["cmd_q"] = cmd_t, np.concatenate([q_side["left"], right_on_left], axis=1)
    vdir = os.path.join(ep_dir, "videos", f"{index}_0")
    vdir = vdir if os.path.isdir(vdir) else os.path.join(ep_dir, "videos")
    videos = {}
    for cam in CAMERAS:
        stamps = pq.read_table(os.path.join(vdir, f"{cam}_timestamps.parquet")).column("header_stamp_ns").to_numpy()
        out[f"{cam}_t"] = (stamps.astype(np.int64) - t0) * 1e-9
        videos[cam] = os.path.abspath(os.path.join(vdir, f"{cam}.mp4"))
    meta = {"dataset": dataset, "episode": index, "videos": videos, "state_joints": STATE_JOINTS,
            "action_joints": ACTION_JOINTS,
            "clock_offset_spread_ms": float(np.percentile(log_minus_stamp, 95) - np.percentile(log_minus_stamp, 5)) * 1e-6}
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "episode.npz"), meta=json.dumps(meta), **out)
    g = out["cmd_q"][:, ACTION_JOINTS.index("gripper_l_joint1")]
    print(f"{dataset} ep {index}: {out['js_t'][-1]:.1f} s, {len(out['js_t'])} joint states, {len(cmd_t)} commands "
          f"(first {cmd_t[0]:+.3f} s), {len(out['cam_left_wrist_t'])} wrist frames (first {out['cam_left_wrist_t'][0]:+.3f} s), "
          f"gripper_l cmd max {g.max():.2f}, clock jitter {meta['clock_offset_spread_ms']:.1f} ms")


if __name__ == "__main__":
    root, out_root = sys.argv[1], sys.argv[2]
    dataset = os.path.basename(os.path.normpath(root))
    wanted = [int(e) for e in sys.argv[3:]] or sorted(int(d) for d in os.listdir(root) if d.isdigit())
    for index in wanted:
        extract(os.path.join(root, str(index)), index, os.path.join(out_root, f"ep{index}"), dataset)
