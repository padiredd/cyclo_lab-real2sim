"""Convert a collected set (collect.py output) into a LeRobot v3.0 dataset with the same features as the real ROBOTIS
datasets the diffusion policies are trained on (pick-blue-cylinder-left-arm-x12-dp-wrist):
    observation.state (22) float32, action (16) float32, observation.images.rgb.cam_left_wrist / cam_right_wrist
    video (3, 424, 240) at 15 fps; optionally observation.images.rgb.cam_left_head (3, 376, 672) with --with_head.
--resize H W stretches every camera to H x W (full view, no crop or pad), the lab's 3-camera recipe (HF
omkarpatil/move-soft-toy-left-dp-cam3-diffusion: all views 240 x 240), since the diffusion policy needs one image shape.
Only successful episodes are converted unless --include_failed. Run where LeRobot is installed, e.g. on lab225:
    PATH=~/miniconda3/envs/lerobot/bin:$PATH python real2sim/tools/to_lerobot.py \
        --src data_local/sim_demos/pick_cube_left --out data_local/lerobot/pick-cube-left-sim --task "pick up the pink cube"
"""
import argparse
import json
import os
import shutil

import cv2
import imageio.v3 as iio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

STATE_NAMES = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
               + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
               + ["head_joint1", "head_joint2", "lift_joint", "linear_x", "linear_y", "angular_z"])
ACTION_NAMES = STATE_NAMES[:16]
CAMERAS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist.mp4",
           "observation.images.rgb.cam_right_wrist": "cam_right_wrist.mp4"}
HEAD = {"observation.images.rgb.cam_left_head": "cam_left_head.mp4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="Dataset root directory (created).")
    ap.add_argument("--repo_id", default="local/pick-cube-sim")
    ap.add_argument("--task", default="pick up the pink cube with the left arm")
    ap.add_argument("--with_head", action="store_true")
    ap.add_argument("--resize", type=int, nargs=2, metavar=("H", "W"), help="Stretch every camera to H x W.")
    ap.add_argument("--include_failed", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_episodes", type=int, default=0, help="Convert only the first N selected episodes (0 = all); used to cut a set at exactly N successes.")
    args = ap.parse_args()
    if os.path.exists(args.out):
        if not args.overwrite:
            raise SystemExit(f"{args.out} exists (use --overwrite)")
        shutil.rmtree(args.out)
    cameras = {**CAMERAS, **(HEAD if args.with_head else {})}
    index = json.load(open(os.path.join(args.src, "index.json")))
    fps = index["config"]["scene"]["fps"]
    episodes = [e for e in index["episodes"] if e["success"] or args.include_failed]
    if args.max_episodes > 0:
        episodes = episodes[:args.max_episodes]
    features = {"observation.state": {"dtype": "float32", "shape": (22,), "names": STATE_NAMES},
                "action": {"dtype": "float32", "shape": (16,), "names": ACTION_NAMES}}
    for key, fname in cameras.items():
        frame = iio.imread(os.path.join(args.src, f"episode_{episodes[0]['episode']:04d}", fname), index=0)
        h, w = args.resize or frame.shape[:2]
        features[key] = {"dtype": "video", "shape": (h, w, 3),
                         "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(args.repo_id, fps, features=features, root=args.out, robot_type="ffw_sg2_rev1_sim",
                               use_videos=True, image_writer_threads=4)
    for e in episodes:
        ep_dir = os.path.join(args.src, f"episode_{e['episode']:04d}")
        d = np.load(os.path.join(ep_dir, "obs.npz"))
        videos = {key: iio.imread(os.path.join(ep_dir, fname)) for key, fname in cameras.items()}
        if args.resize:
            h, w = args.resize
            videos = {key: np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in v])
                      for key, v in videos.items()}
        T = len(d["state"])
        for t in range(T):
            frame = {"observation.state": d["state"][t].astype(np.float32), "action": d["action"][t].astype(np.float32),
                     "task": args.task}
            for key in cameras:
                frame[key] = videos[key][t]
            ds.add_frame(frame)
        ds.save_episode()
        print(f"episode {e['episode']:04d}: {T} frames", flush=True)
    ds.finalize()
    print(f"wrote {len(episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
