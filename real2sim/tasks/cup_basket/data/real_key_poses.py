"""Pose the sim robot at a real episode's recorded joint states at the key moments of the handover and read both TCPs.

Key moments from the gripper joints: left_close (gripper_l crosses 0.5 upward), right_close (gripper_r crosses 0.4 upward),
left_open (gripper_l crosses 0.5 downward after the handover), right_open (gripper_r crosses 0.4 downward at the end).
At each, both arms are written to the recorded joint positions (no physics stepping), and the left/right TCP poses
(fingertip midpoints, env frame, wxyz) are printed and saved to data/real_key_poses.json; a head-camera frame of
the handover moment is saved per episode.

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh real2sim/tasks/cup_basket/data/real_key_poses.py \
        --episodes data_local/real_demos/pick-cup-and-place-on-basket/0/joint_states.npz ... --robot sg2 --cad_gripper --table_in 29.25 --board
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", nargs="+", required=True)
parser.add_argument("--robot", choices=("bg2", "sg2"), default="sg2")
parser.add_argument("--cad_gripper", action="store_true")
parser.add_argument("--wrist_calib", default=None)
parser.add_argument("--table_in", type=float, default=29.25)
parser.add_argument("--board", action="store_true")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
simulation_app = AppLauncher(args).app

import numpy as np       # noqa: E402
import torch             # noqa: E402
import imageio.v3 as iio  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402

from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.collect_config import BoardConfig, SceneConfig, table_raise_for_inches  # noqa: E402
from real2sim.tasks.cup_basket.scene_cup_basket import CupBasketScene  # noqa: E402

EVENTS = (("left_close", "gripper_l_joint1", 0.5, +1, 0), ("right_close", "gripper_r_joint1", 0.4, +1, 0),
          ("left_open", "gripper_l_joint1", 0.5, -1, 1), ("right_open", "gripper_r_joint1", 0.4, -1, 1))


def crossings(x, thr, direction):
    a = x[:-1] < thr if direction > 0 else x[:-1] > thr
    b = x[1:] >= thr if direction > 0 else x[1:] <= thr
    return np.where(a & b)[0] + 1


def main():
    sc = SceneConfig(robot=args.robot, cad_gripper=args.cad_gripper, table_raise=table_raise_for_inches(args.table_in),
                     wrist_calib=os.path.abspath(args.wrist_calib) if args.wrist_calib else None,
                     board=BoardConfig() if args.board else None)
    apply_real_sim_args(args, sc)
    device = "cuda:0"
    def no_self_collision(env_cfg):
        # the two hands overlap at the handover (the cup is between them in the real episode): read the pose kinematically
        env_cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = False
    scene = CupBasketScene(1, device, sc, cfg_hook=no_self_collision)
    iks = {s: ArmIK(scene.robot, s, device) for s in ("l", "r")}
    r = scene.robot
    names = r.joint_names
    out = {}
    for path in args.episodes:
        d = np.load(path); jn = list(d["js_names"]); q, t = d["js_q"], d["js_t"]
        ep = os.path.basename(os.path.dirname(path))
        idx = {}
        for ev, joint, thr, direction, which in EVENTS:
            c = crossings(q[:, jn.index(joint)], thr, direction)
            if ev == "left_open":       # the release after the right hand closed
                c = c[c > idx.get("right_close", 0)]
            if ev == "right_open":
                c = c[c > idx.get("right_close", 0)]
            idx[ev] = int(c[which] if len(c) > which else c[-1]) if len(c) else None
        # the handover: midway between right_close and left_open (both hands hold)
        if idx["right_close"] is not None and idx["left_open"] is not None:
            idx["handover"] = (idx["right_close"] + idx["left_open"]) // 2
        cup = torch.tensor([[0.60, 0.22, 0.0]], device=device); tray = torch.tensor([[0.46, -0.47, 0.0]], device=device)
        scene.reset(cup, tray)
        res = {}
        for ev, k in idx.items():
            if k is None:
                continue
            full = r.data.default_joint_pos.clone()
            for j, nm in enumerate(jn):
                if nm in names:
                    full[0, names.index(nm)] = float(q[k, j])
            r.write_joint_state_to_sim(full, torch.zeros_like(full))
            scene.targets = full.clone()
            for _ in range(3):
                scene.step()                                   # let the renderer / kinematics update
            r.write_joint_state_to_sim(full, torch.zeros_like(full))
            scene.step()
            lim = r.data.soft_joint_pos_limits[0]
            for side in ("l", "r"):
                ids = [names.index(f"arm_{side}_joint{i}") for i in range(1, 8)]
                cmd = [float(full[0, j]) for j in ids]; got = [float(r.data.joint_pos[0, j]) for j in ids]
                bad = [f"j{i + 1}: cmd {c:.2f} got {g:.2f} lim [{float(lim[j, 0]):.2f},{float(lim[j, 1]):.2f}]"
                       for i, (j, c, g) in enumerate(zip(ids, cmd, got)) if abs(c - g) > 0.02 or c < lim[j, 0] or c > lim[j, 1]]
                print(f"[JOINTS] ep {ep} {ev:12s} arm_{side}: " + ("; ".join(bad) if bad else "all within 0.02 rad of the command and inside limits"), flush=True)
            poses = {}
            for s, ik in iks.items():
                p, qq = ik.tcp_pose_w()
                p = (p[0] - scene.origins[0]).tolist(); qq = qq[0].tolist()
                rot = mu.matrix_from_quat(torch.tensor([qq], device=device))[0]
                poses[s] = {"pos": [round(v, 4) for v in p], "quat": [round(v, 4) for v in qq],
                            "approach_axis": [round(float(v), 3) for v in rot[:, 2]], "closing_axis": [round(float(v), 3) for v in rot[:, 0]]}
            res[ev] = {"t": round(float(t[k]), 2), "grip_l": round(float(q[k, jn.index("gripper_l_joint1")]), 3),
                       "grip_r": round(float(q[k, jn.index("gripper_r_joint1")]), 3), "tcp": poses,
                       "arm_l": [round(float(v), 3) for v in q[k, [jn.index(f"arm_l_joint{i}") for i in range(1, 8)]]],
                       "arm_r": [round(float(v), 3) for v in q[k, [jn.index(f"arm_r_joint{i}") for i in range(1, 8)]]]}
            print(f"[POSES] ep {ep} {ev:12s} t {t[k]:5.2f}  L tcp {np.round(poses['l']['pos'], 3)} a {poses['l']['approach_axis']}  "
                  f"R tcp {np.round(poses['r']['pos'], 3)} a {poses['r']['approach_axis']}  gl {q[k, jn.index('gripper_l_joint1')]:.2f} gr {q[k, jn.index('gripper_r_joint1')]:.2f}", flush=True)
            iio.imwrite(os.path.join(HERE, f"real_key_pose_{ev}_ep{ep}.png"), scene.head_image()[0].cpu().numpy())
            wr = scene.wrist_images()
            for key, img in wr.items():
                side = "left" if "left" in key else "right"
                iio.imwrite(os.path.join(HERE, f"real_key_pose_{ev}_ep{ep}_{side}_wrist.png"), img[0].cpu().numpy())
        out[ep] = res
    json.dump(out, open(os.path.join(HERE, "real_key_poses.json"), "w"), indent=1)
    print("[POSES] wrote real2sim/tasks/cup_basket/data/real_key_poses.json", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
