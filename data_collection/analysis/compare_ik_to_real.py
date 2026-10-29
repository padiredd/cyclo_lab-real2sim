"""Does the differential IK (data_collection/arm_ik.py) reproduce the real demonstrations' joint motion?

For each real episode: (1) forward kinematics pass: replay the recorded joint states frame by frame in sim and read the
fingertip (TCP) pose at every frame of the left-arm pick segment; (2) IK pass: put the robot at a start pose (the
episode's real start, or the yaml start), then feed that real TCP path to the IK one frame per tick and record the
joints the IK produces; (3) compare sim joints vs recorded joints per joint, and the TCP tracking error.

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh data_collection/analysis/compare_ik_to_real.py --episodes 0 1 2 --start real
"""
import argparse
import os
import sys

REPO = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(REPO, "data_collection"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", default="data_local/real_demos/put-blocks-in-bowl/put_blocks_in_bowl_15fps.npz")
parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
parser.add_argument("--start", choices=("real", "yaml"), default="real", help="Start pose for the IK pass.")
parser.add_argument("--close_thresh", type=float, default=0.4)
parser.add_argument("--after_close", type=int, default=20, help="Frames to keep after the close command (the lift).")
parser.add_argument("--max_joint_step", type=float, default=0.05)
parser.add_argument("--posture_gain", type=float, default=0.1)
parser.add_argument("--damping", type=float, default=0.05)
parser.add_argument("--lock_joint3", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

from arm_ik import ArmIK
from scene import PickCubeScene

ARM_L = [f"arm_l_joint{i + 1}" for i in range(7)]
ARM_R = [f"arm_r_joint{i + 1}" for i in range(7)]
GRIP_L = [f"gripper_l_joint{i + 1}" for i in range(4)]
GRIP_R = [f"gripper_r_joint{i + 1}" for i in range(4)]
HEAD_LIFT = ["head_joint1", "head_joint2", "lift_joint"]


def full_q(robot, ids, state_row):
    """Full joint vector (1, J) from a real 22-dim state row (both arms, grippers, head, lift)."""
    q = robot.data.default_joint_pos.clone()
    for names, sl in ((ARM_L, slice(0, 7)), (ARM_R, slice(8, 15)), (HEAD_LIFT, slice(16, 19))):
        for n, v in zip(names, state_row[sl]):
            q[:, ids[n]] = float(v)
    for n in GRIP_L:
        q[:, ids[n]] = float(state_row[7])
    for n in GRIP_R:
        q[:, ids[n]] = float(state_row[15])
    return q


def main():
    data = np.load(os.path.join(REPO, args_cli.npz))
    penv = PickCubeScene(1, "cuda:0")
    robot = penv.robot
    ids = {n: robot.find_joints(n)[0][0] for n in ARM_L + ARM_R + GRIP_L + GRIP_R + HEAD_LIFT}
    ik = ArmIK(robot, "l", "cuda:0", locked_joints=("joint3",) if args_cli.lock_joint3 else (),
               max_joint_step=args_cli.max_joint_step, damping=args_cli.damping, posture_gain=args_cli.posture_gain)
    far = torch.tensor([[2.0, 0.0, 0.0]], device="cuda:0")  # cube out of the way
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    all_rms, all_close, all_tcp = [], [], []
    for e in args_cli.episodes:
        if f"state_{e:03d}" not in data:
            continue
        S, A = data[f"state_{e:03d}"], data[f"action_{e:03d}"]
        ic = int(np.argmax(A[:, 7] > args_cli.close_thresh))
        moving = np.abs(S[:, :7] - S[0, :7]).max(1) > 0.05
        i0 = max(int(np.argmax(moving)) - 5, 0)
        i1 = min(ic + args_cli.after_close, len(S) - 1)
        frames = list(range(i0, i1 + 1))
        # ---- (1) FK pass: real joints -> TCP path
        penv.reset(far)
        tcp_path = []
        for i in frames:
            q = full_q(robot, ids, S[i])
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            penv.targets = q.clone()
            penv.step(); penv.step()
            tcp_path.append([x.clone() for x in ik.tcp_pose_w()])
        # ---- (2) IK pass: start pose, then track the TCP path
        penv.reset(far)
        q = full_q(robot, ids, S[0]) if args_cli.start == "real" else robot.data.default_joint_pos.clone()
        q[:, [ids[n] for n in ARM_R]] = full_q(robot, ids, S[0])[:, [ids[n] for n in ARM_R]]  # right arm as real
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        penv.targets = q.clone()
        for _ in range(3):
            penv.step()
        sim_q, tcp_err = [], []
        for k, i in enumerate(frames):
            pos, quat = tcp_path[k]
            penv.set_arm_targets("l", ik.step(pos, quat))
            penv.set_gripper_targets("l", torch.full((1,), float(A[i, 7]), device="cuda:0"))
            penv.step()
            sim_q.append(ik.q()[0].cpu().numpy().copy())
            tcp_err.append(float((ik.tcp_pose_w()[0][0] - pos[0]).norm()))
        sim_q = np.stack(sim_q); real_q = S[frames, :7]
        diff = sim_q - real_q
        rms = np.sqrt((diff ** 2).mean(0)); mx = np.abs(diff).max(0)
        kc = frames.index(ic)
        all_rms.append(rms); all_close.append(diff[kc]); all_tcp.append(np.array(tcp_err))
        print(f"[CMP] ep {e:03d} frames {i0}-{i1} (close {ic}) start={args_cli.start}")
        print(f"[CMP]   joint RMS diff (rad) {rms}  max {mx}")
        print(f"[CMP]   diff at close {diff[kc]}  |  real q at close {real_q[kc]}")
        print(f"[CMP]   TCP tracking err: mean {np.mean(tcp_err):.4f} m, max {np.max(tcp_err):.4f} m, at close {tcp_err[kc]:.4f} m")
    print(f"[CMP] ALL ({len(all_rms)} eps) start={args_cli.start} lock_joint3={args_cli.lock_joint3}: mean joint RMS diff {np.mean(all_rms, 0)}")
    print(f"[CMP] ALL mean |diff| at close {np.abs(np.stack(all_close)).mean(0)}  max |diff| at close {np.abs(np.stack(all_close)).max(0)}")
    print(f"[CMP] ALL TCP err mean {np.mean(np.concatenate(all_tcp)):.4f} m, max {np.max(np.concatenate(all_tcp)):.4f} m")
    print("[CMP] done", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
