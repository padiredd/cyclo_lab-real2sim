"""Replay real ROBOTIS episodes in the sim and record what the sim does, for comparison with the real recording.

Two passes per episode (episode.npz from extract.py):
  drive  The sim robot starts at the real first joint state with the object at its real table pose, then receives the
         real leader commands (100 Hz, the same targets the real follower got) open loop. Recorded every physics step:
         joint positions, applied efforts, object pose; camera frames at the real frame times. This is the test of
         "does the sim robot move, grasp and lift the same way".
  pose   The sim robot is set to the real MEASURED joint state at every real camera frame time (no dynamics) and the
         object held at its real pose, up to the first gripper close command. This is the test of "do the cameras see
         the same picture" without dynamics errors mixed in.

Sim settings (defaults = the scene of the SG2 rod-pick evaluation, except the physics rate) can be changed with
--params <json> so the same replay can test a change (keys: SimParams fields, e.g. {"cmd_delay_ms": 160}).
--task picks the objects (sim_scene.TASK_OBJECTS): rod_pick (rod poses: SimParams.rod_poses), block_pick and cup_basket
(poses: SimParams.object_poses from fit_objects.py). The object picked first (rod, block, cup) is the one the pose pass
moves out of the way after the first close; the basket stays.

Usage (container, repo root; one GPU, e.g. 4):
    real2sim/run.sh --gpu 4 --name replay_rod real2sim/replay_test/replay.py --task rod_pick \
        --episodes data_local/replay_test/rod_pick --out data_local/replay_test/rod_pick_runs/baseline [--ep 0 5]
Output per episode: <out>/ep<i>/{sim_drive.npz, drive_<cam>.mp4, sim_pose.npz, pose_<cam>.mp4}, <out>/config.json.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay real episodes in the sim (see module docstring).")
parser.add_argument("--task", choices=("rod_pick", "block_pick", "cup_basket"), default="rod_pick")
parser.add_argument("--episodes", required=True, help="Dir with ep<i>/episode.npz from extract.py.")
parser.add_argument("--ep", type=int, nargs="*", default=None, help="Episode indices (default: all in --episodes).")
parser.add_argument("--out", required=True, help="Output dir.")
parser.add_argument("--params", default=None, help="JSON file with SimParams overrides.")
parser.add_argument("--passes", nargs="+", choices=("drive", "pose"), default=["drive", "pose"])
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import dataclasses
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # this folder (sim_scene.py)

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import torch

from sim_scene import REPO, TASK_OBJECTS, WRIST_ROT90, SimParams, after_build, build_scene, load_params, object_pose7

from real2sim.common.cameras import rod_rot_with_yaw
from real2sim.common.policy.sampler import STATE_JOINTS

ACTION_JOINTS = STATE_JOINTS[:16]
CAMERAS = {"cam_left_head": "head_cam", "cam_left_wrist": "left_wrist_cam", "cam_right_wrist": "right_wrist_cam"}


class Replayer:
    def __init__(self, p: SimParams, task):
        self.p, self.task = p, task
        self.env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=build_scene(p, args_cli.device, task=task))
        after_build(self.env, p, task)
        self.uw = self.env.unwrapped
        self.look = None
        if p.real_look:
            from real2sim.common.real_look import RealLook
            self.look = RealLook(self.uw.scene.env_prim_paths, p.real_look, args_cli.device)
        self.env.reset()
        if self.look is not None:
            for _ in range(30):
                self.uw.sim.render()
        self.sim, self.scene = self.uw.sim, self.uw.scene
        self.robot = self.scene["robot"]
        self.names = TASK_OBJECTS[task]
        self.objects = [self.scene[n] for n in self.names]
        self.dt = self.uw.physics_dt
        self.lock = None
        if p.gripper_lock is not None:   # the real gripper's hold (common/gripper_lock.py)
            from real2sim.common.gripper_lock import GripperLock
            self.lock = GripperLock(self.scene["robot"], self.dt, **p.gripper_lock)
        self.state_ids = self.robot.find_joints(STATE_JOINTS, preserve_order=True)[0]
        self.arm_ids = self.robot.find_joints(
            [j for j in ACTION_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
        self.finger_ids = {s: self.robot.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)],
                                                     preserve_order=True)[0] for s in ("l", "r")}
        self.head_lift_ids = self.robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]
        # fingertip links of each gripper; their midpoint is "where the gripper is"
        self.tip_ids = {s: self.robot.find_bodies(f"gripper_{s}_rh_p12_rn_[lr]2")[0] for s in ("l", "r")}
        assert all(len(v) == 2 for v in self.tip_ids.values()), f"fingertip links not found: {self.robot.body_names}"
        if task == "rod_pick":
            self.rod_rot0 = tuple(self.uw.cfg.scene.rod.init_state.rot)
            self.poses = {e: {"rod": v} for e, v in json.load(open(REPO / p.rod_poses)).items()}
        else:
            self.poses = json.load(open(REPO / p.object_poses))

    # ---------------------------------------------------------------- robot targets / state from real 16/19 vectors
    def full_targets(self, q19):
        """Joint target tensor for all robot joints from a 19-vector in STATE_JOINTS order (grippers -> 4 finger joints)."""
        q = self.robot.data.joint_pos_target.clone()
        q19 = torch.as_tensor(q19, dtype=torch.float32, device=self.uw.device)
        q[0, self.arm_ids] = q19[[i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]]
        q[0, self.finger_ids["l"]] = min(float(q19[7]), self.p.gripper_max)
        q[0, self.finger_ids["r"]] = min(float(q19[15]), self.p.gripper_max)
        q[0, self.head_lift_ids] = q19[16:]
        return q

    def write_state(self, q19):
        q = self.full_targets(q19)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)

    def place_objects(self, ep, away=()):
        """Every object at its fitted real pose of episode ep; objects named in away are parked off the table."""
        for name, obj in zip(self.names, self.objects):
            pose = self.poses[str(ep)][name]
            if name == "rod":
                x7 = [pose["x"], pose["y"], pose["z"], *rod_rot_with_yaw(self.rod_rot0, pose["yaw_deg"])]
            else:
                x7 = object_pose7(name, self.p, pose)
            if name in away:
                x7[:3] = [3.0, 3.0, 0.77]
            x = torch.tensor([x7], device=self.uw.device)
            x[:, :3] += self.scene.env_origins[0]
            obj.write_root_pose_to_sim(x)
            obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.uw.device))

    def physics_step(self):
        if self.lock is not None:
            self.lock.update()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(dt=self.dt)

    def render(self):
        self.sim.render()
        frames = {}
        for real_name, sim_name in CAMERAS.items():
            cam = self.scene[sim_name]
            cam.update(dt=0.0, force_recompute=True)
            rgb = cam.data.output["rgb"][0, ..., :3]
            if sim_name != "head_cam":
                rgb = torch.rot90(rgb, k=WRIST_ROT90, dims=(0, 1))
            if self.look is not None:
                rgb = self.look.image(real_name, rgb[None])[0]
            frames[real_name] = rgb.cpu().numpy()
        return frames

    def tips(self):
        """(2, 3) fingertip midpoints of the left and right grippers (env frame)."""
        pos = self.robot.data.body_pos_w[0] - self.scene.env_origins[0]
        return torch.stack([pos[self.tip_ids[s]].mean(0) for s in ("l", "r")]).tolist()

    def object_poses(self):
        """(n objects, 7) env-frame poses."""
        return [torch.cat([o.data.root_pos_w[0] - self.scene.env_origins[0], o.data.root_quat_w[0]]).tolist()
                for o in self.objects]

    def start(self, ep, q0):
        """Robot at the real first joint state, objects at their real poses, then settle_s of holding. The objects are
        placed twice, a few physics steps apart: the first placement after a big jump can leave the body moving (rod
        ep 0 rolled 1-3.5 cm in every run; the same placement repeated stays put, probes/rod_roll_probe.py)."""
        self.env.reset()
        if self.lock is not None:
            self.lock.reset()
        self.write_state(q0)
        self.place_objects(ep)
        for _ in range(5):
            self.robot.set_joint_position_target(self.full_targets(q0))
            self.physics_step()
        self.write_state(q0)
        self.place_objects(ep)
        for _ in range(round(self.p.settle_s / self.dt)):
            self.robot.set_joint_position_target(self.full_targets(q0))
            self.physics_step()

    # ---------------------------------------------------------------- passes
    def drive(self, ep, d):
        """Real leader commands -> sim, open loop, one physics step at a time."""
        js_t, js_q, cmd_t, cmd_q = d["js_t"], d["js_q"], d["cmd_t"], d["cmd_q"]
        head_lift = js_q[0, 16:]
        self.start(ep, js_q[0])
        n = int(min(js_t[-1], cmd_t[-1]) / self.dt)
        frame_t = d["cam_left_wrist_t"]
        frame_steps = {int(round(t / self.dt)): k for k, t in enumerate(frame_t) if 0 <= t < n * self.dt}
        log = {k: [] for k in ("t", "q", "target", "effort", "obj", "tips")}
        frames = {c: [] for c in CAMERAS}
        delay = self.p.cmd_delay_ms / 1000.0
        g_delay = delay if self.p.gripper_delay_ms is None else self.p.gripper_delay_ms / 1000.0
        grip_cols = (7, 15)
        for step in range(n):
            t = step * self.dt
            tc, tg = max(t - delay, cmd_t[0]), max(t - g_delay, cmd_t[0])
            c16 = np.array([np.interp(tg if k in grip_cols else tc, cmd_t, cmd_q[:, k]) for k in range(16)])
            target = self.full_targets(np.concatenate([c16, head_lift]))
            self.robot.set_joint_position_target(target)
            self.physics_step()
            log["t"].append(t + self.dt)
            log["q"].append(self.robot.data.joint_pos[0, self.state_ids].tolist())
            log["target"].append(c16.tolist())
            log["effort"].append(self.robot.data.applied_torque[0, self.state_ids].tolist())
            log["obj"].append(self.object_poses())
            log["tips"].append(self.tips())
            if step in frame_steps:
                for c, im in self.render().items():
                    frames[c].append(im)
        return {k: np.array(v) for k, v in log.items()}, frames, [frame_t[k] for k in sorted(frame_steps.values())]

    def pose(self, ep, d):
        """Real MEASURED joint states, no dynamics: the whole episode at 100 Hz for the real fingertip path, and camera
        frames at the real frame times up to the first (left) gripper close, with the objects held at their real poses
        (after the close the picked object is moved out of the way, since a kinematic gripper would only knock it
        around)."""
        js_t, js_q, cmd_t, cmd_q = d["js_t"], d["js_q"], d["cmd_t"], d["cmd_q"]
        g = cmd_q[:, 7]
        closing = g > np.minimum.accumulate(g) + self.p.close_rise
        t_close = cmd_t[np.argmax(closing)] if closing.any() else js_t[-1]
        self.start(ep, js_q[0])
        frame_t = [t for t in d["cam_left_wrist_t"] if 0 <= t <= t_close]
        grid = np.arange(0.0, js_t[-1], 0.01)
        render_at = {int(np.argmin(np.abs(grid - t))): t for t in frame_t}
        frames = {c: [] for c in CAMERAS}
        tips, rendered_t = [], []
        for i, t in enumerate(grid):
            q19 = np.array([np.interp(t, js_t, js_q[:, k]) for k in range(19)])
            self.write_state(q19)
            self.place_objects(ep, away=() if t <= t_close else self.names[:1])
            self.physics_step()
            tips.append(self.tips())
            if i in render_at:
                rendered_t.append(render_at[i])
                for c, im in self.render().items():
                    frames[c].append(im)
        return frames, rendered_t, float(t_close), grid, np.array(tips)


def save_frames(path, frames):
    iio.imwrite(path, np.stack(frames), fps=30, codec="libx264", quality=9, macro_block_size=2)  # no resize to x16


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    json.dump({"task": args_cli.task, "params": dataclasses.asdict(p)}, open(os.path.join(args_cli.out, "config.json"), "w"),
              indent=1)
    eps = args_cli.ep if args_cli.ep else sorted(int(d[2:]) for d in os.listdir(args_cli.episodes) if d.startswith("ep"))
    rp = Replayer(p, args_cli.task)
    print(f"[REPLAY] physics dt {rp.dt * 1000:.1f} ms, episodes {eps}", flush=True)
    with torch.inference_mode():
        for ep in eps:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            out = os.path.join(args_cli.out, f"ep{ep}")
            os.makedirs(out, exist_ok=True)
            if "drive" in args_cli.passes:
                log, frames, frame_t = rp.drive(ep, d)
                np.savez(os.path.join(out, "sim_drive.npz"), frame_t=np.array(frame_t), obj_names=np.array(rp.names), **log)
                for c, fr in frames.items():
                    save_frames(os.path.join(out, f"drive_{c}.mp4"), fr)
                lift = log["obj"][:, 0, 2] - log["obj"][0, 0, 2]
                print(f"[REPLAY] ep {ep} drive: {len(log['t'])} steps, {rp.names[0]} max lift {lift.max() * 100:.1f} cm, "
                      f"end {lift[-1] * 100:.1f} cm", flush=True)
            if "pose" in args_cli.passes:
                frames, frame_t, t_close, grid, tips = rp.pose(ep, d)
                np.savez(os.path.join(out, "sim_pose.npz"), frame_t=np.array(frame_t), t_close=t_close, t=grid, tips=tips)
                for c, fr in frames.items():
                    save_frames(os.path.join(out, f"pose_{c}.mp4"), fr)
                print(f"[REPLAY] ep {ep} pose: {len(frame_t)} frames up to the close at {t_close:.2f} s", flush=True)
    print("[REPLAY] done", flush=True)
    rp.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
