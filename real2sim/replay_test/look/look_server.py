"""Render the sim at real recorded moments under a given "look" and score it against the real frames, per camera.

One Isaac Sim process serves many looks: it builds the replay scene once (robot, table, board and the objects of all
three tasks: rod, block, cup, basket), then waits for job files in --jobs. A job <name>.json is a look (look_apply.py:
lights, materials, render settings; look_post.py: the per-camera image pipeline under "post"). For every view the
robot is set to the real measured joints, the task's objects to their fitted real poses, and the three cameras are
rendered (rgb + which pixel is table / board / robot / object). Written to <jobs>/<name>/:

    <view>_<cam>.png        the render (before the per-camera pipeline), <view>_<cam>_seg.png the pixel classes
    metrics.json            per camera and region: mean |real - sim| (after the pipeline) and the mean colours
    dump.txt                (job {"dump": true}) the lights and material inputs of the scene

and once to <jobs>/_real/<view>_<cam>.png: the real frames. A view = (task, episode, moment before the first gripper
close, so the objects still stand where they were fitted). Stop the server by creating <jobs>/STOP.

Usage (container, repo root):
    real2sim/run.sh --gpu 4 --detach --name look_server real2sim/replay_test/look/look_server.py \
        --jobs data_local/replay_test/look/jobs --views real2sim/replay_test/look/views.json
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", required=True)
parser.add_argument("--views", required=True, help="json: {params, poses {task: file}, episodes {task: dir}, views [...]}")
parser.add_argument("--poll_s", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import os
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # replay_test (sim_scene, fit_common)
sys.path.insert(0, str(HERE))

import cv2
import gymnasium as gym
import numpy as np
import torch

from fit_common import frame_at
from sim_scene import REPO, WRIST_ROT90, build_scene, load_params, object_cfg, object_pose7

from real2sim.common.look_apply import LookState
from real2sim.common.look_post import CAMS, CLASSES, apply_post, distort, pool, region_stats

from real2sim.common.cameras import rod_rot_with_yaw
from real2sim.common.policy.sampler import STATE_JOINTS

SIM_CAMS = {"cam_left_head": ("head_cam", 0), "cam_left_wrist": ("left_wrist_cam", WRIST_ROT90),
            "cam_right_wrist": ("right_wrist_cam", WRIST_ROT90)}
FAR = 50.0
TASK_OBJECTS = {"rod_pick": ("rod",), "block_pick": ("block",), "cup_basket": ("cup", "basket")}


class Rig:
    def __init__(self, spec, device):
        self.spec, self.device = spec, device
        p = self.p = load_params(str(REPO / spec["params"]) if spec.get("params") else None, robot_semantic=True)
        cfg = build_scene(p, device, num_envs=1, camera_types=("rgb", "semantic_segmentation"), rod_kinematic=True,
                          rod_semantic=True, task="rod_pick")
        cfg.scene.table.spawn = cfg.scene.table.spawn.replace(semantic_tags=[("class", "table")])
        for name in list(vars(cfg.scene)):
            if name.startswith("board"):
                c = getattr(cfg.scene, name)
                c.spawn = c.spawn.replace(semantic_tags=[("class", "board")])
        for name in ("block", "cup", "basket"):
            c = object_cfg(name, p, kinematic=True, semantic=name)
            c.init_state = c.init_state.replace(pos=(FAR, FAR + 2.0 * len(name), 0.0))
            setattr(cfg.scene, name, c)
        self.env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
        self.uw = self.env.unwrapped
        self.env.reset()
        self.sim, self.scene = self.uw.sim, self.uw.scene
        self.robot = self.scene["robot"]
        self.origin = self.scene.env_origins[0]
        self.rod_rot0 = tuple(cfg.scene.rod.init_state.rot)
        self.objects = {n: self.scene[n] for n in ("rod", "block", "cup", "basket")}
        self.arm_ids = self.robot.find_joints([j for j in STATE_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
        self.arm_cols = [i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]
        self.finger_ids = {s: self.robot.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)],
                                                     preserve_order=True)[0] for s in ("l", "r")}
        self.head_lift_ids = self.robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]
        self.look = LookState(self.scene.env_prim_paths)
        self.poses = {t: json.load(open(REPO / f)) for t, f in spec["poses"].items()}
        self.views = [self.load_view(v) for v in spec["views"]]

    # ---------------------------------------------------------------- views
    def load_view(self, v):
        """v {id, task, ep, frac}: the moment frac of the way from the start to just before the first gripper close."""
        d = np.load(REPO / self.spec["episodes"][v["task"]] / f"ep{v['ep']}" / "episode.npz")
        meta = json.loads(str(d["meta"]))
        g = d["cmd_q"][:, 7]
        closing = g > np.minimum.accumulate(g) + self.p.close_rise
        t_close = float(d["cmd_t"][np.argmax(closing)]) if closing.any() else float(d["js_t"][-1])
        t = 0.05 + float(v["frac"]) * (max(0.1, t_close - 0.15) - 0.05)
        q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
        real = {c: frame_at(meta["videos"][c], int(np.argmin(np.abs(d[f"{c}_t"] - t)))) for c in CAMS}   # BGR
        pose = self.poses[v["task"]][str(v["ep"])]
        return {**v, "t": t, "q19": q19, "real": real, "pose": pose if v["task"] != "rod_pick" else {"rod": pose}}

    def set_robot(self, q19):
        q = self.robot.data.default_joint_pos.clone()
        q19 = torch.as_tensor(q19, dtype=torch.float32, device=self.device)
        q[:, self.arm_ids] = q19[self.arm_cols]
        q[:, self.finger_ids["l"]] = float(q19[7])
        q[:, self.finger_ids["r"]] = float(q19[15])
        q[:, self.head_lift_ids] = q19[16:]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)

    def set_view(self, view, overrides=None):
        self.set_robot(view["q19"])
        for k, (name, obj) in enumerate(self.objects.items()):
            if name in view["pose"]:
                pose = {**view["pose"][name], **((overrides or {}).get(name) or {})}
                if name == "rod":
                    x7 = [pose["x"], pose["y"], pose["z"] + pose.get("dz", 0.0),
                          *rod_rot_with_yaw(self.rod_rot0, pose["yaw_deg"])]
                else:
                    x7 = object_pose7(name, self.p, pose)
            else:
                x7 = [FAR, FAR + 2.0 * k, 0.0, 1.0, 0.0, 0.0, 0.0]
            x = torch.tensor([x7], dtype=torch.float32, device=self.device)
            x[:, :3] += self.origin
            obj.write_root_pose_to_sim(x)

    def render(self, warm):
        """{camera: (rgb (H, W, 3) uint8 RGB, seg (H, W) uint8 class ids)}; warm extra frames first, so nothing of the
        previous view is left in the renderer's frame history (ghosts, light that has not settled)."""
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(dt=self.uw.physics_dt)
        for _ in range(warm + 1):
            self.sim.render()
        out = {}
        for real_name, (sim_name, rot) in SIM_CAMS.items():
            cam = self.scene[sim_name]
            cam.update(dt=0.0, force_recompute=True)
            rgb = torch.rot90(cam.data.output["rgb"][0, ..., :3], k=rot, dims=(0, 1)).cpu().numpy()
            raw = torch.rot90(cam.data.output["semantic_segmentation"][0, ..., 0], k=rot, dims=(0, 1)).cpu().numpy()
            seg = np.zeros(raw.shape, np.uint8)
            for i, lab in cam.data.info[0]["semantic_segmentation"]["idToLabels"].items():
                cls = str(lab.get("class", ""))
                hit = [k for k, name in enumerate(CLASSES) if k and name in cls.split(",")]
                if hit:
                    seg[raw == int(i)] = max(hit)     # an object over the table / robot wins
            out[real_name] = (np.ascontiguousarray(rgb), seg)
        return out

    def camera_poses(self, spec, out):
        """Job {"camera_poses": {"episodes": {task: [ep, ...]}, "dt": 0.25}}: where every camera is (env frame, ROS
        camera axes: x right, y down, z into the scene; of the sensor's own landscape image, i.e. before the wrist
        images' quarter turn) at the real measured joints, every dt seconds of the episodes. No rendering."""
        import types
        from real2sim.common.camera_poses import CameraPoses
        shim = types.SimpleNamespace(unwrapped=self.uw, robot=self.robot, device=self.device, num_envs=1,
                                     origins=self.scene.env_origins)
        cp = CameraPoses(shim, {c: s for c, (s, _) in SIM_CAMS.items()})
        rows = []
        for task, eps in spec["episodes"].items():
            for ep in eps:
                d = np.load(REPO / self.spec["episodes"][task] / f"ep{ep}" / "episode.npz")
                for t in np.arange(0.05, float(d["js_t"][-1]), float(spec.get("dt", 0.25))):
                    q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
                    self.set_robot(q19)
                    self.scene.write_data_to_sim()
                    self.sim.step(render=False)
                    self.scene.update(dt=self.uw.physics_dt)
                    rows.append({"task": task, "ep": int(ep), "t": round(float(t), 3), "q19": q19.round(5).tolist(),
                                 "cams": {c: [round(float(v), 6) for v in p[0]] for c, p in cp.poses().items()}})
        json.dump({"intrinsics": {c: cp.intrinsics(c, 0) for c in SIM_CAMS}, "wrist_rot90": WRIST_ROT90, "rows": rows},
                  open(os.path.join(out, "camera_poses.json"), "w"))
        print(f"[LOOK] camera poses: {len(rows)} moments", flush=True)

    # ---------------------------------------------------------------- one job
    def run(self, name, look, out):
        os.makedirs(out, exist_ok=True)
        self.look.apply(look)
        for _ in range(int(look.get("warm_look", 30))):   # new textures and lights need frames to load and settle
            self.sim.render()
        if look.get("dump"):
            open(os.path.join(out, "dump.txt"), "w").write(self.look.dump())
        if look.get("camera_poses"):
            self.camera_poses(look["camera_poses"], out)
        want = look.get("views")
        views = [v for v in self.views if not want or any(v["id"].startswith(w) for w in want)]
        warm, post = int(look.get("warm", 4)), look.get("post") or {}
        per_cam = {c: [] for c in CAMS}
        per_view = {}
        for view in views:
            self.set_view(view, look.get("object_pose"))
            frames = self.render(warm)
            per_view[view["id"]] = {}
            for c, (rgb, seg) in frames.items():
                bgr = rgb[..., ::-1]
                cv2.imwrite(os.path.join(out, f"{view['id']}_{c}.png"), bgr)
                cv2.imwrite(os.path.join(out, f"{view['id']}_{c}_seg.png"), seg)
                if (post.get(c) or {}).get("distort"):
                    seg = distort(seg, c, nearest=True)
                st = region_stats(view["real"][c], apply_post(np.ascontiguousarray(bgr), post.get(c), cam=c), seg)
                per_cam[c].append(st)
                per_view[view["id"]][c] = round(st["all"]["diff"], 2)
        metrics = {"cameras": {c: pool(v) for c, v in per_cam.items()}, "views": per_view, "order": "BGR"}
        json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
        if not views:
            print(f"[LOOK] job {name}: no views", flush=True)
            return
        line = "  ".join(f"{c.replace('cam_', '')} {m['all']['diff']:.1f} (table {m.get('table', {}).get('diff', 0):.1f}, "
                         f"robot {m.get('robot', {}).get('diff', 0):.1f})" for c, m in metrics["cameras"].items())
        print(f"[LOOK] job {name}: {len(views)} views  {line}", flush=True)


def main():
    spec = json.load(open(args_cli.views))
    os.makedirs(os.path.join(args_cli.jobs, "_real"), exist_ok=True)
    rig = Rig(spec, args_cli.device)
    for view in rig.views:
        for c, f in view["real"].items():
            cv2.imwrite(os.path.join(args_cli.jobs, "_real", f"{view['id']}_{c}.png"), f)
    json.dump([{k: (v[k].tolist() if k == "q19" else v[k]) for k in ("id", "task", "ep", "frac", "t", "q19", "pose")}
               for v in rig.views], open(os.path.join(args_cli.jobs, "_real", "views.json"), "w"), indent=1)
    print(f"[LOOK] server ready: {len(rig.views)} views, jobs in {args_cli.jobs}", flush=True)
    with torch.inference_mode():
        while not os.path.exists(os.path.join(args_cli.jobs, "STOP")):
            todo = sorted(f[:-5] for f in os.listdir(args_cli.jobs) if f.endswith(".json")
                          and not os.path.exists(os.path.join(args_cli.jobs, f[:-5], "metrics.json"))
                          and not os.path.exists(os.path.join(args_cli.jobs, f[:-5], "error.txt")))
            if not todo:
                time.sleep(args_cli.poll_s)
                continue
            name = todo[0]
            out = os.path.join(args_cli.jobs, name)
            try:
                rig.run(name, json.load(open(os.path.join(args_cli.jobs, name + ".json"))), out)
            except Exception:                     # a bad look must not take the server down
                os.makedirs(out, exist_ok=True)
                open(os.path.join(out, "error.txt"), "w").write(traceback.format_exc())
                print(f"[LOOK] job {name} FAILED, see {out}/error.txt", flush=True)
    print("[LOOK] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
