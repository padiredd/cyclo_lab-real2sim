"""Shared by the fits: real frames and object colour masks of an episode, and batched pose rigs (the sim robot at real
measured joints in every env, cameras rendered on demand): PoseRig for the rod (fit_rod*.py), ObjectRig for the block,
cup and basket (fit_objects.py, fit_cup_track.py). Import only after the Isaac Sim app is launched.
"""
import json
import os

import cv2
import gymnasium as gym
import numpy as np
import torch

from sim_scene import REPO, TASK_OBJECTS, WRIST_ROT90, build_scene, object_cfg, object_pose7, rod_rest_z, rod_spawn

from real2sim.common.cameras import rod_rot_with_yaw
from real2sim.common.policy.sampler import STATE_JOINTS

CAMS = {"cam_left_head": ("head_cam", 0), "cam_left_wrist": ("left_wrist_cam", WRIST_ROT90),
        "cam_right_wrist": ("right_wrist_cam", WRIST_ROT90)}
FAR = 50.0  # m: unused rods are parked out of every camera's view


def real_rod_mask(frame_bgr):
    """Blue rod pixels in a real frame: blue clearly above red and green, not too dark (as in align_rod_to_real.py)."""
    f = frame_bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (b > 1.5 * r) & (b > 1.25 * g) & (b > 45)


def resolve(path):
    """Video paths in episode.npz are host paths; inside the container the repo sits elsewhere (REPO)."""
    if os.path.exists(path) or "/data_local/" not in path:
        return path
    return str(REPO / ("data_local/" + path.split("/data_local/", 1)[1]))


def frame_at(path, idx):
    cap = cv2.VideoCapture(resolve(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    assert ok, (path, idx)
    return f


def outline(mask):
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((5, 5), np.uint8))) > 0


def episode_views(d, n_frames, close_rise, device):
    """n_frames moments between the start and the first gripper close (the rod is untouched until then):
    [(q19 measured joints, {camera: real rod mask (1, H, W) on device})], [{camera: real BGR frame}], times, t_close."""
    meta = json.loads(str(d["meta"]))
    g = d["cmd_q"][:, 7]
    closing = g > np.minimum.accumulate(g) + close_rise
    t_close = float(d["cmd_t"][np.argmax(closing)]) if closing.any() else float(d["js_t"][-1])
    times = np.linspace(0.05, max(0.1, t_close - 0.15), n_frames)
    views, images = [], []
    for t in times:
        q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
        real, imgs = {}, {}
        for cam in CAMS:
            f = frame_at(meta["videos"][cam], int(np.argmin(np.abs(d[f"{cam}_t"] - t))))
            imgs[cam] = f
            real[cam] = torch.from_numpy(real_rod_mask(f))[None].to(device)
        views.append((q19, real))
        images.append(imgs)
    return views, images, times, t_close


class PoseRig:
    """num_envs copies of the replay scene with segmentation cameras; one kinematic rod asset per radius."""

    def __init__(self, p, device, num_envs, radii, lengths=None):
        """One kinematic rod asset per (radius, length) variant: radii[k] with lengths[k] (None = SimParams')."""
        self.p, self.radii, self.n, self.device = p, list(radii), num_envs, device
        self.lengths = list(lengths) if lengths is not None else [None] * len(self.radii)
        cfg = build_scene(p, device, num_envs=num_envs, camera_types=("rgb", "semantic_segmentation"),
                          rod_kinematic=True, rod_semantic=True)
        base = cfg.scene.rod
        cfg.scene.rod = base.replace(spawn=rod_spawn(base.spawn, p, radius=self.radii[0], kinematic=True, semantic=True,
                                                     length=self.lengths[0]))
        for k, r in enumerate(self.radii[1:], 1):
            setattr(cfg.scene, f"rod_{k}", base.replace(
                prim_path=f"{{ENV_REGEX_NS}}/Rod_{k}",
                spawn=rod_spawn(base.spawn, p, radius=r, kinematic=True, semantic=True, length=self.lengths[k])))
        self.env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
        self.uw = self.env.unwrapped
        self.env.reset()
        self.sim, self.scene = self.uw.sim, self.uw.scene
        self.robot = self.scene["robot"]
        self.look = None
        if p.real_look:   # the fitted lens and camera mounts (not the lights and textures: only silhouettes count here)
            from real2sim.common.real_look import RealLook
            self.look = RealLook(self.scene.env_prim_paths, p.real_look, device, only=("attrs",))
        self.rods = [self.scene["rod"]] + [self.scene[f"rod_{k}"] for k in range(1, len(self.radii))]
        self.rod_paths = ["Rod"] + [f"Rod_{k}" for k in range(1, len(self.radii))]
        self.rot0 = tuple(base.init_state.rot)
        self.origins = self.scene.env_origins
        self.arm_ids = self.robot.find_joints([j for j in STATE_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
        self.arm_cols = [i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]
        self.finger_ids = {s: self.robot.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)],
                                                     preserve_order=True)[0] for s in ("l", "r")}
        self.head_lift_ids = self.robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]
        self.park = torch.zeros(self.n, 7, device=device)
        self.park[:, 0] = FAR
        self.park[:, 3] = 1.0
        self.park[:, :3] += self.origins

    def set_robot(self, q19):
        q = self.robot.data.default_joint_pos.clone()
        q19 = torch.as_tensor(q19, dtype=torch.float32, device=self.device)
        q[:, self.arm_ids] = q19[self.arm_cols]
        q[:, self.finger_ids["l"]] = float(q19[7])
        q[:, self.finger_ids["r"]] = float(q19[15])
        q[:, self.head_lift_ids] = q19[16:]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)

    def place(self, k, poses):
        """poses (n, 4): x, y, yaw_deg, dz for rod k (one per env); the other rods are parked."""
        pose = torch.zeros(self.n, 7, device=self.device)
        pose[:, 0], pose[:, 1] = poses[:, 0], poses[:, 1]
        pose[:, 2] = rod_rest_z(self.radii[k], self.p.table_raise) + poses[:, 3]
        pose[:, :3] += self.origins
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw(self.rot0, float(a)) for a in poses[:, 2]], device=self.device)
        for j, rod in enumerate(self.rods):
            rod.write_root_pose_to_sim(pose if j == k else self.park)

    def render(self):
        """{camera: (rod masks (n, H, W) bool, rgb (n, H, W, 3) uint8)}, rotated like the real videos."""
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(dt=self.uw.physics_dt)
        self.sim.render()
        out = {}
        for real_name, (sim_name, rot) in CAMS.items():
            cam = self.scene[sim_name]
            cam.update(dt=0.0, force_recompute=True)
            seg = cam.data.output["semantic_segmentation"][..., 0]
            ids = [int(i) for i, v in cam.data.info[0]["semantic_segmentation"]["idToLabels"].items()
                   if v.get("class") == "rod"]
            m = torch.zeros_like(seg, dtype=torch.bool)
            for i in ids:
                m |= seg == i
            rgb = cam.data.output["rgb"][..., :3]
            m = torch.rot90(m, k=rot, dims=(1, 2))
            if self.look is not None:
                m = self.look.mask(real_name, m)
            out[real_name] = (m, torch.rot90(rgb, k=rot, dims=(1, 2)))
        return out


# ------------------------------------------------------------------------------------------------ real masks
def _close(m, k):
    """Fill the small gaps of a colour mask (the basket's weave, the cup's shaded inside): morphological closing."""
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def _hsv(f):
    h = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.int16)
    return h[..., 0], h[..., 1], h[..., 2]


def lime_mask(f):
    """The lime foam block (#A0C800): yellow-green, saturated."""
    H, S, V = _hsv(f)
    return (H >= 25) & (H <= 50) & (S >= 110) & (V >= 70)


def blue_mask(f):
    """The blue cup (the rod's mask, fit_common.real_rod_mask)."""
    x = f.astype(np.float32)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    return _close((b > 1.5 * r) & (b > 1.25 * g) & (b > 45), 7)


def beige_mask(f):
    """The woven basket: beige/light brown, moderately saturated (the white table and grey board are not)."""
    H, S, V = _hsv(f)
    lit = (S >= 40) & (V >= 90)              # the woven top
    side = (S >= 70) & (V >= 45)             # the darker side band
    return _close((H >= 8) & (H <= 30) & (S <= 175) & (lit | side), 15)


REAL_MASKS = {"block": lime_mask, "cup": blue_mask, "basket": beige_mask}
CLOSE_K = {"cup": 7, "basket": 15}   # the same closing on the sim silhouettes (the sim basket's weave has real holes)


def close_torch(m, k):
    """Morphological closing of (n, H, W) bool masks with a k x k square (dilate, then erode)."""
    x = m.float()[:, None]
    x = torch.nn.functional.max_pool2d(x, k, stride=1, padding=k // 2)
    x = -torch.nn.functional.max_pool2d(-x, k, stride=1, padding=k // 2)
    return x[:, 0] > 0.5


# ------------------------------------------------------------------------------------------------ rig
class ObjectRig:
    """num_envs copies of the replay scene; one kinematic, semantically tagged asset per (object, variant)."""

    def __init__(self, p, task, device, num_envs, options):
        """options {object: [variant parameter, ...]}: block -> footprint (m), cup / basket -> footprint scale; an
        object without options has one variant (SimParams' size)."""
        self.p, self.n, self.device = p, num_envs, device
        self.names = list(TASK_OBJECTS[task])
        self.options = {o: list(options.get(o) or [None]) for o in self.names}
        self.n_var = max(len(v) for v in self.options.values())
        assert all(len(v) in (1, self.n_var) for v in self.options.values()), "variant lists must have equal length"
        cfg = build_scene(p, device, num_envs=num_envs, camera_types=("rgb", "semantic_segmentation"), task=task,
                          objects=False)
        self.keys = []   # (object, variant index, scene key = semantic class, block size or None)
        for name in self.names:
            for v, opt in enumerate(self.options[name]):
                key = f"fit_{name}_{v}"
                size = [opt, opt, p.block_size[2]] if name == "block" and opt else None
                scale = opt if name != "block" else None
                c = object_cfg(name, p, kinematic=True, semantic=key, prim_name=key.capitalize(), block_size=size,
                               scale=scale)
                c.init_state = c.init_state.replace(pos=(FAR, FAR, 0.0))
                setattr(cfg.scene, key, c)
                self.keys.append((name, v, key, size))
        self.env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
        self.uw = self.env.unwrapped
        self.env.reset()
        self.sim, self.scene = self.uw.sim, self.uw.scene
        self.robot = self.scene["robot"]
        self.origins = self.scene.env_origins
        self.arm_ids = self.robot.find_joints([j for j in STATE_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
        self.arm_cols = [i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]
        self.finger_ids = {s: self.robot.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)],
                                                     preserve_order=True)[0] for s in ("l", "r")}
        self.head_lift_ids = self.robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]
        self.look = None
        if p.real_look:   # the fitted lens and camera mounts (not the lights and textures: only silhouettes count here)
            from real2sim.common.real_look import RealLook
            self.look = RealLook(self.scene.env_prim_paths, p.real_look, device, only=("attrs",))

    def set_robot(self, q19):
        q = self.robot.data.default_joint_pos.clone()
        q19 = torch.as_tensor(q19, dtype=torch.float32, device=self.device)
        q[:, self.arm_ids] = q19[self.arm_cols]
        q[:, self.finger_ids["l"]] = float(q19[7])
        q[:, self.finger_ids["r"]] = float(q19[15])
        q[:, self.head_lift_ids] = q19[16:]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)

    def active(self, name, v, variant):
        return len(self.options[name]) == 1 or v == variant

    def variant_label(self, variant):
        parts = []
        for o in self.names:
            if len(self.options[o]) > 1:
                opt = self.options[o][variant]
                parts.append(f"block{opt * 100:.1f}cm" if o == "block" else f"{o}{opt:.2f}")
        return "_".join(parts) or "default"

    def place(self, cands, variant=0):
        """cands {object: (n, 3) x, y, yaw_deg}; each object's asset of the chosen variant gets its candidates, every
        other asset is parked far away."""
        for name, v, key, size in self.keys:
            pose = torch.zeros(self.n, 7, device=self.device)
            if name in cands and self.active(name, v, variant):
                c = cands[name].tolist()
                pose[:] = torch.tensor([object_pose7(name, self.p, {"x": x, "y": y, "yaw_deg": a}, size)
                                        for x, y, a in c], device=self.device)
            else:
                pose[:, 0], pose[:, 1], pose[:, 3] = FAR, FAR, 1.0
            pose[:, :3] += self.origins
            self.scene[key].write_root_pose_to_sim(pose)

    def place_pose7(self, name, pose7, variant=0):
        """Put object `name` (its asset of `variant`) at free poses (n, 7) x, y, z, qw, qx, qy, qz (env frame); every
        other object asset is parked."""
        for nm, v, key, size in self.keys:
            pose = torch.zeros(self.n, 7, device=self.device)
            if nm == name and self.active(nm, v, variant):
                pose[:] = pose7
            else:
                pose[:, 0], pose[:, 1], pose[:, 3] = FAR, FAR, 1.0
            pose[:, :3] += self.origins
            self.scene[key].write_root_pose_to_sim(pose)

    def body_pose(self, pattern):
        """(k, 7) env-frame poses of env 0's bodies matching a regex (positions minus the env origin)."""
        ids = self.robot.find_bodies(pattern)[0]
        p = self.robot.data.body_pos_w[0, ids] - self.origins[0]
        return torch.cat([p, self.robot.data.body_quat_w[0, ids]], -1)

    def render(self, variant=0):
        """{camera: {object: sim masks (n, H, W) bool}} (the chosen variant), rotated like the real videos."""
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(dt=self.uw.physics_dt)
        self.sim.render()
        out = {}
        for real_name, (sim_name, rot) in CAMS.items():
            cam = self.scene[sim_name]
            cam.update(dt=0.0, force_recompute=True)
            seg = cam.data.output["semantic_segmentation"][..., 0]
            labels = cam.data.info[0]["semantic_segmentation"]["idToLabels"]
            out[real_name] = {}
            for name, v, key, _ in self.keys:
                if not self.active(name, v, variant):
                    continue
                m = torch.zeros_like(seg, dtype=torch.bool)
                for i, lab in labels.items():
                    if lab.get("class") == key:
                        m |= seg == int(i)
                if name in CLOSE_K:
                    m = close_torch(m, CLOSE_K[name])
                m = torch.rot90(m, k=rot, dims=(1, 2))
                if self.look is not None:
                    m = self.look.mask(real_name, m)
                out[real_name][name] = m
        return out
