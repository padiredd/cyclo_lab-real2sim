"""Batched FFW_BG2 rod-pick env for DSRL training and evaluation (dsrl/train_dsrl.py, rollout/eval_batched.py).

Same scene, robot, gripper (--gripper_armature 0.01), cameras, 15 Hz control and "picked" rule as
rollout_diffusion_policy.py, but with num_envs parallel envs, each reset on its own:
  - reset: robot written to the yaml start pose (+ optional joint noise), rod to the given pose, then settle_steps
    hold steps (rollout_diffusion_policy.py holds 10) before the first observation;
  - picked: rod >= 5 cm above its post-settle height for 15 consecutive policy steps (1 s); the episode ends there;
  - timeout: max_steps policy steps (240 = the 50-seed eval's --steps).

Scene variations for the out-of-distribution tests (all default to the nominal scene) are fields of SceneVariation,
applied once at spawn. Per-episode domain randomization for training (TrainRandomization) is applied at every reset:
rod mass / friction / colour and table colour per env, light intensity for the whole scene, start-pose noise.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from dataclasses import dataclass

import gymnasium as gym
import omni.usd
import torch
from pxr import Gf, Usd

from real2sim.common.cameras import WRIST_CAMERAS, rod_rot_with_yaw
from real2sim.common.env import SceneVariation, build_env_cfg
from real2sim.common.policy.sampler import STATE_JOINTS


ACTION_SLICES = {"arm_l_action": slice(0, 7), "gripper_l_action": 7, "arm_r_action": slice(8, 15), "gripper_r_action": 15}

@dataclass
class TrainRandomization:
    """Uniform per-episode randomization ranges for DSRL training (None = that knob off)."""
    start_joint_noise: float = 0.02  # rad, +- on arm joints 1-7, capped per joint at a quarter of its training range
    rod_mass: tuple | None = (0.05, 0.2)  # kg (nominal 0.1)
    rod_friction: tuple | None = (1.0, 3.0)  # static = dynamic (nominal 2.0)
    rod_color_scale: tuple | None = (0.6, 1.6)  # x nominal navy, plus +-color_jitter per channel
    table_color_scale: tuple | None = (0.6, 1.6)  # x nominal grey, plus +-color_jitter per channel
    color_jitter: float = 0.008  # the table's nominal grey is 0.05, so this is a mild tint
    light_scale: tuple | None = (0.6, 1.4)  # x all light intensities; re-drawn once every num_envs resets

def make_env(num_envs, device, wrist_rot90=1, wrist_yaw_deg=0.0, gripper_armature=0.01, gripper_max=1.10,
             variation=SceneVariation(), randomization=None, task="Cyclo-Reach-FFW-BG2-v0", img_hw=(424, 240),
             joint_pos=None, env_spacing=10.0, real_dynamics=None, table_raise=0.0, board=False, rod_radius=None,
             real_robot=False, real_look=None):
    """Batched rod-pick env (see build_env_cfg for the shared config and PickEnv for the episode logic).
    real_dynamics / table_raise / board / rod_radius: the replay-test scene (eval_batched.py --real_sim: real command
    delays and gripper, the 29.25 in table, the far-edge board, the 7.5 cm rod); defaults = the scene as before.
    real_robot: the real robot's model, FFW_SG2 with the ROBOTIS CAD gripper and the calibrated wrist cameras (as in
    the replay test) instead of BG2. real_look: look json fitted to the real frames (common/real_look.py)."""
    calib = None
    if real_robot:
        import json
        from real2sim.common.real_look import REPO
        calib = {f"{s}_wrist_cam": json.load(open(REPO / "real2sim/assets/real_gripper/wrist_calib" / f"{s}.json"))
                 for s in ("left", "right")}
    env_cfg = build_env_cfg(num_envs, device, wrist_rot90=wrist_rot90, wrist_yaw_deg=wrist_yaw_deg,
                            gripper_armature=gripper_armature, variation=variation, task=task, img_hw=img_hw,
                            joint_pos=joint_pos, env_spacing=env_spacing, real_dynamics=real_dynamics, wrist_calib=calib)
    if real_robot:
        from real2sim.common.collect_config import SceneConfig
        from real2sim.common.scene import use_sg2
        use_sg2(env_cfg, SceneConfig(robot="sg2", cad_gripper=True, gripper_armature=gripper_armature))
    if table_raise or board:
        from real2sim.common.collect_config import BoardConfig
        from real2sim.common.scene import raise_table_and_board
        raise_table_and_board(env_cfg, table_raise, BoardConfig() if board else None)
    if real_look:     # the measured real table and board from the look file (physics; the look draws the table top)
        from real2sim.common.real_table import apply_real_table, load_spec
        table_spec = load_spec(real_look)
        if table_spec:
            apply_real_table(env_cfg, table_spec)
    if rod_radius is not None:
        rod = env_cfg.scene.rod
        env_cfg.scene.rod = rod.replace(spawn=rod.spawn.replace(radius=rod_radius))
    if table_raise or rod_radius is not None:   # spawn the rod resting on the table (0.770 is inside a raised one)
        import math
        from real2sim.common.collect_config import SCANNED_TABLE_TOP
        rod = env_cfg.scene.rod
        x, y, _ = rod.init_state.pos
        z = SCANNED_TABLE_TOP + table_raise + rod.spawn.radius * math.cos(math.pi / 32) + 0.0005
        env_cfg.scene.rod = rod.replace(init_state=rod.init_state.replace(pos=(x, y, z)))
    env = gym.make(task, cfg=env_cfg)
    penv = PickEnv(env, env_cfg, wrist_rot90, gripper_max, variation, randomization)
    if real_look:
        from real2sim.common.real_look import RealLook
        penv.real_look = RealLook(penv.unwrapped.scene.env_prim_paths, real_look, penv.device)
    return penv

def _find_shader(stage, root):
    """The UsdPreviewSurface shader prim Isaac Lab spawned for the asset at root (the one with inputs:diffuseColor):
    <root>/material/Shader for a USD file, <root>/geometry/material/Shader for a shape; else the first one under root."""
    for cand in (f"{root}/material/Shader", f"{root}/geometry/material/Shader"):
        prim = stage.GetPrimAtPath(cand)
        if prim.IsValid() and prim.HasAttribute("inputs:diffuseColor"):
            return prim
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.HasAttribute("inputs:diffuseColor"):
            return prim
    return None

class PickEnv:
    def __init__(self, env, env_cfg, wrist_rot90, gripper_max, variation, randomization=None, settle_steps=10,
                 max_steps=240):
        self.env, self.unwrapped = env, env.unwrapped
        self.num_envs, self.device = self.unwrapped.num_envs, self.unwrapped.device
        self.robot, self.rod = self.unwrapped.scene["robot"], self.unwrapped.scene["rod"]
        self.state_ids = self.robot.find_joints(STATE_JOINTS, preserve_order=True)[0]
        self.arm_ids = self.robot.find_joints([f"arm_{s}_joint{i + 1}" for s in ("l", "r") for i in range(7)],
                                              preserve_order=True)[0]
        am = self.unwrapped.action_manager
        self.terms = list(am.active_terms)
        self.term_dims = dict(zip(am.active_terms, am.action_term_dim))
        self.term_joint_ids = {n: am.get_term(n)._joint_ids for n in self.terms}
        self.rod_rot0 = tuple(env_cfg.scene.rod.init_state.rot)
        self.wrist_rot90, self.gripper_max, self.variation = wrist_rot90, gripper_max, variation
        self.real_look = None    # set by make_env(real_look=...): per-camera distortion + colour response on the images
        self.settle_steps, self.max_steps = settle_steps, max_steps
        n, dev = self.num_envs, self.device
        self.settle = torch.zeros(n, dtype=torch.long, device=dev)  # hold steps left before the episode starts
        self.t = torch.zeros(n, dtype=torch.long, device=dev)  # policy steps taken this episode
        self.lift_run = torch.zeros(n, dtype=torch.long, device=dev)
        self.rod_z0 = torch.zeros(n, device=dev)
        self.max_lift = torch.zeros(n, device=dev)
        self.hold_targets = self.robot.data.default_joint_pos.clone()
        self.rand = randomization
        self.start_noise_amp = None  # (14,) per-arm-joint noise amplitude (rad), set by the trainer; else the scalar
        self.resets_since_light = 0
        stage = omni.usd.get_context().get_stage()
        env_paths = self.unwrapped.scene.env_prim_paths
        self.rod_shaders = [_find_shader(stage, f"{p}/Rod") for p in env_paths]
        self.table_shaders = [_find_shader(stage, f"{p}/Table") for p in env_paths]
        self.rod_color0 = tuple(env_cfg.scene.rod.spawn.visual_material.diffuse_color)
        self.table_color0 = tuple(env_cfg.scene.table.spawn.visual_material.diffuse_color)
        self.lights = []  # (intensity attribute, nominal value); per-env lights contribute one entry per env
        for name in ("light", "ceiling_light_0", "ceiling_light_1"):
            cfg = getattr(env_cfg.scene, name, None)
            if cfg is None:
                continue
            # Isaac Lab resolves "{ENV_REGEX_NS}" to "/World/envs/env_.*" when the scene is built
            per_env = "{ENV_REGEX_NS}" in cfg.prim_path or "env_.*" in cfg.prim_path
            paths = ([cfg.prim_path.replace("{ENV_REGEX_NS}", p).replace("/World/envs/env_.*", p) for p in env_paths]
                     if per_env else [cfg.prim_path])
            for path in paths:
                prim = stage.GetPrimAtPath(path)
                assert prim.IsValid(), f"light prim {path} not found"
                self.lights.append((prim.GetAttribute("inputs:intensity"), float(cfg.spawn.intensity)))
        if self.rand is not None:
            assert all(self.rod_shaders) and all(self.table_shaders) and self.lights, "randomization prims not found"
        self.env.reset()

    # ------------------------------------------------------------------ resets
    def reset_envs(self, env_ids, rod_poses, generator=None):
        """env_ids (k,), rod_poses (k, 4): x, y, z (env frame), yaw_deg on top of the env's rod orientation."""
        if len(env_ids) == 0:
            return
        r = self.robot
        q = r.data.default_joint_pos[env_ids].clone()
        joint_noise = self.variation.start_joint_noise + (self.rand.start_joint_noise if self.rand else 0.0)
        if self.start_noise_amp is not None:
            joint_noise = self.start_noise_amp + self.variation.start_joint_noise
        if torch.is_tensor(joint_noise) or joint_noise:
            noise = torch.rand(len(env_ids), len(self.arm_ids), device=self.device, generator=generator)
            q[:, self.arm_ids] += (2 * noise - 1) * joint_noise
        r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        r.set_joint_position_target(q, env_ids=env_ids)
        self.hold_targets[env_ids] = q
        am = self.unwrapped.action_manager    # delayed actions (real_dynamics): drop this env's queued old targets
        for name in am.active_terms:
            term = am.get_term(name)
            if hasattr(term, "flush"):
                term.flush(env_ids)
        pose = torch.zeros(len(env_ids), 7, device=self.device)
        pose[:, :3] = rod_poses[:, :3] + self.unwrapped.scene.env_origins[env_ids]
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw(self.rod_rot0, float(y)) for y in rod_poses[:, 3]],
                                   device=self.device)
        self.rod.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.rod.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)
        self.settle[env_ids] = self.settle_steps
        self.t[env_ids] = 0
        self.lift_run[env_ids] = 0
        self.max_lift[env_ids] = 0
        if self.rand is not None:
            self.randomize(env_ids, generator)

    # ------------------------------------------------------------------ domain randomization
    def _uniform(self, k, lo_hi, generator):
        return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(k, device=self.device, generator=generator)

    def _set_colors(self, shaders, env_ids, base, scale_range, generator):
        k = len(env_ids)
        scale = self._uniform(k, scale_range, generator)
        jit = (2 * torch.rand(k, 3, device=self.device, generator=generator) - 1) * self.rand.color_jitter
        rgb = (torch.tensor(base, device=self.device)[None] * scale[:, None] + jit).clamp(0.0, 1.0).tolist()
        for i, c in zip(env_ids.tolist(), rgb):
            shaders[i].GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*c))

    def randomize(self, env_ids, generator=None):
        """Per-env rod mass / friction / colour and table colour; scene lights once every num_envs resets."""
        rd, k = self.rand, len(env_ids)
        view, ids = self.rod.root_physx_view, env_ids.cpu()
        if rd.rod_mass is not None:
            masses = view.get_masses()
            masses[ids] = self._uniform(k, rd.rod_mass, generator).cpu()[:, None].expand(-1, masses.shape[1])
            view.set_masses(masses, ids)
        if rd.rod_friction is not None:
            mats = view.get_material_properties()
            mu = self._uniform(k, rd.rod_friction, generator).cpu()[:, None].expand(-1, mats.shape[1])
            mats[ids, :, 0], mats[ids, :, 1] = mu, mu
            view.set_material_properties(mats, ids)
        if rd.rod_color_scale is not None:
            self._set_colors(self.rod_shaders, env_ids, self.rod_color0, rd.rod_color_scale, generator)
        if rd.table_color_scale is not None:
            self._set_colors(self.table_shaders, env_ids, self.table_color0, rd.table_color_scale, generator)
        self.resets_since_light += k
        if rd.light_scale is not None and self.resets_since_light >= self.num_envs:
            self.resets_since_light = 0
            scale = self._uniform(1, rd.light_scale, generator).item()
            for attr, nominal in self.lights:
                attr.Set(nominal * scale)

    # ------------------------------------------------------------------ observation
    def wrist_rgb(self):
        """List (config camera order) of (N, H, W, 3) uint8 wrist images, rotated like the real wrist videos."""
        out = [torch.rot90(self.unwrapped.scene[cam["name"]].data.output["rgb"][..., :3], k=self.wrist_rot90, dims=(1, 2))
               for cam in WRIST_CAMERAS.values()]
        if self.real_look is not None:
            out = [self.real_look.image(cam["name"], img) for cam, img in zip(WRIST_CAMERAS.values(), out)]
        return out

    def batch(self, sampler, env_ids):
        state = sampler.normalize_state(self.robot.data.joint_pos[env_ids][:, self.state_ids])
        ims = [sampler.normalize_image(key, rgb[env_ids]) for key, rgb in zip(WRIST_CAMERAS, self.wrist_rgb())]
        return sampler.make_batch(state, ims)

    # ------------------------------------------------------------------ step
    def to_env_action(self, sampler, actions):
        """(N, 16) normalized policy actions -> env action (absolute joint targets in action-term order)."""
        targets = sampler.unnormalize(actions).clone()
        for i in (ACTION_SLICES["gripper_l_action"], ACTION_SLICES["gripper_r_action"]):
            targets[:, i] = targets[:, i].clamp(max=self.gripper_max)
        parts = []
        for name in self.terms:
            sl = ACTION_SLICES[name]
            part = targets[:, sl]
            parts.append(part if isinstance(sl, slice) else part[:, None].expand(-1, self.term_dims[name]))
        return torch.cat(parts, -1)

    def hold_action(self):
        return torch.cat([self.hold_targets[:, self.term_joint_ids[n]] for n in self.terms], -1)

    def step(self, env_action):
        """env_action (N, A) for envs that are running; settling envs get their hold action. Returns
        (picked, timed_out, settled_now) bool (N,) for this step."""
        settling = self.settle > 0
        env_action = torch.where(settling[:, None], self.hold_action(), env_action)
        self.env.step(env_action)
        running = ~settling
        z = self.rod.data.root_pos_w[:, 2]
        settled_now = settling & (self.settle == 1)
        self.settle = (self.settle - 1).clamp(min=0)
        self.rod_z0 = torch.where(settled_now, z, self.rod_z0)
        self.t += running.long()
        lift = (z - self.rod_z0) * running
        self.max_lift = torch.maximum(self.max_lift, lift)
        self.lift_run = torch.where(running & (lift >= 0.05), self.lift_run + 1, torch.zeros_like(self.lift_run))
        picked = running & (self.lift_run >= 15)
        timed_out = running & ~picked & (self.t >= self.max_steps)
        return picked, timed_out, settled_now

def demo_rod_poses(alignment, episodes, device):
    """(k, 4) x, y, z, yaw_deg of the given demo episodes from an align_rod_to_real.py rod_alignment.json dict."""
    return torch.tensor([[alignment[str(e)][k] for k in ("x", "y", "z", "yaw_deg")] for e in episodes],
                        dtype=torch.float32, device=device)

def jitter(poses, xy, yaw_deg, generator=None):
    """Uniform +-xy (m) and +-yaw_deg jitter on (k, 4) rod poses."""
    u = 2 * torch.rand(len(poses), 3, device=poses.device, generator=generator) - 1
    out = poses.clone()
    out[:, :2] += u[:, :2] * xy
    out[:, 3] += u[:, 2] * yaw_deg
    return out
