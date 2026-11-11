"""Roll out a LeRobot Diffusion Policy checkpoint (FFW SG2 wrist-camera policy) in a Cyclo Lab FFW_BG2 scene.

The policy was trained on the real FFW SG2. Its arms, grippers, head and lift share joint names with BG2, so it
runs on the stationary BG2 scene; the 3 base-odometry state dims are zero-padded (as on the real robot).

  state  (22): arm_l_joint1-7, gripper_l_joint1, arm_r_joint1-7, gripper_r_joint1, head_joint1-2, lift_joint, odom x3
  action (16): absolute targets for arm_l_joint1-7, gripper_l, arm_r_joint1-7, gripper_r
  images     : left and right wrist cameras, 424 (H) x 240 (W), RGB in [0, 1]

Saves a third-person video, the two wrist images the policy sees, the head camera view (recorded only, not a policy
input), and all cameras side by side. Runs headless.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys


from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Roll out a LeRobot Diffusion Policy in a Cyclo Lab FFW_BG2 scene.")
parser.add_argument("--task", type=str, default="Cyclo-Reach-FFW-BG2-v0", help="Name of the task.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion",
    help="LeRobot checkpoint directory (config.json, model.safetensors, normalizer files).",
)
parser.add_argument("--steps", type=int, default=240, help="Number of policy steps (at 15 Hz) to roll out.")
parser.add_argument(
    "--n_action_steps", type=int, default=None, help="Actions executed per predicted chunk (default: checkpoint's)."
)
parser.add_argument("--num_inference_steps", type=int, default=None, help="Denoising steps (default: checkpoint's).")
parser.add_argument(
    "--ddim_steps", type=int, default=None,
    help="Sample with a deterministic DDIM scheduler (eta 0) with this many steps instead of the checkpoint's DDPM;"
    " the DSRL setting (10)."
)
parser.add_argument(
    "--dsrl_actor", type=str, default="",
    help="train_dsrl.py checkpoint (ckpt_*.pt): its noise actor picks the DDIM starting noise per chunk. Use with"
    " --ddim_steps."
)
parser.add_argument(
    "--ticket", type=str, default="",
    help="golden_ticket_search.py best_ticket.pt: use its constant initial noise for every chunk (Patil et al. 2026)."
    " Use with --ddim_steps."
)
parser.add_argument(
    "--actor_mode", choices=("sample", "mean"), default="sample",
    help="DSRL actor output: a sample from its policy (as DSRL evaluates) or its mean."
)
parser.add_argument(
    "--no_pin_state", action="store_true",
    help="Do not pin the lift/odometry state dims to their training value before normalizing (the behaviour before"
    " 2026-10-23, where the sim's mm-scale lift sag normalized to +-100)."
)
parser.add_argument(
    "--wrist_rot90",
    type=int,
    default=1,
    help="Quarter turns (torch.rot90, counter-clockwise) applied to the wrist render before it reaches the policy."
    " Odd values render landscape (87 deg across the gripper axis) and rotate it to portrait; 1 puts the gripper"
    " along the bottom edge, as in the real wrist videos (omkarpatil/pick-blue-cylinder-left-armx2), 3 along the top."
    " Even values render portrait 424x240 directly (58 deg across, only the fingertips' edges show).",
)
parser.add_argument(
    "--wrist_yaw_deg",
    type=float,
    default=0.0,
    help="Extra wrist camera yaw about camera_link z on top of the URDF pose, in degrees (positive = away from the"
    " gripper). Default 0 = exactly the ROBOTIS URDF mount (since 2026-10-30; the old default was -4.5).",
)
parser.add_argument(
    "--joint_pos",
    type=str,
    default="",
    help="Override start joint positions, e.g. 'arm_l_joint1=-1.2994,arm_r_joint1=-1.2994'. A gripper_*_joint1 value"
    " is applied to all four finger joints of that gripper.",
)
parser.add_argument(
    "--mimic_gripper",
    action="store_true",
    help="Use FFW_BG2.usd, whose gripper finger joints mimic joint1 like the real linkage, instead of the env's"
    " FFW_BG2_without_mimic.usd (finger joints 2-4 as separate soft drives, which cannot squeeze an object).",
)
parser.add_argument(
    "--rigid_mimic",
    action="store_true",
    help="Like --mimic_gripper, but with FFW_BG2_rigid_mimic.usda, whose finger mimic joints are hard constraints"
    " instead of FFW_BG2.usd's soft ones (see real2sim/tools/make_rigid_mimic_usd.py).",
)
parser.add_argument(
    "--stiff_fingers",
    action="store_true",
    help="Give gripper finger joints 2-4 the same drive as joint1 (FFW_BG2.py's gripper_master) instead of their soft"
    " gripper_slave drive, so both fingers press when closing on an object.",
)
parser.add_argument(
    "--no_finger_self_collision",
    action="store_true",
    help="Use FFW_BG2_rigid_mimic_no_finger_collision.usda: the env's linkage gripper, but the 4 finger links of each"
    " gripper do not collide with each other, so fingers pushed past each other cannot jam out of sync.",
)
parser.add_argument(
    "--gripper_effort", type=float, default=None,
    help="Effort limit (Nm) of the gripper motor (finger joint1) instead of FFW_BG2.py's 30.",
)
parser.add_argument(
    "--gripper_armature", type=float, default=None,
    help="Armature (kg m^2) on all gripper finger joints: geared-motor rotor inertia, which also keeps PhysX from letting"
    " contact on the very light finger links pull the mimic linkage apart.",
)
parser.add_argument(
    "--old_gripper",
    action="store_true",
    help="The gripper of the 5/5 glare run (logs/policy_glare_lighting_x0.506): FFW_BG2_without_mimic.usd, all 4 finger"
    " joints with FFW_BG2.py's gripper_master drive (stiffness 100, damping 4, 30 Nm), no linkage.",
)
parser.add_argument(
    "--gripper_max",
    type=float,
    default=1.10,
    help="Cap the policy's gripper targets (both grippers) at this value. Default: the finger joints' upper limit"
    " (1.10); the policy commands up to ~1.5. 0.454 is where the real fingers stop on the rod in the recorded demo.",
)
parser.add_argument(
    "--rod_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
    help="Put the rod at this position (m, env frame) instead of the env default, e.g. episode 0's 0.396 0.048 0.760.",
)
parser.add_argument(
    "--rod_yaw", type=float, default=0.0,
    help="Turn the rod about world z by this many degrees on top of the env's orientation (lying along world Y).",
)
parser.add_argument(
    "--real_episode", type=str, default="",
    help="Real demo this rollout's rod pose was aligned to (align_rod_to_real.py); only recorded in the summary.",
)
parser.add_argument("--robot", choices=("bg2", "sg2"), default="bg2",
                    help="sg2 = the real robot's model (FFW_SG2) swapped into the scene as in real2sim/common/scene.py.")
parser.add_argument("--cad_gripper", action="store_true",
                    help="With --robot sg2: ROBOTIS's RH-P12-RN CAD as the gripper visuals (real2sim/assets/real_gripper/cad/).")
parser.add_argument("--wrist_calib", type=str, default=None,
                    help="Dir with left.json/right.json wrist camera corrections (real_gripper/analysis/calibrate_wrist_cam.py).")
parser.add_argument("--board", action="store_true",
                    help="Add the far-edge foam board of the real table (real2sim/common/collect_config.py BoardConfig).")
parser.add_argument("--seed", type=int, default=0, help="Seed for the diffusion sampling noise.")
parser.add_argument("--video_dir", type=str, default="logs/rollout_diffusion", help="Directory to save the videos in.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# cameras need rendering enabled
args_cli.enable_cameras = True
args_cli.headless = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
from collections import deque

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import torch

from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab_tasks.utils import parse_env_cfg

import cyclo_lab  # noqa: F401
from cyclo_lab.assets.robots.FFW_BG2 import FFW_BG2_CFG, FFW_BG2_WITHOUT_MIMIC_CFG

from real2sim.common.policy.diffusion_model import OBS_IMAGES, OBS_STATE, PINNED_STATE_DIMS, _make_noise_scheduler, load_diffusion_model, load_stats, normalize_state
from real2sim.common.cameras import HEAD_CAMERA, WRIST_CAMERAS, add_head_camera, add_wrist_cameras, rod_rot_with_yaw

STATE_JOINTS = (
    [f"arm_l_joint{i + 1}" for i in range(7)]
    + ["gripper_l_joint1"]
    + [f"arm_r_joint{i + 1}" for i in range(7)]
    + ["gripper_r_joint1"]
    + ["head_joint1", "head_joint2", "lift_joint"]
)
NUM_ODOM_DIMS = 3

# Action dims -> action term. The real gripper is one motor; in sim its value drives all four finger joints.
ACTION_SLICES = {"arm_l_action": slice(0, 7), "gripper_l_action": 7, "arm_r_action": slice(8, 15), "gripper_r_action": 15}


def main():
    checkpoint = os.path.abspath(args_cli.checkpoint)
    model = load_diffusion_model(checkpoint, device=args_cli.device)
    if args_cli.num_inference_steps is not None:
        model.num_inference_steps = args_cli.num_inference_steps
    if args_cli.ddim_steps:
        cfg = model.config
        model.noise_scheduler = _make_noise_scheduler(
            "DDIM", num_train_timesteps=cfg.num_train_timesteps, beta_start=cfg.beta_start, beta_end=cfg.beta_end,
            beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample, clip_sample_range=cfg.clip_sample_range,
            prediction_type=cfg.prediction_type)
        model.num_inference_steps = args_cli.ddim_steps
    actor, noise_rows = None, None
    if args_cli.dsrl_actor:
        from real2sim.common.policy.sampler import expand_noise
        from real2sim.tasks.rod_pick.dsrl.sac import load_actor
        actor, noise_rows = load_actor(os.path.abspath(args_cli.dsrl_actor), args_cli.device)
        print(f"[INFO]: DSRL noise actor {args_cli.dsrl_actor} ({noise_rows} noise rows, {args_cli.actor_mode})")
    ticket = None
    if args_cli.ticket:
        tk = torch.load(os.path.abspath(args_cli.ticket), map_location=args_cli.device)
        ticket = tk["ticket"].to(args_cli.device)[None]  # (1, horizon, 16)
        print(f"[INFO]: golden ticket #{tk['index']} from {args_cli.ticket} (searched with DDIM-{tk['ddim_steps']})")
    pinned = () if args_cli.no_pin_state else PINNED_STATE_DIMS
    n_action_steps = args_cli.n_action_steps or model.config.n_action_steps
    pre = {k: v.to(args_cli.device) for k, v in load_stats(
        os.path.join(checkpoint, "policy_preprocessor_step_3_normalizer_processor.safetensors")).items()}
    post = {k: v.to(args_cli.device) for k, v in load_stats(
        os.path.join(checkpoint, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")).items()}
    img_h, img_w = model.config.image_features[next(iter(WRIST_CAMERAS))].shape[1:]
    # even quarter turns render the policy's portrait shape directly; odd ones render landscape and rotate to portrait
    render_h, render_w = (img_w, img_h) if args_cli.wrist_rot90 % 2 else (img_h, img_w)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    if args_cli.old_gripper:
        robot = FFW_BG2_WITHOUT_MIMIC_CFG.replace(
            prim_path=env_cfg.scene.robot.prim_path, init_state=env_cfg.scene.robot.init_state)
        master = robot.actuators["gripper_master"]
        robot.actuators = {**robot.actuators, "gripper_slave": robot.actuators["gripper_slave"].replace(
            stiffness=master.stiffness, damping=master.damping,
            effort_limit_sim=master.effort_limit_sim, velocity_limit_sim=master.velocity_limit_sim)}
        env_cfg.scene.robot = robot
    if args_cli.mimic_gripper or args_cli.rigid_mimic:
        # same start pose, but the robot USD whose finger joints mimic joint1 like the real gripper linkage
        env_cfg.scene.robot = FFW_BG2_CFG.replace(
            prim_path=env_cfg.scene.robot.prim_path, init_state=env_cfg.scene.robot.init_state)
    if args_cli.rigid_mimic:
        usd = os.path.join(os.path.dirname(FFW_BG2_CFG.spawn.usd_path), "FFW_BG2_rigid_mimic.usda")
        env_cfg.scene.robot = env_cfg.scene.robot.replace(spawn=env_cfg.scene.robot.spawn.replace(usd_path=usd))
    if args_cli.stiff_fingers:
        # finger joints 2-4 get joint1's drive instead of the soft gripper_slave drive (new dict: shared cfg untouched)
        actuators = env_cfg.scene.robot.actuators
        master, slave = actuators["gripper_master"], actuators["gripper_slave"]
        env_cfg.scene.robot.actuators = {**actuators, "gripper_slave": slave.replace(
            stiffness=master.stiffness, damping=master.damping,
            effort_limit_sim=master.effort_limit_sim, velocity_limit_sim=master.velocity_limit_sim)}
    if args_cli.no_finger_self_collision:
        usd = os.path.join(os.path.dirname(FFW_BG2_CFG.spawn.usd_path), "FFW_BG2_rigid_mimic_no_finger_collision.usda")
        env_cfg.scene.robot = env_cfg.scene.robot.replace(spawn=env_cfg.scene.robot.spawn.replace(usd_path=usd))
    if args_cli.gripper_effort is not None:
        actuators = env_cfg.scene.robot.actuators
        env_cfg.scene.robot.actuators = {**actuators, "gripper_master": actuators["gripper_master"].replace(
            effort_limit_sim=args_cli.gripper_effort)}
    if args_cli.gripper_armature is not None:
        actuators = env_cfg.scene.robot.actuators
        env_cfg.scene.robot.actuators = {**actuators, **{n: actuators[n].replace(armature=args_cli.gripper_armature)
                                                         for n in ("gripper_master", "gripper_slave")}}
    # start pose overrides
    overrides = {}
    for item in filter(None, args_cli.joint_pos.split(",")):
        name, value = item.split("=")
        name, value = name.strip(), float(value)
        if name.startswith("gripper_") and name.endswith("_joint1"):
            overrides.update({f"{name[:-1]}{i + 1}": value for i in range(4)})
        else:
            overrides[name] = value
    if overrides:
        init_state = env_cfg.scene.robot.init_state
        env_cfg.scene.robot.init_state = init_state.replace(joint_pos={**init_state.joint_pos, **overrides})
    if args_cli.rod_pos is not None:
        env_cfg.scene.rod.init_state = env_cfg.scene.rod.init_state.replace(pos=tuple(args_cli.rod_pos))
    if args_cli.rod_yaw:
        rod_init = env_cfg.scene.rod.init_state
        env_cfg.scene.rod.init_state = rod_init.replace(rot=rod_rot_with_yaw(rod_init.rot, args_cli.rod_yaw))
    # run the controller at the dataset rate (15 fps)
    env_cfg.decimation = round(1.0 / (15.0 * env_cfg.sim.dt))
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = 1e6  # no time-out resets during the rollout
    # absolute joint-position actions for arms and grippers; lift/head hold their default pose
    env_cfg.actions.lift_action = None
    for side in ("l", "r"):
        setattr(env_cfg.actions, f"arm_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=[f"arm_{side}_joint[1-7]"], scale=1.0, use_default_offset=False))
        # one gripper value for all four finger joints (the env's gripper drives only joint1; 2-4 follow its mimic joints)
        setattr(env_cfg.actions, f"gripper_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=[f"gripper_{side}_joint[1-4]"], scale=1.0, use_default_offset=False))
    calib = None
    if args_cli.wrist_calib:
        calib = {f"{side}_wrist_cam": json.load(open(os.path.join(args_cli.wrist_calib, f"{side}.json")))
                 for side in ("left", "right")}
    add_wrist_cameras(env_cfg.scene, render_h, render_w, args_cli.wrist_yaw_deg, calib=calib)
    add_head_camera(env_cfg.scene)
    if args_cli.robot == "sg2":
        # the real robot's model with the CAD gripper: same swap as the pick-cube scene (keeps this env's start pose,
        # gripper drives/armature and rod); the head camera prim path is remapped like the wrist ones
        from real2sim.common.collect_config import SceneConfig
        from real2sim.common.scene import sg2_path, use_sg2
        use_sg2(env_cfg, SceneConfig(robot="sg2", cad_gripper=args_cli.cad_gripper))
        env_cfg.scene.head_cam.prim_path = sg2_path(env_cfg.scene.head_cam.prim_path)
    if args_cli.board:   # the real table's far-edge foam board (real2sim/common/collect_config.py BoardConfig)
        from real2sim.common.collect_config import BoardConfig
        from real2sim.common.scene import board_cfgs
        for name, c in board_cfgs(BoardConfig()).items():
            setattr(env_cfg.scene, name, c)
    # third-person camera close in on the table, from the robot's front-left
    env_cfg.viewer.eye = (1.9, 1.3, 1.6)
    env_cfg.viewer.lookat = (0.45, 0.0, 0.85)
    env_cfg.viewer.resolution = (1280, 720)
    # hide command debug markers so they do not show up in the camera images
    for term in vars(env_cfg.commands).values():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    state_ids, _ = robot.find_joints(STATE_JOINTS, preserve_order=True)
    action_manager = unwrapped.action_manager
    term_dims = dict(zip(action_manager.active_terms, action_manager.action_term_dim))
    print(f"[INFO]: Action terms: {term_dims}")

    def get_observation():
        state = normalize_state(robot.data.joint_pos[:, state_ids], pre, pinned)  # (N, 22), odometry padded
        images, raw = [], []
        for key, cam in WRIST_CAMERAS.items():
            rgb = unwrapped.scene[cam["name"]].data.output["rgb"][..., :3]  # (N, H, W, 3) uint8
            rgb = torch.rot90(rgb, k=args_cli.wrist_rot90, dims=(1, 2))
            raw.append(rgb[0].cpu().numpy())
            img = rgb.permute(0, 3, 1, 2).float() / 255.0
            images.append((img - pre[f"{key}.mean"]) / (pre[f"{key}.std"] + 1e-8))
        batch = {
            OBS_STATE: state[:, None],  # (N, n_obs_steps=1, 22)
            OBS_IMAGES: torch.stack(images, dim=1)[:, None],  # (N, 1, num_cams, 3, H, W)
        }
        return batch, raw

    def to_env_action(policy_action):
        lo, hi = post["action.min"], post["action.max"]
        joint_targets = (policy_action + 1) / 2 * (hi - lo + 1e-8) + lo
        if args_cli.gripper_max is not None:
            joint_targets = joint_targets.clone()
            for i in (ACTION_SLICES["gripper_l_action"], ACTION_SLICES["gripper_r_action"]):
                joint_targets[:, i] = joint_targets[:, i].clamp(max=args_cli.gripper_max)
        parts = []
        for name in action_manager.active_terms:
            sl = ACTION_SLICES[name]
            part = joint_targets[:, sl]
            parts.append(part if isinstance(sl, slice) else part[:, None].expand(-1, term_dims[name]))
        return torch.cat(parts, dim=-1)

    torch.manual_seed(args_cli.seed)
    env.reset()
    # let the robot settle and the renderer warm up before the first observation
    with torch.inference_mode():
        hold = torch.cat([
            robot.data.default_joint_pos[:, action_manager.get_term(name)._joint_ids]
            for name in action_manager.active_terms
        ], dim=-1)
        for _ in range(10):
            env.step(hold)

    # record the joint state the policy starts from (compare against the real robot's start pose)
    video_dir = os.path.abspath(args_cli.video_dir)
    os.makedirs(video_dir, exist_ok=True)
    start_state = {
        name: {"actual": robot.data.joint_pos[0, i].item(), "default": robot.data.default_joint_pos[0, i].item()}
        for i, name in enumerate(robot.joint_names)
    }
    with open(os.path.join(video_dir, "start_state.json"), "w") as f:
        json.dump(start_state, f, indent=2)

    scene_frames, wrist_frames, head_frames = [], [], []
    rod = unwrapped.scene["rod"]
    rod_track = []  # rod position (env frame) after every step
    # left gripper finger joints 1-4 (joint1 drives the right finger, joint3 the left one): target and position
    grip_ids = robot.find_joints([f"gripper_l_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
    grip_log = []
    # per gripper: joint1 (how far it is closed) and the distance from its fingertip center to the rod's axis
    rod_half_len = env_cfg.scene.rod.spawn.height / 2
    tip_ids = {side: robot.find_bodies([f"gripper_{side}_rh_p12_rn_l2", f"gripper_{side}_rh_p12_rn_r2"],
                                       preserve_order=True)[0] for side in ("l", "r")}
    closed_ids = {side: robot.find_joints(f"gripper_{side}_joint1")[0][0] for side in ("l", "r")}

    def tip_to_rod_axis(side):
        tip = robot.data.body_pos_w[0, tip_ids[side]].mean(0)
        center = rod.data.root_pos_w[0]
        q = rod.data.root_quat_w[0]  # the rod's long axis is its local z
        w, x, y, z = q.tolist()
        axis = torch.tensor([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], device=tip.device)
        along = torch.dot(tip - center, axis).clamp(-rod_half_len, rod_half_len)
        return torch.linalg.norm(tip - (center + along * axis)).item()

    hold_log = []
    # per step: the env action (joint targets, action-term order) and the arm joints 1-7 (left then right) before it
    arm_ids = robot.find_joints([f"arm_{s}_joint{i + 1}" for s in ("l", "r") for i in range(7)], preserve_order=True)[0]
    arm_log = []
    action_queue = deque()
    with torch.inference_mode():
        for step in range(args_cli.steps):
            batch, raw = get_observation()
            wrist_frames.append(np.concatenate(raw, axis=1))
            head_frames.append(unwrapped.scene[HEAD_CAMERA["name"]].data.output["rgb"][0, ..., :3].cpu().numpy())
            if not action_queue:
                noise = ticket
                if actor is not None:  # DSRL: the actor picks the chunk's starting noise from the policy's features
                    cond = model._prepare_global_conditioning(batch)
                    z = actor(cond, deterministic=args_cli.actor_mode == "mean")[0]
                    noise = expand_noise(z, noise_rows, model.config.horizon)
                chunk = model.generate_actions(batch, noise=noise)[:, :n_action_steps]  # (N, n_action_steps, 16)
                action_queue.extend(chunk.transpose(0, 1))
                lo, hi = post["action.min"][7], post["action.max"][7]
                gripper_l = (chunk[0, 0, 7] + 1) / 2 * (hi - lo + 1e-8) + lo
                print(f"[INFO]: step {step}: new action chunk, gripper_l target {gripper_l.item():.3f}")
                # state dims outside the training range ([-1, 1] after normalization)
                ood = {STATE_JOINTS[j] if j < len(STATE_JOINTS) else f"odom{j}": round(v, 2)
                       for j, v in enumerate(batch[OBS_STATE][0, 0].tolist()) if abs(v) > 1.05}
                print(f"[INFO]: step {step}: out-of-range normalized state {ood}")
            env_action = to_env_action(action_queue.popleft())
            arm_log.append({"chunk_start": len(action_queue) == n_action_steps - 1,
                            "target": [round(v, 4) for v in env_action[0].tolist()],
                            "pos": [round(v, 4) for v in robot.data.joint_pos[0, arm_ids].tolist()]})
            env.step(env_action)
            scene_frames.append(env.render())
            rod_track.append((rod.data.root_pos_w[0] - unwrapped.scene.env_origins[0]).tolist())
            grip_log.append({"t": round((step + 1) / 15.0, 4),
                             "target": [round(v, 4) for v in robot.data.joint_pos_target[0, grip_ids].tolist()],
                             "pos": [round(v, 4) for v in robot.data.joint_pos[0, grip_ids].tolist()]})
            hold_log.append({side: (robot.data.joint_pos[0, closed_ids[side]].item(), tip_to_rod_axis(side))
                             for side in ("l", "r")})

    # picked up = rod held at least 5 cm above its start for at least 1 s (15 steps), so a toss does not count
    rod_track = np.array(rod_track)
    lifted = rod_track[:, 2] - rod_track[0, 2] >= 0.05
    longest, run = 0, 0
    for up in lifted:
        run = run + 1 if up else 0
        longest = max(longest, run)
    # a gripper holds the rod when it is closed past its open start (> 0.3) with its fingertip center within the rod
    # radius + 2 cm of the rod's axis; handover = picked and the right gripper holds the rod in the last second
    rod_radius = env_cfg.scene.rod.spawn.radius

    def holds(side, entry):
        closed, dist = entry[side]
        return closed > 0.3 and dist < rod_radius + 0.02

    last_s = hold_log[-15:]
    lifted_end = bool(lifted[-15:].all())
    summary = {
        "checkpoint": os.path.basename(checkpoint), "seed": args_cli.seed, "real_episode": args_cli.real_episode,
        "ddim_steps": args_cli.ddim_steps, "dsrl_actor": args_cli.dsrl_actor or None, "ticket": args_cli.ticket or None,
        "actor_mode": args_cli.actor_mode if args_cli.dsrl_actor else None, "pin_state": not args_cli.no_pin_state,
        "rod_yaw_deg": args_cli.rod_yaw,
        "rod_start": rod_track[0].tolist(), "rod_end": rod_track[-1].tolist(),
        "rod_max_lift_m": float(rod_track[:, 2].max() - rod_track[0, 2]),
        "steps_lifted_5cm": int(lifted.sum()), "longest_lift_steps": longest, "picked": longest >= 15,
        "lifted_at_end": lifted_end,
        "left_holds_at_end": all(holds("l", e) for e in last_s),
        "right_holds_at_end": all(holds("r", e) for e in last_s),
        "handed_over": bool(longest >= 15 and lifted_end and all(holds("r", e) for e in last_s)),
        "gripper_l_joints_1_to_4": grip_log,
        "action_terms": list(action_manager.active_terms),
        "actions_and_arm_joints": arm_log,
        "grippers_closed_and_tip_to_rod_axis_m": [
            {side: [round(v, 4) for v in e[side]] for side in e} for e in hold_log],
    }
    with open(os.path.join(video_dir, "rollout_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO]: Rod max lift {summary['rod_max_lift_m'] * 100:.1f} cm, held >= 5 cm for {longest} steps,"
          f" picked={summary['picked']}, left/right hold at end {summary['left_holds_at_end']}/"
          f"{summary['right_holds_at_end']}, handed_over={summary['handed_over']}")

    iio.imwrite(os.path.join(video_dir, "scene.mp4"), np.stack(scene_frames), fps=15)
    iio.imwrite(os.path.join(video_dir, "wrist_cameras.mp4"), np.stack(wrist_frames), fps=15)
    iio.imwrite(os.path.join(video_dir, "head_camera.mp4"), np.stack(head_frames), fps=15)
    # head camera next to the two wrist views (wrist views scaled to the head image height)
    wrist = np.stack(wrist_frames)
    scale = HEAD_CAMERA["height"] / wrist.shape[1]
    wrist = torch.nn.functional.interpolate(
        torch.from_numpy(wrist).permute(0, 3, 1, 2).float(), scale_factor=scale, mode="bilinear"
    ).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    iio.imwrite(os.path.join(video_dir, "all_cameras.mp4"),
                np.concatenate([np.stack(head_frames), wrist], axis=2), fps=15)
    print(f"[INFO]: Saved rollout videos to: {video_dir}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
