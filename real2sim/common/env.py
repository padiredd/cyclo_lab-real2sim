"""The environment config every task builds on: the ROBOTIS FFW tabletop env (Cyclo-Reach-FFW-BG2-v0) set up for
15 Hz absolute joint-position control of both arms and grippers, with the real wrist cameras.

build_env_cfg() sets the start pose (optional overrides), gripper armature, light layout per env, the control rate and
the cameras; SceneVariation holds the optional rod/table/light variations of the rod-pick out-of-distribution tests.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, so `import real2sim...` works
from dataclasses import dataclass

from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab_tasks.utils import parse_env_cfg

import cyclo_lab  # noqa: F401  (registers the Cyclo-* gym envs)

from real2sim.common.cameras import add_wrist_cameras


@dataclass
class RealDynamics:
    """Robot timing and gripper settings measured by replaying real episodes in the sim (real2sim/replay_test/README.md).
    Default off (build_env_cfg(real_dynamics=None)); RealDynamics() = the measured values."""
    arm_delay_ms: float = 110.0    # the real arm follows its commands ~160 ms late, the sim's PD drives ~50 ms
    gripper_delay_ms: float = 30.0  # the real gripper ~80 ms late; the sim (at the real speed limit below) ~50 ms
    arm_smooth_ms: float = 0.0     # moving average on the arm targets (the servos' time-based profile, 300 ms on the robot);
                                   # with it, arm_delay_ms ~10 keeps the measured ~160 ms lag on slow motion
    gripper_velocity: float = 1.35  # rad/s, the real gripper's top closing speed (the robot cfg's limit is 2.2)
    gripper_effort: float | None = None  # N m on gripper joint1; None = the robot cfg's 30. The real 661 mA current
                                         # limit is ~6 N m (~57 N), but at 6 the sim lets the rod and the cup slip out
                                         # in replays the real robot completed (rod 23/26 vs 25/26; cup handovers)
    physics_hz: float = 120.0      # physics rate (the env's is 60; the replays ran at 100); a multiple of 15 Hz control


@dataclass
class SceneVariation:
    rod_mass: float | None = None  # kg (nominal 0.1)
    rod_friction: float | None = None  # static = dynamic (nominal 2.0)
    rod_color: tuple | None = None  # RGB (nominal navy (0, 0.01, 0.08))
    table_color: tuple | None = None  # RGB (nominal grey (0.05, 0.05, 0.05))
    light_scale: float = 1.0  # all light intensities x this
    ceiling_lights: bool = True  # False = dome light only (no glare spots)
    start_joint_noise: float = 0.0  # rad, uniform +- on arm joints 1-7 at reset

def _position_action(joints, delay_s, smooth_s=0.0):
    """Absolute joint-position action on these joints, applied delay_s late after a smooth_s moving average
    (both 0 = the plain Isaac Lab term)."""
    if delay_s > 0 or smooth_s > 0:
        from real2sim.common.delayed_action import DelayedJointPositionActionCfg
        return DelayedJointPositionActionCfg(asset_name="robot", joint_names=[joints], scale=1.0,
                                             use_default_offset=False, delay_s=delay_s, smooth_s=smooth_s)
    return JointPositionActionCfg(asset_name="robot", joint_names=[joints], scale=1.0, use_default_offset=False)


def build_env_cfg(num_envs, device, wrist_rot90=1, wrist_yaw_deg=0.0, gripper_armature=0.01, wrist_calib=None,
                  variation=SceneVariation(), task="Cyclo-Reach-FFW-BG2-v0", img_hw=(424, 240), joint_pos=None,
                  env_spacing=10.0, real_dynamics: RealDynamics | None = None):
    """The env config shared by the rod-pick eval/training envs and the block-pick demo collector (block_pick_env.py):
    start pose, gripper armature, scene variation, lights per env, 15 Hz absolute joint-position control, wrist cameras.
    joint_pos: optional start-pose overrides {joint name: rad} on top of the env's yaml start (a gripper_*_joint1
    value is applied to all four finger joints of that gripper, as in rollout_diffusion_policy.py --joint_pos).
    real_dynamics: RealDynamics() to delay the arm/gripper commands like the real robot, give the gripper the real
    closing speed and force and run the physics at physics_hz (None = the env as before)."""
    env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs)
    if joint_pos:
        overrides = {}
        for name, value in joint_pos.items():
            if name.startswith("gripper_") and name.endswith("_joint1"):
                overrides.update({f"{name[:-1]}{i + 1}": value for i in range(4)})
            else:
                overrides[name] = value
        init_state = env_cfg.scene.robot.init_state
        env_cfg.scene.robot.init_state = init_state.replace(joint_pos={**init_state.joint_pos, **overrides})
    actuators = env_cfg.scene.robot.actuators
    env_cfg.scene.robot.actuators = {**actuators, **{n: actuators[n].replace(armature=gripper_armature)
                                                     for n in ("gripper_master", "gripper_slave")}}
    if real_dynamics is not None:
        a = env_cfg.scene.robot.actuators
        a["gripper_master"] = a["gripper_master"].replace(velocity_limit_sim=real_dynamics.gripper_velocity)
        if real_dynamics.gripper_effort is not None:
            a["gripper_master"] = a["gripper_master"].replace(effort_limit_sim=real_dynamics.gripper_effort)
        env_cfg.sim.dt = 1.0 / real_dynamics.physics_hz
    rod = env_cfg.scene.rod.spawn
    if variation.rod_mass is not None:
        rod = rod.replace(mass_props=rod.mass_props.replace(mass=variation.rod_mass))
    if variation.rod_friction is not None:
        rod = rod.replace(physics_material=rod.physics_material.replace(
            static_friction=variation.rod_friction, dynamic_friction=variation.rod_friction))
    if variation.rod_color is not None:
        rod = rod.replace(visual_material=rod.visual_material.replace(diffuse_color=tuple(variation.rod_color)))
    env_cfg.scene.rod.spawn = rod
    if variation.table_color is not None:
        table = env_cfg.scene.table.spawn
        env_cfg.scene.table.spawn = table.replace(
            visual_material=table.visual_material.replace(diffuse_color=tuple(variation.table_color)))
    # Envs far enough apart that no neighbour's table or robot shows in a wrist image and the ceiling lights of one
    # env barely reach the next (the single-env rollout scene has nothing nearby). The ceiling lights are spawned per
    # env (the scene cfg puts them at fixed world positions, i.e. only over env 0) so every env gets the glare spots.
    env_cfg.scene.env_spacing = env_spacing
    for name in ("light", "ceiling_light_0", "ceiling_light_1"):
        light = getattr(env_cfg.scene, name)
        if name.startswith("ceiling") and not variation.ceiling_lights:
            setattr(env_cfg.scene, name, None)
        else:
            light.spawn = light.spawn.replace(intensity=light.spawn.intensity * variation.light_scale)
            if name.startswith("ceiling"):
                light.prim_path = "{ENV_REGEX_NS}/" + name
    # 15 Hz control, no time-out resets, absolute joint-position actions for arms and grippers (as in the rollouts)
    env_cfg.decimation = round(1.0 / (15.0 * env_cfg.sim.dt))
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = 1e6
    env_cfg.actions.lift_action = None
    arm_delay = real_dynamics.arm_delay_ms / 1000.0 if real_dynamics else 0.0
    grip_delay = real_dynamics.gripper_delay_ms / 1000.0 if real_dynamics else 0.0
    for side in ("l", "r"):
        arm_smooth = real_dynamics.arm_smooth_ms / 1000.0 if real_dynamics else 0.0
        setattr(env_cfg.actions, f"arm_{side}_action", _position_action(f"arm_{side}_joint[1-7]", arm_delay, arm_smooth))
        setattr(env_cfg.actions, f"gripper_{side}_action", _position_action(f"gripper_{side}_joint[1-4]", grip_delay))
    img_h, img_w = img_hw
    render_h, render_w = (img_w, img_h) if wrist_rot90 % 2 else (img_h, img_w)
    add_wrist_cameras(env_cfg.scene, render_h, render_w, wrist_yaw_deg, calib=wrist_calib)
    for term in vars(env_cfg.commands).values():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False
    return env_cfg
