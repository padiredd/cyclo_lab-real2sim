"""Where does the sim gripper stop on an object of known size? A ruler for reading object sizes off the real gripper.

The real gripper closes until it touches the object and then holds at its current limit, so its joint1 value at rest
says how wide the object is between the fingertip pads. Here, one env per diameter: a fixed (kinematic) sphere of that
diameter sits between the open left fingertips, the gripper is commanded closed (1.10) and its joint1 value after it
stops is read. Inverting the curve at the real stop value gives the object width (rod: 0.42, lime block: 0.78).

--block_k adds the 5 x 5 x 4 cm block (sim_scene.object_cfg, SimParams.block_size) once per compliant-contact stiffness
(N/m, 0 = rigid), oriented with two faces across the closing fingers: where the gripper stops on a foam block of that
softness. The gripper force comes from --params (e.g. {"actuators": {"gripper_master": {"effort_limit_sim": 6.0}}}).

Usage (container, repo root):
    real2sim/run.sh --gpu 4 --name probe_gap real2sim/replay_test/probe_gripper_gap.py [--params P] [--block_k 0 5000 1e4]
Prints the table and writes data_local/replay_test/gripper_gap.json (--out).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--diameters_cm", type=float, nargs="+",
                    default=[3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5])
parser.add_argument("--pad_offset", type=float, default=0.03,
                    help="Sphere centre this far past the fingertip link origins along the approach axis (m).")
parser.add_argument("--params", default=None)
parser.add_argument("--block_k", type=float, nargs="*", default=[], help="Block compliant-contact stiffnesses (N/m; 0 = rigid).")
parser.add_argument("--block_damping", type=float, default=50.0, help="Compliant-contact damping (N s/m).")
parser.add_argument("--out", default="data_local/replay_test/gripper_gap.json")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import dataclasses
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gymnasium as gym
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import RigidObjectCfg

from sim_scene import REPO, build_scene, load_params, object_cfg


def block_quat(x_dir, z_dir):
    """wxyz quaternion of a frame whose x axis is x_dir (the fingers' closing direction) and z axis is z_dir (the
    approach direction), made orthonormal."""
    x = x_dir / x_dir.norm()
    z = z_dir - (z_dir @ x) * x
    z = z / z.norm()
    y = torch.linalg.cross(z, x)
    from isaaclab.utils.math import quat_from_matrix
    return quat_from_matrix(torch.stack([x, y, z], dim=1))  # columns = the block's axes in world


def main():
    p = load_params(args_cli.params)
    diams = [d / 100 for d in args_cli.diameters_cm]
    ks = list(args_cli.block_k)
    n = len(diams) + len(ks) + 1  # envs: spheres, blocks, and the last one with no object (the fully closed value)
    cfg = build_scene(p, args_cli.device, num_envs=n)
    cfg.scene.rod = None
    for k, stiff in enumerate(ks):
        pk = dataclasses.replace(p, compliance={"block": [stiff, args_cli.block_damping]} if stiff > 0 else {})
        c = object_cfg("block", pk, kinematic=True, prim_name=f"Block_{k}")
        c.init_state = c.init_state.replace(pos=(50.0, 0.0, 0.0))
        setattr(cfg.scene, f"block_{k}", c)
    for k, d in enumerate(diams):
        setattr(cfg.scene, f"sphere_{k}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Sphere_{k}",
            spawn=sim_utils.SphereCfg(
                radius=d / 2,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(50.0, 0.0, 0.0))))
    env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
    uw = env.unwrapped
    env.reset()
    sim, scene, robot = uw.sim, uw.scene, uw.scene["robot"]
    dev, dt = uw.device, uw.physics_dt
    fingers = robot.find_joints([f"gripper_l_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
    j1 = fingers[0]
    tips = robot.find_bodies("gripper_l_rh_p12_rn_[lr]2")[0]
    base = robot.find_bodies("arm_l_link7")[0]  # the gripper is fixed to link 7 (no gripper base body)
    print(f"[GAP] tips {[robot.body_names[i] for i in tips]}, base {[robot.body_names[i] for i in base]}", flush=True)

    def step(k=1):
        for _ in range(k):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=dt)

    with torch.inference_mode():
        q = robot.data.default_joint_pos.clone()
        q[:, fingers] = 0.0
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)
        step(30)
        pos = robot.data.body_pos_w
        mid = pos[:, tips].mean(1)
        approach = mid - pos[:, base[0]]
        approach = approach / approach.norm(dim=-1, keepdim=True)
        centre = mid + args_cli.pad_offset * approach
        open_gap = (pos[:, tips[0]] - pos[:, tips[1]]).norm(dim=-1)
        for k in range(len(diams)):
            pose = torch.zeros(n, 7, device=dev)
            pose[:, 3] = 1.0
            pose[:, 0] = 50.0
            pose[:, :3] += scene.env_origins
            pose[k, :3] = centre[k]
            scene[f"sphere_{k}"].write_root_pose_to_sim(pose)
        close_dir = pos[:, tips[0]] - pos[:, tips[1]]
        for k in range(len(ks)):
            e = len(diams) + k
            pose = torch.zeros(n, 7, device=dev)
            pose[:, 3] = 1.0
            pose[:, 0] = 50.0
            pose[:, :3] += scene.env_origins
            pose[e, :3] = centre[e]
            pose[e, 3:] = block_quat(close_dir[e], approach[e])
            scene[f"block_{k}"].write_root_pose_to_sim(pose)
        step(10)
        q_open = robot.data.joint_pos[:, j1].clone()
        target = robot.data.joint_pos_target.clone()
        target[:, fingers] = 1.10
        robot.set_joint_position_target(target)
        step(int(2.0 / dt))
        q_stop = robot.data.joint_pos[:, j1].tolist()
        torque = robot.data.applied_torque[:, j1].tolist()
    rows = [{"diameter_cm": round(d * 100, 2), "stop": round(s, 4), "torque": round(t, 2)}
            for d, s, t in zip(diams, q_stop, torque)]
    blocks = [{"block_k": k, "stop": round(q_stop[len(diams) + i], 4), "torque": round(torque[len(diams) + i], 2)}
              for i, k in enumerate(ks)]
    rows.append({"diameter_cm": 0.0, "stop": round(q_stop[-1], 4), "torque": round(torque[-1], 2)})
    print(f"[GAP] open joint1 {q_open[0]:.3f}, fingertip-link distance when open {open_gap[0] * 100:.1f} cm", flush=True)
    for r in rows:
        print(f"[GAP] diameter {r['diameter_cm']:5.1f} cm -> stops at {r['stop']:.3f} (torque {r['torque']:.1f})", flush=True)
    d_cm = np.array([r["diameter_cm"] for r in rows[:-1]])
    s = np.array([r["stop"] for r in rows[:-1]])
    order = np.argsort(s)
    inv = {f"{v}": round(float(np.interp(v, s[order], d_cm[order])), 2) for v in (0.42, 0.78)}
    print(f"[GAP] object width for a stop at 0.42 (real rod): {inv['0.42']} cm; at 0.78 (real lime block): {inv['0.78']} cm",
          flush=True)
    for b in blocks:
        print(f"[GAP] 5 cm block, contact stiffness {b['block_k']:g} N/m -> stops at {b['stop']:.3f} "
              f"(torque {b['torque']:.1f})", flush=True)
    out = REPO / args_cli.out
    json.dump({"pad_offset": args_cli.pad_offset, "params": args_cli.params, "rows": rows, "width_at_stop": inv,
               "blocks": blocks}, open(out, "w"), indent=1)
    print("[GAP] done", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
