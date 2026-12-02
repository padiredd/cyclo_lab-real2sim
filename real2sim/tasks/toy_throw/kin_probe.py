"""Sim body positions at given left-arm poses, to check the offline URDF model (throw_opt.py) against the sim robot.

Env 0 = the yaml start pose; envs 1.. = random left-arm poses inside the joint limits (seed 0). Writes
data_local/outputs/real2sim/tasks/toy_throw/kin_probe.json: per env the 7 left-arm joints and the world positions (env
frame) of the left arm's links 3-7, the gripper bodies, the TCP (fingertip midpoint, common/arm_ik.py), the right arm's
links 3-7 + gripper bodies.

    real2sim/run.sh --gpu 4 --name kin_probe real2sim/tasks/toy_throw/kin_probe.py --real_sim
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
import argparse
import dataclasses
import json
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=12)
p.add_argument("--real_sim", action="store_true")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import torch                                                                   # noqa: E402

from real2sim.common.arm_ik import ArmIK                                       # noqa: E402
from real2sim.common.collect_config import BoardConfig, CollectConfig          # noqa: E402
from real2sim.common.env import RealDynamics                                   # noqa: E402
from real2sim.common.scene import PickCubeScene                                # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
OUT = REPO / "data_local/outputs/real2sim/tasks/toy_throw/kin_probe.json"
N, dev = a.n, "cuda:0"
cfg = CollectConfig(arm="l")
cfg.scene = dataclasses.replace(cfg.scene, robot="sg2", cad_gripper=True, head_camera=True, board=BoardConfig(),
                                wrist_calib=str(REPO / "real2sim/assets/real_gripper/wrist_calib"),
                                real_dynamics=RealDynamics(arm_delay_ms=0.0, gripper_delay_ms=0.0))
if a.real_sim:
    cfg.scene = dataclasses.replace(cfg.scene, head_calib=str(REPO / "real2sim/assets/real_gripper/head_calib/head.json"),
                                    real_look=str(REPO / "real2sim/assets/real_look/look.json"))
scene = PickCubeScene(N, dev, cfg.cube, cfg.scene)
U = scene.unwrapped
isc, sim, org, robot = U.scene, U.sim, scene.origins, scene.robot
LARM = scene.arm_ids["l"]
scene.reset(torch.tensor([[1.15, 0.90, 0.0]] * N, device=dev))
ik = ArmIK(robot, "l", dev)
q = robot.data.joint_pos.clone()
lo = robot.data.soft_joint_pos_limits[0, LARM, 0] + 0.05
hi = robot.data.soft_joint_pos_limits[0, LARM, 1] - 0.05
g = torch.Generator(device="cpu").manual_seed(0)
r = torch.rand(N - 1, 7, generator=g).to(dev)
q[1:, LARM] = lo + (hi - lo) * r
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
robot.set_joint_position_target(q)
isc.write_data_to_sim()
sim.forward()
isc.update(0.0)
names = robot.body_names
want = [b for b in names if b.startswith(("arm_l_link", "gripper_l_", "arm_r_link", "gripper_r_"))]
ids = [names.index(b) for b in want]
pos = (robot.data.body_pos_w[:, ids] - org[:, None]).cpu()
tcp, _ = ik.tcp_pose_w()
tcp = (tcp - org).cpu()
qa = robot.data.joint_pos[:, LARM].cpu()
res = dict(bodies=want, envs=[dict(q=[round(float(x), 5) for x in q[i, LARM].cpu()],
                                   q_read=[round(float(x), 5) for x in qa[i]],
                                   tcp=[round(float(x), 5) for x in tcp[i]],
                                   pos={b: [round(float(x), 5) for x in pos[i, k]] for k, b in enumerate(want)})
                              for i in range(N)])
os.makedirs(OUT.parent, exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(f"[PROBE] env 0 TCP {res['envs'][0]['tcp']}, arm_l_link7 {res['envs'][0]['pos']['arm_l_link7']}", flush=True)
print(f"[PROBE] wrote {OUT}", flush=True)
print("[PROBE] done", flush=True)
os._exit(0)
