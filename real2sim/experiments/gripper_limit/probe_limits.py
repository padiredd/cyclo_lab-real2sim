"""Gripper finger joint limits as PhysX enforces them, and how far each gripper closes on air when commanded past them.
Scene = the --real_setup robot (SG2 + CAD gripper). Usage: real2sim/run.sh --gpu 4 real2sim/experiments/gripper_limit/probe_limits.py"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--command", type=float, default=1.30)
parser.add_argument("--real_dynamics", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app
import torch  # noqa: E402
from real2sim.common.collect_config import BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

cfg = CollectConfig(arm="l")
cfg.scene.robot, cfg.scene.cad_gripper = "sg2", True
cfg.scene.table_raise = table_raise_for_inches(29.25)
if args.real_dynamics:
    from real2sim.common.env import RealDynamics
    cfg.scene.real_dynamics = RealDynamics()
scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene)
r = scene.robot
names = [f"gripper_{s}_joint{i}" for s in "lr" for i in range(1, 7)]
ids, found = r.find_joints(names, preserve_order=True)
lim = r.data.joint_pos_limits[0, ids]
for n, l in zip(found, lim):
    print(f"[PROBE] limit {n}: {float(l[0]):+.4f} .. {float(l[1]):+.4f}")
for a in ("gripper_master", "gripper_slave"):
    act = r.actuators[a]
    print(f"[PROBE] actuator {a}: joints {act.joint_names} stiffness {act.stiffness[0].tolist()} damping {act.damping[0].tolist()}")
scene.reset(torch.tensor([[0.40, 0.0, 0.0]], device="cuda:0"))
for t in range(60):
    scene.set_gripper_targets("l", torch.tensor([args.command], device="cuda:0"))
    scene.set_gripper_targets("r", torch.tensor([args.command], device="cuda:0"))
    scene.step()
q = r.data.joint_pos[0, ids]
print("[PROBE] closed on air (command %.2f): " % args.command + ", ".join(f"{n[8:]} {float(v):.4f}" for n, v in zip(found, q)))
print("[PROBE] done", flush=True)
