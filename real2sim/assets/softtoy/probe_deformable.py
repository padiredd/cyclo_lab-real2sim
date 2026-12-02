"""Bare soft-body probe: the deformable panda alone on a ground plane (no robot, no cameras), to tune the PhysX FEM
settings fast. Prints, every 0.2 s for --seconds, the toy's tilt, sink and how far its nodes are from the rigid rest
shape (best rigid fit); then, with --squeeze, closes two kinematic boxes on the head (like gripper pads) and prints the
head's width.

  real2sim/run.sh --gpu 4 --name probe real2sim/assets/softtoy/probe_deformable.py --dt 0.0083 --iters 64
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--usd", default="panda_plush_deformable.usda")
p.add_argument("--dt", type=float, default=1 / 60)
p.add_argument("--iters", type=int, default=None, help="override physxDeformable:solverPositionIterationCount")
p.add_argument("--res", type=int, default=None, help="override physxDeformable:simulationHexahedralResolution")
p.add_argument("--youngs", type=float, default=None, help="override the material's Young's modulus (Pa)")
p.add_argument("--seconds", type=float, default=3.0)
p.add_argument("--squeeze", type=float, default=0.0, help="m per side the two pads push into the head (0 = none)")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.headless = True
app = AppLauncher(a).app

import torch                                   # noqa: E402
import isaaclab.sim as sim_utils               # noqa: E402
import isaaclab.utils.math as mu               # noqa: E402
from isaaclab.assets import DeformableObject, DeformableObjectCfg, RigidObject, RigidObjectCfg   # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext   # noqa: E402

from real2sim.assets.softtoy.softtoy_assets import ASSET_DIR   # noqa: E402

dev = "cuda:0"
sim = SimulationContext(SimulationCfg(dt=a.dt, device=dev))
ground = sim_utils.GroundPlaneCfg()
ground.func("/World/ground", ground)
toy = DeformableObject(DeformableObjectCfg(
    prim_path="/World/Toy", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, a.usd)),
    init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.002))))
pads = []
if a.squeeze > 0:
    for k, sy in enumerate((1, -1)):
        pads.append(RigidObject(RigidObjectCfg(
            prim_path=f"/World/Pad{k}", spawn=sim_utils.CuboidCfg(
                size=(0.02, 0.006, 0.03), collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, sy * 0.045, 0.097)))))
stage = sim_utils.get_current_stage()
mesh = stage.GetPrimAtPath("/World/Toy/mesh")
if a.iters is not None:
    mesh.GetAttribute("physxDeformable:solverPositionIterationCount").Set(a.iters)
if a.res is not None:
    mesh.GetAttribute("physxDeformable:simulationHexahedralResolution").Set(a.res)
if a.youngs is not None:
    stage.GetPrimAtPath("/World/Toy/DeformableMaterial").GetAttribute("physxDeformableBodyMaterial:youngsModulus").Set(a.youngs)
sim.reset()
rest = toy.data.default_nodal_state_w[0, :, :3].clone() - torch.tensor([0.0, 0.0, 0.002], device=dev)
head = rest[:, 2] > 0.075
print(f"[PROBE] {a.usd} dt {a.dt:.4f} iters {mesh.GetAttribute('physxDeformable:solverPositionIterationCount').Get()} "
      f"res {mesh.GetAttribute('physxDeformable:simulationHexahedralResolution').Get()} E "
      f"{stage.GetPrimAtPath('/World/Toy/DeformableMaterial').GetAttribute('physxDeformableBodyMaterial:youngsModulus').Get()}: "
      f"{rest.shape[0]} nodes, {toy.max_collision_vertices_per_body} collision vertices", flush=True)


def frame():
    w = toy.data.nodal_pos_w[0]
    lc, wc = rest.mean(0), w.mean(0)
    U, S, Vt = torch.linalg.svd((rest - lc).T @ (w - wc))
    d = torch.sign(torch.det(Vt.T @ U.T))
    R = Vt.T @ torch.diag(torch.tensor([1.0, 1.0, float(d)], device=dev)) @ U.T
    t = wc - R @ lc
    loc = (w - t) @ R
    tilt = math.degrees(math.acos(float(R[2, 2].clamp(-1, 1))))
    tilt = math.copysign(tilt, float(R[0, 2]))                      # + = leaning toward the face (+x), - = backward
    hy = loc[head, 1]
    return tilt, 1000 * float(t[2]), 1000 * float((loc - rest).norm(dim=-1).max()), 1000 * float(hy.max() - hy.min())


steps = round(a.seconds / a.dt)
every = max(1, round(0.2 / a.dt))
for i in range(steps):
    sim.step(); toy.update(a.dt)
    if i % every == 0 or i == steps - 1:
        tilt, z, dmax, hw = frame()
        print(f"[PROBE] t {i * a.dt:.2f} s: tilt {tilt:5.1f} deg, origin z {z:+5.1f} mm, largest node offset {dmax:5.1f} mm, "
              f"head nodes {hw:.1f} mm across", flush=True)
if pads:
    tilt, z, dmax, hw0 = frame()
    n = round(1.0 / a.dt)
    for i in range(2 * n):                                   # 1 s closing, 1 s holding
        s = min(1.0, (i + 1) / n)
        for k, sy in enumerate((1, -1)):
            y = sy * (0.045 - s * (0.045 - 0.026 + a.squeeze))   # from 45 mm out to the head's side (26 mm) + squeeze
            pose = torch.tensor([[0.0, y, 0.097, 1.0, 0.0, 0.0, 0.0]], device=dev)
            pads[k].write_root_pose_to_sim(pose)
        sim.step(); toy.update(a.dt)
        for pd in pads:
            pd.update(a.dt)
    tilt, z, dmax, hw = frame()
    print(f"[PROBE] squeeze {1000 * a.squeeze:.0f} mm per side: head nodes {hw0:.1f} -> {hw:.1f} mm across, largest node "
          f"offset {dmax:.1f} mm, tilt {tilt:.1f} deg", flush=True)
print("[PROBE] done", flush=True)
os._exit(0)
