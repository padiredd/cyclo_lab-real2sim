"""How deep a gripper's meshes sit inside the cup (cup_basket task, 2026-11-02).

The user saw the right fingers pass through the blue cup at the handover (success_current_program_ep11.mp4). This
measures, every tick, for one gripper: the deepest point of its VISUAL meshes (what the cameras see: the CAD gripper
with --cad_gripper) and of its COLLISION shapes inside the cup's outer surface (straight taper, rim bead included).
Depth > 0 = inside the cup's outline. A finger resting on the cup reads ~0 (collider) and <= ~0 (visual).

Mesh points are taken once from env_0's USD (each body's meshes in that body's frame) and posed every tick from the
physics body poses, so it works for every env.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, so `import real2sim...` works
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics
import isaaclab.utils.math as mu

from real2sim.assets.objects.geometry import CUP


def _points(body_prim, collision, max_pts=4000, seed=0):
    xf_inv = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    pts = []
    for p in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        is_col = p.HasAPI(UsdPhysics.CollisionAPI)
        if collision != is_col:
            continue
        if not collision and UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if not collision and UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        rel = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * xf_inv
        pp = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pp:
            pts += [list(rel.Transform(q)) for q in pp]
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    if len(pts) > max_pts:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_pts, replace=False)]
    return pts


class CupPenetration:
    def __init__(self, scene, side="r", env0="/World/envs/env_0/Robot", cup=CUP):
        r, stage = scene.robot, scene.unwrapped.sim.stage
        self.robot, self.cup, self.dev = r, scene.obj, scene.robot.data.body_pos_w.device
        names = [n for n in r.body_names if n.startswith(f"gripper_{side}_")]
        prims = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(env0)) if p.GetName() in names}
        self.parts = {}   # kind -> (points (P,3), body index per point (P,), body names)
        for kind in ("visual", "collision"):
            P, B = [], []
            for n in names:
                if n not in prims:
                    continue
                q = _points(prims[n], kind == "collision")
                if len(q):
                    P.append(q); B += [r.body_names.index(n)] * len(q)
            self.parts[kind] = (torch.tensor(np.concatenate(P), device=self.dev), torch.tensor(B, device=self.dev))
        self.summary = {k: {r.body_names[b]: int((v[1] == b).sum()) for b in v[1].unique().tolist()} for k, v in self.parts.items()}
        self.rb, self.rt, self.h = cup["bottom_d"] / 2, cup["top_d"] / 2 + cup["bead"], cup["height"]   # cup: geometry dict

    def depth(self):
        """{kind: (max depth (n,) m, body index of the deepest point (n,))}."""
        d = self.robot.data
        cp, cq = self.cup.data.root_pos_w, self.cup.data.root_quat_w
        out = {}
        for kind, (pts, bid) in self.parts.items():
            pw = mu.quat_apply(d.body_quat_w[:, bid], pts.unsqueeze(0).expand(len(cp), -1, -1)) + d.body_pos_w[:, bid]
            pc = mu.quat_apply_inverse(cq.unsqueeze(1).expand(-1, pts.shape[0], -1), pw - cp.unsqueeze(1))
            rho, z = pc[..., :2].norm(dim=-1), pc[..., 2]
            r_out = self.rb + (self.rt - self.rb) * z.clamp(0, self.h) / self.h
            dep = torch.where((z > 0.002) & (z < self.h - 0.001), r_out - rho, torch.full_like(rho, -1.0))
            m, k = dep.max(-1)
            out[kind] = (m, bid[k])
        return out
