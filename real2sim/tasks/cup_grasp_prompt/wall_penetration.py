"""How deep the left hand (fingers, outer bars and the palm/wrist link) sits inside the cup's WALL (the hollow-cup version of common/penetration.py).

The user saw the hand pass through the cup in the prompt-test videos (2026-11-15). A finger inside the hollow cup is a
legitimate rim pinch, so "inside the cup's outline" is not the right test here. This measures, every tick, how far the
gripper's mesh points are inside the cup's solid material:
    above SOLID_TOP   the wall: between the outer surface and `wall` inside it
    below SOLID_TOP   the whole cross-section (the collider is solid there)
Depth = the shortest way out of that solid (through the outer surface, the inner surface, or the rim's top), in metres;
<= 0 = not inside. Two point sets, as common/penetration.py: the gripper's VISUAL meshes (what the videos show: the CAD
gripper) and its COLLISION shapes (what the physics uses). The outline is the cup's COLLIDER (vertical rim band and grip band, taper elsewhere);
the drawn cup is a straight taper that lies up to 2.9 mm inside the collider's vertical bands.
Import after the Isaac app is launched.
"""
import torch
from pxr import Usd
import isaaclab.utils.math as mu

from real2sim.assets.objects.geometry import CUP_HANDOVER
from real2sim.common.penetration import _points

SOLID_TOP = 0.050      # m, geometry.CUP_HOLLOW_GRIP_BAND[1]: the collider is solid below this
GRIP_BAND_LO = 0.025   # m, geometry.CUP_HOLLOW_GRIP_BAND[0]
RIM_BAND = 0.030       # m, geometry.CUP_HOLLOW_BAND: the top of the collider wall is vertical


class WallPenetration:
    def __init__(self, scene, cup, wall, side="l", env0="/World/envs/env_0/Robot", c=CUP_HANDOVER):
        r, stage = scene.robot, scene.unwrapped.sim.stage
        self.robot, self.cup, self.wall = r, cup, float(wall)
        dev = r.data.body_pos_w.device
        names = [n for n in r.body_names if n.startswith(f"gripper_{side}_")] + [f"arm_{side}_link7"]   # fingers, outer bars, palm
        prims = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(env0)) if p.GetName() in names}
        self.parts, self.names = {}, r.body_names
        for kind in ("visual", "collision"):
            P, B = [], []
            for n in names:
                if n in prims:
                    q = _points(prims[n], kind == "collision")
                    if len(q):
                        P.append(torch.tensor(q, device=dev)); B += [r.body_names.index(n)] * len(q)
            self.parts[kind] = (torch.cat(P), torch.tensor(B, device=dev))
        self.summary = {k: {r.body_names[b]: int((v[1] == b).sum()) for b in v[1].unique().tolist()}
                        for k, v in self.parts.items()}
        self.rb, self.rt, self.h = c["bottom_d"] / 2, c["top_d"] / 2 + c["bead"], c["height"]

    def depth(self):
        """{kind: (deepest point's depth (n,) m, its body index (n,))}."""
        d = self.robot.data
        cp, cq = self.cup.data.root_pos_w, self.cup.data.root_quat_w
        out = {}
        for kind, (pts, bid) in self.parts.items():
            pw = mu.quat_apply(d.body_quat_w[:, bid], pts.unsqueeze(0).expand(len(cp), -1, -1)) + d.body_pos_w[:, bid]
            pc = mu.quat_apply_inverse(cq.unsqueeze(1).expand(-1, pts.shape[0], -1), pw - cp.unsqueeze(1))
            rho, z = pc[..., :2].norm(dim=-1), pc[..., 2]
            taper = lambda zz: self.rb + (self.rt - self.rb) * zz.clamp(0, self.h) / self.h      # noqa: E731
            # the COLLIDER's outer radius (geometry.cup_hollow_collision_parts, solid_grip): vertical rim band, taper,
            # vertical grip band, taper to the bottom
            r_out = torch.where(z >= self.h - RIM_BAND, torch.full_like(z, self.rt),
                                torch.where(z >= SOLID_TOP, taper(z),
                                            torch.where(z >= GRIP_BAND_LO, taper(torch.full_like(z, SOLID_TOP)), taper(z))))
            radial = torch.where(z < SOLID_TOP, r_out - rho, torch.minimum(r_out - rho, rho - (r_out - self.wall)))
            dep = torch.minimum(torch.minimum(radial, self.h - z), z)       # shortest way out: side, rim top, bottom
            m, k = dep.max(-1)
            out[kind] = (m, bid[k])
        return out
