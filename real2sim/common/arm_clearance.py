"""Closest distance between the LEFT and the RIGHT arm, every tick (cup_basket task, 2026-11-03).

User: "ensure that both the arms never hit each other". The robot has self-collision on, so in sim the arms would push
each other, but nothing measured or prevented it. This samples points on the SURFACE of every mesh of each arm's bodies
(arm_<side>_link1-7 and all gripper_<side>_* bodies), visual meshes (the CAD gripper incl. its outer bars, which have no
collider) and collision meshes alike, poses them every tick from the physics body poses, and returns per env the
smallest left-to-right point distance (m) and the pair of bodies where it happens.

Accuracy: points are area-weighted samples (max_pts per arm), so the distance is an upper bound that is within roughly
the sample spacing (~5-10 mm on the gripper, coarser on large links) of the true gap; touching arms read < ~1 cm.
"""
import os
import re

import numpy as np
import torch
from pxr import Usd, UsdGeom
import isaaclab.utils.math as mu


def _surface_points(body_prim, n_per_m2=60000.0, max_per_mesh=3000, seed=0):
    """(P, 3) points on the triangles of every mesh under body_prim (visual and collision), in the body frame
    (area-weighted samples + a random subset of the vertices, at most max_per_mesh of each per mesh)."""
    rng = np.random.default_rng(seed)
    xf_inv = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    out = []
    for p in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts, counts, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts:
            continue
        rel = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * xf_inv
        M = np.asarray(rel, np.float64)                        # row-vector convention: p' = [p, 1] @ M
        v = np.asarray(pts, np.float64) @ M[:3, :3] + M[3, :3]
        counts, idx = np.asarray(counts), np.asarray(idx)
        if (counts == 3).all():
            tris = idx.reshape(-1, 3)
        else:                                                  # fan-triangulate the faces
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            tris = np.concatenate([np.stack([idx[s0].repeat(c - 2), idx[s0 + 1:s0 + c - 1], idx[s0 + 2:s0 + c]], 1)
                                   for s0, c in zip(starts, counts) if c >= 3])
        t = v[tris]                                            # (T, 3, 3)
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        n = int(min(max_per_mesh, max(8, area.sum() * n_per_m2)))
        pick = rng.choice(len(t), n, p=area / area.sum()) if area.sum() > 0 else rng.integers(0, len(t), n)
        a, b = rng.random(n), rng.random(n)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        tt = t[pick]
        out.append(tt[:, 0] + a[:, None] * (tt[:, 1] - tt[:, 0]) + b[:, None] * (tt[:, 2] - tt[:, 0]))
        out.append(v[rng.choice(len(v), min(len(v), max_per_mesh), replace=False)])   # vertices: corners, thin bars
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), np.float32)


# Bug found 2026-11-03 (ARM_CLR_DEBUG dumps): every arm link has a child prim with the SAME name
# (arm_l_link1/collisions/arm_l_link1) that carries the mm->m 0.001 scale, and the name->prim map kept that child instead of
# the body. All 14 arm-link point sets came out 1000x too big (only the gripper bodies, unique names, were right): the arm
# links were effectively not checked, and their stray clouds tens of metres away met now and then = ~30 one-tick dips per
# episode down to 1.6 cm while the arms were 30 cm apart. Fixed in __init__; this radius check stays as a guard (no arm or
# gripper body extends more than ~0.3 m from its frame origin) and its drops are printed.
MAX_BODY_RADIUS = 0.4


class ArmClearance:
    def __init__(self, scene, env0="/World/envs/env_0/Robot", max_pts=8000, seed=0):
        r, stage = scene.robot, scene.unwrapped.sim.stage
        self.robot, self.dev = r, r.data.body_pos_w.device
        prims = {}
        for p in Usd.PrimRange(stage.GetPrimAtPath(env0)):      # pre-order: the BODY prim comes before its same-named child
            prims.setdefault(p.GetName(), p)                    # (arm_l_link1/collisions/arm_l_link1 holds the mm->m 0.001
                                                                # scale; v1-v3.1 took that child, see MAX_BODY_RADIUS)
        self.sides, self.dropped = {}, {}
        rng = np.random.default_rng(seed)
        for s in ("l", "r"):
            names = [n for n in r.body_names if re.match(rf"^(arm|gripper)_{s}_", n) and n in prims]
            P, B = [], []
            for n in names:
                q = _surface_points(prims[n], seed=seed)
                far = np.linalg.norm(q, axis=1) > MAX_BODY_RADIUS
                if far.any():                              # see MAX_BODY_RADIUS
                    self.dropped[n] = int(far.sum()); q = q[~far]
                if len(q):
                    P.append(q); B += [r.body_names.index(n)] * len(q)
            P, B = np.concatenate(P), np.asarray(B)
            if len(P) > max_pts:                           # keep every body represented: thin out proportionally
                keep = rng.choice(len(P), max_pts, replace=False)
                P, B = P[keep], B[keep]
            self.sides[s] = (torch.tensor(P, device=self.dev), torch.tensor(B, device=self.dev, dtype=torch.long), names)
        self.summary = {s: {r.body_names[b]: int((v[1] == b).sum()) for b in v[1].unique().tolist()} for s, v in self.sides.items()}

    def _world(self, s, pos_all, quat_all):
        p, b, _ = self.sides[s]
        pos, quat = pos_all[:, b], quat_all[:, b]                            # (N, P, 3), (N, P, 4)
        return mu.quat_apply(quat, p.unsqueeze(0).expand(pos.shape[0], -1, -1).contiguous()) + pos

    @torch.no_grad()
    def distance(self, chunk=1):   # 1 (was 2): a 2-env chunk is a ~490 MB spike, OOM with 2+ collectors per GPU (cup2k_v3)
        """-> (min distance (N,) m, left body index (N,), right body index (N,))."""
        d = self.robot.data
        c = d.root_pos_w[:, None, :]
        pos_all, quat_all = d.body_pos_w - c, d.body_quat_w       # centre each env on its own robot root (env grid is metres
                                                                  # from the origin; keeps float32 exact to << 1 mm)
        L, R = self._world("l", pos_all, quat_all), self._world("r", pos_all, quat_all)
        n = L.shape[0]
        dmin = torch.empty(n, device=self.dev); bl = torch.empty(n, dtype=torch.long, device=self.dev)
        br = torch.empty(n, dtype=torch.long, device=self.dev)
        nr = R.shape[1]
        for i in range(0, n, chunk):
            # (c, PL, PR). Matmul mode (2026-11-03, cup2k_v3): ~70x faster than "donot_use_mm" (10 s -> 0.14 s per tick for 24 envs,
            # which made each 24-env batch ~2x slower); points are centred on the robot root, so float32 error <= 0.08 mm (measured).
            d = torch.cdist(L[i:i + chunk], R[i:i + chunk], compute_mode="use_mm_for_euclid_dist")
            flat = d.flatten(1).argmin(1)
            dmin[i:i + chunk] = d.flatten(1).gather(1, flat[:, None]).squeeze(1)
            bl[i:i + chunk] = self.sides["l"][1][flat // nr]
            br[i:i + chunk] = self.sides["r"][1][flat % nr]
        if os.environ.get("ARM_CLR_DEBUG"):
            self._debug(L, R, dmin, bl, br, pos_all)
        return dmin, bl, br

    def _debug(self, L, R, dmin, bl, br, pos_all):
        """ARM_CLR_DEBUG=1: brute-force re-check per env and a dump when the distance drops > 5 cm in one tick."""
        self._t = getattr(self, "_t", -1) + 1
        prev = getattr(self, "_prev", None)
        names = self.robot.body_names
        for i in range(L.shape[0]):
            bf = torch.sqrt(((L[i][:, None] - R[i][None]) ** 2).sum(-1)).min()
            if abs(float(bf) - float(dmin[i])) > 1e-4:
                print(f"[CLRDBG] t{self._t} env {i}: cdist {float(dmin[i]):.4f} vs brute {float(bf):.4f}", flush=True)
            if prev is not None and float(prev[0][i]) - float(dmin[i]) > 0.05:
                d = torch.cdist(L[i:i + 1], R[i:i + 1], compute_mode="donot_use_mm_for_euclid_dist")[0]
                k = int(d.flatten().argmin()); a, b = k // R.shape[1], k % R.shape[1]
                pa, pb = L[i, a], R[i, b]
                print(f"[CLRDBG] t{self._t} env {i}: {float(prev[0][i]):.3f} -> {float(dmin[i]):.3f}  {names[int(bl[i])]} pt {pa.tolist()}"
                      f"  {names[int(br[i])]} pt {pb.tolist()}  body pos l {pos_all[i, int(bl[i])].tolist()} r {pos_all[i, int(br[i])].tolist()}"
                      f"  prev body pos l {prev[1][i, int(bl[i])].tolist()} r {prev[1][i, int(br[i])].tolist()}"
                      f"  pt idx {a} {b}", flush=True)
        self._prev = (dmin.clone(), pos_all.clone())
