"""Yellow foam block and blue slanted bowl for the yellow-block throw (2026-11-27; photos: artifact WJX7TEUhJYRCLvnXAqFqsw).

Writes <out>/yellow_block.usda and <out>/blue_bowl.usda, one rigid body each (root prim = default prim, RigidBodyAPI +
MassAPI), plus <out>/meshes.npz (the visual meshes, for previews).

Yellow block (user: 4 7/8 x 1 7/8 x 1 1/2 in = 123.8 x 47.6 x 38.1 mm): yellow EVA-like foam with stepped
(counterbored) holes read off the photos: two vertical through-holes in the large face at +-32 mm from the centre, and
one horizontal hole through the long side face at the centre; each 14.5 mm across with a 20.5 mm recess 10 mm deep on the
face it is seen from. Visual mesh from a signed-distance model (surface nets, 1 mm cells); collision = the solid box
(holes play no part in grasping or landing). Origin = the block's centre. Mass 30 g (ESTIMATE: foam 0.03-0.1 g/cm^3).

Blue bowl (user: base 4 in across, rim 5 in high on the low side and 7 in on the high side, 8 in across the rim from
its high edge to its low edge; photos: round, tapered, rim cut on a slant, thin translucent blue plastic, flat base
with a raised ring): a truncated cone r(z) = 50.8 mm + z tan(17.3 deg) cut by the plane through the two rim heights.
The 8 in is read as the rim's long axis; with the photos' proportions that gives a rim ~7.75 in wide (the other reading,
8 in down the tall side's wall, would make it 10.6 in wide, which the photos do not show). Origin = the centre of the
base at the table; the high side of the rim points along +x. Visual: 2 mm wall, rolled rim, foot ring; colliders: floor
disc + 24 wall pieces 6 mm thick (thicker than the real wall so a thrown block cannot pass through). Mass 120 g
(ESTIMATE).

Run (Isaac Lab python, no Kit app needed): python build_throw_objects.py <repo root> <out dir>
"""
import math
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt   # no PhysxSchema module here: PhysX attributes by name
from scipy.spatial import ConvexHull

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT)
from real2sim.assets.softtoy.softtoy_geometry import surface_nets   # noqa: E402  (numpy only)

IN = 25.4  # mm
BLOCK = dict(L=4.875 * IN, W=1.875 * IN, H=1.5 * IN, hole_d=14.5, cb_d=20.5, cb_depth=10.0, hole_x=32.0,
             mass=0.030, color=(0.93, 0.80, 0.02), friction=1.5, combine="max", compliance=(10000.0, 50.0))
BOWL = dict(r0=2.0 * IN, z_lo=5.0 * IN, z_hi=7.0 * IN, rim_long=8.0 * IN, wall=2.0, floor=3.0, col_wall=6.0,
            col_floor=4.0, segments=144, rows=48, col_segments=24, mass=0.120, com_z=0.045,
            color=(0.10, 0.50, 0.80), opacity=0.35, friction=0.5, combine="average")


# ------------------------------------------------------------------------------------------------ USD helpers
def new_stage(path, root):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(xf.GetPrim())
    Usd.ModelAPI(xf.GetPrim()).SetKind("component")
    return stage, xf.GetPrim()


def mesh(stage, path, pts, tris, nrm=None, double_sided=True):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(tris).reshape(-1).tolist()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(double_sided)
    if nrm is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(nrm, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return m


def surface(stage, path, color, roughness, opacity=None, ior=None, clearcoat=0.0):
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/Surface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if clearcoat:
        pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    if opacity is not None:
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if ior is not None:
        pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat, purpose=None):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(mat)


def physics_material(stage, path, friction, combine, compliance=None):
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction); pm.CreateDynamicFrictionAttr(friction); pm.CreateRestitutionAttr(0.0)
    prim = mat.GetPrim()
    prim.AddAppliedSchema("PhysxMaterialAPI")
    prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(combine)
    if compliance:
        prim.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(float(compliance[0]))
        prim.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(float(compliance[1]))
    return mat


def rigid(root, mass, com):
    UsdPhysics.RigidBodyAPI.Apply(root)
    m = UsdPhysics.MassAPI.Apply(root)
    m.CreateMassAttr(float(mass)); m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))


def convex_collider(stage, path, pts, pmat):
    pts = np.asarray(pts, float)
    col = mesh(stage, path, pts, ConvexHull(pts).simplices, double_sided=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
    bind(col.GetPrim(), pmat, "physics")


def vertex_normals(pts, tris):
    n = np.zeros_like(pts)
    fn = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------------------------ yellow block
def block_sdf(p):
    """Signed distance (mm, negative inside) of the block with its three counterbored holes; p (N, 3) mm, centre origin."""
    b = BLOCK
    half = np.array([b["L"], b["W"], b["H"]]) / 2
    q = np.abs(p) - half
    f = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
    rh, rc = b["hole_d"] / 2, b["cb_d"] / 2
    for sx in (-1.0, 1.0):                                   # vertical holes, recess on the top face (+z)
        d = np.hypot(p[:, 0] - sx * b["hole_x"], p[:, 1])
        f = np.maximum(f, rh - d)
        f = np.maximum(f, np.minimum(rc - d, p[:, 2] - (half[2] - b["cb_depth"])))
    d = np.hypot(p[:, 0], p[:, 2])                          # horizontal hole through y, recess on the +y face
    f = np.maximum(f, rh - d)
    f = np.maximum(f, np.minimum(rc - d, p[:, 1] - (half[1] - b["cb_depth"])))
    return f


def build_block(path):
    b = BLOCK
    half = np.array([b["L"], b["W"], b["H"]]) / 2
    pts, tris = surface_nets(block_sdf, -half - 1.5, half + 1.5, 1.0)   # 1 mm cells: ~65k triangles (0.6 mm gave 175k)
    pts_m = pts / 1000.0
    stage, root = new_stage(path, "YellowBlock")
    rigid(root, b["mass"], (0.0, 0.0, 0.0))
    UsdGeom.Scope.Define(stage, "/YellowBlock/Looks")
    foam = surface(stage, "/YellowBlock/Looks/Foam", b["color"], roughness=0.85)
    UsdGeom.Xform.Define(stage, "/YellowBlock/visuals")
    bind(mesh(stage, "/YellowBlock/visuals/block", pts_m, tris, vertex_normals(pts_m, tris), double_sided=False).GetPrim(), foam)
    pmat = physics_material(stage, "/YellowBlock/PhysicsMaterial", b["friction"], b["combine"], b["compliance"])
    box = UsdGeom.Cube.Define(stage, "/YellowBlock/collision")
    box.CreateSizeAttr(1.0)
    box.AddScaleOp().Set(Gf.Vec3f(*map(float, half * 2 / 1000.0)))
    box.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    bind(box.GetPrim(), pmat, "physics")
    stage.GetRootLayer().Save()
    print(f"[OBJ] yellow block: {len(pts)} vertices, {len(tris)} triangles, "
          f"bounds {np.round(pts.min(0), 1)} .. {np.round(pts.max(0), 1)} mm -> {path}", flush=True)
    return pts_m, tris


# ------------------------------------------------------------------------------------------------ blue bowl
def bowl_shape():
    """tan(theta) of the wall, and the rim plane z = z0 + k x (mm), from the user's numbers."""
    b = BOWL
    dz = b["z_hi"] - b["z_lo"]
    across = math.sqrt(b["rim_long"] ** 2 - dz ** 2)          # horizontal distance between the high and low rim points
    t = (across - 2 * b["r0"]) / (b["z_hi"] + b["z_lo"])       # r_hi + r_lo = 2 r0 + (z_hi + z_lo) t
    k = dz / across
    z0 = b["z_hi"] - k * (b["r0"] + b["z_hi"] * t)
    return t, k, z0


def rim_z(phi, r_at0, t, k, z0):
    """Height where a cone of radius r_at0 + z t (at angle phi from +x) meets the rim plane."""
    c = np.cos(phi)
    return (z0 + k * c * r_at0) / (1.0 - k * c * t)


def bowl_wall(r_at0, z_from, t, k, z0, segs, rows, inward=False):
    """Grid surface of the cone r = r_at0 + z t from z_from up to the rim plane."""
    phi = np.linspace(0, 2 * np.pi, segs + 1)[:-1]
    zt = rim_z(phi, r_at0, t, k, z0)
    s = np.linspace(0, 1, rows + 1)
    z = z_from + s[:, None] * (zt - z_from)[None]
    r = r_at0 + z * t
    pts = np.stack([r * np.cos(phi), r * np.sin(phi), z], -1).reshape(-1, 3)
    idx = np.arange((rows + 1) * segs).reshape(rows + 1, segs)
    tris = []
    for i in range(rows):
        for j in range(segs):
            a_, b_, c_, d_ = idx[i, j], idx[i, (j + 1) % segs], idx[i + 1, (j + 1) % segs], idx[i + 1, j]
            tris += [[a_, b_, c_], [a_, c_, d_]] if not inward else [[a_, c_, b_], [a_, d_, c_]]
    return pts, np.asarray(tris), idx


def disc(r, z, segs, up):
    phi = np.linspace(0, 2 * np.pi, segs + 1)[:-1]
    pts = np.concatenate([[[0.0, 0.0, z]], np.stack([r * np.cos(phi), r * np.sin(phi), np.full(segs, z)], -1)])
    tris = np.array([[0, 1 + j, 1 + (j + 1) % segs] for j in range(segs)])
    return pts, (tris if up else tris[:, [0, 2, 1]])


def torus_ring(R, rt, z, segs, tube=12):
    u = np.linspace(0, 2 * np.pi, segs + 1)[:-1]
    v = np.linspace(0, 2 * np.pi, tube + 1)[:-1]
    U, V = np.meshgrid(u, v, indexing="ij")
    pts = np.stack([(R + rt * np.cos(V)) * np.cos(U), (R + rt * np.cos(V)) * np.sin(U), z + rt * np.sin(V)], -1).reshape(-1, 3)
    idx = np.arange(segs * tube).reshape(segs, tube)
    tris = []
    for i in range(segs):
        for j in range(tube):
            a_, b_, c_, d_ = idx[i, j], idx[(i + 1) % segs, j], idx[(i + 1) % segs, (j + 1) % tube], idx[i, (j + 1) % tube]
            tris += [[a_, b_, c_], [a_, c_, d_]]
    return pts, np.asarray(tris)


def build_bowl(path):
    b = BOWL
    t, k, z0 = bowl_shape()
    th = math.atan(t)
    segs, rows = b["segments"], b["rows"]
    inner_r0 = b["r0"] - b["wall"] / math.cos(th)
    parts = {}
    parts["outer"] = bowl_wall(b["r0"], 0.0, t, k, z0, segs, rows)[:2]
    parts["inner"] = bowl_wall(inner_r0, b["floor"], t, k, z0, segs, rows, inward=True)[:2]
    # rim: the rolled lip as a torus-like tube that follows the slanted rim
    phi = np.linspace(0, 2 * np.pi, segs + 1)[:-1]
    zr = rim_z(phi, b["r0"] - b["wall"] / 2 / math.cos(th), t, k, z0)
    rr = b["r0"] - b["wall"] / 2 / math.cos(th) + zr * t
    v = np.linspace(0, 2 * np.pi, 13)[:-1]
    lip = 1.4                                                  # mm, tube radius of the rolled lip
    P = np.stack([(rr[:, None] + lip * np.cos(v)[None]) * np.cos(phi)[:, None],
                  (rr[:, None] + lip * np.cos(v)[None]) * np.sin(phi)[:, None],
                  zr[:, None] + lip * np.sin(v)[None]], -1).reshape(-1, 3)
    idx = np.arange(segs * len(v)).reshape(segs, len(v))
    tris = [[idx[i, j], idx[(i + 1) % segs, j], idx[(i + 1) % segs, (j + 1) % len(v)]] for i in range(segs) for j in range(len(v))]
    tris += [[idx[i, j], idx[(i + 1) % segs, (j + 1) % len(v)], idx[i, (j + 1) % len(v)]] for i in range(segs) for j in range(len(v))]
    parts["rim"] = (P, np.asarray(tris))
    parts["bottom"] = disc(b["r0"], 0.0, segs, up=False)
    parts["floor"] = disc(inner_r0 + b["floor"] * t, b["floor"], segs, up=True)
    parts["foot_ring"] = torus_ring(b["r0"] - 2.0, 1.6, 1.6, segs)
    stage, root = new_stage(path, "BlueBowl")
    rigid(root, b["mass"], (0.0, 0.0, b["com_z"]))
    UsdGeom.Scope.Define(stage, "/BlueBowl/Looks")
    plastic = surface(stage, "/BlueBowl/Looks/Plastic", b["color"], roughness=0.05, opacity=b["opacity"], ior=1.49, clearcoat=0.5)
    UsdGeom.Xform.Define(stage, "/BlueBowl/visuals")
    out = {}
    for name, (p, tr) in parts.items():
        pm = p / 1000.0
        bind(mesh(stage, f"/BlueBowl/visuals/{name}", pm, tr, vertex_normals(pm, tr)).GetPrim(), plastic)
        out[name] = (pm, tr)
    # colliders: floor disc + wall pieces (6 mm thick, inward from the outer surface), tops on the rim plane
    pmat = physics_material(stage, "/BlueBowl/PhysicsMaterial", b["friction"], b["combine"])
    UsdGeom.Xform.Define(stage, "/BlueBowl/collision")
    ring = np.linspace(0, 2 * np.pi, 33)[:-1]
    fl = np.concatenate([np.stack([b["r0"] * np.cos(ring), b["r0"] * np.sin(ring), np.full(32, z)], -1)
                         for z in (0.0, b["col_floor"])]) / 1000.0
    convex_collider(stage, "/BlueBowl/collision/floor", fl, pmat)
    cs = b["col_segments"]
    ph = np.linspace(0, 2 * np.pi, cs + 1)
    rin0 = b["r0"] - b["col_wall"] / math.cos(th)
    for j in range(cs):
        pts = []
        for p_ in (ph[j], ph[j + 1]):
            for r_at0 in (b["r0"], rin0):
                ztop = float(rim_z(np.array([p_]), r_at0, t, k, z0)[0])
                for z in (0.0, ztop):
                    r = r_at0 + z * t
                    pts.append([r * math.cos(p_), r * math.sin(p_), z])
        convex_collider(stage, f"/BlueBowl/collision/wall{j:02d}", np.asarray(pts) / 1000.0, pmat)
    stage.GetRootLayer().Save()
    r_hi, r_lo = b["r0"] + b["z_hi"] * t, b["r0"] + b["z_lo"] * t
    print(f"[OBJ] blue bowl: wall {math.degrees(th):.1f} deg from vertical, rim heights {b['z_lo']:.1f} / {b['z_hi']:.1f} mm, "
          f"rim {2 * (b['r0'] + 0.5 * (b['z_hi'] + b['z_lo']) * t):.1f} mm across (minor), long axis "
          f"{math.hypot(r_hi + r_lo, b['z_hi'] - b['z_lo']):.1f} mm, base {2 * b['r0']:.1f} mm -> {path}", flush=True)
    return out, dict(tan=t, k=k, z0=z0)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    bp, bt = build_block(os.path.join(OUT, "yellow_block.usda"))
    bowl, shape = build_bowl(os.path.join(OUT, "blue_bowl.usda"))
    np.savez(os.path.join(OUT, "meshes.npz"), block_pts=bp, block_tris=bt,
             **{f"bowl_{n}_pts": p for n, (p, _) in bowl.items()}, **{f"bowl_{n}_tris": t_ for n, (_, t_) in bowl.items()})
    import json
    json.dump({"block": {k_: v for k_, v in BLOCK.items()}, "bowl": {**{k_: v for k_, v in BOWL.items()}, **shape}},
              open(os.path.join(OUT, "dims.json"), "w"), indent=1, default=float)
    print("[OBJ] done", flush=True)
