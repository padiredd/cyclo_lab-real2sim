"""Write the panda plush (2 user photos, 2026-11-19) as one rigid body: data_local/softtoy_assets/panda_plush.usda
(+ textures/ from softtoy_textures.py).

  /SoftToy (default prim)   rigid body, MASS kg, centre of mass COM (low: the filling settles in the bottom)
    Looks/                  FurWhite, FurBlack (tileable plush noise, box-mapped), Face (face.png, front projection)
    visuals/black|white|face   one smooth surface-nets mesh (softtoy_geometry), split by look
    collision/<part>        one convex hull per part group (body, head, ear_l/r, arm_l/r, leg_l/r), invisible
    PhysicsMaterial         friction FRICTION, compliant (soft) contact COMPLIANCE: the pads sink into the plush
                            instead of stopping at its surface; torsional friction patch TORSION on every collider
Frame: x = front (the face looks along +x), y = the toy's left, z up, origin = the floor under the body's centre.
This one is not deformable: the toy keeps its shape; only the contacts are soft.

DEFORMABLE version (argument `deformable`): data_local/softtoy_assets/panda_plush_deformable.usda, a PhysX FEM soft body
(the legacy PhysxDeformableBodyAPI that Isaac Lab's DeformableObject uses): it squashes where the gripper presses and
springs back. A soft body must be ONE mesh, so the three looks become GeomSubsets of /SoftToy/mesh.
  /SoftToy                  Xform (default prim), no rigid body
    mesh                    the surface-nets mesh (no authored normals: they are recomputed as it deforms), face-varying
                            st, subsets black/white/face bound to the three looks; PhysxDeformableBodyAPI: PhysX cooks a
                            voxel simulation mesh (SIM_RES cells along the longest side) and a simplified collision
                            tet mesh, and moves the render mesh with them
    DeformableMaterial      PhysxDeformableBodyMaterialAPI: DEFORM (Young's modulus, Poisson's ratio, damping,
                            friction), density = MASS / mesh volume
Spawn it with softtoy_assets.softtoy_deformable_cfg() (Isaac Lab DeformableObject; needs replicate_physics = False).
Run (container, repo root): /isaac-sim/python.sh real2sim/assets/softtoy/build_softtoy_usd.py [deformable]
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os
import sys

from real2sim.assets.objects import build_usd as B           # noqa: E402  (shared USD helpers; launches the Isaac Sim app on import)

import numpy as np              # noqa: E402
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt   # noqa: E402
from scipy.spatial import ConvexHull                        # noqa: E402

from real2sim.assets.softtoy import softtoy_geometry as G   # noqa: E402
from real2sim.assets.softtoy import softtoy_textures as T   # noqa: E402

OUT = "data_local/softtoy_assets"
NAME = "panda_plush.usda"
MASS = 0.08                     # kg, estimate (a ~13 cm bean-filled plush); weigh the real one
COM = (-0.004, 0.0, 0.034)      # m, estimate: below the body's middle (the filling settles in the bottom)
FRICTION = dict(friction=0.9, combine="average")
COMPLIANCE = (1000.0, 10.0)     # PhysX compliant contact per contact point: stiffness N/m, damping N s/m
TORSION = (0.010, 0.006)        # m, torsional patch radius, minimum: a squeezed plush does not spin between the pads
SOLVER_ITERS = 16
HULL_POINTS = 64                # per collider (the PhysX hull vertex limit)
FUR = dict(roughness=0.92)      # matte plush
# ---- deformable version
NAME_DEFORMABLE = "panda_plush_deformable.usda"
# Tuned on a ground plane (probe_deformable.py, README): the PhysX soft-body solver is iteration-limited, so the toy is
# softer than its Young's modulus says. 24 iterations at 60 Hz: it sags 30 mm and falls on its back for ANY modulus
# (3e4..3e5); 128 iterations at 120 Hz (PHYSICS_HZ in softtoy_assets.py): sits, leaning back ~5 deg, 4-5 mm sag.
# A finer simulation mesh (24, 32) converges worse and falls again.
DEFORM = dict(youngs_modulus=1.0e5,     # Pa: plush (3e5 gives the same squash at 128 iterations: solver-limited)
              poissons_ratio=0.3,       # stuffing compresses without bulging much (0.5 = incompressible)
              elasticity_damping=0.02,  # no jelly wobble
              damping_scale=1.0,
              dynamic_friction=0.9)
SIM_RES = 16                    # simulation voxels along the longest side (126 mm -> ~8 mm)
COLLISION_TRIS = 4000           # target triangles of the simplified collision mesh
DEFORM_SOLVER_ITERS = 128
CONTACT = dict(contact_offset=0.002, rest_offset=0.0005)


def visual(stage, path, m, tri_ids, mat, uv):
    """Mesh of the triangles tri_ids (compacted vertices, smooth normals), face-varying st (len(tri_ids) * 3, 2)."""
    tris = m["tris"][tri_ids]
    used, inv = np.unique(tris, return_inverse=True)
    mesh = B.mesh(stage, path, m["pts"][used], inv.reshape(-1, 3), m["normals"][used], None, double_sided=False)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    B.bind(mesh.GetPrim(), mat)
    return mesh


def spread(pts, k):
    """k of the points, each as far as possible from those already taken (farthest-point sampling)."""
    take = [int(np.argmax(pts[:, 2]))]
    d = np.linalg.norm(pts - pts[take[0]], axis=1)
    for _ in range(k - 1):
        take.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[take[-1]], axis=1))
    return pts[take]


def collider(stage, path, pts, pmat):
    """Convex hull of HULL_POINTS well-spread points of the hull (PhysX keeps at most 64 hull vertices anyway)."""
    pts = spread(pts[ConvexHull(pts).vertices], HULL_POINTS)
    hull = ConvexHull(pts)
    keep = hull.vertices
    remap = np.full(len(pts), -1, int); remap[keep] = np.arange(len(keep))
    col = B.mesh(stage, path, pts[keep], remap[hull.simplices], double_sided=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    prim = col.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pc.CreateTorsionalPatchRadiusAttr(TORSION[0]); pc.CreateMinTorsionalPatchRadiusAttr(TORSION[1])
    B.bind(prim, pmat, "physics")
    return len(keep)


def build(path):
    T.write_all(os.path.join(os.path.dirname(path), "textures"))
    m = G.build_mesh()
    stage, root = B.new_stage(path, "SoftToy")
    B.rigid(root, MASS, COM, SOLVER_ITERS)
    UsdGeom.Scope.Define(stage, "/SoftToy/Looks")
    looks = {"white": B.surface(stage, "/SoftToy/Looks/FurWhite", texture="./textures/fur_white.png", **FUR),
             "black": B.surface(stage, "/SoftToy/Looks/FurBlack", texture="./textures/fur_black.png", **FUR),
             "face": B.surface(stage, "/SoftToy/Looks/Face", texture="./textures/face.png", **FUR)}
    UsdGeom.Xform.Define(stage, "/SoftToy/visuals")
    for name, ids in m["groups"].items():
        tris = m["tris"][ids]
        uv = m["face_uv"][tris].reshape(-1, 2) if name == "face" else G.box_uv(m["pts"], m["normals"], tris, T.FUR_TILE_M)
        visual(stage, f"/SoftToy/visuals/{name}", m, ids, looks[name], uv)
    pmat = B.physics_material(stage, "/SoftToy/PhysicsMaterial", FRICTION["friction"], FRICTION["combine"], COMPLIANCE)
    UsdGeom.Xform.Define(stage, "/SoftToy/collision")
    hulls = {name: collider(stage, f"/SoftToy/collision/{name}", p, pmat) for name, p in m["colliders"].items()}
    stage.GetRootLayer().Save()
    return m, hulls


def mesh_volume(pts, tris):
    p = pts[tris]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def build_deformable(path):
    """One mesh with three look subsets, PhysX FEM soft body, soft plush material."""
    from omni.physx.scripts import deformableUtils
    T.write_all(os.path.join(os.path.dirname(path), "textures"))
    m = G.build_mesh()
    pts, tris = m["pts"], m["tris"]
    stage, root = B.new_stage(path, "SoftToy")
    UsdGeom.Scope.Define(stage, "/SoftToy/Looks")
    looks = {"white": B.surface(stage, "/SoftToy/Looks/FurWhite", texture="./textures/fur_white.png", **FUR),
             "black": B.surface(stage, "/SoftToy/Looks/FurBlack", texture="./textures/fur_black.png", **FUR),
             "face": B.surface(stage, "/SoftToy/Looks/Face", texture="./textures/face.png", **FUR)}
    mesh = B.mesh(stage, "/SoftToy/mesh", pts, tris, None, None, double_sided=False)
    uv = np.zeros((len(tris), 3, 2))
    for name, ids in m["groups"].items():
        t = tris[ids]
        uv[ids] = (m["face_uv"][t] if name == "face" else G.box_uv(pts, m["normals"], t, T.FUR_TILE_M).reshape(-1, 3, 2))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))
    for name, ids in m["groups"].items():
        sub = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, Vt.IntArray(ids.tolist()),
                                             "materialBind", UsdGeom.Tokens.partition)
        B.bind(sub.GetPrim(), looks[name])
    path_mesh = mesh.GetPath()
    ok = deformableUtils.add_physx_deformable_body(
        stage, path_mesh, collision_simplification=True, collision_simplification_remeshing=True,
        collision_simplification_target_triangle_count=COLLISION_TRIS, simulation_hexahedral_resolution=SIM_RES,
        solver_position_iteration_count=DEFORM_SOLVER_ITERS, self_collision=False)
    assert ok, "add_physx_deformable_body failed"
    pc = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
    pc.CreateContactOffsetAttr(CONTACT["contact_offset"]); pc.CreateRestOffsetAttr(CONTACT["rest_offset"])
    vol = mesh_volume(pts, tris)
    density = MASS / vol
    mat_path = "/SoftToy/DeformableMaterial"
    assert deformableUtils.add_deformable_body_material(stage, mat_path, density=density, **DEFORM)
    B.bind(mesh.GetPrim(), UsdShade.Material(stage.GetPrimAtPath(mat_path)), "physics")
    stage.GetRootLayer().Save()
    return m, vol, density


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:2] == ["deformable"]:
        # optional key=value: youngs=<Pa> poisson=<0..0.5> damping=<elasticity damping> name=<file.usda> (a variant)
        kw = dict(arg.split("=", 1) for arg in sys.argv[2:])
        for k, key in (("youngs", "youngs_modulus"), ("poisson", "poissons_ratio"), ("damping", "elasticity_damping")):
            if k in kw:
                DEFORM[key] = float(kw[k])
        name = kw.get("name", NAME_DEFORMABLE)
        m, vol, density = build_deformable(f"{OUT}/{name}")
        print(f"[BUILD] wrote {OUT}/{name}: {len(m['pts'])} vertices, {len(m['tris'])} triangles, volume "
              f"{vol * 1e6:.0f} cm^3, density {density:.0f} kg/m^3 ({MASS} kg), {DEFORM}, sim res {SIM_RES}, "
              f"collision tris {COLLISION_TRIS}, {DEFORM_SOLVER_ITERS} iterations", flush=True)
        os._exit(0)
    m, hulls = build(f"{OUT}/{NAME}")
    p = m["pts"]
    print(f"[BUILD] wrote {OUT}/{NAME}: {len(p)} vertices, {len(m['tris'])} triangles "
          f"({', '.join(f'{k} {len(v)}' for k, v in m['groups'].items())}); size x {p[:, 0].min():.4f}..{p[:, 0].max():.4f} "
          f"y {p[:, 1].min():.4f}..{p[:, 1].max():.4f} z {p[:, 2].max():.4f} m; hull vertices {hulls}; "
          f"mass {MASS} kg, COM {COM}, friction {FRICTION}, compliance {COMPLIANCE}", flush=True)
    os._exit(0)
