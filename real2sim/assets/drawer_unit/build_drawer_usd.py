"""Write the white steel mesh drawer unit (IKEA LENNART type, user photos 2026-11-08) as ONE articulation:
data_local/drawer_unit_assets/drawer_unit.usda (textures from drawer_textures.py).

  /DrawerUnit (default prim)
    Frame            root rigid body, ArticulationRootAPI, self-collision off: 4 square-tube posts, top rim + diamond
                     mesh top, bottom rails, 2 BLACK casters under the BACK posts only (the front posts run down to
                     the floor and the front bottom rail lies on it: the front does not roll), back X-brace, 2 L-rails
                     per drawer. Colliders: posts, top slab, bottom rails, rails, back casters (boxes).
    DrawerTop/Middle/Bottom   perforated-mesh baskets with a flat front lip (the handle): bottom + 4 walls + lip
                     colliders (boxes), so things can be put in and the lip can be pinched from above.
    Joints/drawer_top, drawer_middle, drawer_bottom   prismatic along +x (the front), 0 .. TRAVEL (9 in), force drive
                     with a little damping (Isaac Lab's actuator cfg overrides it: drawer_assets.py).
Frame: x = front-to-back (the FRONT = +x, the drawers slide out toward +x), y = across the front, z up; origin = the
floor under the unit's centre (the front posts and the back casters stand on z = 0). Dimensions (user): length 13.5 in (x), width 11.75 in (y),
height 22 in, drawer travel 9 in. Everything else (tube sizes, basket height, caster height, lip) is read off the
photos; see the README for the table.
Run (container, repo root): /isaac-sim/python.sh real2sim/assets/drawer_unit/build_drawer_usd.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.objects import build_usd as B           # noqa: E402  (can_tray helpers; launches the Isaac Sim app on import)

import numpy as np              # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics   # noqa: E402

from real2sim.assets.drawer_unit import drawer_textures as T     # noqa: E402

OUT = "data_local/drawer_unit_assets"
IN = 0.0254
# ---- the user's dimensions
L, W, H, TRAVEL = 13.5 * IN, 11.75 * IN, 22.0 * IN, 9.0 * IN     # 0.3429, 0.2985, 0.5588, 0.2286 m
# ---- read off the photos (m)
POST = 0.016            # square tube posts and bottom rails
TOP_RIM_H, TOP_RIM_T = 0.028, 0.002   # the flat strip around the top panel
CASTER_H = 0.018        # floor to the bottom of the BACK posts (small caster, about one tube width in the photos); the front posts reach the floor
WHEEL_R, WHEEL_W = 0.008, 0.008
RAIL = 0.012            # the drawer runners (L angles) riding on the posts' inner faces
N_DRAWERS = 3
BASKET_H, BASKET_D = 0.125, 0.300
BASKET_W = W - 2 * POST - 2 * (RAIL + 0.002)    # 0.2385: between the runners
LIP_H, LIP_T, LIP_SETBACK = 0.022, 0.002, 0.006 # the flat handle strip in front of the mesh front panel
EDGE = 0.004            # folded top edge wire of each basket (visual)
WALL_T = 0.004          # collider thickness of the mesh panels
BRACE_R = 0.0025        # back X-brace rods
ZONE0 = 0.071                             # drawer zone bottom (fixed: unchanged when the casters were shrunk 2026-11-09)
ZONE1 = H - TOP_RIM_H - 0.008             # drawer zone top
PITCH = (ZONE1 - ZONE0) / N_DRAWERS       # 0.1506: basket 0.125 + gap
MASS = dict(frame=3.3, drawer=0.8)        # kg (the whole unit ~5.7 kg)
PAINT = dict(color=(0.80, 0.80, 0.77), roughness=0.42)   # white powder coat (linear RGB)
CASTER_BLACK = dict(color=(0.015, 0.015, 0.015), roughness=0.55)   # the back casters: black plastic wheel + fork
FRICTION = dict(friction=0.6, combine="average")
DRIVE = dict(damping=20.0, max_force=200.0)              # N s/m, N: the runners' friction feel; the cfg sets its own
NAMES = ("top", "middle", "bottom")

paint = black = mesh_top = mesh_perf = pmat = None


def cube(stage, path, c, size, mat, collide=True, rot=(0.0, 0.0, 0.0), visible=True):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    box.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    box.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if not visible:
        box.CreatePurposeAttr(UsdGeom.Tokens.guide)
    elif mat is not None:
        B.bind(box.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        B.bind(box.GetPrim(), pmat, "physics")
    return box


def cylinder(stage, path, c, radius, height, axis, mat, rot=(0.0, 0.0, 0.0)):
    cy = UsdGeom.Cylinder.Define(stage, path)
    cy.CreateRadiusAttr(float(radius)); cy.CreateHeightAttr(float(height)); cy.CreateAxisAttr(axis)
    cy.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    cy.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    B.bind(cy.GetPrim(), mat)
    return cy


def panel(stage, path, c, u_axis, v_axis, su, sv, mat, tile_m):
    """A double-sided textured quad: centre c, spanning su along u_axis and sv along v_axis (unit vectors);
    st repeats every tile_m metres so the holes come out at their real size."""
    u, v = np.asarray(u_axis, float), np.asarray(v_axis, float)
    c = np.asarray(c, float)
    pts = [c - u * su / 2 - v * sv / 2, c + u * su / 2 - v * sv / 2, c + u * su / 2 + v * sv / 2, c - u * su / 2 + v * sv / 2]
    n = np.cross(u, v)
    uv = [(0, 0), (su / tile_m, 0), (su / tile_m, sv / tile_m), (0, sv / tile_m)]
    m = B.mesh(stage, path, pts, [(0, 1, 2), (0, 2, 3)], [n] * 4, uv, double_sided=True)
    B.bind(m.GetPrim(), mat)
    return m


def frame_body(stage, base):
    root = UsdGeom.Xform.Define(stage, base).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    m = UsdPhysics.MassAPI.Apply(root)
    m.CreateMassAttr(MASS["frame"]); m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.28))
    vis, col = f"{base}/visuals", f"{base}/collision"
    UsdGeom.Xform.Define(stage, vis); UsdGeom.Xform.Define(stage, col)
    xo, yo = L / 2 - POST / 2, W / 2 - POST / 2
    post_z0, post_z1 = CASTER_H, H - TOP_RIM_T
    # posts
    for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        z0 = 0.0 if sx > 0 else post_z0        # front (+x) posts stand on the floor; back posts sit on the casters
        cube(stage, f"{vis}/post{k}", (sx * xo, sy * yo, (z0 + post_z1) / 2), (POST, POST, post_z1 - z0), paint)
        if sx > 0:
            continue
        # back caster (black): fork under the post + a wheel; collider = one block from the floor to the post
        cube(stage, f"{vis}/caster_bracket{k}", (sx * xo, sy * yo, (WHEEL_R + CASTER_H) / 2), (0.012, 0.012, CASTER_H - WHEEL_R), black, collide=False)
        cylinder(stage, f"{vis}/wheel{k}", (sx * xo - 0.004, sy * yo, WHEEL_R), WHEEL_R, WHEEL_W, "Y", black)
        cube(stage, f"{col}/caster{k}", (sx * xo, sy * yo, CASTER_H / 2), (0.018, 0.018, CASTER_H), None, visible=False)
    # bottom rails between the posts: the front one lies on the floor, the back and side ones at the casters' height
    zb = CASTER_H + POST / 2
    for k, sx in enumerate((1, -1)):
        cube(stage, f"{vis}/bottom_rail_x{k}", (sx * xo, 0.0, POST / 2 if sx > 0 else zb), (POST, W - 2 * POST, POST), paint)
    for k, sy in enumerate((1, -1)):
        cube(stage, f"{vis}/bottom_rail_y{k}", (0.0, sy * yo, zb), (L - 2 * POST, POST, POST), paint)
    # top: rim strips around the footprint, the diamond mesh inside, one slab collider
    zr = H - TOP_RIM_H / 2
    for k, sx in enumerate((1, -1)):
        cube(stage, f"{vis}/top_rim_x{k}", (sx * (L / 2 - TOP_RIM_T / 2), 0.0, zr), (TOP_RIM_T, W, TOP_RIM_H), paint, collide=False)
    for k, sy in enumerate((1, -1)):
        cube(stage, f"{vis}/top_rim_y{k}", (0.0, sy * (W / 2 - TOP_RIM_T / 2), zr), (L, TOP_RIM_T, TOP_RIM_H), paint, collide=False)
    panel(stage, f"{vis}/top_mesh", (0.0, 0.0, H - 0.001), (1, 0, 0), (0, 1, 0), L - 2 * TOP_RIM_T, W - 2 * TOP_RIM_T, mesh_top, T.DIAMOND_TILE_M)
    cube(stage, f"{col}/top", (0.0, 0.0, zr), (L, W, TOP_RIM_H), None, visible=False)
    # back X-brace: two rods between the back posts, top-left to bottom-right and the mirror
    xb = -L / 2 + POST / 2
    dy, dz = (W - 2 * POST), (post_z1 - TOP_RIM_H - 0.02) - (post_z0 + POST + 0.02)
    zc = ((post_z1 - TOP_RIM_H - 0.02) + (post_z0 + POST + 0.02)) / 2
    length = math.hypot(dy, dz)
    for k, s in enumerate((1, -1)):
        ang = -math.degrees(math.atan2(s * dy, dz))            # rotate the z-axis rod about x toward (0, s*dy, dz)
        cylinder(stage, f"{vis}/brace{k}", (xb, 0.0, zc), BRACE_R, length, "Z", paint, rot=(ang, 0.0, 0.0))
    # drawer runners: an L-rail on each side under every basket, posts' inner faces
    yr = W / 2 - POST - RAIL / 2
    for d in range(N_DRAWERS):
        zk = basket_bottom(d)
        for k, sy in enumerate((1, -1)):
            cube(stage, f"{vis}/rail{d}_{k}", (0.0, sy * yr, zk - RAIL / 2 - 0.001), (L - 2 * POST, RAIL, RAIL), paint)
    return root


def basket_bottom(d):
    """z of the basket floor of drawer d (0 = top)."""
    return ZONE0 + (N_DRAWERS - 1 - d) * PITCH


def drawer_rest(d):
    """Rest (closed) position of drawer d's origin in the frame: the basket's bottom-centre, lip flush with the posts."""
    return (L / 2 - LIP_T - LIP_SETBACK - BASKET_D / 2, 0.0, basket_bottom(d))


def drawer_body(stage, base, at):
    """One basket: origin = its floor centre; the front (+x) carries the lip. Local coordinates."""
    xf = UsdGeom.Xform.Define(stage, base)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, at)))
    root = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    m = UsdPhysics.MassAPI.Apply(root)
    m.CreateMassAttr(MASS["drawer"]); m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, BASKET_H * 0.4))
    vis, col = f"{base}/visuals", f"{base}/collision"
    UsdGeom.Xform.Define(stage, vis); UsdGeom.Xform.Define(stage, col)
    hw, hd, hh = BASKET_W / 2, BASKET_D / 2, BASKET_H / 2
    # mesh panels (visual quads) ...
    panel(stage, f"{vis}/floor", (0, 0, 0.002), (1, 0, 0), (0, 1, 0), BASKET_D, BASKET_W, mesh_perf, T.PERF_TILE_M)
    panel(stage, f"{vis}/front", (hd, 0, hh), (0, 1, 0), (0, 0, 1), BASKET_W, BASKET_H, mesh_perf, T.PERF_TILE_M)
    panel(stage, f"{vis}/back", (-hd, 0, hh), (0, 1, 0), (0, 0, 1), BASKET_W, BASKET_H, mesh_perf, T.PERF_TILE_M)
    panel(stage, f"{vis}/left", (0, hw, hh), (1, 0, 0), (0, 0, 1), BASKET_D, BASKET_H, mesh_perf, T.PERF_TILE_M)
    panel(stage, f"{vis}/right", (0, -hw, hh), (1, 0, 0), (0, 0, 1), BASKET_D, BASKET_H, mesh_perf, T.PERF_TILE_M)
    # ... and their box colliders
    cube(stage, f"{col}/floor", (0, 0, WALL_T / 2), (BASKET_D, BASKET_W, WALL_T), None, visible=False)
    cube(stage, f"{col}/front", (hd, 0, hh), (WALL_T, BASKET_W, BASKET_H), None, visible=False)
    cube(stage, f"{col}/back", (-hd, 0, hh), (WALL_T, BASKET_W, BASKET_H), None, visible=False)
    cube(stage, f"{col}/left", (0, hw, hh), (BASKET_D, WALL_T, BASKET_H), None, visible=False)
    cube(stage, f"{col}/right", (0, -hw, hh), (BASKET_D, WALL_T, BASKET_H), None, visible=False)
    # folded top edge (visual wire) on all four sides
    for k, (c, s) in enumerate([((hd, 0, BASKET_H), (EDGE, BASKET_W, EDGE)), ((-hd, 0, BASKET_H), (EDGE, BASKET_W, EDGE)),
                                ((0, hw, BASKET_H), (BASKET_D, EDGE, EDGE)), ((0, -hw, BASKET_H), (BASKET_D, EDGE, EDGE))]):
        cube(stage, f"{vis}/edge{k}", c, s, paint, collide=False)
    # the handle lip: a flat strip across the front, top flush with the basket top, set LIP_SETBACK in front of the mesh
    lip_c = (hd + LIP_SETBACK + LIP_T / 2, 0.0, BASKET_H - LIP_H / 2)
    cube(stage, f"{vis}/lip", lip_c, (LIP_T, BASKET_W + 2 * RAIL, LIP_H), paint)
    # two short brackets joining the lip to the front panel at its ends
    for k, sy in enumerate((1, -1)):
        cube(stage, f"{vis}/lip_bracket{k}", (hd + LIP_SETBACK / 2, sy * (hw - 0.01), BASKET_H - LIP_H / 2), (LIP_SETBACK, 0.004, LIP_H), paint, collide=False)
    return root


def build(path):
    global paint, black, mesh_top, mesh_perf, pmat
    stage, root = B.new_stage(path, "DrawerUnit")
    UsdGeom.Scope.Define(stage, "/DrawerUnit/Looks")
    paint = B.surface(stage, "/DrawerUnit/Looks/Paint", color=PAINT["color"], roughness=PAINT["roughness"])
    black = B.surface(stage, "/DrawerUnit/Looks/CasterBlack", color=CASTER_BLACK["color"], roughness=CASTER_BLACK["roughness"])
    mesh_top = B.surface(stage, "/DrawerUnit/Looks/MeshDiamond", texture="./textures/mesh_diamond.png", roughness=0.45, cutout=True)
    mesh_perf = B.surface(stage, "/DrawerUnit/Looks/MeshPerforated", texture="./textures/mesh_perf.png", roughness=0.45, cutout=True)
    pmat = B.physics_material(stage, "/DrawerUnit/PhysicsMaterial", FRICTION["friction"], FRICTION["combine"])
    frame = frame_body(stage, "/DrawerUnit/Frame")
    UsdPhysics.ArticulationRootAPI.Apply(frame)
    art = PhysxSchema.PhysxArticulationAPI.Apply(frame)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(16); art.CreateSolverVelocityIterationCountAttr(1)
    UsdGeom.Scope.Define(stage, "/DrawerUnit/Joints")
    for d, name in enumerate(NAMES):
        rest = drawer_rest(d)
        body = f"/DrawerUnit/Drawer{name.capitalize()}"
        drawer_body(stage, body, rest)
        j = UsdPhysics.PrismaticJoint.Define(stage, f"/DrawerUnit/Joints/drawer_{name}")
        j.CreateBody0Rel().SetTargets([Sdf.Path("/DrawerUnit/Frame")]); j.CreateBody1Rel().SetTargets([Sdf.Path(body)])
        j.CreateAxisAttr("X")
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, rest))); j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0)); j.CreateLocalRot1Attr(Gf.Quatf(1.0))
        j.CreateLowerLimitAttr(0.0); j.CreateUpperLimitAttr(float(TRAVEL))
        drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
        drv.CreateTypeAttr("force"); drv.CreateStiffnessAttr(0.0); drv.CreateDampingAttr(DRIVE["damping"])
        drv.CreateMaxForceAttr(DRIVE["max_force"])
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    build(f"{OUT}/drawer_unit.usda")
    print(f"[BUILD] wrote {OUT}/drawer_unit.usda  (L {L:.4f} W {W:.4f} H {H:.4f} travel {TRAVEL:.4f}; basket "
          f"{BASKET_D:.3f} x {BASKET_W:.4f} x {BASKET_H:.3f}, pitch {PITCH:.4f}, floors z "
          + ", ".join(f"{basket_bottom(d):.3f}" for d in range(N_DRAWERS)) + ")", flush=True)
    os._exit(0)
