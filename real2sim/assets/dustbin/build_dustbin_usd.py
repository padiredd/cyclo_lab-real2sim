"""Write the stainless-steel pedal dustbin (5 user photos + dimensions 2026-11-09) as ONE articulation:
data_local/dustbin_assets/dustbin.usda

  /Dustbin (default prim)
    Body     root rigid body, ArticulationRootAPI, self-collision off: hollow brushed-steel shell on a black plastic
             base ring, black hinge housing at the back with the wire carry handle (visual), black foot tab on the
             floor under the pedal, dark slot in the shell above it. Colliders: base disc, N_WALL wall boxes (hollow:
             things can be dropped in), hinge housing box, foot tab.
    Lid      flat steel lid with a rounded edge and a skirt that overlaps the shell, black hinge cap at the back;
             collider = one cylinder.
    Pedal    steel tread plate with a black rubber insert, tilted PEDAL_TILT_DEG up at rest, on a steel lever through
             the shell; colliders = lever + plate boxes.
    Joints/lid     revolute at the back hinge, 0 (shut) .. LID_OPEN_DEG
    Joints/pedal   revolute under the front of the base, 0 (up) .. PEDAL_DEG (pressed)
             lid is a PhysX MIMIC of pedal (lid = GEAR x pedal): pressing the pedal lifts the lid, the lid's weight
             pushes the pedal back up (no spring), as the real push-rod does.
Frame: x = back-to-front (the PEDAL at +x, the hinge at -x), z up, origin = the floor under the bin's centre.
User dimensions: height 11 in, lid diameter 8 in, lid height 1 3/8 in, pedal length 1 1/4 in, pedal width 2 3/8 in.
Everything else is read off the photos (README table).
Run (container, repo root): /isaac-sim/python.sh real2sim/assets/dustbin/build_dustbin_usd.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.objects import build_usd as B           # noqa: E402  (can_tray helpers; launches the Isaac Sim app on import)

import numpy as np              # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics   # noqa: E402

OUT = "data_local/dustbin_assets"
IN = 0.0254
# ---- the user's dimensions
H, LID_D, LID_H = 11.0 * IN, 8.0 * IN, 1.375 * IN            # 0.2794, 0.2032, 0.0349 m
PEDAL_L, PEDAL_W = 1.25 * IN, 2.375 * IN                     # 0.0318 (sticks out in front), 0.0603 m
# ---- read off the photo (m)
LID_R = LID_D / 2
BODY_R = LID_R - 0.003          # the shell sits just inside the lid skirt
BASE_H, BASE_INSET = 0.014, 0.002   # black plastic base ring
SHELL_TOP = H - 0.010           # the shell's rim, hidden inside the lid
WALL_T = 0.004                  # collider wall thickness (visual steel is a zero-thickness double-sided sheet)
N_WALL, N_SEG = 20, 72
LID_FILLET = 0.006              # rounded top edge of the lid
HINGE_X, HINGE_Z = -(LID_R + 0.006), H - LID_H + 0.008      # hinge axis (along y), behind the lid's lower edge
HOUSING = (0.030, 0.050, 0.058) # black hinge housing box on the body (x, y, z), below the lid's hinge cap
HINGE_CAP = (0.034, 0.056, 0.028)   # black ribbed cap on the lid's back edge (moves with the lid)
HANDLE_W, HANDLE_DROP = 0.074, 0.085   # wire carry handle: loop width, how far it hangs below its pivots
PIVOT_X, PIVOT_Z = BODY_R - 0.035, 0.012                    # pedal pivot under the front of the base
PEDAL_TILT_DEG, PEDAL_Z0 = 30.0, 0.022                     # rest tilt of the tread plate (tip up), height of its inner edge
LEVER_W, PLATE_T = 0.012, 0.004
FOOT = (0.040, 0.056, 0.010)                               # black foot tab on the floor under the pedal (x beyond the shell, y, z)
SLOT = (0.024, 0.036)                                      # dark slot in the shell above the pedal (width, height)
LID_OPEN_DEG, PEDAL_DEG = 75.0, 15.0
GEAR = LID_OPEN_DEG / PEDAL_DEG                              # 5: lid angle per pedal angle
MASS = dict(body=0.90, lid=0.15, pedal=0.05)                 # kg, estimate (~1.1 kg, a 5 L steel pedal bin)
STEEL = dict(color=(0.60, 0.60, 0.61), metallic=0.45, roughness=0.34)  # small bare parts; metallic 1 renders near-black here (it mirrors the dark room)
STEEL_TEX = dict(metallic=0.35, roughness=0.36)                         # shell + lid: brushed-steel textures (write_textures)
BLACK = dict(color=(0.02, 0.02, 0.02), roughness=0.5)
FRICTION = dict(friction=0.6, combine="average")

steel = steel_shell = steel_lid = black = pmat = None


def lathe(stage, path, profile, mat, uv=None):
    """Surface of revolution about z from (r, z) profile points (smooth normals from the profile's tangents).
    uv="wrap": u around the circumference, v along the profile; uv="planar": the top-view (x, y) scaled to the unit
    square (the lid: its skirt then samples the texture's rim at the same angle, so the streaks run on down it)."""
    pr = np.asarray(profile, float)
    tan = np.gradient(pr, axis=0)
    nrz = np.stack([tan[:, 1], -tan[:, 0]], 1)
    nrz /= np.linalg.norm(nrz, axis=1, keepdims=True) + 1e-12
    n1 = N_SEG + 1                                   # the seam column is doubled so u can run 0..1
    th = np.linspace(0, 2 * math.pi, n1)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]); arc /= max(arc[-1], 1e-9)
    rmax = pr[:, 0].max()
    pts, nrm, uvs, tris = [], [], [], []
    for k, ((r, z), (nr, nz)) in enumerate(zip(pr, nrz)):
        pts += [(r * math.cos(t), r * math.sin(t), z) for t in th]
        nrm += [(nr * math.cos(t), nr * math.sin(t), nz) for t in th]
        if uv == "planar":
            uvs += [(0.5 + 0.49 * r / rmax * math.cos(t), 0.5 + 0.49 * r / rmax * math.sin(t)) for t in th]
        else:
            uvs += [(t / (2 * math.pi), arc[k]) for t in th]
    for i in range(len(pr) - 1):
        for j in range(N_SEG):
            a, b = i * n1 + j, i * n1 + j + 1
            tris += [(a, b, b + n1), (a, b + n1, a + n1)]
    m = B.mesh(stage, path, pts, tris, nrm, uvs if uv else None, double_sided=True)
    B.bind(m.GetPrim(), mat)
    return m


def write_textures(out):
    """Brushed-steel diffuse maps (the reflections of a real room baked in, so the bin reads as steel under any sim
    lighting): steel_shell.png = vertical streaks around the body, steel_lid.png = the lid's spun (radial) finish."""
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    tint = np.array([1.0, 1.0, 1.02])
    u = np.linspace(0, 1, 1024, endpoint=False) * 2 * math.pi
    lum = 0.50 + 0.17 * np.cos(2 * u + 0.6) + 0.10 * np.cos(5 * u + 1.3) + 0.05 * np.cos(9 * u) + rng.normal(0, 0.02, 1024)
    img = np.clip(lum, 0.22, 0.88)[None, :, None] * tint * np.ones((64, 1, 1))
    Image.fromarray((img * 255).astype(np.uint8)).save(f"{out}/steel_shell.png")
    n = 768
    yy, xx = np.mgrid[0:n, 0:n]; x, y = (xx - n / 2 + 0.5) / (n / 2), (n / 2 - yy - 0.5) / (n / 2)
    th, r = np.arctan2(y, x), np.hypot(x, y)
    ring = rng.normal(0, 0.025, n)[np.clip((r * n / 2).astype(int), 0, n - 1)]          # fine concentric brushing
    lum = 0.52 + 0.20 * np.cos(2 * th + 0.5) + 0.09 * np.cos(4 * th + 1.0) + 0.04 * np.cos(6 * th) + ring
    img = np.clip(lum, 0.22, 0.9)[..., None] * tint
    Image.fromarray((img * 255).astype(np.uint8)).save(f"{out}/steel_lid.png")


def box(stage, path, c, size, mat, collide=True, rot=(0.0, 0.0, 0.0), visible=True):
    b = UsdGeom.Cube.Define(stage, path)
    b.CreateSizeAttr(1.0)
    b.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    b.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    b.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if not visible:
        b.CreatePurposeAttr(UsdGeom.Tokens.guide)
    elif mat is not None:
        B.bind(b.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(b.GetPrim()); B.bind(b.GetPrim(), pmat, "physics")
    return b


def cyl(stage, path, c, radius, height, axis, mat, collide=False, visible=True, rot=(0.0, 0.0, 0.0)):
    cy = UsdGeom.Cylinder.Define(stage, path)
    cy.CreateRadiusAttr(float(radius)); cy.CreateHeightAttr(float(height)); cy.CreateAxisAttr(axis)
    cy.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    cy.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    if not visible:
        cy.CreatePurposeAttr(UsdGeom.Tokens.guide)
    elif mat is not None:
        B.bind(cy.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cy.GetPrim()); B.bind(cy.GetPrim(), pmat, "physics")
    return cy


def body(stage, base):
    root = UsdGeom.Xform.Define(stage, base).GetPrim()
    B.rigid(root, MASS["body"], (0.0, 0.0, 0.10))
    vis, col = f"{base}/visuals", f"{base}/collision"
    UsdGeom.Xform.Define(stage, vis); UsdGeom.Xform.Define(stage, col)
    # steel shell (open top) + inside floor, black base ring
    lathe(stage, f"{vis}/shell", [(BODY_R, BASE_H), (BODY_R, SHELL_TOP), (BODY_R - 0.003, SHELL_TOP)], steel_shell, uv="wrap")
    # the shadow line under the lid's edge
    lathe(stage, f"{vis}/seam", [(BODY_R + 0.0006, H - LID_H - 0.004), (BODY_R + 0.0006, H - LID_H + 0.003)], black)
    cyl(stage, f"{vis}/inner_floor", (0, 0, BASE_H + 0.001), BODY_R - 0.001, 0.002, "Z", black)
    lathe(stage, f"{vis}/base_ring", [(0.0, 0.0005), (BODY_R - BASE_INSET, 0.0005), (BODY_R - BASE_INSET, BASE_H)], black)
    cyl(stage, f"{col}/base", (0, 0, (BASE_H + 0.002) / 2), BODY_R - BASE_INSET, BASE_H + 0.002, "Z", None, collide=True, visible=False)
    wz, wh = (BASE_H + SHELL_TOP) / 2, SHELL_TOP - BASE_H
    ww = 2 * BODY_R * math.tan(math.pi / N_WALL) + 0.002
    for k in range(N_WALL):
        a = 2 * math.pi * k / N_WALL
        r = BODY_R - WALL_T / 2
        box(stage, f"{col}/wall{k:02d}", (r * math.cos(a), r * math.sin(a), wz), (WALL_T, ww, wh), None,
            rot=(0.0, 0.0, math.degrees(a)), visible=False)
    # hinge housing (black) at the back, below the lid's hinge cap; the wire carry handle pivots on its sides
    hx = -(BODY_R + HOUSING[0] / 2 - 0.002)
    hz = HINGE_Z - 0.004 - HOUSING[2] / 2
    box(stage, f"{vis}/hinge_housing", (hx, 0.0, hz), HOUSING, black)
    wy, wr = HANDLE_W / 2, 0.0018
    z1, z0 = hz + 0.012, hz + 0.012 - HANDLE_DROP
    lean = 0.012                                      # the loop hangs a little away from the shell at the bottom
    ang = math.degrees(math.atan2(lean, z1 - z0))
    for k, sy in enumerate((1, -1)):
        cyl(stage, f"{vis}/handle_side{k}", (hx - lean / 2, sy * wy, (z0 + z1) / 2), wr, math.hypot(lean, z1 - z0), "Z", steel, rot=(0.0, ang, 0.0))
        cyl(stage, f"{vis}/handle_pin{k}", (hx, sy * (wy - 0.006), z1), wr, 0.012, "Y", steel)
    cyl(stage, f"{vis}/handle_bar", (hx - lean, 0.0, z0), wr, 2 * wy, "Y", steel)
    # front: black foot tab on the floor under the pedal, dark slot in the shell the lever comes through
    box(stage, f"{vis}/foot", (BODY_R - 0.006 + FOOT[0] / 2, 0.0, FOOT[2] / 2), (FOOT[0] + 0.012, FOOT[1], FOOT[2]), black)
    box(stage, f"{vis}/slot", (BODY_R - 0.0005, 0.0, BASE_H + SLOT[1] / 2), (0.003, SLOT[0], SLOT[1]), black, collide=False)
    return root


def lid(stage, base):
    """Lid body: origin ON the hinge axis; the lid's centre is at local (-HINGE_X, 0)."""
    xf = UsdGeom.Xform.Define(stage, base)
    xf.AddTranslateOp().Set(Gf.Vec3d(HINGE_X, 0.0, HINGE_Z))
    root = xf.GetPrim()
    cx, top, bot = -HINGE_X, H - HINGE_Z, H - LID_H - HINGE_Z
    B.rigid(root, MASS["lid"], (cx, 0.0, (top + bot) / 2 + 0.008))
    vis = UsdGeom.Xform.Define(stage, f"{base}/visuals")
    vis.AddTranslateOp().Set(Gf.Vec3d(cx, 0.0, 0.0))
    f = LID_FILLET
    prof = [(0.0, top), (LID_R - f, top)]
    prof += [(LID_R - f + f * math.sin(a), top - f + f * math.cos(a)) for a in np.linspace(0, math.pi / 2, 7)[1:]]
    prof += [(LID_R, bot), (LID_R - 0.002, bot)]
    lathe(stage, f"{base}/visuals/shell", prof, steel_lid, uv="planar")
    # hinge tab joining the lid to the housing
    box(stage, f"{base}/visuals/hinge_cap", (-cx + 0.008, 0.0, HINGE_CAP[2] / 2 - 0.002), HINGE_CAP, black, collide=False)
    cyl(stage, f"{base}/collision", (cx, 0.0, (top + bot) / 2), LID_R, LID_H, "Z", None, collide=True, visible=False)
    return root


def pedal(stage, base):
    """Pedal body: origin ON its pivot axis (along y). The tread plate starts at the shell (height PEDAL_Z0), sticks
    out PEDAL_L and is tilted PEDAL_TILT_DEG up at rest; pressing it rotates it down about the pivot."""
    xf = UsdGeom.Xform.Define(stage, base)
    xf.AddTranslateOp().Set(Gf.Vec3d(PIVOT_X, 0.0, PIVOT_Z))
    root = xf.GetPrim()
    sx, sz = BODY_R - PIVOT_X, PEDAL_Z0 - PIVOT_Z                  # the plate's inner edge, pedal frame
    t = math.radians(PEDAL_TILT_DEG)
    cx, cz = sx + PEDAL_L / 2 * math.cos(t), sz + PEDAL_L / 2 * math.sin(t)
    B.rigid(root, MASS["pedal"], (cx, 0.0, cz))
    la = math.atan2(sz, sx)
    box(stage, f"{base}/lever", (sx / 2, 0.0, sz / 2), (math.hypot(sx, sz) + 0.004, LEVER_W, 0.005), steel, rot=(0.0, -math.degrees(la), 0.0))
    box(stage, f"{base}/plate", (cx, 0.0, cz), (PEDAL_L, PEDAL_W, PLATE_T), steel, rot=(0.0, -PEDAL_TILT_DEG, 0.0))
    nx, nz = -math.sin(t), math.cos(t)                             # the plate's upper normal
    box(stage, f"{base}/rubber", (cx + nx * PLATE_T / 2, 0.0, cz + nz * PLATE_T / 2), (PEDAL_L - 0.006, PEDAL_W - 0.008, 0.002),
        black, collide=False, rot=(0.0, -PEDAL_TILT_DEG, 0.0))
    return root


def revolute(stage, name, child, pos, lo, hi, flip):
    """Revolute about the body y axis at `pos` (Body frame); flip=True -> about -y (positive = +x side goes UP)."""
    j = UsdPhysics.RevoluteJoint.Define(stage, f"/Dustbin/Joints/{name}")
    j.CreateBody0Rel().SetTargets([Sdf.Path("/Dustbin/Body")]); j.CreateBody1Rel().SetTargets([Sdf.Path(child)])
    j.CreateAxisAttr("Y")
    q = Gf.Quatf(0.0, 0.0, 0.0, 1.0) if flip else Gf.Quatf(1.0)       # 180 deg about z: joint y = body -y
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pos))); j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot0Attr(q); j.CreateLocalRot1Attr(q)
    j.CreateLowerLimitAttr(float(lo)); j.CreateUpperLimitAttr(float(hi))
    drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    drv.CreateTypeAttr("force"); drv.CreateStiffnessAttr(0.0); drv.CreateDampingAttr(0.0)
    return j


def build(path):
    global steel, steel_shell, steel_lid, black, pmat
    stage, root = B.new_stage(path, "Dustbin")
    UsdGeom.Scope.Define(stage, "/Dustbin/Looks")
    steel = B.surface(stage, "/Dustbin/Looks/BrushedSteel", **STEEL)
    write_textures(os.path.join(os.path.dirname(path), "textures"))
    steel_shell = B.surface(stage, "/Dustbin/Looks/SteelShell", texture="./textures/steel_shell.png", **STEEL_TEX)
    steel_lid = B.surface(stage, "/Dustbin/Looks/SteelLid", texture="./textures/steel_lid.png", **STEEL_TEX)
    black = B.surface(stage, "/Dustbin/Looks/BlackPlastic", **BLACK)
    pmat = B.physics_material(stage, "/Dustbin/PhysicsMaterial", FRICTION["friction"], FRICTION["combine"])
    b = body(stage, "/Dustbin/Body")
    UsdPhysics.ArticulationRootAPI.Apply(b)
    art = PhysxSchema.PhysxArticulationAPI.Apply(b)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(16); art.CreateSolverVelocityIterationCountAttr(1)
    lid(stage, "/Dustbin/Lid"); pedal(stage, "/Dustbin/Pedal")
    UsdGeom.Scope.Define(stage, "/Dustbin/Joints")
    jl = revolute(stage, "lid", "/Dustbin/Lid", (HINGE_X, 0.0, HINGE_Z), 0.0, LID_OPEN_DEG, flip=True)
    jp = revolute(stage, "pedal", "/Dustbin/Pedal", (PIVOT_X, 0.0, PIVOT_Z), 0.0, PEDAL_DEG, flip=False)
    # lid + gearing * pedal + offset = 0  ->  lid = GEAR * pedal
    mim = PhysxSchema.PhysxMimicJointAPI.Apply(jl.GetPrim(), UsdPhysics.Tokens.rotY)
    mim.CreateReferenceJointRel().SetTargets([jp.GetPath()])
    mim.CreateReferenceJointAxisAttr(UsdPhysics.Tokens.rotY)
    mim.CreateGearingAttr(-GEAR); mim.CreateOffsetAttr(0.0)
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    build(f"{OUT}/dustbin.usda")
    print(f"[BUILD] wrote {OUT}/dustbin.usda  (H {H:.4f}, lid r {LID_R:.4f} h {LID_H:.4f}, body r {BODY_R:.4f}, pedal "
          f"{PEDAL_L:.4f} x {PEDAL_W:.4f}, hinge x {HINGE_X:.4f} z {HINGE_Z:.4f}, pivot x {PIVOT_X:.4f} z {PIVOT_Z:.4f}, "
          f"gear {GEAR:.1f})", flush=True)
    os._exit(0)
