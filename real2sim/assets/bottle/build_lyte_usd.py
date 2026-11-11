"""Write the LYTE bottle + cap USD assets (data_local/bottle_cap_assets/), textures from lyte_textures.py.

  bottle_cap_screw.usda  the task asset: ONE articulation (default prim /BottleCap)
                           Bottle (root body, ArticulationRootAPI, self-collision off)
                             -- cap_lift  prismatic along the bottle axis, 0 .. 60 mm --> Riser (2 g, no collider)
                             -- cap_twist revolute about the axis, -2 .. 340 deg      --> Cap (2.5 g)
                         The thread is NOT contact geometry: screw.py couples the two joints every physics step (rise =
                         12 mm lead per turn), resists the twist with a stick-slip torque, and frees the lift joint past
                         the release turn. Cap and bottle never collide (self-collision off); the robot touches both.
  cap_lyte.usda          the cap alone as a free rigid body (previews; a cap set down on the table)
  bottle_lyte.usda       the bottle alone as a rigid body (no cap)
Visuals (lyte_geometry; cap and band opaque, see cap_body): bottle = can_tray mould widened to 86 mm, LYTE Peach Mango sleeve (glossy film), clear PET base
and neck with the drink inside, the 38 mm 3-start finish, the white tamper band left on the neck; cap = translucent
natural PP shell with 114 knurl ribs, the internal thread and the bore-seal ring. See-through parts (clear PET base,
neck, finish; PP cap and band) are grey with fractional opacity (SEE_THROUGH).
Physics: bottle 0.869 kg (828 mL + PET + band), centre of mass 85 mm up, 5 convex colliders; cap 2.5 g, convex hull of
its outside; friction 1.0 "max" on both (as the block / can); contact offset 2 mm, rest 0.
Run (container, repo root): /isaac-sim/python.sh real2sim/assets/bottle/build_lyte_usd.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.objects import build_usd as B           # noqa: E402  (can_tray helpers; launches the Isaac Sim app on import)

import numpy as np              # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics   # noqa: E402
from scipy.spatial import ConvexHull   # noqa: E402

from real2sim.assets.bottle import lyte_geometry as L       # noqa: E402

OUT = "data_local/bottle_cap_assets"
# EMPTY bottle (user 2026-11-05): 28 oz PET bottle ~38 g + shrink sleeve ~5 g + tamper band ~1 g; centre of mass about
# mid-height (the heavy base and shoulder balance). Full would be 0.869 kg at 85 mm (L.FULL = True).
BOTTLE = dict(mass=0.869 if L.FULL else 0.045, com_z=0.085 if L.FULL else 0.095, friction=1.0, combine="max",
              solver_iters=32, contact_offset=0.002)
CAP = dict(mass=0.0025, friction=1.0, combine="max")
RISER = dict(mass=0.002, inertia=(2e-7, 2e-7, 2e-7))
LIFT_RANGE = (0.0, 0.060)            # m
TWIST_RANGE = (-2.0, 340.0)          # deg; unscrewing = + (counter-clockwise seen from above)


def lin(c):
    """sRGB 0-255 -> linear 0-1."""
    c = np.asarray(c, float) / 255.0
    return tuple(float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


PET = (0.90, 0.92, 0.93)
# see-through parts (user 2026-11-05: "greyish transparent"): grey UsdPreviewSurface with fractional opacity, NO
# refraction. analysis/debug_grey.py compared it with OmniGlass (clear, frosted, thin-walled grey): glass rendered as
# dark smoked glass / cut crystal; this matches cap_side.jpg (milky grey, knurl visible). Needs
# rtx.raytracing.fractionalCutoutOpacity (lyte_assets.enable_glass), else opacity < 1 renders as nothing.
SEE_THROUGH = {   # name: (linear RGB, opacity, roughness)
    "pp": ((0.55, 0.57, 0.57), 0.45, 0.45),     # natural PP cap + tamper band: milky grey translucent
    "pet": ((0.60, 0.62, 0.62), 0.25, 0.15),    # clear PET neck, flare, threaded finish: light grey see-through
}
DRINK = lin((205, 100, 62))          # peach-mango drink seen through the clear base and neck (neck_finish.jpg)


def see_through(stage, path, kind):
    color, opacity, rough = SEE_THROUGH[kind]
    return B.surface(stage, path, color=color, roughness=rough, opacity=opacity)


def collider(stage, path, pts, pmat, offset=0.002):
    col = B.mesh(stage, path, pts, ConvexHull(pts).simplices, double_sided=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
    pc = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
    pc.CreateContactOffsetAttr(offset); pc.CreateRestOffsetAttr(0.0)
    B.bind(col.GetPrim(), pmat, "physics")


def bottle_body(stage, base):
    root = UsdGeom.Xform.Define(stage, base).GetPrim()
    B.rigid(root, BOTTLE["mass"], (0.0, 0.0, BOTTLE["com_z"]), BOTTLE["solver_iters"])
    lp = f"{base}/Looks"
    UsdGeom.Scope.Define(stage, lp)
    looks = {"sleeve": B.surface(stage, f"{lp}/Sleeve", texture="./textures/lyte_label.png", roughness=0.25, clearcoat=0.3,
                                 clearcoat_roughness=0.15),
             # the clear bottom (z 0-16): full = the drink seen through PET (opaque, glossy; as glass it drew a dark disc
             # over the label, debug_glass.py); empty = the same grey see-through PET as the neck
             "base": (B.surface(stage, f"{lp}/DrinkThroughPET", color=DRINK, roughness=0.05, clearcoat=0.9,
                                clearcoat_roughness=0.03) if L.FULL else see_through(stage, f"{lp}/BasePET", "pet")),
             "pet": see_through(stage, f"{lp}/ClearPET", "pet"),
             "liquid": B.surface(stage, f"{lp}/Drink", color=DRINK, roughness=0.08),
             "band": see_through(stage, f"{lp}/BandPP", "pp"),             # translucent PP, as the cap
             "finish": see_through(stage, f"{lp}/FinishPET", "pet")}       # clear threaded finish
    looks["neck_low"], looks["neck"], looks["inside"] = looks["pet"], looks["pet"], looks["liquid"]
    UsdGeom.Xform.Define(stage, f"{base}/visuals")
    for name, (p, t, n, uv) in L.bottle_meshes().items():
        B.bind(B.mesh(stage, f"{base}/visuals/{name}", p, t, n, uv if name == "sleeve" else None).GetPrim(), looks[name])
    pmat = B.physics_material(stage, f"{base}/PhysicsMaterial", BOTTLE["friction"], BOTTLE["combine"])
    UsdGeom.Xform.Define(stage, f"{base}/collision")
    for k, pts in enumerate(L.bottle_collision_parts()):
        collider(stage, f"{base}/collision/part{k}", pts, pmat, BOTTLE["contact_offset"])
    return root


def cap_body(stage, base, at=(0.0, 0.0, 0.0)):
    xf = UsdGeom.Xform.Define(stage, base)
    if any(at):
        xf.AddTranslateOp().Set(Gf.Vec3d(*at))
    root = xf.GetPrim()
    B.rigid(root, CAP["mass"], (0.0, 0.0, 0.006), BOTTLE["solver_iters"])
    UsdGeom.Scope.Define(stage, f"{base}/Looks")
    # milky grey translucent PP (SEE_THROUGH); no starburst decal: an opaque disc would show through the translucent
    # top as a white disc, while the real starburst is only a faint relief
    pp = see_through(stage, f"{base}/Looks/PP", "pp")
    UsdGeom.Xform.Define(stage, f"{base}/visuals")
    p, t, n = L.cap_solid()
    B.bind(B.mesh(stage, f"{base}/visuals/shell", p, t, n, double_sided=False).GetPrim(), pp)
    pmat = B.physics_material(stage, f"{base}/PhysicsMaterial", CAP["friction"], CAP["combine"])
    UsdGeom.Xform.Define(stage, f"{base}/collision")
    collider(stage, f"{base}/collision/shell", L.cap_collision_points(), pmat)
    return root


def drive(prim, kind, max_force):
    d = UsdPhysics.DriveAPI.Apply(prim, kind)
    d.CreateTypeAttr("force"); d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(0.0); d.CreateMaxForceAttr(max_force)


def build_screw(path):
    stage, root = B.new_stage(path, "BottleCap")
    bottle = bottle_body(stage, "/BottleCap/Bottle")
    UsdPhysics.ArticulationRootAPI.Apply(bottle)
    art = PhysxSchema.PhysxArticulationAPI.Apply(bottle)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(BOTTLE["solver_iters"]); art.CreateSolverVelocityIterationCountAttr(1)
    seat = (0.0, 0.0, L.CAP_SEAT)
    riser = UsdGeom.Xform.Define(stage, "/BottleCap/Riser")
    riser.AddTranslateOp().Set(Gf.Vec3d(*seat))
    UsdPhysics.RigidBodyAPI.Apply(riser.GetPrim())
    m = UsdPhysics.MassAPI.Apply(riser.GetPrim())
    m.CreateMassAttr(RISER["mass"]); m.CreateDiagonalInertiaAttr(Gf.Vec3f(*RISER["inertia"]))
    m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    cap_body(stage, "/BottleCap/Cap", at=seat)
    UsdGeom.Scope.Define(stage, "/BottleCap/Joints")
    lift = UsdPhysics.PrismaticJoint.Define(stage, "/BottleCap/Joints/cap_lift")
    lift.CreateBody0Rel().SetTargets([Sdf.Path("/BottleCap/Bottle")]); lift.CreateBody1Rel().SetTargets([Sdf.Path("/BottleCap/Riser")])
    lift.CreateAxisAttr("Z")
    lift.CreateLocalPos0Attr(Gf.Vec3f(*seat)); lift.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    lift.CreateLocalRot0Attr(Gf.Quatf(1.0)); lift.CreateLocalRot1Attr(Gf.Quatf(1.0))
    lift.CreateLowerLimitAttr(LIFT_RANGE[0]); lift.CreateUpperLimitAttr(LIFT_RANGE[1])
    drive(lift.GetPrim(), "linear", 1000.0)
    twist = UsdPhysics.RevoluteJoint.Define(stage, "/BottleCap/Joints/cap_twist")
    twist.CreateBody0Rel().SetTargets([Sdf.Path("/BottleCap/Riser")]); twist.CreateBody1Rel().SetTargets([Sdf.Path("/BottleCap/Cap")])
    twist.CreateAxisAttr("Z")
    twist.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0)); twist.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    twist.CreateLocalRot0Attr(Gf.Quatf(1.0)); twist.CreateLocalRot1Attr(Gf.Quatf(1.0))
    twist.CreateLowerLimitAttr(TWIST_RANGE[0]); twist.CreateUpperLimitAttr(TWIST_RANGE[1])
    drive(twist.GetPrim(), "angular", 1000.0)
    stage.GetRootLayer().Save()


def build_cap(path):
    stage, root = B.new_stage(path, "Cap")
    cap_body(stage, "/Cap")
    stage.GetRootLayer().Save()


def build_bottle(path):
    stage, root = B.new_stage(path, "Bottle")
    bottle_body(stage, "/Bottle")
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    build_screw(f"{OUT}/bottle_cap_screw.usda")
    build_cap(f"{OUT}/cap_lyte.usda")
    build_bottle(f"{OUT}/bottle_lyte.usda")
    print(f"[BUILD] wrote {OUT}/bottle_cap_screw.usda, cap_lyte.usda, bottle_lyte.usda", flush=True)
    os._exit(0)
