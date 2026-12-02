"""Write the can, cup, bottle and tray USD assets (data_local/can_tray_assets/{can,cup,bottle,tray}.usda; textures from
textures.py).

Each file is one rigid body (root prim with RigidBodyAPI + MassAPI, the default prim) with
  visuals    meshes from geometry.py with UsdPreviewSurface materials:
               can   printed body = label texture, metallic 0.6, roughness 0.16, clear coat (glossy printed aluminium);
                     bottom/lid/tab = bare aluminium, metallic 1, roughness 0.28-0.35
               tray  floor/walls = weave texture with alpha cut-out (see-through holes), roughness 0.6;
                     rim = bamboo texture, roughness 0.45
  collision  invisible (purpose guide): can = convex hull of the outer profile; tray = floor box + 4 slanted wall boxes
  physics    mass (can 0.24 kg full, centre of mass at mid height; tray 0.25 kg) and a friction material bound to the
             colliders (can 1.0 with "max" combine like the block, tray 0.6)
  bottle     BODYARMOR 28 oz: sleeve = label texture, glossy shrink film (roughness 0.22, clear coat); base and neck =
             clear PET (opacity 0.12, ior 1.47) with the red drink visible inside the base and down the open neck; 0.87 kg
             full (828 mL + ~40 g PET), centre of mass 85 mm up; 4 convex colliders (body, shoulder, neck + tamper band,
             threads), friction 1.0. No cap: that is cap.usda, a separate rigid body (white plastic, 3 g, hollow: top plate
             with its own internal thread as an SDF collision solid, geometry.cap_thread_mesh) screwed onto the finish
             (assets.cap_cfg puts it there); it unscrews, resists pulling and re-caps by contact physics alone.
             Both bodies: 64 position solver iterations, contact offset 2 mm, rest offset 0 (Factory nut-bolt recipe).
             the threaded finish is a closed mesh with PhysX SDF collision (geometry.neck_thread_mesh, 3-start thread).
  cup        the blue plastic tumbler: one lathe mesh, glossy plastic (roughness 0.3, light clear coat), 35 g (estimate),
             colliders = taper + straight grip band at the top (geometry.cup_collision_parts), friction 1.0 "max"
The origin is the bottom centre (place the asset at the table height). Texture paths are relative to the .usda.
Run (inside the container, from the repo root):
  /isaac-sim/python.sh real2sim/assets/objects/textures.py      (once, or after changing a texture)
  /isaac-sim/python.sh real2sim/assets/objects/build_usd.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

from real2sim.assets.objects import geometry as G

OUT = "data_local/can_tray_assets"
CAN = dict(mass=0.24, com_z=0.052, friction=1.0, combine="max")
TRAY_PHYS = dict(mass=0.25, friction=0.6, combine="average")
BOTTLE = dict(mass=0.867, com_z=0.085, friction=1.0, combine="max",  # full: 828 mL drink + ~40 g PET, no cap
              solver_iters=64, contact_offset=0.002,
              pet=(0.90, 0.92, 0.93), cap=(0.92, 0.92, 0.89), liquid=(0.31, 0.008, 0.008))   # linear RGB
CAP = dict(mass=0.005, com_z=0.010, friction=0.8, combine="average")   # 5 g (real ~3 g: a touch heavier for the solver)
THREADS = dict(friction=0.3, combine="average")                        # PET finish vs the PP cap: ~0.3 -> 0.55 with the cap
SDF = dict(resolution=256, subgrid=6, margin=0.01, narrow_band=0.01)   # PhysX SDF collision for the two threaded solids
CUP_TORSION = dict(patch=0.012, min_patch=0.008)   # m, PhysX torsional patch radii on the cup colliders (see build_cup)
CUP = dict(mass=0.035, com_z=0.055, friction=1.0, combine="max",   # light plastic tumbler; friction as the block
           color=(0.004, 0.09, 0.40))                                # linear RGB of sRGB (10, 85, 170): photo blue, a bit lighter


def mesh(stage, path, pts, tris, nrm=None, uvs=None, double_sided=True):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(tris).reshape(-1).tolist()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(double_sided)
    if nrm is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(nrm, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if uvs is not None:
        st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uvs, np.float32)))
    return m


def surface(stage, path, color=(0.8, 0.8, 0.8), texture=None, metallic=0.0, roughness=0.5, clearcoat=0.0,
            clearcoat_roughness=0.05, cutout=False, opacity=None, ior=None):
    """UsdPreviewSurface material; texture (relative path) drives the diffuse colour (and the opacity cut-out);
    opacity < 1 (+ ior) makes a translucent material (clear plastic, liquid)."""
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/Surface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    if clearcoat > 0:
        pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
    if opacity is not None:
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if ior is not None:
        pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    if texture is None:
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    else:
        st = UsdShade.Shader.Define(stage, f"{path}/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{path}/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        if cutout:
            pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "a")
            pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat, purpose=None):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(mat)


def physics_material(stage, path, friction, combine, compliance=None):
    """compliance: (stiffness N/m, damping N s/m) for a PhysX compliant (soft) contact; None = rigid."""
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction); pm.CreateDynamicFrictionAttr(friction); pm.CreateRestitutionAttr(0.0)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(combine)
    if compliance:
        px.CreateCompliantContactStiffnessAttr(float(compliance[0]))
        px.CreateCompliantContactDampingAttr(float(compliance[1]))
    return mat


def new_stage(path, root):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(xf.GetPrim())
    Usd.ModelAPI(xf.GetPrim()).SetKind("component")
    return stage, xf.GetPrim()


def rigid(root, mass, com, solver_iters=None):
    UsdPhysics.RigidBodyAPI.Apply(root)
    m = UsdPhysics.MassAPI.Apply(root)
    m.CreateMassAttr(mass); m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    if solver_iters:
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        rb.CreateSolverPositionIterationCountAttr(int(solver_iters)); rb.CreateSolverVelocityIterationCountAttr(1)
        rb.CreateMaxDepenetrationVelocityAttr(5.0)


def sdf_collider(stage, path, pts, tris, pmat, contact_offset):
    """A closed triangle mesh as a PhysX SDF collider (dynamic-body capable), invisible."""
    col = mesh(stage, path, pts, tris, double_sided=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("sdf")
    prim = col.GetPrim()
    prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
    prim.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int).Set(SDF["resolution"])
    prim.CreateAttribute("physxSDFMeshCollision:sdfSubgridResolution", Sdf.ValueTypeNames.Int).Set(SDF["subgrid"])
    prim.CreateAttribute("physxSDFMeshCollision:sdfMargin", Sdf.ValueTypeNames.Float).Set(SDF["margin"])
    prim.CreateAttribute("physxSDFMeshCollision:sdfNarrowBandThickness", Sdf.ValueTypeNames.Float).Set(SDF["narrow_band"])
    pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pc.CreateContactOffsetAttr(float(contact_offset)); pc.CreateRestOffsetAttr(0.0)
    bind(prim, pmat, "physics")
    return col


def build_can(path):
    stage, root = new_stage(path, "Can")
    rigid(root, CAN["mass"], (0.0, 0.0, CAN["com_z"]))
    UsdGeom.Scope.Define(stage, "/Can/Looks")
    printed = surface(stage, "/Can/Looks/Printed", texture="./textures/can_label.png", metallic=0.6, roughness=0.16, clearcoat=1.0)
    alu = surface(stage, "/Can/Looks/Aluminium", color=(0.86, 0.86, 0.84), metallic=1.0, roughness=0.28)
    tab_mat = surface(stage, "/Can/Looks/Tab", color=(0.82, 0.82, 0.80), metallic=1.0, roughness=0.35)
    UsdGeom.Xform.Define(stage, "/Can/visuals")
    for name, (p, t, n, uv) in G.can_meshes().items():
        m = mesh(stage, f"/Can/visuals/{name}", p, t, n, uv if name == "printed" else None)
        bind(m.GetPrim(), {"printed": printed, "tab": tab_mat}.get(name, alu))
    hull_pts = G.can_collision_points()
    hull = ConvexHull(hull_pts)
    col = mesh(stage, "/Can/collision", hull_pts, hull.simplices, double_sided=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
    bind(col.GetPrim(), physics_material(stage, "/Can/PhysicsMaterial", CAN["friction"], CAN["combine"]), "physics")
    stage.GetRootLayer().Save()


def build_cup(path, hollow=False, c=None, solid_grip=False, wall=G.CUP_HOLLOW_WALL, torsion=None, compliance=None):
    """hollow=True: floor + thin wall slabs (geometry.cup_hollow_collision_parts) so the rim can be pinched.
    c: cup dimensions (geometry.CUP default; geometry.CUP_HANDOVER for the handover cup, centre of mass scaled with the
    height). solid_grip: the lower body up to the right hand's grip band is one solid collider (see the geometry function).
    wall: the hollow collider's wall thickness (default 12 mm, thicker than the real 1.5 mm so CaP pinches are robust).
    torsion: (patch, min_patch) torsional friction radii in m (default CUP_TORSION).
    compliance: (stiffness, damping) soft contact on the cup (the thin plastic wall and the rubber pads give)."""
    torsion = torsion or (CUP_TORSION["patch"], CUP_TORSION["min_patch"])
    c = c or G.CUP
    stage, root = new_stage(path, "Cup")
    rigid(root, CUP["mass"], (0.0, 0.0, CUP["com_z"] * c["height"] / G.CUP["height"]))   # (32 solver iterations tried 2026-11-02: rim pinch got WORSE, 30/48 lost)
    UsdGeom.Scope.Define(stage, "/Cup/Looks")
    plastic = surface(stage, "/Cup/Looks/Plastic", color=CUP["color"], roughness=0.3, clearcoat=0.3, clearcoat_roughness=0.2)
    UsdGeom.Xform.Define(stage, "/Cup/visuals")
    for name, (p, t, n, uv) in G.cup_meshes(c=c).items():
        bind(mesh(stage, f"/Cup/visuals/{name}", p, t, n).GetPrim(), plastic)
    pmat = physics_material(stage, "/Cup/PhysicsMaterial", CUP["friction"], CUP["combine"], compliance)
    UsdGeom.Xform.Define(stage, "/Cup/collision")
    parts = G.cup_hollow_collision_parts(c=c, solid_grip=solid_grip, wall=wall) if hollow else G.cup_collision_parts()   # hollow: floor + wall slabs; else taper + band
    assert hollow or c is G.CUP, "the solid taper collider is only defined for geometry.CUP"
    for k, pts in enumerate(parts):
        col = mesh(stage, f"/Cup/collision/part{k}", pts, ConvexHull(pts).simplices, double_sided=False)
        col.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
        # torsional friction (PhysX has none by default): a pinched or side-gripped cup must not spin about the pad
        # contact normal like a hinge; the real cup, pinched by rubber pads, follows the hand rigidly (cup_basket task)
        pcol = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
        pcol.CreateTorsionalPatchRadiusAttr(torsion[0])
        pcol.CreateMinTorsionalPatchRadiusAttr(torsion[1])
        bind(col.GetPrim(), pmat, "physics")
    stage.GetRootLayer().Save()


def bottle_body(stage, base, looks_path=None):
    """The bottle as one rigid body at prim `base` (visuals + 4 convex colliders, mass, materials)."""
    root = stage.GetPrimAtPath(base) if stage.GetPrimAtPath(base) else UsdGeom.Xform.Define(stage, base).GetPrim()
    rigid(root, BOTTLE["mass"], (0.0, 0.0, BOTTLE["com_z"]), BOTTLE["solver_iters"])
    lp = looks_path or f"{base}/Looks"
    UsdGeom.Scope.Define(stage, lp)
    looks = {
        "sleeve": surface(stage, f"{lp}/Sleeve", texture="./textures/bottle_label.png", roughness=0.22, clearcoat=0.6, clearcoat_roughness=0.1),
        "base": surface(stage, f"{lp}/ClearPET", color=BOTTLE["pet"], roughness=0.03, opacity=0.12, ior=1.47),
        "liquid": surface(stage, f"{lp}/Liquid", color=BOTTLE["liquid"], roughness=0.08),
    }
    looks["neck"], looks["finish"], looks["inside"] = looks["base"], looks["base"], looks["liquid"]
    UsdGeom.Xform.Define(stage, f"{base}/visuals")
    for name, (p, t, n, uv) in G.bottle_meshes().items():
        bind(mesh(stage, f"{base}/visuals/{name}", p, t, n, uv if name == "sleeve" else None).GetPrim(), looks[name])
    pmat = physics_material(stage, f"{base}/PhysicsMaterial", BOTTLE["friction"], BOTTLE["combine"])
    tmat = physics_material(stage, f"{base}/ThreadMaterial", THREADS["friction"], THREADS["combine"])
    UsdGeom.Xform.Define(stage, f"{base}/collision")
    for k, pts in enumerate(G.bottle_collision_parts()):                # body, shoulder, neck + support ring: each convex
        col = mesh(stage, f"{base}/collision/part{k}", pts, ConvexHull(pts).simplices, double_sided=False)
        col.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
        for pc_attr in (PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim()),):
            pc_attr.CreateContactOffsetAttr(BOTTLE["contact_offset"]); pc_attr.CreateRestOffsetAttr(0.0)
        bind(col.GetPrim(), pmat, "physics")
    p, t, _ = G.neck_thread_mesh()                                       # the threaded finish: SDF
    sdf_collider(stage, f"{base}/collision/finish", p, t, tmat, BOTTLE["contact_offset"])
    return root


def cap_body(stage, base):
    """The cap as one rigid body at prim `base`: white plastic lathe visual, SDF collision solid with the internal thread."""
    root = stage.GetPrimAtPath(base) if stage.GetPrimAtPath(base) else UsdGeom.Xform.Define(stage, base).GetPrim()
    rigid(root, CAP["mass"], (0.0, 0.0, CAP["com_z"]), BOTTLE["solver_iters"])
    UsdGeom.Scope.Define(stage, f"{base}/Looks")
    white = surface(stage, f"{base}/Looks/Plastic", color=BOTTLE["cap"], roughness=0.45)
    UsdGeom.Xform.Define(stage, f"{base}/visuals")
    p, t, n, _ = G.cap_mesh()
    bind(mesh(stage, f"{base}/visuals/cap", p, t, n).GetPrim(), white)
    pmat = physics_material(stage, f"{base}/PhysicsMaterial", CAP["friction"], CAP["combine"])
    UsdGeom.Xform.Define(stage, f"{base}/collision")
    p, t, _ = G.cap_thread_mesh()                                        # the whole cap with its internal thread: SDF
    sdf_collider(stage, f"{base}/collision/cap", p, t, pmat, BOTTLE["contact_offset"])
    return root


def build_bottle(path):
    stage, root = new_stage(path, "Bottle")
    bottle_body(stage, "/Bottle")
    stage.GetRootLayer().Save()


def build_cap(path):
    stage, root = new_stage(path, "Cap")
    cap_body(stage, "/Cap")
    stage.GetRootLayer().Save()


def build_tray(path, geo=None, cutout=True):
    """cutout False: the weave without its see-through holes (the real-look scenes: basket_opaque*.usda)."""
    geo = G.TRAY if geo is None else geo
    stage, root = new_stage(path, "Tray")
    rigid(root, TRAY_PHYS["mass"], (0.0, 0.0, 0.012))
    UsdGeom.Scope.Define(stage, "/Tray/Looks")
    weave = surface(stage, "/Tray/Looks/Weave", texture="./textures/weave.png", roughness=0.6, cutout=cutout)
    rim = surface(stage, "/Tray/Looks/Rim", texture="./textures/bamboo_rim.png", roughness=0.45)
    UsdGeom.Xform.Define(stage, "/Tray/visuals")
    for name, (p, t, n, uv) in G.tray_meshes(geo).items():
        m = mesh(stage, f"/Tray/visuals/{name}", p, t, n, uv)
        bind(m.GetPrim(), rim if name == "rim" else weave)
    pmat = physics_material(stage, "/Tray/PhysicsMaterial", TRAY_PHYS["friction"], TRAY_PHYS["combine"])
    UsdGeom.Xform.Define(stage, "/Tray/collision")
    for name, c, size, rot in G.tray_colliders(geo):
        box = UsdGeom.Cube.Define(stage, f"/Tray/collision/{name}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
        box.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
        box.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        box.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        bind(box.GetPrim(), pmat, "physics")
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["basket"]:                     # the 3.25 in tall tray (cup_basket task)
        build_tray(f"{OUT}/basket.usda", G.BASKET)
        print(f"[BUILD] wrote {OUT}/basket.usda", flush=True)
        os._exit(0)
    if sys.argv[1:] == ["basket_round"]:               # the real basket's rounded top edge (geometry.BASKET_ROUND)
        build_tray(f"{OUT}/basket_round.usda", G.BASKET_ROUND)
        build_tray(f"{OUT}/basket_round_opaque.usda", G.BASKET_ROUND, cutout=False)
        print(f"[BUILD] wrote {OUT}/basket_round.usda, basket_round_opaque.usda", flush=True)
        os._exit(0)
    if sys.argv[1:] == ["cup_handover"]:               # the handover task's cup (6.25 in tall), pinchable rim + solid grip
        build_cup(f"{OUT}/cup_handover.usda", hollow=True, c=G.CUP_HANDOVER, solid_grip=True)
        print(f"[BUILD] wrote {OUT}/cup_handover.usda", flush=True)
        os._exit(0)
    if sys.argv[1:2] == ["cup_handover_real"]:          # replay test: the real cup as the real camera frames see it
        # args: [footprint scale (default 1.15, replay_test fit_objects.py), wall m (default 0.003)]: same height,
        # top/bottom diameters x scale, a thin collider wall so the left pinch closes like the real one (1.135)
        # optional 4th arg: torsional patch radius (m; min = 0.6 x it), default CUP_TORSION; "-" = default
        # optional soft=<N/m>: soft contact (damping 20 N s/m); the replays matched the right hand's stop at 3000
        pos = [a for a in sys.argv[2:] if "=" not in a]
        kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
        s = float(pos[0]) if len(pos) > 0 else 1.15
        w = float(pos[1]) if len(pos) > 1 else 0.003
        tp = float(pos[2]) if len(pos) > 2 and pos[2] != "-" else None
        soft = float(kw["soft"]) if "soft" in kw else None
        c = dict(G.CUP_HANDOVER, top_d=G.CUP_HANDOVER["top_d"] * s, bottom_d=G.CUP_HANDOVER["bottom_d"] * s)
        name = "cup_handover_real.usda" if (s, w) == (1.15, 0.003) else f"cup_handover_real_x{s:.2f}_w{w * 1000:.0f}mm.usda"
        if tp is not None:
            name = name.replace(".usda", f"_t{tp * 1000:.0f}mm.usda")
        if soft is not None:
            name = name.replace(".usda", f"_soft{soft:.0f}.usda")
        build_cup(f"{OUT}/{name}", hollow=True, c=c, solid_grip=True, wall=w, torsion=(tp, 0.6 * tp) if tp else None,
                  compliance=(soft, 20.0) if soft else None)
        print(f"[BUILD] wrote {OUT}/{name} (footprint x{s}, wall {w * 1000:.1f} mm)", flush=True)
        os._exit(0)
    if sys.argv[1:] == ["cup_hollow"]:                 # just the pinchable cup (cup_basket task)
        build_cup(f"{OUT}/cup_hollow.usda", hollow=True)
        print(f"[BUILD] wrote {OUT}/cup_hollow.usda", flush=True)
        os._exit(0)
    build_can(f"{OUT}/can.usda")
    build_cup(f"{OUT}/cup.usda")
    build_bottle(f"{OUT}/bottle.usda")
    build_cap(f"{OUT}/cap.usda")
    build_tray(f"{OUT}/tray.usda")
    print(f"[BUILD] wrote {OUT}/can.usda, {OUT}/cup.usda, {OUT}/bottle.usda, {OUT}/cap.usda, {OUT}/tray.usda", flush=True)
    os._exit(0)
