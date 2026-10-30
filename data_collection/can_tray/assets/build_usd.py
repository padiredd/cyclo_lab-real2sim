"""Write the can, cup and tray USD assets (data_local/can_tray_assets/{can,cup,tray}.usda; textures from textures.py).

Each file is one rigid body (root prim with RigidBodyAPI + MassAPI, the default prim) with
  visuals    meshes from geometry.py with UsdPreviewSurface materials:
               can   printed body = label texture, metallic 0.6, roughness 0.16, clear coat (glossy printed aluminium);
                     bottom/lid/tab = bare aluminium, metallic 1, roughness 0.28-0.35
               tray  floor/walls = weave texture with alpha cut-out (see-through holes), roughness 0.6;
                     rim = bamboo texture, roughness 0.45
  collision  invisible (purpose guide): can = convex hull of the outer profile; tray = floor box + 4 slanted wall boxes
  physics    mass (can 0.24 kg full, centre of mass at mid height; tray 0.25 kg) and a friction material bound to the
             colliders (can 1.0 with "max" combine like the block, tray 0.6)
  cup        the blue plastic tumbler: one lathe mesh, glossy plastic (roughness 0.3, light clear coat), 35 g (estimate),
             colliders = taper + straight grip band at the top (geometry.cup_collision_parts), friction 1.0 "max"
The origin is the bottom centre (place the asset at the table height). Texture paths are relative to the .usda.
Run (inside the container, from the repo root):
  /isaac-sim/python.sh data_collection/can_tray/assets/textures.py      (once, or after changing a texture)
  /isaac-sim/python.sh data_collection/can_tray/assets/build_usd.py
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, HERE)
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

import geometry as G

OUT = "data_local/can_tray_assets"
CAN = dict(mass=0.24, com_z=0.052, friction=1.0, combine="max")
TRAY_PHYS = dict(mass=0.25, friction=0.6, combine="average")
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
            clearcoat_roughness=0.05, cutout=False):
    """UsdPreviewSurface material; texture (relative path) drives the diffuse colour (and the opacity cut-out)."""
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/Surface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    if clearcoat > 0:
        pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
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


def physics_material(stage, path, friction, combine):
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction); pm.CreateDynamicFrictionAttr(friction); pm.CreateRestitutionAttr(0.0)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(combine)
    return mat


def new_stage(path, root):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(xf.GetPrim())
    Usd.ModelAPI(xf.GetPrim()).SetKind("component")
    return stage, xf.GetPrim()


def rigid(root, mass, com):
    UsdPhysics.RigidBodyAPI.Apply(root)
    m = UsdPhysics.MassAPI.Apply(root)
    m.CreateMassAttr(mass); m.CreateCenterOfMassAttr(Gf.Vec3f(*com))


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


def build_cup(path):
    stage, root = new_stage(path, "Cup")
    rigid(root, CUP["mass"], (0.0, 0.0, CUP["com_z"]))
    UsdGeom.Scope.Define(stage, "/Cup/Looks")
    plastic = surface(stage, "/Cup/Looks/Plastic", color=CUP["color"], roughness=0.3, clearcoat=0.3, clearcoat_roughness=0.2)
    UsdGeom.Xform.Define(stage, "/Cup/visuals")
    for name, (p, t, n, uv) in G.cup_meshes().items():
        bind(mesh(stage, f"/Cup/visuals/{name}", p, t, n).GetPrim(), plastic)
    pmat = physics_material(stage, "/Cup/PhysicsMaterial", CUP["friction"], CUP["combine"])
    UsdGeom.Xform.Define(stage, "/Cup/collision")
    for k, pts in enumerate(G.cup_collision_parts()):                   # taper + straight grip band, each convex
        col = mesh(stage, f"/Cup/collision/part{k}", pts, ConvexHull(pts).simplices, double_sided=False)
        col.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
        bind(col.GetPrim(), pmat, "physics")
    stage.GetRootLayer().Save()


def build_tray(path):
    stage, root = new_stage(path, "Tray")
    rigid(root, TRAY_PHYS["mass"], (0.0, 0.0, 0.012))
    UsdGeom.Scope.Define(stage, "/Tray/Looks")
    weave = surface(stage, "/Tray/Looks/Weave", texture="./textures/weave.png", roughness=0.6, cutout=True)
    rim = surface(stage, "/Tray/Looks/Rim", texture="./textures/bamboo_rim.png", roughness=0.45)
    UsdGeom.Xform.Define(stage, "/Tray/visuals")
    for name, (p, t, n, uv) in G.tray_meshes().items():
        m = mesh(stage, f"/Tray/visuals/{name}", p, t, n, uv)
        bind(m.GetPrim(), rim if name == "rim" else weave)
    pmat = physics_material(stage, "/Tray/PhysicsMaterial", TRAY_PHYS["friction"], TRAY_PHYS["combine"])
    UsdGeom.Xform.Define(stage, "/Tray/collision")
    for name, c, size, rot in G.tray_colliders():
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
    build_can(f"{OUT}/can.usda")
    build_cup(f"{OUT}/cup.usda")
    build_tray(f"{OUT}/tray.usda")
    print(f"[BUILD] wrote {OUT}/can.usda, {OUT}/cup.usda, {OUT}/tray.usda", flush=True)
    os._exit(0)
