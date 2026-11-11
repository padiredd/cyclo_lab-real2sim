"""Textured UsdPreviewSurface materials and the texture library, shared by the backdrop and the table randomizer.
Import only after the Isaac Sim app is launched."""
import json
from pathlib import Path

from pxr import Gf, Sdf, UsdShade


def texture_list(textures_dir, split):
    """[(id, absolute path)] of the library's textures in split ("train", "heldout" or "all"; fetch_textures.py)."""
    root = Path(textures_dir)
    entries = json.loads((root / "manifest.json").read_text())["textures"]
    return [(t["id"], (root / f"{t['id']}.jpg").resolve()) for t in entries if split in ("all", t["split"])]


def texture_material(stage, path, texture, varname="st", emissive=False, gain=1.0, roughness=0.9, wrap="repeat"):
    """A material showing the image texture at the mesh's varname texture coordinates.
    emissive: unlit (diffuse black, texture as emitted colour), else lit (texture as diffuse colour).
    gain: multiplies the texture's colour. wrap: "repeat" tiles it, "clamp" stretches the edge texels."""
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/Surface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    st = UsdShade.Shader.Define(stage, f"{path}/St")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)
    tex = UsdShade.Shader.Define(stage, f"{path}/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(gain, gain, gain, 1.0))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    if emissive:
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        pbr.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        pbr.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        pbr.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
