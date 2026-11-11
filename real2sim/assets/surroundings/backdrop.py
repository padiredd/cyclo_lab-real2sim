"""The backdrop in the running scene: per env, the four surfaces of geometry.py twice over.

  real quads     texture coordinates 0..1 across each surface; one emissive material per real variant and surface with
                 the baked projection of a real lab background (bake_backdrops.py)
  texture quads  texture coordinates in metres / tile size; one lit material per library texture (fetch_textures.py),
                 tiled, so the floor and the walls look like a room finished in that material

Each episode an env shows one of: a real background (p_real), random textures, a different one on the floor and on the
walls (p_texture), or nothing, i.e. the grid floor (the rest). All quads are invisible to secondary rays and cast no
shadows: the camera sees them, but the table's lighting, shadows and reflections are those of the scene without them.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import json
from pathlib import Path

import numpy as np
import omni.usd
import torch
from pxr import Gf, Sdf, UsdGeom, Vt

import importlib.util as _ilu   # 2026-11-07: load OUR geometry.py by path; the cup/can-tray scenes import can_tray/assets/geometry.py
_spec = _ilu.spec_from_file_location("surroundings_geometry", Path(__file__).resolve().parent / "geometry.py")   # first
_geo = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_geo)
corners, surfaces = _geo.corners, _geo.surfaces
from real2sim.assets.surroundings.materials import bind, texture_list, texture_material

LOOKS = "/World/BackdropLooks"


def _quad(stage, path, origin, edge_s, edge_t):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in corners(origin, edge_s, edge_t)]))
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    pv = UsdGeom.PrimvarsAPI(mesh)
    st = pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    pv.CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    pv.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh, st


class Backdrop:
    def __init__(self, env_paths, cfg, device):
        """env_paths: the envs' prim paths; cfg: SurroundingsConfig."""
        self.cfg, self.device, self.n = cfg, device, len(env_paths)
        stage = omni.usd.get_context().get_stage()
        self.geo = surfaces(cfg)
        baked = Path(cfg.baked_dir)
        index = json.loads((baked / "variants.json").read_text())["variants"]
        self.all_variants = sorted(index)
        self.variants = list(cfg.variants) or sorted(k for k, v in index.items() if v["kind"] == "real")
        self.real_materials = {v: {s: texture_material(stage, f"{LOOKS}/real/{v}/{s}", (baked / v / f"{s}.png").resolve(),
                                                       emissive=True, gain=cfg.emissive_scale, wrap="clamp")
                                   for s in self.geo}
                               for v in self.all_variants}
        self.textures = texture_list(cfg.textures_dir, cfg.texture_split) if cfg.p_texture > 0 else []
        self.texture_materials = [texture_material(stage, f"{LOOKS}/texture/{tid}", path, gain=cfg.texture_gain,
                                                   roughness=0.9) for tid, path in self.textures]
        self.real_quads = [{s: _quad(stage, f"{p}/Backdrop/real_{s}", *self.geo[s][:3])[0] for s in self.geo}
                           for p in env_paths]
        self.tex_quads = [{s: _quad(stage, f"{p}/Backdrop/texture_{s}", *self.geo[s][:3]) for s in self.geo}
                          for p in env_paths] if self.textures else []
        self.info = [None] * self.n
        self.show_real(range(self.n), [self.variants[0]] * self.n)

    # ------------------------------------------------------------------ what an env shows
    def _visible(self, i, real, texture):
        for mesh in self.real_quads[i].values():
            (UsdGeom.Imageable(mesh).MakeVisible if real else UsdGeom.Imageable(mesh).MakeInvisible)()
        for mesh, _ in (self.tex_quads[i].values() if self.tex_quads else []):
            (UsdGeom.Imageable(mesh).MakeVisible if texture else UsdGeom.Imageable(mesh).MakeInvisible)()

    def show_real(self, env_ids, names):
        """Real variant names[k] in env env_ids[k]; None hides the backdrop there (grid floor)."""
        for i, name in zip(env_ids, names):
            self._visible(i, real=name is not None, texture=False)
            if name is not None:
                for s, mesh in self.real_quads[i].items():
                    bind(mesh.GetPrim(), self.real_materials[name][s])
            self.info[i] = {"mode": "real", "variant": name} if name is not None else {"mode": "off"}

    def show_texture(self, i, floor, walls, tile_m, offset):
        """Library textures (indices) floor / walls in env i, repeating every tile_m metres, shifted by offset (m)."""
        self._visible(i, real=False, texture=True)
        for s, (mesh, st) in self.tex_quads[i].items():
            bind(mesh.GetPrim(), self.texture_materials[floor if s == "floor" else walls])
            _, es, et, _ = self.geo[s]
            ls, lt = np.linalg.norm(es), np.linalg.norm(et)
            uv = (np.array([[0, 0], [ls, 0], [ls, lt], [0, lt]]) + offset) / tile_m
            st.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, p)) for p in uv]))
        self.info[i] = {"mode": "texture", "floor": self.textures[floor][0], "walls": self.textures[walls][0],
                        "tile_m": round(float(tile_m), 3)}

    # ------------------------------------------------------------------ per episode
    def randomize(self, env_ids, generator=None):
        """A new backdrop per env; returns the info dicts ({"mode": "real" | "texture" | "off", ...})."""
        cfg, k = self.cfg, len(env_ids)
        u = torch.rand(k, 6, device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            if u[j, 0] < cfg.p_real:
                self.show_real([i], [self.variants[min(int(u[j, 1] * len(self.variants)), len(self.variants) - 1)]])
            elif u[j, 0] < cfg.p_real + cfg.p_texture and self.textures:
                n = len(self.textures)
                tile = cfg.tile_m[0] + u[j, 4] * (cfg.tile_m[1] - cfg.tile_m[0])
                self.show_texture(i, min(int(u[j, 2] * n), n - 1), min(int(u[j, 3] * n), n - 1), tile,
                                  offset=u[j, 5] * tile)
            else:
                self.show_real([i], [None])
        return [self.info[i] for i in env_ids]

    # ------------------------------------------------------------------ start-up
    def warmup_items(self):
        return len(self.all_variants) + len(self.textures)

    def warmup(self, item, i):
        """Show material number item (real variants first, then library textures) in env i; textures load on first use."""
        if item < len(self.all_variants):
            self.show_real([i], [self.all_variants[item]])
        else:
            t = item - len(self.all_variants)
            self.show_texture(i, t, t, 1.0, 0.0)
