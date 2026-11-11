"""Per-episode randomization of the table's look and of the lights (TableRandConfig, LightRandConfig in collect_config).
The backdrop around the table is surroundings/backdrop.py. Import only after the Isaac Sim app is launched.

Table, per env, one of:
  nominal   the original grey glossy material (diffuse 0.05, roughness 0.15)
  colour    that material with a random flat colour (HSV) and roughness
  texture   a library texture (surroundings/fetch_textures.py), tiled over the table top through planar texture
            coordinates made from the vertices' x, y (the mesh's own UVs are a baked atlas, useless for tiling),
            with random tile size, rotation and shift
Lights: per env, the two ceiling lights (they make the glare spots on the table) get a random position, intensity and
colour temperature; the dome light is shared by all envs and gets a random intensity and colour temperature per reset.
Cameras: per env, every camera's mount pose (relative to its link) is shifted and turned a little and its FOV scaled.
Block: per env, its colour jittered in sRGB HSV and a random roughness.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import colorsys
import math
import sys

import numpy as np
import omni.usd
import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from real2sim.assets.surroundings.materials import bind, texture_list, texture_material  # noqa: E402


def _uniform(u, lo_hi):
    return lo_hi[0] + u * (lo_hi[1] - lo_hi[0])


class TableRandomizer:
    def __init__(self, env_paths, origins, cfg, device):
        """env_paths: the envs' prim paths; origins: (N, 3) env origins (world); cfg: TableRandConfig."""
        self.cfg, self.device, self.n = cfg, device, len(env_paths)
        stage = omni.usd.get_context().get_stage()
        self.roots = [stage.GetPrimAtPath(f"{p}/Table") for p in env_paths]
        meshes = [UsdGeom.Mesh(next(q for q in Usd.PrimRange(r) if q.IsA(UsdGeom.Mesh))) for r in self.roots]
        self.nominal = [UsdShade.Material(stage.GetPrimAtPath(f"{p}/Table/material")) for p in env_paths]
        shaders = [stage.GetPrimAtPath(f"{p}/Table/material/Shader") for p in env_paths]
        self.diffuse = [s.GetAttribute("inputs:diffuseColor") for s in shaders]
        self.rough = [s.GetAttribute("inputs:roughness") for s in shaders]
        self.diffuse0, self.rough0 = tuple(self.diffuse[0].Get()), float(self.rough[0].Get())
        # every vertex's x, y in the env frame (the table is static), and the planar texture coordinate primvar
        cache = UsdGeom.XformCache()
        self.xy, self.st = [], []
        for mesh, origin in zip(meshes, origins.cpu().numpy()):
            pts = np.asarray(mesh.GetPointsAttr().Get(), np.float64)
            m = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()), np.float64)  # row-vector convention
            self.xy.append((pts @ m[:3, :3] + m[3, :3])[:, :2] - origin[:2])
            self.st.append(UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st_planar", Sdf.ValueTypeNames.TexCoord2fArray,
                                                                   UsdGeom.Tokens.vertex))
        self.textures = texture_list(cfg.textures_dir, cfg.texture_split)
        rough = np.random.default_rng(0).uniform(*cfg.texture_roughness, len(self.textures))
        self.materials = [texture_material(stage, f"/World/TableLooks/{tid}", path, varname="st_planar",
                                           gain=cfg.texture_gain, roughness=r)
                          for (tid, path), r in zip(self.textures, rough)]
        self.info = [{"mode": "nominal"}] * self.n

    def show_nominal(self, i, color=None, roughness=None):
        bind(self.roots[i], self.nominal[i])
        self.diffuse[i].Set(Gf.Vec3f(*(color if color is not None else self.diffuse0)))
        self.rough[i].Set(float(roughness if roughness is not None else self.rough0))
        self.info[i] = ({"mode": "nominal"} if color is None else
                        {"mode": "colour", "rgb": [round(float(c), 3) for c in color], "roughness": round(float(roughness), 3)})

    def show_texture(self, i, t, tile_m, angle, offset):
        bind(self.roots[i], self.materials[t])
        c, s = math.cos(angle), math.sin(angle)
        uv = (self.xy[i] @ np.array([[c, -s], [s, c]]) + offset) / tile_m
        self.st[i].Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        self.info[i] = {"mode": "texture", "texture": self.textures[t][0], "tile_m": round(float(tile_m), 3),
                        "angle_deg": round(math.degrees(angle), 1)}

    def randomize(self, env_ids, generator=None):
        cfg = self.cfg
        u = torch.rand(len(env_ids), 8, device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            if u[j, 0] < cfg.p_nominal:
                self.show_nominal(i)
            elif u[j, 0] < cfg.p_nominal + cfg.p_color:
                rgb = colorsys.hsv_to_rgb(u[j, 1], _uniform(u[j, 2], cfg.color_saturation), _uniform(u[j, 3], cfg.color_value))
                self.show_nominal(i, rgb, _uniform(u[j, 4], cfg.color_roughness))
            else:
                tile = _uniform(u[j, 2], cfg.tile_m)
                self.show_texture(i, min(int(u[j, 1] * len(self.textures)), len(self.textures) - 1), tile,
                                  u[j, 3] * 2 * math.pi, u[j, 4:6] * tile)
        return [self.info[i] for i in env_ids]

    def warmup_items(self):
        return len(self.materials)

    def warmup(self, item, i):
        self.show_texture(i, item, 0.5, 0.0, np.zeros(2))


class LightRandomizer:
    def __init__(self, env_paths, cfg, device):
        """cfg: LightRandConfig."""
        self.cfg, self.device, self.n = cfg, device, len(env_paths)
        stage = omni.usd.get_context().get_stage()
        self.ceiling = [[stage.GetPrimAtPath(f"{p}/ceiling_light_{k}") for k in (0, 1)] for p in env_paths]
        assert all(q.IsValid() for lights in self.ceiling for q in lights), "per-env ceiling lights not found"
        self.pos0 = [tuple(q.GetAttribute("xformOp:translate").Get()) for q in self.ceiling[0]]
        self.int0 = [float(q.GetAttribute("inputs:intensity").Get()) for q in self.ceiling[0]]
        self.dome = stage.GetPrimAtPath("/World/light")
        self.dome_int0 = float(self.dome.GetAttribute("inputs:intensity").Get())
        self.info = [{"mode": "nominal"}] * self.n

    @staticmethod
    def _set(prim, intensity, temperature=None, pos=None):
        prim.GetAttribute("inputs:intensity").Set(float(intensity))
        prim.GetAttribute("inputs:enableColorTemperature").Set(temperature is not None)
        if temperature is not None:
            prim.GetAttribute("inputs:colorTemperature").Set(float(temperature))
        if pos is not None:
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, pos)))

    def randomize(self, env_ids, generator=None):
        cfg = self.cfg
        u = torch.rand(len(env_ids) + 1, 12, device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            if u[j, 0] < cfg.p_nominal:
                for q, p0, i0 in zip(self.ceiling[i], self.pos0, self.int0):
                    self._set(q, i0, pos=p0)
                self.info[i] = {"mode": "nominal"}
                continue
            lights = []
            level = None
            if getattr(cfg, "shared_level", None) is not None:   # one log-uniform level per episode for both lights
                lo, hi = cfg.shared_level
                level = float(np.exp(np.log(lo) + u[j, 11] * (np.log(hi) - np.log(lo))))
            for k, (q, p0, i0) in enumerate(zip(self.ceiling[i], self.pos0, self.int0)):
                v = u[j, 1 + 5 * k: 6 + 5 * k]
                pos = (p0[0] + (2 * v[0] - 1) * cfg.ceiling_shift_xy, p0[1] + (2 * v[1] - 1) * cfg.ceiling_shift_xy,
                       _uniform(v[2], cfg.ceiling_z))
                scale = (level * _uniform(v[3], cfg.per_light_jitter) if level is not None
                         else _uniform(v[3], cfg.ceiling_intensity_scale))
                temp = _uniform(v[4], cfg.color_temperature)
                self._set(q, i0 * scale, temp, pos)
                lights.append({"pos": [round(c, 3) for c in pos], "intensity_scale": round(scale, 3), "kelvin": round(temp)})
            self.info[i] = {"mode": "random", "ceiling": lights, **({"level": round(level, 3)} if level is not None else {})}
        d = u[-1]   # the dome is shared: one draw per reset
        if d[0] < cfg.p_nominal:
            self._set(self.dome, self.dome_int0)
            dome = {"mode": "nominal"}
        else:
            if getattr(cfg, "dome_level", None) is not None:
                lo, hi = cfg.dome_level
                scale = float(np.exp(np.log(lo) + d[1] * (np.log(hi) - np.log(lo))))
            else:
                scale = _uniform(d[1], cfg.dome_intensity_scale)
            temp = _uniform(d[2], cfg.color_temperature)
            self._set(self.dome, self.dome_int0 * scale, temp)
            dome = {"intensity_scale": round(scale, 3), "kelvin": round(temp)}
        return [{**self.info[i], "dome": dome} for i in env_ids]


class CameraRandomizer:
    def __init__(self, env_paths, cameras, cfg, device):
        """cameras: {name: (prim path under the env with {ENV_REGEX_NS} as the env, "wrist" or "head")}; cfg: CameraRandConfig.
        Moves the camera prims' own translate/orient ops (they ride on their link) and scales horizontalAperture (the
        renderer derives the vertical FOV from the aspect ratio)."""
        self.cfg, self.device, self.n = cfg, device, len(env_paths)
        stage = omni.usd.get_context().get_stage()
        self.cams = {}   # name -> (kind, [(translate attr, orient attr, aperture attr) per env])
        for name, (path, kind) in cameras.items():
            attrs = []
            for p in env_paths:
                # the cfg path holds {ENV_REGEX_NS} or, once Isaac Lab has formatted it in place (e.g. after the SG2
                # swap), the expanded regex namespace; both name the same per-env prim
                prim = stage.GetPrimAtPath(path.replace("{ENV_REGEX_NS}", p).replace("/World/envs/env_.*", p))
                assert prim.IsValid(), f"camera prim not found: {path} in {p}"
                attrs.append(tuple(prim.GetAttribute(a) for a in ("xformOp:translate", "xformOp:orient", "horizontalAperture")))
                assert all(a.IsValid() for a in attrs[-1]), f"{prim.GetPath()} lacks translate/orient/horizontalAperture"
            self.cams[name] = (kind, attrs)
        self.nominal = {name: tuple(a.Get() for a in attrs[0]) for name, (_, attrs) in self.cams.items()}
        self.info = [{"mode": "nominal"}] * self.n

    def randomize(self, env_ids, generator=None):
        cfg = self.cfg
        u = torch.rand(len(env_ids), 1 + 7 * len(self.cams), device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            nominal = u[j, 0] < cfg.p_nominal
            info = {}
            for k, (name, (kind, attrs)) in enumerate(self.cams.items()):
                t_attr, q_attr, ap_attr = attrs[i]
                t0, q0, ap0 = self.nominal[name]
                if nominal:
                    t_attr.Set(t0), q_attr.Set(q0), ap_attr.Set(ap0)
                    continue
                v = 2 * u[j, 1 + 7 * k: 8 + 7 * k] - 1          # 7 values in [-1, 1]
                pos_m, rot_deg = (cfg.wrist_pos_m, cfg.wrist_rot_deg) if kind == "wrist" else (cfg.head_pos_m, cfg.head_rot_deg)
                dpos, drot, fov = v[0:3] * pos_m, v[3:6] * rot_deg, 1 + v[6] * cfg.fov_scale
                t_attr.Set(type(t0)(*(float(a + b) for a, b in zip(t0, dpos))))
                dq = (Gf.Rotation(Gf.Vec3d(1, 0, 0), float(drot[0])) * Gf.Rotation(Gf.Vec3d(0, 1, 0), float(drot[1]))
                      * Gf.Rotation(Gf.Vec3d(0, 0, 1), float(drot[2]))).GetQuat()
                q = Gf.Quatd(q0.GetReal(), Gf.Vec3d(q0.GetImaginary())) * dq   # turned about the camera's own axes
                q_attr.Set(type(q0)(q.GetReal(), type(q0.GetImaginary())(*q.GetImaginary())))
                ap_attr.Set(float(ap0 / fov))                    # smaller aperture = narrower view
                info[name] = {"dpos_mm": [round(float(x) * 1000, 2) for x in dpos],
                              "drot_deg": [round(float(x), 2) for x in drot], "fov_scale": round(float(fov), 4)}
            self.info[i] = {"mode": "nominal"} if nominal else {"mode": "random", **info}
        return [self.info[i] for i in env_ids]


def _srgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class CubeLookRandomizer:
    def __init__(self, env_paths, color, cfg, device, cube_name="PinkCube"):
        """color: the nominal linear RGB (CubeConfig.color); cfg: CubeRandConfig."""
        self.cfg, self.device, self.n = cfg, device, len(env_paths)
        stage = omni.usd.get_context().get_stage()
        self.shaders = []
        for p in env_paths:
            sh = next((q for q in Usd.PrimRange(stage.GetPrimAtPath(f"{p}/{cube_name}"))
                       if q.IsA(UsdShade.Shader) and q.GetAttribute("inputs:diffuseColor").IsValid()), None)
            assert sh is not None, f"no block shader under {p}/{cube_name}"
            self.shaders.append((sh.GetAttribute("inputs:diffuseColor"), sh.GetAttribute("inputs:roughness")))
        self.color0 = tuple(float(c) for c in color)
        self.rough0 = float(self.shaders[0][1].Get()) if self.shaders[0][1].Get() is not None else 0.5
        self.hsv0 = colorsys.rgb_to_hsv(*(_srgb(c) for c in self.color0))
        self.info = [{"mode": "nominal"}] * self.n

    def randomize(self, env_ids, generator=None):
        cfg = self.cfg
        u = torch.rand(len(env_ids), 5, device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            col_attr, rough_attr = self.shaders[i]
            if u[j, 0] < cfg.p_nominal:
                col_attr.Set(Gf.Vec3f(*self.color0)), rough_attr.Set(self.rough0)
                self.info[i] = {"mode": "nominal"}
                continue
            h0, s0, v0 = self.hsv0
            h = (h0 + (2 * u[j, 1] - 1) * cfg.hue) % 1.0
            s = min(max(s0 + (2 * u[j, 2] - 1) * cfg.saturation, 0.0), 1.0)
            v = min(max(v0 + (2 * u[j, 3] - 1) * cfg.value, 0.0), 1.0)
            rgb = tuple(_linear(c) for c in colorsys.hsv_to_rgb(h, s, v))
            rough = _uniform(u[j, 4], cfg.roughness)
            col_attr.Set(Gf.Vec3f(*rgb)), rough_attr.Set(float(rough))
            self.info[i] = {"mode": "random", "rgb": [round(c, 3) for c in rgb], "roughness": round(float(rough), 3)}
        return [self.info[i] for i in env_ids]
