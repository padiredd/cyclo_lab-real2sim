"""Item 4: light pools on the table (SpotLightConfig). Import only after the Isaac Sim app is launched.

Per env, MAX spotlights are created once under the env prim (<env>/dr2_spot_<k>, UsdLux SphereLight + ShapingAPI cone;
the beam points along the light's local -Z). Every reset each env draws how many are on and, for those, the aim point
on the table, distance, tilt, cone, softness, bulb radius, brightness and colour temperature; the rest are switched off.
Plugs into PickCubeScene.randomizers (randomize(env_ids, generator) -> per-env info dicts).
"""
import math

import numpy as np
import omni.usd
import torch
from pxr import Gf, UsdGeom, UsdLux

# Spot intensity per unit brightness per m^2 of distance: brightness 1 at distance d gives the aim point the same
# irradiance as the brighter ceiling light (60000 at ~3.4 m from the work area: 60000 / 3.4^2 ~ 5200). Checked on a render
# in dr2/README.md (table pixels inside vs outside a pool).
SPOT_UNIT = 5200.0


def _uniform(u, lo_hi):
    return lo_hi[0] + u * (lo_hi[1] - lo_hi[0])


def _quat_down_to(direction):
    """Quaternion (w, x, y, z) turning local -Z onto the unit vector direction."""
    a = np.array([0.0, 0.0, -1.0])
    d = np.asarray(direction, np.float64) / np.linalg.norm(direction)
    c = float(a @ d)
    if c < -0.999999:                         # opposite: turn 180 deg about x
        return Gf.Quatd(0.0, 1.0, 0.0, 0.0)
    axis = np.cross(a, d)
    w = 1.0 + c
    q = np.array([w, *axis]) / math.sqrt(w * w + axis @ axis)
    return Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:])))


class SpotLightRandomizer:
    def __init__(self, env_paths, table_top_z, cfg, device):
        """table_top_z: table-top height in the env frame (m); cfg: SpotLightConfig."""
        self.cfg, self.device, self.n, self.z0 = cfg, device, len(env_paths), table_top_z
        self.k = cfg.count[1]
        stage = omni.usd.get_context().get_stage()
        self.lights = []
        for p in env_paths:
            row = []
            for j in range(self.k):
                light = UsdLux.SphereLight.Define(stage, f"{p}/dr2_spot_{j}")
                UsdLux.ShapingAPI.Apply(light.GetPrim())
                light.CreateEnableColorTemperatureAttr(True)
                light.CreateIntensityAttr(0.0)
                xf = UsdGeom.Xformable(light.GetPrim())
                xf.ClearXformOpOrder()
                row.append({"light": light, "shaping": UsdLux.ShapingAPI(light.GetPrim()),
                            "t": xf.AddTranslateOp(), "r": xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
                            "img": UsdGeom.Imageable(light.GetPrim())})
            self.lights.append(row)

    def randomize(self, env_ids, generator=None):
        cfg, out = self.cfg, []
        u = torch.rand(len(env_ids), 1 + 10 * self.k, device=self.device, generator=generator).cpu().numpy()
        for j, i in enumerate(env_ids):
            count = min(cfg.count[0] + int(u[j, 0] * (cfg.count[1] - cfg.count[0] + 1)), cfg.count[1])
            spots = []
            for s, L in enumerate(self.lights[i]):
                if s >= count:
                    L["light"].CreateIntensityAttr().Set(0.0)
                    L["img"].MakeInvisible()
                    continue
                v = u[j, 1 + 10 * s: 11 + 10 * s]
                aim = np.array([_uniform(v[0], cfg.aim_x), _uniform(v[1], cfg.aim_y), self.z0])
                dist, tilt = _uniform(v[2], cfg.distance), math.radians(_uniform(v[3], cfg.tilt_deg))
                az = 2 * math.pi * v[4]
                beam = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)])
                pos = aim - dist * beam
                cone, soft, radius = _uniform(v[5], cfg.cone_deg), _uniform(v[6], cfg.softness), _uniform(v[7], cfg.radius)
                bright, kelvin = _uniform(v[8], cfg.brightness), _uniform(v[9], cfg.color_temperature)
                L["t"].Set(Gf.Vec3d(*map(float, pos)))
                L["r"].Set(_quat_down_to(beam))
                L["light"].CreateRadiusAttr().Set(float(radius))
                L["light"].CreateIntensityAttr().Set(float(bright * SPOT_UNIT * dist * dist))
                L["light"].CreateColorTemperatureAttr().Set(float(kelvin))
                L["shaping"].CreateShapingConeAngleAttr().Set(float(cone))
                L["shaping"].CreateShapingConeSoftnessAttr().Set(float(soft))
                L["img"].MakeVisible()
                spots.append({"aim": [round(float(c), 3) for c in aim[:2]], "dist": round(dist, 3),
                              "tilt_deg": round(math.degrees(tilt), 1), "cone_deg": round(cone, 1), "softness": round(soft, 2),
                              "radius": round(radius, 3), "brightness": round(bright, 2), "kelvin": round(kelvin)})
            out.append({"count": count, "spots": spots})
        return out
