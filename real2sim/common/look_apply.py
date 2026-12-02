"""Apply a "look" (lights, materials, render settings) to a built stage. Import only after the Isaac Sim app is launched.

A look is a plain dict (JSON). Everything in it is optional; what it does not mention stays as the scene was built.

    {"render":  {"<carb setting path>": value, ...},              # renderer settings, e.g. "/rtx/reflections/enabled"
     "dome":    {"intensity": 2500, "color": [r, g, b], "texture": "<hdr/exr/png path>"},
     "ceiling": [{"pos": [x, y, z], "intensity": I, "radius": r} | null, ...],   # the env's two sphere lights
     "lights":  [{"name": "panel0", "type": "rect" | "disk" | "sphere", "pos": [x, y, z], "rpy_deg": [r, p, y],
                  "width": w, "height": h, "radius": r, "intensity": I, "exposure": e, "color": [r, g, b],
                  "normalize": false, "visible": false}, ...],                 # extra lights (env frame)
     "shaders": [{"prim": "{env}/Table/material/Shader", "inputs": {"diffuseColor": [r, g, b], "roughness": 0.3}}, ...],
     "robot":   {"<name pattern>": {"diffuseColor": [...], "roughness": ..}},  # robot shaders whose path matches
     "attrs":   [{"prim": "<path>", "attr": "<name>", "value": v}, ...],
     "cameras": {"head_cam": {"rotvec_deg": [..], "trans_mm": [..], "focal_scale": k, "cx": px, "cy": px, "size": [W, H]}},
     "table":   {"top_z", "x": [near, far], "y": [right, left], "thickness", "board": {..}, "strip": {..}}}   # real_table.py

"{env}" in a prim path is replaced by every env's prim path. A rect / disk light shines along its local -z, so
rpy 0 0 0 = straight down (a ceiling panel). LookState remembers every value it changes and restore() puts them back,
so looks do not leak into each other when several are applied one after another (look_server.py).
"""
import json
import pathlib
import re

import carb
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

LIGHT_ROOT = "LookLights"
ROOM_ROOT = "LookRoom"
BOX_ROOT = "LookBoxes"
REPO = pathlib.Path(__file__).resolve().parents[2]


def _sdf_type(value):
    if isinstance(value, bool):
        return Sdf.ValueTypeNames.Bool
    if isinstance(value, int):
        return Sdf.ValueTypeNames.Int
    if isinstance(value, float):
        return Sdf.ValueTypeNames.Float
    if isinstance(value, str):
        return Sdf.ValueTypeNames.Asset
    if len(value) == 4:
        return Sdf.ValueTypeNames.Float4
    if len(value) == 3:
        return Sdf.ValueTypeNames.Color3f
    if len(value) == 2:
        return Sdf.ValueTypeNames.Float2
    raise ValueError(value)


def _convert(value, type_name):
    """A JSON value as the pxr value the attribute's type needs."""
    t = str(type_name)
    if isinstance(value, (list, tuple)):
        v = [float(x) for x in value]
        if "3d" in t:
            return Gf.Vec3d(*v)
        if len(v) == 3:
            return Gf.Vec3f(*v)
        if len(v) == 2:
            return Gf.Vec2f(*v)
        if len(v) == 4 and "quat" not in t:
            return Gf.Vec4f(*v)
        if len(v) == 4:
            return Gf.Quatd(v[0], Gf.Vec3d(*v[1:])) if "quatd" in t else Gf.Quatf(v[0], Gf.Vec3f(*v[1:]))
    if t == "token":
        return str(value)
    if t == "asset":
        return Sdf.AssetPath(str(value))
    if t in ("float", "double"):
        return float(value)
    if t == "int":
        return int(value)
    if t == "bool":
        return bool(value)
    return value


class LookState:
    def __init__(self, env_paths, strict=True):
        """strict: a look entry naming a prim that does not exist is an error (False: it is skipped, so one look file
        serves scenes with different objects)."""
        self.strict = strict
        self.stage = omni.usd.get_context().get_stage()
        self.env_paths = list(env_paths)
        self.settings = carb.settings.get_settings()
        self.saved_attrs = {}      # attribute path -> (attribute, value before the first change; None = did not exist)
        self.saved_settings = {}   # carb path -> value before the first change
        self.robot_shaders = None
        self.cam_base = {}         # camera prim name -> (prims, translate, orient, focal length, aperture) as spawned

    # ---------------------------------------------------------------- bookkeeping
    def _set_attr(self, prim, name, value, type_name=None):
        attr = prim.GetAttribute(name)
        key = f"{prim.GetPath()}.{name}"
        if not attr.IsValid():
            attr = prim.CreateAttribute(name, type_name or _sdf_type(value))
            self.saved_attrs.setdefault(key, (attr, None))
        else:
            self.saved_attrs.setdefault(key, (attr, attr.Get()))
        attr.Set(_convert(value, attr.GetTypeName()))

    def restore(self):
        for attr, old in self.saved_attrs.values():
            if old is None:
                attr.Clear()
            else:
                attr.Set(old)
        for path, old in self.saved_settings.items():
            self.settings.set(path, old)
        for env in self.env_paths:
            for name in (LIGHT_ROOT, ROOM_ROOT, BOX_ROOT):
                root = self.stage.GetPrimAtPath(f"{env}/{name}")
                if root.IsValid():
                    self.stage.RemovePrim(root.GetPath())

    def prims(self, pattern):
        out = []
        for env in self.env_paths if "{env}" in pattern else [None]:
            path = pattern.replace("{env}", env) if env else pattern
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                assert not self.strict, f"no prim at {path}"
                continue
            out.append(prim)
        return out

    # ---------------------------------------------------------------- pieces
    def set_render(self, settings):
        for path, value in settings.items():
            self.saved_settings.setdefault(path, self.settings.get(path))
            self.settings.set(path, value)

    def set_dome(self, dome):
        prim = self.stage.GetPrimAtPath("/World/light")
        for key, name in (("intensity", "inputs:intensity"), ("color", "inputs:color"), ("exposure", "inputs:exposure"),
                          ("texture", "inputs:texture:file")):
            if key in dome and dome[key] is not None:
                self._set_attr(prim, name, dome[key])
        if dome.get("texture"):
            self._set_attr(prim, "inputs:texture:format", "latlong", Sdf.ValueTypeNames.Token)
        if "rpy_deg" in dome:
            xf = UsdGeom.Xformable(prim)
            op = next((o for o in xf.GetOrderedXformOps() if o.GetOpName() == "xformOp:rotateXYZ"), None)
            if op is None:
                op = xf.AddRotateXYZOp()
            op.Set(Gf.Vec3f(*map(float, dome["rpy_deg"])))

    def set_ceiling(self, ceiling):
        for k, c in enumerate(ceiling):
            for prim in self.prims(f"{{env}}/ceiling_light_{k}"):
                if c is None:
                    self._set_attr(prim, "inputs:intensity", 0.0)
                    continue
                if "intensity" in c:
                    self._set_attr(prim, "inputs:intensity", float(c["intensity"]))
                if "radius" in c:
                    self._set_attr(prim, "inputs:radius", float(c["radius"]))
                if "color" in c:
                    self._set_attr(prim, "inputs:color", c["color"])
                if "pos" in c:   # the light is a child of the env prim: its translate is in the env frame
                    self._set_attr(prim, "xformOp:translate", [float(v) for v in c["pos"]])

    def add_lights(self, lights):
        for env in self.env_paths:
            UsdGeom.Xform.Define(self.stage, f"{env}/{LIGHT_ROOT}")
            for k, spec in enumerate(lights):
                path = f"{env}/{LIGHT_ROOT}/{spec.get('name', f'light{k}')}"
                kind = spec.get("type", "rect")
                if kind == "rect":
                    light = UsdLux.RectLight.Define(self.stage, path)
                    light.CreateWidthAttr(float(spec.get("width", 0.6)))
                    light.CreateHeightAttr(float(spec.get("height", 0.6)))
                elif kind == "disk":
                    light = UsdLux.DiskLight.Define(self.stage, path)
                    light.CreateRadiusAttr(float(spec.get("radius", 0.3)))
                elif kind == "sphere":
                    light = UsdLux.SphereLight.Define(self.stage, path)
                    light.CreateRadiusAttr(float(spec.get("radius", 0.3)))
                else:
                    raise ValueError(kind)
                light.CreateIntensityAttr(float(spec.get("intensity", 1000.0)))
                light.CreateExposureAttr(float(spec.get("exposure", 0.0)))
                light.CreateColorAttr(Gf.Vec3f(*map(float, spec.get("color", (1.0, 1.0, 1.0)))))
                light.CreateNormalizeAttr(bool(spec.get("normalize", False)))
                if "temperature" in spec:
                    light.CreateEnableColorTemperatureAttr(True)
                    light.CreateColorTemperatureAttr(float(spec["temperature"]))
                xf = UsdGeom.Xformable(light.GetPrim())
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, spec["pos"])))
                xf.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, spec.get("rpy_deg", (0.0, 0.0, 0.0)))))
                if len(self.env_paths) > 1:          # each env's lamps light only that env (envs stand side by side)
                    link = UsdLux.LightAPI(light.GetPrim()).GetLightLinkCollectionAPI()
                    link.CreateIncludeRootAttr(False)
                    link.CreateIncludesRel().SetTargets([Sdf.Path(env)])
                if not spec.get("visible", False):   # the lamp itself is not drawn in the cameras, only its light
                    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    def add_room(self, spec):
        """{"dir": <bake_room.py output>, "gain": 1.0, "gains": {surface: g}, "skip": [surface, ...]}: the real lab painted on a floor patch and three walls around
        the table (emitted, not lit; invisible to reflections and shadows, like assets/surroundings/backdrop.py)."""
        import sys
        sys.path.insert(0, str(REPO))
        from real2sim.assets.surroundings.materials import bind, texture_material
        root = REPO / spec["dir"]
        room = json.loads((root / "room.json").read_text())
        tag = re.sub(r"[^A-Za-z0-9]", "_", spec["dir"])
        for env in self.env_paths:
            UsdGeom.Xform.Define(self.stage, f"{env}/{ROOM_ROOT}")
            for name, g in room["surfaces"].items():
                if name in spec.get("skip", ()):      # e.g. "strip": drawn as a lit box instead (look "boxes")
                    continue
                o, es, et = (Gf.Vec3f(*map(float, g[k])) for k in ("origin", "edge_s", "edge_t"))
                mesh = UsdGeom.Mesh.Define(self.stage, f"{env}/{ROOM_ROOT}/{name}")
                mesh.CreatePointsAttr([o, o + es, o + es + et, o + et])
                mesh.CreateFaceVertexCountsAttr([4])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                mesh.CreateDoubleSidedAttr(True)
                pv = UsdGeom.PrimvarsAPI(mesh)
                pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                    [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
                pv.CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
                pv.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                mat = texture_material(self.stage, f"/World/LookRoomLooks/{tag}/{name}", (root / f"{name}.png").resolve(),
                                       emissive=True, wrap="clamp",
                                       gain=float((spec.get("gains") or {}).get(name, spec.get("gain", 1.0))))
                bind(mesh.GetPrim(), mat)

    def add_boxes(self, boxes):
        """[{"name", "center": [x, y, z], "size": [dx, dy, dz], "material": "<existing material prim, {env} allowed>" |
        "color": [r, g, b] (+ "roughness", "clearcoat", "clearcoat_roughness", "ior", "opacity"), "semantic": "table"}]: static visual boxes in the env frame, e.g. the table
        top at its real size (the env's table is a draped cloth, wider than the real one) and tape patches."""
        for env in self.env_paths:
            UsdGeom.Xform.Define(self.stage, f"{env}/{BOX_ROOT}")
            for k, b in enumerate(boxes):
                path = f"{env}/{BOX_ROOT}/{b.get('name', f'box{k}')}"
                cube = UsdGeom.Cube.Define(self.stage, path)
                cube.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(cube.GetPrim())
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, b["center"])))
                xf.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, b.get("rpy_deg", (0.0, 0.0, 0.0)))))
                xf.AddScaleOp().Set(Gf.Vec3f(*map(float, b["size"])))
                if b.get("material"):
                    mat = UsdShade.Material(self.stage.GetPrimAtPath(b["material"].replace("{env}", env)))
                else:
                    mat = UsdShade.Material.Define(self.stage, path + "/material")
                    sh = UsdShade.Shader.Define(self.stage, path + "/material/Shader")
                    sh.CreateIdAttr("UsdPreviewSurface")
                    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, b.get("color", (0.5, 0.5, 0.5)))))
                    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(b.get("roughness", 0.8)))
                    for key, inp in (("clearcoat", "clearcoat"), ("clearcoat_roughness", "clearcoatRoughness"),
                                     ("ior", "ior"), ("opacity", "opacity")):
                        if key in b:
                            sh.CreateInput(inp, Sdf.ValueTypeNames.Float).Set(float(b[key]))
                    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                if b.get("semantic"):
                    try:
                        from isaacsim.core.utils.semantics import add_labels
                        add_labels(cube.GetPrim(), labels=[b["semantic"]], instance_name="class")
                    except Exception:                    # older / newer API name
                        from isaacsim.core.utils.semantics import add_update_semantics
                        add_update_semantics(cube.GetPrim(), b["semantic"], "class")

    def add_table(self, spec):
        """The measured real table top (common/real_table.py: the same entry gives the scene its collision box) as a
        visible box with the env table's material, which the look's shaders tune. The tape on it and the board's face
        come from "boxes" and the room."""
        if not spec.get("draw", True):          # physics only (ablations against an older look's own table box)
            return
        (x0, x1), (y0, y1), t = spec["x"], spec["y"], spec["thickness"]
        self.add_boxes([{"name": "table_top", "center": [(x0 + x1) / 2, (y0 + y1) / 2, spec["top_z"] - t / 2],
                         "size": [x1 - x0, y1 - y0, t], "material": spec.get("material", "{env}/Table/material"),
                         "semantic": "table"}])

    def set_hidden(self, patterns):
        """Prims (paths, {env} allowed) made invisible to the cameras, e.g. the env's cloth table when a box replaces it."""
        for pattern in patterns:
            for prim in self.prims(pattern):
                self._set_attr(prim, "visibility", "invisible", Sdf.ValueTypeNames.Token)

    def set_shaders(self, entries):
        for e in entries:
            for prim in self.prims(e["prim"]):
                for name, value in e["inputs"].items():
                    self._set_attr(prim, f"inputs:{name}", value)

    def set_robot(self, spec):
        if self.robot_shaders is None:
            self.robot_shaders = [p for env in self.env_paths
                                  for p in Usd.PrimRange(self.stage.GetPrimAtPath(f"{env}/Robot"))
                                  if p.IsA(UsdShade.Shader)]
        for pattern, inputs in spec.items():
            rx = re.compile(pattern)
            hit = [p for p in self.robot_shaders if rx.search(str(p.GetPath()))]
            assert hit or not self.strict, f"no robot shader matches {pattern}"
            for prim in hit:
                for name, value in inputs.items():
                    if name.startswith("scale:"):          # "scale:diffuseColor": k -> multiply the current value
                        attr = prim.GetAttribute(f"inputs:{name[6:]}")
                        if attr.IsValid() and attr.Get() is not None:
                            base = self.saved_attrs.get(f"{prim.GetPath()}.inputs:{name[6:]}", (None, attr.Get()))[1]
                            self._set_attr(prim, f"inputs:{name[6:]}", [float(c) * float(value) for c in base])
                    else:
                        self._set_attr(prim, f"inputs:{name}", value)

    def set_cameras(self, spec):
        """spec {camera prim name (head_cam, left_wrist_cam, right_wrist_cam): {"rotvec_deg": [..], "trans_mm": [..],
        "focal_scale": k, "cx": px, "cy": px, "size": [W, H]}}: the mount moved from where it was spawned (a small
        rotation and shift, both in the camera's own USD axes: x right, y up, z backward), the focal length scaled,
        and the lens' optical centre put at pixel (cx, cy) of the sensor's own W x H image (the wrist images before
        their quarter turn). +horizontalApertureOffset moves the picture left, +vertical moves it down (measured)."""
        import math
        for name, c in spec.items():
            if name not in self.cam_base:
                prims = [p for env in self.env_paths
                         for p in Usd.PrimRange(self.stage.GetPrimAtPath(f"{env}/Robot"), Usd.TraverseInstanceProxies())
                         if p.IsA(UsdGeom.Camera) and p.GetName() == name]
                assert prims, f"no camera prim named {name}"
                p0 = prims[0]
                self.cam_base[name] = (prims, Gf.Vec3d(p0.GetAttribute("xformOp:translate").Get()),
                                       Gf.Quatd(p0.GetAttribute("xformOp:orient").Get()),
                                       float(p0.GetAttribute("focalLength").Get()),
                                       float(p0.GetAttribute("horizontalAperture").Get()))
            prims, t0, q0, f0, hap = self.cam_base[name]
            rv = [math.radians(float(v)) for v in c.get("rotvec_deg", (0, 0, 0))]
            angle = math.sqrt(sum(v * v for v in rv))
            dq = Gf.Quatd(1.0) if angle < 1e-12 else Gf.Quatd(
                math.cos(angle / 2), Gf.Vec3d(*[v / angle * math.sin(angle / 2) for v in rv]))
            dt = Gf.Vec3d(*[float(v) / 1000.0 for v in c.get("trans_mm", (0, 0, 0))])
            q = q0 * dq
            t = t0 + Gf.Rotation(q0).TransformDir(dt)
            for prim in prims:
                self._set_attr(prim, "xformOp:translate", [t[0], t[1], t[2]])
                self._set_attr(prim, "xformOp:orient", [q.GetReal(), *q.GetImaginary()])
                self._set_attr(prim, "focalLength", f0 * float(c.get("focal_scale", 1.0)))
                if "cx" in c:
                    w, h = c["size"]
                    mm_per_px = hap / w
                    self._set_attr(prim, "horizontalApertureOffset", ((w - 1) / 2 - float(c["cx"])) * mm_per_px)
                    self._set_attr(prim, "verticalApertureOffset", (float(c["cy"]) - (h - 1) / 2) * mm_per_px)

    def set_attrs(self, entries):
        for e in entries:
            for prim in self.prims(e["prim"]):
                self._set_attr(prim, e["attr"], e["value"])

    # ---------------------------------------------------------------- all of it
    def apply(self, look):
        self.restore()
        if look.get("render"):
            self.set_render(look["render"])
        if look.get("dome"):
            self.set_dome(look["dome"])
        if look.get("ceiling") is not None:
            self.set_ceiling(look["ceiling"])
        if look.get("lights"):
            self.add_lights(look["lights"])
        if look.get("room"):
            self.add_room(look["room"])
        if look.get("hide"):
            self.set_hidden(look["hide"])
        if look.get("table"):
            self.add_table(look["table"])
        if look.get("boxes"):
            self.add_boxes(look["boxes"])
        if look.get("shaders"):
            self.set_shaders(look["shaders"])
        if look.get("robot"):
            self.set_robot(look["robot"])
        if look.get("attrs"):
            self.set_attrs(look["attrs"])
        if look.get("cameras"):
            self.set_cameras(look["cameras"])

    def dump(self, roots=("Table", "Board", "Robot", "Rod", "PinkCube", "Cup", "Tray"), max_per_root=400):
        """Text listing of the lights and of the materials' shader inputs under env 0 (to see what can be changed)."""
        lines = []
        env = self.env_paths[0]
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith("Light"):
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if a.GetName().startswith(("inputs:", "xformOp")) and a.Get() is not None}
                lines.append(f"LIGHT {prim.GetPath()} {prim.GetTypeName()} {attrs}")
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(env), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Camera):
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if a.GetName().startswith(("xformOp", "focal", "horizontal", "vertical", "clipping"))}
                lines.append(f"CAMERA {prim.GetPath()} {attrs}")
        for root in roots:
            base = self.stage.GetPrimAtPath(f"{env}/{root}")
            if not base.IsValid():
                lines.append(f"-- no {env}/{root}")
                continue
            n = 0
            for prim in Usd.PrimRange(base, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdShade.Shader):
                    sh = UsdShade.Shader(prim)
                    ins = {i.GetBaseName(): (i.Get() if not i.HasConnectedSource() else "<connected>")
                           for i in sh.GetInputs()}
                    src = sh.GetIdAttr().Get() or prim.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get()
                    lines.append(f"SHADER {prim.GetPath()} [{src}] {ins}")
                    n += 1
                    if n >= max_per_root:
                        break
        return "\n".join(lines)
