"""The table top's finish (2026-11-17): the table is 44 % of the head camera's remaining error and ~75 % of the wrist
cameras', mostly where the ceiling lamps reflect: the real reflections are brighter and sharper-edged than the v1 look's
single rough layer (roughness 0.34). Here the table gets a clear coat (UsdPreviewSurface clearcoat / clearcoatRoughness:
a sharp reflection on top of the rough base), and the lamps' brightness and size are refitted with it. Everything
else is the current look (BASE = real2sim/assets/real_look/look.json without its lights and post)."""
import json

BASE = "data_local/replay_test/look/base_t3.look"
LENS = True
LIGHTS = json.load(open("real2sim/assets/real_look/look.json"))["lights"]
VIEWS = ["rod", "block", "cup"]                       # all 36
REGIONS = {"table": 3.0, "board": 0.5, "robot": 1.0}
PARAMS = [
    ("table_d", 0.362, 0.15, 0.6, "lin"),
    ("table_rough", 0.335, 0.05, 0.7, "lin"),
    ("table_ior", 2.0, 1.3, 3.0, "lin"),
    ("clearcoat", 0.3, 0.0, 1.0, "lin"),
    ("cc_rough", 0.08, 0.005, 0.4, "log"),
    ("lamp_k", 1.0, 0.5, 2.0, "log"),
    ("lamp_w", 0.15, 0.05, 0.5, "log"),
    ("lamp_l", 1.76, 0.8, 2.6, "lin"),
]


def make_look(p):
    lights = [{**l, "intensity": l["intensity"] * p["lamp_k"] * 0.15 * 1.76 / (p["lamp_w"] * p["lamp_l"]),
               "width": p["lamp_l"], "height": p["lamp_w"]} for l in LIGHTS]      # same power per lamp at k = 1
    return {
        "warm": 4, "warm_look": 8,
        "lights": lights,
        "shaders": [{"prim": "{env}/Table/material/Shader",
                     "inputs": {"diffuseColor": [p["table_d"]] * 3, "roughness": p["table_rough"],
                                "ior": p["table_ior"], "clearcoat": p["clearcoat"],
                                "clearcoatRoughness": p["cc_rough"]}}],
    }
