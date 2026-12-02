"""Lamps and table finish together (2026-11-17, after table_finish.py). With the clear coat the lamp reflections are
sharp, so the lamps' positions (fitted under the old single rough layer, lights_table2.py) now decide where the
highlights land. Refit both lamps' position, height, size, rotation about the vertical and power with the table's
finish. BASE = the current look without its lights and post."""
import math

BASE = "data_local/replay_test/look/base_tl.look"
LENS = True
VIEWS = ["rod", "block", "cup"]
REGIONS = {"table": 3.0, "board": 0.5, "robot": 1.0}
PARAMS = [
    ("lx", 2.263, 1.6, 2.9, "lin"), ("ly", 0.910, 0.4, 1.4, "lin"),
    ("rx", 1.718, 1.1, 2.4, "lin"), ("ry", -1.791, -2.3, -1.2, "lin"),
    ("H", 3.173, 2.6, 3.6, "lin"),
    ("yaw", 0.0, -30.0, 30.0, "lin"),
    ("plen", 1.0, 0.5, 2.0, "lin"), ("pwid", 0.197, 0.08, 0.5, "log"),
    ("power", 1.0, 0.5, 2.0, "log"), ("ratio", 0.82, 0.5, 1.3, "lin"),
    ("table_d", 0.290, 0.15, 0.5, "lin"), ("table_rough", 0.308, 0.08, 0.6, "lin"),
    ("clearcoat", 0.359, 0.0, 1.0, "lin"), ("cc_rough", 0.0155, 0.004, 0.2, "log"),
]
I0 = 166218.575 * 1.0004 * 0.1974      # intensity x area of the current left lamp (same power at power 1)


def make_look(p):
    area = p["plen"] * p["pwid"]
    lamp = lambda name, x, y, k: {"name": name, "type": "rect", "pos": [x, y, p["H"]], "rpy_deg": [0.0, 0.0, p["yaw"]],
                                  "width": p["plen"], "height": p["pwid"], "intensity": I0 * p["power"] * k / area}
    return {
        "warm": 4, "warm_look": 8,
        "lights": [lamp("panelL", p["lx"], p["ly"], 1.0), lamp("panelR", p["rx"], p["ry"], p["ratio"])],
        "shaders": [{"prim": "{env}/Table/material/Shader",
                     "inputs": {"diffuseColor": [p["table_d"]] * 3, "roughness": p["table_rough"],
                                "clearcoat": p["clearcoat"], "clearcoatRoughness": p["cc_rough"]}}],
    }
