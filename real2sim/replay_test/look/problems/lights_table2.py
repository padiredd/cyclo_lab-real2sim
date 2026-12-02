"""Stage 1, second pass: the same lights / table / board parameters as lights_table.py, now with the real lens and the
fitted camera mounts in place (BASE), the lens distortion applied, a settle period after each look change, more views,
and the table's reflectivity (index of refraction) as an extra parameter. Starts from the first pass's result."""
BASE = "data_local/replay_test/look/cameras_m1.look"   # renderer settings, real lens, fitted mounts
LENS = True
VIEWS = ["rod00a", "rod00c", "rod05b", "rod12a", "rod12b", "rod20b", "rod20c", "block00a", "block04b", "block04c",
         "block09a", "block09b", "block13b", "block13c", "cup00a", "cup00c", "cup05a", "cup05b", "cup10b", "cup16a",
         "cup16b", "cup16c"]
REGIONS = {"table": 3.0, "board": 1.0, "robot": 1.0}
PARAMS = [
    ("dome", 41.0, 5.0, 600.0, "log"),
    ("panel", 67900.0, 8000.0, 300000.0, "log"),
    ("panel_r", 0.57, 0.3, 2.0, "log"),
    ("H", 2.96, 2.3, 3.6, "lin"),
    ("lx", 1.93, 1.3, 2.6, "lin"), ("ly", 0.82, 0.3, 1.3, "lin"),
    ("rx", 1.41, 1.0, 2.6, "lin"), ("ry", -1.69, -2.3, -1.0, "lin"),
    ("plen", 1.0, 0.4, 1.8, "lin"), ("pwid", 0.29, 0.15, 1.0, "lin"),
    ("table_d", 0.35, 0.1, 0.8, "lin"), ("table_rough", 0.25, 0.08, 0.6, "lin"), ("table_ior", 1.5, 1.2, 2.2, "lin"),
    ("board_d", 0.52, 0.2, 0.9, "lin"),
]


def make_look(p):
    panel = lambda name, x, y, k: {"name": name, "type": "rect", "pos": [x, y, p["H"]], "width": p["plen"],
                                   "height": p["pwid"], "intensity": p["panel"] * k}
    return {
        "warm": 4, "warm_look": 8,
        "dome": {"intensity": p["dome"], "color": [1, 1, 1]},
        "ceiling": [None, None],
        "lights": [panel("panelL", p["lx"], p["ly"], 1.0), panel("panelR", p["rx"], p["ry"], p["panel_r"])],
        "shaders": [{"prim": "{env}/Table/material/Shader",
                     "inputs": {"diffuseColor": [p["table_d"]] * 3, "roughness": p["table_rough"], "ior": p["table_ior"]}},
                    {"prim": "{env}/Board/geometry/material/Shader", "inputs": {"diffuseColor": [p["board_d"]] * 3}}],
    }
