"""Stage 1: the two ceiling panels (found by ceiling_map.py), the ambient light, the table top and the board.
Scored on the neutral surfaces (table, board, robot) in all three cameras."""
VIEWS = ["rod00a", "rod05b", "rod12a", "rod12b", "rod20b", "block00a", "block04b", "block09a", "block09b", "block13b",
         "cup00a", "cup05a", "cup05b", "cup10b", "cup16a", "cup16b"]
REGIONS = {"table": 3.0, "board": 1.0, "robot": 1.0}
PARAMS = [
    ("dome", 300.0, 30.0, 3000.0, "log"),          # ambient light from all around
    ("panel", 8000.0, 800.0, 80000.0, "log"),      # the panels' brightness
    ("panel_r", 1.0, 0.5, 2.0, "log"),             # right panel relative to the left one
    ("H", 2.8, 2.2, 3.5, "lin"),                   # panel height (m)
    ("lx", 1.85, 1.3, 2.5, "lin"), ("ly", 0.75, 0.3, 1.3, "lin"),
    ("rx", 1.95, 1.3, 2.5, "lin"), ("ry", -1.6, -2.2, -1.0, "lin"),
    ("plen", 1.2, 0.5, 1.8, "lin"), ("pwid", 0.6, 0.25, 1.2, "lin"),
    ("table_d", 0.45, 0.1, 0.85, "lin"), ("table_rough", 0.3, 0.08, 0.7, "lin"),
    ("board_d", 0.5, 0.15, 0.9, "lin"),
]


def make_look(p):
    panel = lambda name, x, y, k: {"name": name, "type": "rect", "pos": [x, y, p["H"]], "width": p["plen"],
                                   "height": p["pwid"], "intensity": p["panel"] * k}
    return {
        "warm": 6,
        "render": {"/rtx/post/tonemap/op": 1, "/rtx/reflections/enabled": True, "/rtx/indirectDiffuse/enabled": True,
                   "/rtx/ambientOcclusion/enabled": True},
        "dome": {"intensity": p["dome"], "color": [1, 1, 1]},
        "ceiling": [None, None],
        "lights": [panel("panelL", p["lx"], p["ly"], 1.0), panel("panelR", p["rx"], p["ry"], p["panel_r"])],
        "shaders": [{"prim": "{env}/Table/material/Shader",
                     "inputs": {"diffuseColor": [p["table_d"]] * 3, "roughness": p["table_rough"]}},
                    {"prim": "{env}/Board/geometry/material/Shader", "inputs": {"diffuseColor": [p["board_d"]] * 3}}],
    }
