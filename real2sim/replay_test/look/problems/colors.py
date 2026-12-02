"""Stage 2: the objects' and the robot's colours, with the lights and table of stage 1 fixed (BASE). Scored on every
region in all three cameras; each camera gets its own colour matrix (RESPONSE "matrix"): the cameras do not agree on
colours (the rod is violet-blue in the head camera and cyan-blue in the wrist cameras), the scene has one set."""
BASE = "data_local/replay_test/look/stage1m.look"
LENS = True
RESPONSE = "matrix"
MIX = 0.05     # penalty on channel mixing in the camera matrices (keeps the scene colours meaningful)
VIEWS = ["rod00a", "rod00b", "rod05b", "rod12a", "rod20b", "block00a", "block00b", "block04b", "block09b", "block13a",
         "block13b", "cup00a", "cup00b", "cup05a", "cup05b", "cup10a", "cup10b", "cup16a", "cup16b"]
REGIONS = {"table": 2.0, "board": 1.0, "robot": 1.5, "rod": 1.0, "block": 1.0, "cup": 1.0, "basket": 1.0}
PARAMS = [
    ("rod_r", 0.01, 0.0, 0.15, "lin"), ("rod_g", 0.03, 0.0, 0.2, "lin"), ("rod_b", 0.25, 0.02, 0.6, "lin"),
    ("rod_rough", 0.8, 0.3, 1.0, "lin"),
    ("block_r", 0.33, 0.02, 0.6, "lin"), ("block_g", 0.40, 0.05, 0.7, "lin"), ("block_b", 0.07, 0.0, 0.2, "lin"),
    ("cup_r", 0.05, 0.0, 0.2, "lin"), ("cup_g", 0.12, 0.0, 0.4, "lin"), ("cup_b", 0.6, 0.05, 0.9, "lin"),
    ("basket_r", 0.8, 0.3, 1.3, "lin"), ("basket_g", 0.7, 0.3, 1.3, "lin"), ("basket_b", 0.6, 0.2, 1.3, "lin"),
    ("plastic", 0.5, 0.1, 1.5, "lin"),            # the arm shells' colour x this
    ("black", 0.012, 0.003, 0.06, "log"),         # the gripper's black parts (diffuse)
    ("black_rough", 0.45, 0.2, 0.9, "lin"),
]


def make_look(p):
    g = [p["basket_r"], p["basket_g"], p["basket_b"], 1.0]
    return {
        "warm": 4, "warm_look": 8,
        "shaders": [
            {"prim": "{env}/Rod/geometry/material/Shader",
             "inputs": {"diffuseColor": [p["rod_r"], p["rod_g"], p["rod_b"]], "roughness": p["rod_rough"]}},
            {"prim": "{env}/PinkCube/geometry/material/Shader",
             "inputs": {"diffuseColor": [p["block_r"], p["block_g"], p["block_b"]], "roughness": 0.9}},
            {"prim": "{env}/Cup/Looks/Plastic/Surface",
             "inputs": {"diffuseColor": [p["cup_r"], p["cup_g"], p["cup_b"]]}},
            {"prim": "{env}/Tray/Looks/Weave/Texture", "inputs": {"scale": g}},
            {"prim": "{env}/Tray/Looks/Rim/Texture", "inputs": {"scale": g}},
        ],
        "robot": {"Looks/material_plastic/Shader": {"scale:diffuse_color_constant": p["plastic"]},
                  "cad/Looks/Black/Shader": {"diffuseColor": [p["black"]] * 3, "roughness": p["black_rough"]}},
    }
