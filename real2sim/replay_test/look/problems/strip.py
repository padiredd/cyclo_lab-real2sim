"""The tape strip lying on the table in front of the far board, as a lit surface (2026-11-17). Painted from the head
picture (an emitted texture) it shows the head's view everywhere: a wide bright band, while the wrist cameras see a
faint band with thin bright edges (the crinkled clear tape reflects the lamps only at the head's grazing angle). Here
it is a thin box with a grey base and a clear coat, lit by the fitted lamps, so each camera sees its own reflection.
BASE = the current look with the room's painted strip switched off."""
import json

BASE = "data_local/replay_test/look/base_strip.look"
LENS = True
_base = json.load(open(BASE))
_t = _base["table"]
BOXES = _base["boxes"]
VIEWS = ["rod", "block", "cup"]
REGIONS = {"board": 3.0, "table": 1.0}
PARAMS = [
    ("strip_d", 0.45, 0.15, 0.85, "lin"),
    ("strip_rough", 0.30, 0.03, 0.70, "lin"),
    ("strip_cc", 0.5, 0.0, 1.0, "lin"),
    ("strip_ccr", 0.05, 0.005, 0.4, "log"),
]


def strip_box(p):
    (x0, x1), (y0, y1) = _t["strip"]["x"], _t["board"]["y"]
    return {"name": "tape_strip", "center": [(x0 + x1) / 2, (y0 + y1) / 2, _t["top_z"] + 0.001],
            "size": [x1 - x0, y1 - y0, 0.002], "color": [p["strip_d"]] * 3, "roughness": p["strip_rough"],
            "clearcoat": p["strip_cc"], "clearcoat_roughness": p["strip_ccr"], "semantic": "board"}


def make_look(p):
    return {"warm": 4, "warm_look": 8, "boxes": BOXES + [strip_box(p)]}
