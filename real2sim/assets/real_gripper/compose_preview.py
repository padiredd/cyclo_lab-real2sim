"""Side-by-side sheet: real vs old sim (BG2, Rev 0 fingers, 28.6 in table) vs new sim (SG2, Rev 1 pads, 29 in table).
Rows: front close-up of the left gripper (real: the user's photo), left wrist, head.
Run (host, data_local/.tools_venv has pillow): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/compose_preview.py
Output: data_local/outputs/real2sim/assets/real_gripper/preview/compare.png"""
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
REF = os.path.join(HERE, "..", "..", "..", "data_local", "real_gripper_ref")
PV = os.path.join(HERE, "..", "..", "..", "data_local/outputs/real2sim", "assets", "real_gripper", "preview")
os.makedirs(PV, exist_ok=True)
COLS = (("real robot", None), ("old sim: BG2, Rev 0 fingers, 28.6 in table", "bg2"),
        ("new sim: SG2, Rev 1 pads, 29 in table", "sg2_pads_29in"))
ROWS = (("closeup", "gripper_photo.jpg", "closeup.png", 420), ("left wrist", "real_cam_left_wrist.png", "wrist_left.png", 420),
        ("head", "real_cam_left_head.png", "head.png", 230))


def fit(im, h):
    return im.resize((round(im.width * h / im.height), h))


tiles = []
for _, real, sim, h in ROWS:
    row = [fit(Image.open(os.path.join(REF, real)).convert("RGB"), h)]
    row += [fit(Image.open(os.path.join(PV, tag, sim)).convert("RGB"), h) for _, tag in COLS[1:]]
    tiles.append(row)
colw = [max(r[c].width for r in tiles) for c in range(3)]
W, H = sum(colw) + 40, sum(r[0].height for r in tiles) + 40 + 30 * len(tiles)
sheet = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(sheet)
x = 10
for c, (title, _) in enumerate(COLS):
    d.text((x, 8), title, fill=(0, 0, 0))
    x += colw[c] + 10
y = 30
for (name, *_), row in zip(ROWS, tiles):
    d.text((10, y), name, fill=(120, 0, 0))
    x = 10
    for c, im in enumerate(row):
        sheet.paste(im, (x, y + 18))
        x += colw[c] + 10
    y += row[0].height + 30
sheet.save(os.path.join(PV, "compare.png"))
print("wrote", os.path.join(PV, "compare.png"))
