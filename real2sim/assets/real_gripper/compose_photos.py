"""Collage of the photo shoot (photo_shoot.py): every view with its title and where the camera stood (from the robot
base: x forward, y to the robot's left, z up from the floor; in inches, for taking the matching real photos).
Run (host): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/compose_photos.py
Output: real2sim/assets/real_gripper/photos/collage.png"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.realpath(__file__))
PH = os.path.join(HERE, "photos")
ORDER = ["front", "side_left", "top", "three_quarter", "behind", "head_near", "grippers_front", "gripper_left_front",
         "gripper_right_front", "gripper_left_side_table", "block_closeup", "cam_head", "cam_left_wrist", "cam_right_wrist"]
TILE_W, TILE_H, CAP, COLS = 480, 360, 44, 4


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


info = json.load(open(os.path.join(PH, "cameras.json")))
cams = info["cameras"]
f_title, f_cap, f_head = font(15), font(12), font(20)
rows = -(-len(ORDER) // COLS)
sheet = Image.new("RGB", (COLS * (TILE_W + 10) + 10, 70 + rows * (TILE_H + CAP + 10)), "white")
d = ImageDraw.Draw(sheet)
d.text((10, 10), f"Sim photo shoot at the yaml start: {info['robot'].upper()}, Rev 1 gripper pads, table top "
       f"{info['table_top_z_m'] / 0.0254:.1f} in, block at x {info['block_xy_m'][0]:.2f} y {info['block_xy_m'][1]:.2f} m",
       fill=(0, 0, 0), font=f_head)
d.text((10, 38), "Camera spots: from the robot base, x forward / y to the robot's left / z up from the floor, in inches",
       fill=(90, 90, 90), font=f_cap)
for k, name in enumerate(ORDER):
    r, c = divmod(k, COLS)
    x, y = 10 + c * (TILE_W + 10), 70 + r * (TILE_H + CAP + 10)
    im = Image.open(os.path.join(PH, f"{name}.png")).convert("RGB")
    im.thumbnail((TILE_W, TILE_H))
    sheet.paste(im, (x + (TILE_W - im.width) // 2, y + CAP))
    cam = cams[name]
    d.text((x, y), f"{k + 1}. {cam['title']}", fill=(0, 0, 0), font=f_title)
    if "eye_in" in cam:
        e = cam["eye_in"]
        d.text((x, y + 21), f"camera at x {e[0]:.0f}, y {e[1]:.0f}, z {e[2]:.0f} in; {cam['hfov_deg']:.0f} deg wide",
               fill=(90, 90, 90), font=f_cap)
sheet.save(os.path.join(PH, "collage.png"))
print("wrote", os.path.join(PH, "collage.png"), sheet.size)
