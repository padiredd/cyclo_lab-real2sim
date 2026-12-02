"""Package the --plan throw demos (collect_throw.py --plan ... --record) for the real robot and upload them, in the
replay5 layout (like make_replay_upload.py, but without a basket): the same swing in every folder, only the time the
gripper opens differs, so one replay session shows which timing throws farthest on the real arm.

Per set: ROBOTIS robotis_v2 MCAP folders 0..n-1 (export_robotis_mcap.py), first_frames.png / last_frames.png,
layout.png (top view: toy + where each demo landed in the sim), placement/<i>_head.png (head camera at the start, toy
marked), sim_videos/<i>.mp4 (head + front camera), README.md card.

    python3 real2sim/tasks/toy_throw/make_plan_replay_upload.py --src data_local/sim_demos/toy_throw_natural \
        --out data_local/hf_upload/toy_throw_natural_timing5 --repo padiredd/toy_throw_natural_timing5 \
        --title "Toy throw, natural sidearm toss" --motion "..." [--public] [--no_upload]
One episode per gripper timing is taken: the first recorded one that passed the safety gate (a grasp that slipped fails it).
Needs: data_local/scratch_claude/mcap_venv/bin/python for the export, ffmpeg, numpy + PIL + huggingface_hub here.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXPORT = os.path.join(ROOT, "real2sim", "tools", "export_robotis_mcap.py")
VENV_PY = os.path.join(ROOT, "data_local", "scratch_claude", "mcap_venv", "bin", "python")
REF = os.path.join(ROOT, "data_local", "hf_upload", "cup_drawer_within_joint_limits_replay5", "0")
URDF = os.path.join(ROOT, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
TASK = "Throw the panda toy to the right side of the table"
FPS = 15
START_FRAME = 24      # 1.6 s in: the arm has not started its reach yet
TABLE_X, TABLE_Y = (0.131, 0.93), (-0.741, 0.821)

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--title", required=True)
ap.add_argument("--task_name", default="toy-throw-far-sim")
ap.add_argument("--motion", required=True, help="markdown: the motion, in words, for the card")
ap.add_argument("--look", default="", help="markdown: one sentence on how the motion looks / why this set exists")
ap.add_argument("--source_cmd", default="")
ap.add_argument("--object", choices=("panda", "block"), default="panda",
               help="what the demos throw: the panda plush or the green foam block (collect_throw.py --object block)")
ap.add_argument("--basket", type=float, nargs=2, default=None, metavar=("X", "Y"),
               help="the basket centre the swing aims at (robot base frame); default: no basket")
ap.add_argument("--public", action="store_true")
ap.add_argument("--no_upload", action="store_true")
ap.add_argument("--skip_export", action="store_true")
a = ap.parse_args()
OBJ = "the green foam block" if a.object == "block" else "the small panda plush"
OBJ_SHORT = "block" if a.object == "block" else "toy"
if a.object == "block":
    TASK = "Throw the green block into the basket" if a.basket else "Throw the green block"
elif a.basket:
    TASK = "Throw the panda toy into the basket"

# ---------------------------------------------------------------------- one safe episode per gripper timing
found = {}
for d in sorted(os.listdir(a.src)):
    mp = os.path.join(a.src, d, "meta.json")
    if os.path.exists(mp):
        m = json.load(open(mp))
        if m["safe"] and m["open_ticks"] not in found:
            found[m["open_ticks"]] = (int(d.split("_")[1]), m)
assert found, "no episode passed the safety gate"
eps = [found[k][0] for k in sorted(found)]
BASKET_IN = 0.1225                # m: the sim basket's inside half-width at the bottom
runs = {}                         # open_ticks -> [in basket, safe runs]
for d in sorted(os.listdir(a.src)):
    mp = os.path.join(a.src, d, "meta.json")
    if os.path.exists(mp) and a.basket:
        m = json.load(open(mp))
        if m["safe"]:
            r = m["toy_rest_xyz"]
            c = runs.setdefault(m["open_ticks"], [0, 0])
            c[0] += abs(r[0] - a.basket[0]) < BASKET_IN and abs(r[1] - a.basket[1]) < BASKET_IN
            c[1] += 1
metas = [found[k][1] for k in sorted(found)]
ep_dir = lambda e: os.path.join(a.src, f"episode_{e:04d}")
print(f"gripper timings {sorted(found)} ticks -> episodes {eps}")

if not a.skip_export:
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    subprocess.run([VENV_PY, EXPORT, a.src, a.out, "--ref", REF, "--episodes", *map(str, eps), "--task", TASK,
                    "--task_name", a.task_name], check=True)

# ---------------------------------------------------------------------- numbers per demo (from the recorded commands)
lim = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")}
LO = np.array([float(lim[f"arm_l_joint{i}"].get("lower")) for i in range(1, 8)])
HI = np.array([float(lim[f"arm_l_joint{i}"].get("upper")) for i in range(1, 8)])
rows = []
for k, (e, m) in enumerate(zip(eps, metas)):
    d = np.load(os.path.join(ep_dir(e), "obs.npz"))
    act, st = d["action"][:, :7], d["state"][:, :7]
    sp = np.abs(np.diff(act, axis=0)) * FPS
    land = list(m["toy_cross_xy"])
    rest = m["toy_rest_xyz"]
    moved = math.hypot(rest[0] - m["toy_xy"][0], rest[1] - m["toy_xy"][1]) > 0.10
    if math.isnan(land[0]) and moved:      # e.g. came to rest inside the basket: its centre never crossed the line
        land = [rest[0], rest[1]]
    on = (not math.isnan(land[0])) and TABLE_X[0] <= land[0] <= TABLE_X[1] and TABLE_Y[0] <= land[1] <= TABLE_Y[1]
    inb = bool(a.basket) and abs(rest[0] - a.basket[0]) < BASKET_IN and abs(rest[1] - a.basket[1]) < BASKET_IN
    rows.append(dict(folder=k, ep=e, m=m, act=act, length=len(act) / FPS, land=land, on_table=on, in_basket=inb,
                     stuck=math.isnan(land[0]),
                     cmd_margin=float(np.minimum(act - LO, HI - act).min()),
                     state_margin=float(np.minimum(st - LO, HI - st).min()),
                     cmd_speed=float(sp.max()), cmd_speed_joint=int(np.argmax(sp.max(0))) + 1, joint_speed=sp.max(0)))
    print(f"folder {k} (episode {e}, opens {m['open_ms_after_top_speed']} ms after top speed): lands {land}, command "
          f"margin {rows[-1]['cmd_margin']:.3f} rad, speed {rows[-1]['cmd_speed']:.2f} rad/s (joint {rows[-1]['cmd_speed_joint']})")
n = min(len(r["act"]) for r in rows)
agree = max(float(np.abs(r["act"][:n] - rows[0]["act"][:n]).max()) for r in rows)
saf = [r["m"]["safety"] for r in rows]
m0 = metas[0]
tx, ty = m0["toy_xy"]


def where(r):
    """The sim landing of demo r, in words."""
    if r["stuck"]:
        return f"the {OBJ_SHORT} stayed in the hand"
    x, y = r["land"]
    if r["in_basket"]:
        return f"in the basket, at ({x:.2f}, {y:.2f})"
    return f"({x:.2f}, {y:.2f})" + ("" if r["on_table"] else ", past the table edge") + (", missed the basket" if a.basket else "")


# ---------------------------------------------------------------------- frames, layout, videos, placement
def frame(path, last=False, index=None):
    tmp = os.path.join(a.out, "_tmp_frame.png")
    pre = ["-sseof", "-0.2"] if last else []
    sel = ["-vf", f"select=eq(n\\,{index})", "-vsync", "0"] if index is not None else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", *pre, "-i", path, *sel, "-update", "1", "-frames:v", "1", tmp], check=True)
    img = Image.open(tmp).convert("RGB")
    os.remove(tmp)
    return img


def sheet(last, name):
    h = 240
    tiles = [[frame(os.path.join(ep_dir(e), f"{c}.mp4"), last, None if last else START_FRAME)
              for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist")] for e in eps]
    tiles = [[t.resize((round(t.width * h / t.height), h)) for t in row] for row in tiles]
    out = Image.new("RGB", (sum(t.width for t in tiles[0]) + 16, len(tiles) * (h + 8) - 8), (255, 255, 255))
    for r, row in enumerate(tiles):
        x = 0
        for t in row:
            out.paste(t, (x, r * (h + 8)))
            x += t.width + 8
    out.save(os.path.join(a.out, name))


sheet(False, "first_frames.png")
sheet(True, "last_frames.png")
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
except OSError:
    FONT = BOLD = ImageFont.load_default()
S, Y0 = 520, 0.9                  # px per m; top view: x (forward) up, y (left) to the left
px = lambda x, y: (int(40 + (Y0 - y) * S), int(60 + (1.0 - x) * S))
W_, H_ = px(-0.05, -0.95)
img = Image.new("RGB", (W_, H_ + 24 + 22 * len(rows)), (250, 250, 248))     # legend lines under the drawing
dr = ImageDraw.Draw(img)
dr.rectangle([px(TABLE_X[1], TABLE_Y[1]), px(TABLE_X[0], TABLE_Y[0])], fill=(226, 228, 230), outline=(120, 120, 120))
dr.line([px(0.92, 0.82), px(0.92, -0.724)], fill=(90, 90, 90), width=5)
dr.text(px(0.975, 0.80), "foam board (x 0.92)", fill=(60, 60, 60), font=FONT)
dr.text(px(0.16, 0.80), "table edge x 0.131 / top 0.743 m", fill=(60, 60, 60), font=FONT)
dr.ellipse([px(0.08, 0.08), px(-0.08, -0.08)], outline=(40, 40, 40), width=2)
dr.text(px(0.02, 0.07), "robot", fill=(40, 40, 40), font=FONT)
if a.basket:
    bx, by = a.basket
    dr.rectangle([px(bx + 0.14, by + 0.14), px(bx - 0.14, by - 0.14)], outline=(150, 100, 30), width=4)
    dr.text(px(bx - 0.16, by + 0.14), f"basket ({bx:.2f}, {by:.2f})", fill=(150, 100, 30), font=BOLD)
cx, cy = px(tx, ty)
dr.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(30, 30, 30), outline=(255, 255, 255), width=3)
dr.text((cx + 18, cy - 9), f"{OBJ_SHORT} ({tx:.2f}, {ty:.2f})" + ("" if a.object == "block" else ", face to robot"),
        fill=(20, 20, 20), font=BOLD)
COLORS = [(40, 120, 200), (200, 70, 50), (40, 150, 90), (150, 90, 180), (190, 130, 20), (90, 90, 90)]
ly = 0
for r in rows:
    c = COLORS[r["folder"] % len(COLORS)]
    if not r["stuck"]:
        x, y = r["land"]
        ex, ey = px(min(max(x, -0.02), 1.0), min(max(y, -0.93), 0.88))
        dr.ellipse([ex - 9, ey - 9, ex + 9, ey + 9], outline=c, width=4)
        dr.text((ex + 12, ey - 9), str(r["folder"]), fill=c, font=BOLD)
    dr.text((40, H_ + 12 + 22 * ly), f"folder {r['folder']}: gripper opens "
            f"{r['m']['open_ms_after_top_speed']} ms after top speed; sim: {where(r)}", fill=c, font=FONT)
    ly += 1
dr.text((40, 4), "Top view, robot base frame (x forward = up, y left = left). Units: m. Circles: where the " + OBJ_SHORT +
        " came down\nin the sim for each folder (same swing, different gripper timing)." +
        ("" if a.basket else " No basket."), fill=(40, 40, 40), font=FONT)
img.save(os.path.join(a.out, "layout.png"))

vdir = os.path.join(a.out, "sim_videos")
os.makedirs(vdir, exist_ok=True)
for r in rows:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(ep_dir(r["ep"]), "cam_left_head.mp4"),
                    "-i", os.path.join(ep_dir(r["ep"]), "cam_side.mp4"), "-filter_complex",
                    "[0:v]scale=-2:480[a];[1:v]scale=-2:480[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "21", "-movflags", "+faststart", os.path.join(vdir, f"{r['folder']}.mp4")], check=True)


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(hc, pts):
    """Env-frame points -> head image pixels (pinhole; ROS camera frame: x right, y down, z forward)."""
    K, t, R = np.array(hc["K"]), np.array(hc["pos_env"]), quat_mat(hc["quat_w_ros"])
    uv = (K @ ((np.asarray(pts, float) - t) @ R).T).T
    return uv[:, :2] / uv[:, 2:3]


pdir = os.path.join(a.out, "placement")
os.makedirs(pdir, exist_ok=True)
for r in rows:
    m, hc = r["m"], r["m"].get("head_cam")
    im = frame(os.path.join(ep_dir(r["ep"]), "cam_left_head.mp4"), index=START_FRAME)
    if hc is not None:
        up = 2
        sx, sy = up * im.width / hc["hw"][1], up * im.height / hc["hw"][0]
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
        d2 = ImageDraw.Draw(im)
        T = m["table_top_z"]
        tc = project(hc, [(tx, ty, T + 0.06)])[0] * [sx, sy]
        rad = abs(project(hc, [(tx, ty + 0.06, T + 0.06)])[0][0] * sx - tc[0])
        d2.ellipse([tc[0] - rad, tc[1] - rad, tc[0] + rad, tc[1] + rad], outline=(20, 20, 20), width=4)
        txt = f"{OBJ_SHORT} ({tx:.2f}, {ty:.2f})" + ("" if a.object == "block" else ", face to robot")
        box = d2.textbbox((tc[0] + rad + 10, tc[1] - 12), txt, font=BOLD)
        d2.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(255, 255, 255), outline=(20, 20, 20), width=2)
        d2.text((tc[0] + rad + 10, tc[1] - 12), txt, fill=(20, 20, 20), font=BOLD)
        d2.rectangle([0, im.height - 30, im.width, im.height], fill=(0, 0, 0))
        d2.text((10, im.height - 24), f"Demo {r['folder']} (gripper opens {m['open_ms_after_top_speed']} ms after top speed)   "
                "head camera at the start   robot base frame, m", fill=(255, 255, 255), font=BOLD)
    im.save(os.path.join(pdir, f"{r['folder']}_head.png"))

# ---------------------------------------------------------------------- README
url = f"https://huggingface.co/datasets/{a.repo}/resolve/main"
js = rows[0]["joint_speed"]
top2 = [int(j) + 1 for j in np.argsort(-js)[:2]]
eff = m0.get("grip_effort")
demo_md = "\n\n".join(
    f"### Demo {r['folder']}: gripper opens {r['m']['open_ms_after_top_speed']} ms after top speed\n\n"
    f"![demo {r['folder']} placement](placement/{r['folder']}_head.png)\n\n"
    f"Sim: {where(r)}. Sim video ([{r['folder']}.mp4]({url}/sim_videos/{r['folder']}.mp4)), left = head camera, right = "
    f"a camera in front of the robot:\n\n<video controls width=\"100%\" src=\"{url}/sim_videos/{r['folder']}.mp4\"></video>"
    for r in rows)
table = "\n".join(
    f"| {r['folder']} | {r['m']['open_ms_after_top_speed']} | {where(r)} | "
    f"({r['m']['toy_rest_xyz'][0]:.2f}, {r['m']['toy_rest_xyz'][1]:.2f}) |"
    + (f" {runs[r['m']['open_ticks']][0]} of {runs[r['m']['open_ticks']][1]} |" if a.basket else "")
    + f" {r['cmd_margin']:.2f} | {r['cmd_speed']:.2f} | "
    f"{r['m']['safety']['tau_peak_pct']:.0f} | {100 * r['m']['safety']['arms_apart']:.1f} | {r['length']:.1f} |" for r in rows)
readme = f"""---
tags:
  - robotis
  - cyclo_intelligence
  - robotics
  - isaac-lab
  - sim-demos
---

# {a.title} (sim, scripted): {len(rows)} gripper timings in the ROBOTIS MCAP layout

{len(rows)} Isaac Lab demos of **throwing {OBJ} with the left arm** {('**into a basket at (' + format(a.basket[0], '.2f') + ', ' + format(a.basket[1], '.2f') + ')**.') if a.basket else 'to the right side of the table (about 1 m sideways). There is no basket.'}
**Every folder has the same swing; only the time the gripper opens differs**:
{', '.join(f"folder {r['folder']} = {r['m']['open_ms_after_top_speed']} ms" for r in rows)} after the arm reaches top speed.
The arm commands of the folders agree within {1000 * agree:.0f} mrad. {a.look}

**Why the timings:** where the {OBJ_SHORT} lands depends on the moment it leaves the hand, and that moment is not known for the
real robot: the real arm's lag at this speed is not measured, and {'the block falls out as soon as the fingers open' if a.object == 'block' else 'the squeezed plush lets go only ~250 ms after the gripper starts opening (sim trace)'}.
Replaying all folders shows which timing {'lands in the basket' if a.basket else 'throws farthest'} on the real robot.

Layout: the same as the real Cyclo Intelligence recordings (`format_version: robotis_v2`, one folder per demo with
`<i>_0.mcap`, `metadata.yaml`, `episode_info.json`, `camera_info/`, `robot.urdf`, `videos/<i>_0/<cam>.mp4`), like the
earlier `*-replay5` sets. Leader command topics = the sim joint targets (16: both arms + grippers; only the left arm and
gripper move). `/joint_states` = the sim joint state. Both are resampled from 15 Hz to 100 Hz, and the videos are
frame-repeated to 30 fps. The sim has no right head camera, so `cam_right_head.mp4` is a copy of the left head video.

## Before replaying on the real robot

**This is a fast motion.** The commands reach **{max(r['cmd_speed'] for r in rows):.2f} rad/s** (joint
{rows[0]['cmd_speed_joint']}); the earlier sideways basket set peaked at 3.16 rad/s and the first replay sets at about
0.8 rad/s. Peak command speed per left-arm joint [rad/s]: {", ".join(f"j{j + 1} {v:.2f}" for j, v in enumerate(js))}.
Joints {top2[0]} and {top2[1]} do most of the swing.

- **Replay once without the toy first.** That shows the swing safely.
{('- **Keep everyone clear of the left arm and of the table in front of the robot.** In the sim the ' + OBJ_SHORT + ' comes down between y ' + format(min(r['land'][1] for r in rows if not r['stuck']), '+.2f') + ' and ' + format(max(r['land'][1] for r in rows if not r['stuck']), '+.2f') + ' m, on the table; a real throw can go farther.') if a.basket else '- **Keep everyone clear of the left arm and of the whole right side of the table.** In the sim the toy often flies past\n  the table\'s right edge and comes to rest up to about 1.7 m to the robot\'s right.'}
- **Arm timing at throwing speed is not measured.** The sim applies arm commands 110 ms late and gripper commands
  30 ms late on top of the drives' own lag (measured at teleop speed). The real landing spots will differ from the
  sim's; the order of the folders (earlier / later opening) is what to compare.
- **Grip:** the close command is **{m0['grip_close_cmd']:.2f}**.{(' The sim caps the gripper force at ' + format(eff, '.0f') + ' N m (at 6 N m, the real current limit, the rigid sim toy dropped out of the fingers too often; the real plush deforms instead).') if eff else ''}
- **{'Block' if a.object == 'block' else 'Toy'}:** {'the green (lime) foam block of the block-pick task, 5 x 5 x 4 cm, 50 g in the sim (soft foam contact); grasped top-down at its centre like the block-pick demos' if a.object == 'block' else 'the IKEA DJUNGELSKOG mini panda; the sim model has its size (108 mm) and weight (27 g) and is rigid'}.
- The slow first part of each demo moves the arm from the grasp to the wind-up pose at up to 0.8 rad/s.

## Safety checks in the sim

Every demo passed the throw's safety gate, checked on every physics step (120 Hz) from the start pose to the end:

| check | limit | worst of the {len(rows)} demos |
|---|---|---|
| left-arm joint positions vs `robot.urdf` | >= 0.05 rad inside, planned; >= 0.02 rad, measured | {min(r['cmd_margin'] for r in rows):.2f} rad on the commands, {min(r['state_margin'] for r in rows):.2f} rad on the joint states |
| joint speed | <= 3.84 rad/s commanded, <= 4.32 rad/s measured (URDF 4.8) | {max(r['cmd_speed'] for r in rows):.2f} rad/s commanded (15 Hz commands), {max(s['qd_max'] for s in saf):.2f} rad/s measured |
| command acceleration (smoothness) | <= 40 rad/s^2 | {max(s['cmd_acc_all'] for s in saf):.1f} rad/s^2 |
| joint torque (inverse dynamics incl. gravity and the toy) | <= 70 % of the actuator limit | {max(s['tau_peak_pct'] for s in saf):.0f} % (joint {saf[0]['tau_peak_joint']}) |
| the two arms (upper arm to fingers) | never more than 1 cm closer than at the start pose, and >= 25 cm | {100 * min(s['arms_apart'] for s in saf):.1f} cm (start pose {100 * min(s['arms_start'] for s in saf):.1f} cm) |
| left arm vs the robot's centre line | >= 5 cm on its own side | {100 * min(s['midline'] for s in saf):.1f} cm |
| arm above the table | >= 4 cm | {100 * min(s['table_clear'] for s in saf):.1f} cm |
| held {OBJ_SHORT} above the table | >= 5 cm | {100 * min(s['toy_clear'] for s in saf):.1f} cm |

The swing was planned offline with three more rules, which the sim gate does not check: the arm and fingertips stay
at least 25 cm from the head's joints, in front of the shoulders (no swing behind the robot), and below a height cap.

## Setup to reproduce on the real robot

![layout](layout.png)

Robot base frame: x forward, y to the robot's left. Table top 29.25 in = 0.743 m, the measured real table (near edge
x 0.131, far edge 0.93, foam board at x 0.92). The robot starts at its home pose with both grippers open (0.2577).

{'- **Block**: flat on the table at **x ' + format(tx, '.2f') + ', y ' + format(ty, '.2f') + '**, sides along x / y (the left hand grasps it from above at its centre).' if a.object == 'block' else '- **Toy**: sitting upright at **x ' + format(tx, '.2f') + ', y ' + format(ty, '.2f') + '**, face toward the robot (the left hand grasps its head from above).'}
{('- **Basket**: upright, centre at **x ' + format(a.basket[0], '.3f') + ', y ' + format(a.basket[1], '.3f') + '** (the sim basket is 0.28 m wide, 8.3 cm tall; the real one is 0.33-0.35 m).') if a.basket else ''}
- Nothing else on the table. The right arm stays at its home pose.
- Each demo below has the head camera's first frame with the {OBJ_SHORT} marked: match the real head view to it.

## The motion

Only the left arm and gripper move; lift, head and base stay put.

{a.motion}

## Each demo: placement on the head camera + sim video

{demo_md}

Start frames, 1.6 s in (rows = folders 0-{len(rows) - 1}; columns = head, left wrist, right wrist):

![first frames](first_frames.png)

Last frames:

![last frames](last_frames.png)

| folder | gripper opens after top speed [ms] | where it came down (sim) | at rest (x, y) |{' in the basket, all recorded sim runs of this timing |' if a.basket else ''} min joint margin, commands [rad] | peak joint speed, commands [rad/s] | peak torque [%] | arms apart, min [cm] | length [s] |
|---|---|---|---|---|---|---|---|---|{'---|' if a.basket else ''}
{table}

Source: `{a.source_cmd}` (realistic sim: measured table and board, the look fitted to the real camera frames, the real
head-camera lens). Swing plan: `{m0['plan']}` from `real2sim/tasks/toy_throw/throw_opt.py`; exported with
`real2sim/tools/export_robotis_mcap.py`, packaged with `real2sim/tasks/toy_throw/make_plan_replay_upload.py`. The safety
gate is `real2sim/tasks/toy_throw/throw_safety.py`.
"""
open(os.path.join(a.out, "README.md"), "w").write(readme)
print(f"wrote {a.out}/README.md")

if not a.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.out, ignore_patterns=["_tmp_*"],
                      commit_message=f"{len(rows)} scripted sim demos: {a.title} (gripper timing variants), "
                                     "robotis_v2 MCAP layout")
    print(f"uploaded https://huggingface.co/datasets/{a.repo} ({'public' if a.public else 'private'})")
