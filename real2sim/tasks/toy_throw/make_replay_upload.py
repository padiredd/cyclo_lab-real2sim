"""Package the toy-throw sim demos for the real robot and upload them, in the layout of the earlier replay5 sets:
ROBOTIS robotis_v2 MCAP folders 0-4 (export_robotis_mcap.py), first_frames.png / last_frames.png (rows = folders,
columns = head / left wrist / right wrist), layout.png (top view), sim_videos/ (head + side camera per demo, plus the
slow-motion overview), README.md dataset card.

    python3 real2sim/tasks/toy_throw/make_replay_upload.py --src data_local/sim_demos/toy_throw_diagonal_replay \
        --out data_local/hf_upload/toy_throw_diagonal_replay5 --repo padiredd/toy_throw_diagonal_replay5 [--public] [--no_upload]
    --style sideways: one basket in front of the robot, the sidearm swing with the IKEA-sized panda (2026-11-19 set).
Needs: data_local/scratch_claude/mcap_venv/bin/python for the export (mcap, pyarrow, yaml), ffmpeg on PATH, numpy + PIL +
huggingface_hub here (HF_HOME with the padiredd token).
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
OVERVIEW = os.path.join(ROOT, "reports", "videos", "toy_throw_demo_diagonal.mp4")
URDF = os.path.join(ROOT, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
TASK = "Throw the panda toy into the basket"
FPS = 15

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repo", default="padiredd/toy_throw_diagonal_replay5")
ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--public", action="store_true")
ap.add_argument("--no_upload", action="store_true")
ap.add_argument("--skip_export", action="store_true")
ap.add_argument("--title", default="Toy throw, diagonal")
ap.add_argument("--overview", default=OVERVIEW, help="slow-motion overview video (near + far) for the card")
ap.add_argument("--results", default=None, help="the recording run's results.json: fills release_ms if meta.json lacks it")
ap.add_argument("--grip_effort", type=float, default=None, help="N m cap used in the sim (if meta.json lacks it)")
ap.add_argument("--head_cam", default=None,
                help="head camera JSON from collect_throw.py --cam_probe (the live pose at the start pose); replaces the "
                     "meta.json head_cam, which runs before 2026-11-19 ~18:00 recorded at the spawn pose (wrong)")
ap.add_argument("--changes", default="", help="markdown paragraph for a 'What changed' section (empty = none)")
ap.add_argument("--style", choices=("diagonal", "sideways"), default="diagonal",
                help="diagonal: near + far basket 30 deg left (2026-11-18 sets); sideways: one basket in front of the "
                     "robot, sidearm swing left to right, IKEA-sized toy")
ap.add_argument("--source_cmd", default="", help="sideways: the recording command line for the card")
a = ap.parse_args()
SIDE = a.style == "sideways"
TASK_NAME = "toy-throw-sideways-sim" if SIDE else "toy-throw-diagonal-sim"

eps = a.episodes
ep_dir = lambda e: os.path.join(a.src, f"episode_{e:04d}")
metas = [json.load(open(os.path.join(ep_dir(e), "meta.json"))) for e in eps]
if a.results:
    res = json.load(open(a.results))["video"]
    for e, m in zip(eps, metas):
        m.setdefault("release_ms", round(1000 * res["release_t"][e], 1))
for m in metas:
    if a.grip_effort is not None:
        m.setdefault("grip_effort", a.grip_effort)
    if a.head_cam:
        m["head_cam"] = json.load(open(a.head_cam))
bad = [e for e, m in zip(eps, metas) if not (m["success"] and m["safe"])]
assert not bad, f"episodes {bad} did not land in the basket or failed the safety gate: not exported"

# ---------------------------------------------------------------------- export (MCAP layout)
if not a.skip_export:
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    subprocess.run([VENV_PY, EXPORT, a.src, a.out, "--ref", REF, "--episodes", *map(str, eps), "--task", TASK,
                    "--task_name", TASK_NAME], check=True)

# ---------------------------------------------------------------------- numbers per demo (from the recorded commands)
root = ET.parse(URDF).getroot()
lim = {j.get("name"): j.find("limit") for j in root.findall("joint")}
LO = np.array([float(lim[f"arm_l_joint{i}"].get("lower")) for i in range(1, 8)])
HI = np.array([float(lim[f"arm_l_joint{i}"].get("upper")) for i in range(1, 8)])
rows = []
for k, (e, m) in enumerate(zip(eps, metas)):
    d = np.load(os.path.join(ep_dir(e), "obs.npz"))
    act, st = d["action"][:, :7], d["state"][:, :7]          # left arm: commands / joint state
    rows.append(dict(folder=k, ep=e, m=m, length=len(act) / FPS,
                     cmd_margin=float(np.minimum(act - LO, HI - act).min()),
                     state_margin=float(np.minimum(st - LO, HI - st).min()),
                     cmd_speed=float((np.abs(np.diff(act, axis=0)) * FPS).max()),
                     state_speed=float((np.abs(np.diff(st, axis=0)) * FPS).max())))
    jmax = int(np.argmax((np.abs(np.diff(act, axis=0)) * FPS).max(axis=0)))
    rows[-1]["cmd_speed_joint"] = jmax + 1
    print(f"folder {k} (episode {e}, {m['group']}): command margin {rows[-1]['cmd_margin']:.3f} rad, command speed "
          f"{rows[-1]['cmd_speed']:.2f} rad/s, {rows[-1]['length']:.1f} s")


# ---------------------------------------------------------------------- frames, layout, videos
def frame(path, last=False, index=None):
    """One frame as PIL: the last, or frame `index`, or the first."""
    tmp = os.path.join(a.out, "_tmp_frame.png")
    pre = ["-sseof", "-0.2"] if last else []
    sel = ["-vf", f"select=eq(n\\,{index})", "-vsync", "0"] if index is not None else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", *pre, "-i", path, *sel, "-update", "1", "-frames:v", "1", tmp], check=True)
    img = Image.open(tmp).convert("RGB")
    os.remove(tmp)
    return img


START_FRAME = 24    # 1.6 s in: the arm has not started its reach yet, and the renderer's fading image of the basket at
                    # its reset spot (it is moved to the demo spot right before the first frame) is gone (frames 0-18 show it)


def sheet(last, name):
    h = 240
    tiles = [[frame(os.path.join(ep_dir(e), f"{c}.mp4"), last, None if last else START_FRAME) for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist")]
             for e in eps]
    tiles = [[t.resize((round(t.width * h / t.height), h)) for t in row] for row in tiles]
    W = sum(t.width for t in tiles[0]) + 8 * 2
    out = Image.new("RGB", (W, len(tiles) * (h + 8) - 8), (255, 255, 255))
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
S, X0, Y0 = 520, 0.0, 0.9         # px per m; top view: x (forward) up, y (left) to the left
px = lambda x, y: (int(40 + (Y0 - y) * S), int(40 + (1.0 - x) * S))
img = Image.new("RGB", px(-0.05, -0.80), (250, 250, 248))
dr = ImageDraw.Draw(img)
m0 = metas[0]
dr.rectangle([px(0.93, 0.821), px(0.131, -0.741)], fill=(226, 228, 230), outline=(120, 120, 120))       # real table
dr.line([px(0.92, 0.82), px(0.92, -0.724)], fill=(90, 90, 90), width=5)                                   # board
dr.text(px(0.975, 0.80), "foam board (x 0.92)", fill=(60, 60, 60), font=FONT)
dr.text(px(0.16, 0.80), "table edge x 0.131 / top 0.743 m", fill=(60, 60, 60), font=FONT)
dr.ellipse([px(0.08, 0.08), px(-0.08, -0.08)], outline=(40, 40, 40), width=2)                             # robot
dr.text(px(0.02, 0.07), "robot", fill=(40, 40, 40), font=FONT)
for side, y in (("L", 0.174), ("R", -0.174)):                                                            # start fingertips
    cx, cy = px(0.506, y)
    dr.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(60, 60, 60))
    dr.text((cx + 8, cy - 8), f"{side} hand at start", fill=(60, 60, 60), font=FONT)
tx, ty = m0["toy_xy"]
cx, cy = px(tx, ty)
dr.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(30, 30, 30), outline=(255, 255, 255), width=3)     # toy
dr.text((cx + 18, cy - 9), f"toy ({tx:.2f}, {ty:.2f}), face to robot", fill=(20, 20, 20), font=BOLD)
rx, ry = m0["release_point"][0], ty
az = math.radians(m0["azimuth_deg"])
dr.line([px(rx, ry), px(rx + 0.40 * math.cos(az), ry + 0.40 * math.sin(az))], fill=(150, 100, 30), width=3)
if SIDE:
    dr.ellipse([px(rx, ry)[0] - 6, px(rx, ry)[1] - 6, px(rx, ry)[0] + 6, px(rx, ry)[1] + 6], fill=(150, 100, 30))
    dr.text(px(rx - 0.13, ry + 0.30), f"release point (brown dot): ({rx:.2f}, {ry:.2f}), {100 * m0['release_point'][1]:.0f} cm up;\n"
            f"throw {abs(m0['azimuth_deg']):.0f} deg right of straight ahead", fill=(150, 100, 30), font=FONT)
else:
    dr.text(px(rx + 0.41 * math.cos(az), ry + 0.41 * math.sin(az) + 0.02), f"throw {m0['azimuth_deg']:.0f} deg left of straight",
            fill=(150, 100, 30), font=FONT)
seen = {}
for r in rows:
    seen.setdefault("basket" if SIDE else r["m"]["group"], []).append(str(r["folder"]))
LABEL_AT = {"near": (0.655, 0.235), "far": (0.80, 0.265), "basket": (0.86, 0.12)}   # label anchors (x, y)
for g, color in ((("basket", (40, 120, 200)),) if SIDE else (("near", (40, 120, 200)), ("far", (200, 70, 50)))):
    m = metas[0] if SIDE else next(r["m"] for r in rows if r["m"]["group"] == g)
    bx, by = m["basket_xy"]
    hw = 0.14
    corners = [(bx + c * hw * math.cos(az) - s_ * hw * math.sin(az), by + c * hw * math.sin(az) + s_ * hw * math.cos(az))
               for c, s_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    dr.polygon([px(*c) for c in corners], outline=color, width=3)
    dr.text(px(*LABEL_AT[g]), f"{'' if SIDE else g + ' '}basket centre ({bx:.3f}, {by:.3f})\nfolders {', '.join(seen[g])}: swing "
            f"{m['swing_speed_mps']:.2f} m/s", fill=color, font=BOLD)
dr.text((40, 4), "Top view, robot base frame (x forward = up, y left = left). Units: m.\n" + (
        f"The same layout for all {len(rows)} demos (folders {', '.join(seen['basket'])})." if SIDE else "One basket per demo: "
        f"near for folders {', '.join(seen['near'])}, far for folders {', '.join(seen['far'])}."), fill=(40, 40, 40), font=FONT)
img.save(os.path.join(a.out, "layout.png"))

vdir = os.path.join(a.out, "sim_videos")
os.makedirs(vdir, exist_ok=True)
names = []
for r in rows:
    name = f"{r['folder']}.mp4" if SIDE else f"{r['folder']}_{r['m']['group']}.mp4"
    names.append(name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(ep_dir(r["ep"]), "cam_left_head.mp4"),
                    "-i", os.path.join(ep_dir(r["ep"]), "cam_side.mp4"), "-filter_complex",
                    "[0:v]scale=-2:480[a];[1:v]scale=-2:480[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "21", "-movflags", "+faststart", os.path.join(vdir, name)], check=True)
OVERVIEW_NAME = "overview_slowmo.mp4" if SIDE else "overview_near_far_slowmo.mp4"
if os.path.exists(a.overview):
    shutil.copy(a.overview, os.path.join(vdir, OVERVIEW_NAME))

# ---------------------------------------------------------------------- placement on the head camera, per demo
def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(hc, pts):
    """Env-frame points -> head image pixels (pinhole; ROS camera frame: x right, y down, z forward)."""
    K, t, R = np.array(hc["K"]), np.array(hc["pos_env"]), quat_mat(hc["quat_w_ros"])
    pc = (np.asarray(pts, float) - t) @ R
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def label(dr, xy, text, color, font):
    x, y = xy
    box = dr.textbbox((x, y), text, font=font)
    dr.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(255, 255, 255), outline=color, width=2)
    dr.text((x, y), text, fill=color, font=font)


pdir = os.path.join(a.out, "placement")
os.makedirs(pdir, exist_ok=True)
GROUP_COLOR = {"near": (30, 110, 200), "far": (205, 60, 40)}
for r in rows:
    m = r["m"]
    hc = m.get("head_cam")
    img = frame(os.path.join(ep_dir(r["ep"]), "cam_left_head.mp4"), index=START_FRAME)
    if hc is None:
        img.save(os.path.join(pdir, f"{r['folder']}_head.png"))
        continue
    up = 2
    sx, sy = up * img.width / hc["hw"][1], up * img.height / hc["hw"][0]
    img = img.resize((img.width * up, img.height * up), Image.LANCZOS)
    dr = ImageDraw.Draw(img)
    color = GROUP_COLOR["near" if SIDE else m["group"]]
    T, H, hw = m["table_top_z"], m["basket_height"], m["basket_top"] / 2
    bx, by = m["basket_xy"]
    yaw = math.radians(m["basket_yaw_deg"])
    for z, width in ((T + H, 4),):                                          # basket rim
        c3 = [(bx + c * hw * math.cos(yaw) - s_ * hw * math.sin(yaw), by + c * hw * math.sin(yaw) + s_ * hw * math.cos(yaw), z)
              for c, s_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        uv = project(hc, c3) * [sx, sy]
        dr.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=color, width=width)
    bc = project(hc, [(bx, by, T + H)])[0] * [sx, sy]
    dr.ellipse([bc[0] - 5, bc[1] - 5, bc[0] + 5, bc[1] + 5], fill=color)
    label(dr, (bc[0] + 14, bc[1] - 50), f"{'basket' if SIDE else m['group'] + ' basket'}, centre ({bx:.3f}, {by:.3f})", color, BOLD)
    tx, ty = m["toy_xy"]
    tc = project(hc, [(tx, ty, T + 0.06)])[0] * [sx, sy]
    rad = abs(project(hc, [(tx, ty + 0.06, T + 0.06)])[0][0] * sx - tc[0])
    dr.ellipse([tc[0] - rad, tc[1] - rad, tc[0] + rad, tc[1] + rad], outline=(20, 20, 20), width=4)
    label(dr, (tc[0] + rad + 10, tc[1] - 12), f"toy ({tx:.2f}, {ty:.2f}), face to robot", (20, 20, 20), BOLD)
    bar = f"Demo {r['folder']} ({'' if SIDE else m['group'] + ' basket, '}swing {m['swing_speed_mps']:.2f} m/s)   head camera at the start   robot base frame, m"
    dr.rectangle([0, img.height - 30, img.width, img.height], fill=(0, 0, 0))
    dr.text((10, img.height - 24), bar, fill=(255, 255, 255), font=BOLD)
    img.save(os.path.join(pdir, f"{r['folder']}_head.png"))

# ---------------------------------------------------------------------- README
url = f"https://huggingface.co/datasets/{a.repo}/resolve/main"
near = next(r["m"] for r in rows if r["m"]["group"] == "near")
far = next(r["m"] for r in rows if r["m"]["group"] == "far")
saf = [r["m"]["safety"] for r in rows]
table = "\n".join(
    f"| {r['folder']} | {r['m']['group']} | {r['m']['basket_xy'][0]:.3f} | {r['m']['basket_xy'][1]:.3f} | "
    f"{100 * r['m']['basket_dist_m']:.0f} | {r['m']['swing_speed_mps']:.2f} | yes | "
    f"({r['m']['toy_rest_xyz'][0]:.3f}, {r['m']['toy_rest_xyz'][1]:.3f}) | {r['cmd_margin']:.2f} | {r['cmd_speed']:.2f} | "
    f"{r['m']['safety']['tau_peak_pct']:.0f} | {100 * r['m']['safety']['arms_apart']:.1f} | {r['length']:.1f} |" for r in rows)
videos = "\n\n".join(
    f"### Demo {r['folder']}: {r['m']['group']} basket\n\n"
    f"![demo {r['folder']} placement](placement/{r['folder']}_head.png)\n\n"
    f"Toy at **({r['m']['toy_xy'][0]:.2f}, {r['m']['toy_xy'][1]:.2f})** facing the robot; {r['m']['group']} basket centre at "
    f"**({r['m']['basket_xy'][0]:.3f}, {r['m']['basket_xy'][1]:.3f})**, turned {r['m']['basket_yaw_deg']:.0f} deg; swing "
    f"{r['m']['swing_speed_mps']:.2f} m/s; sim: in the basket. Head camera 1.6 s in (arm still at its start pose) above (outline = basket rim, dot = its centre, "
    f"circle = toy). Sim video ([{n}]({url}/sim_videos/{n})):\n\n"
    f"<video controls width=\"100%\" src=\"{url}/sim_videos/{n}\"></video>" for r, n in zip(rows, names))


def sideways_readme():
    """Dataset card for the one-basket sideways set (--style sideways)."""
    m = metas[0]
    acts = [np.load(os.path.join(ep_dir(r["ep"]), "obs.npz"))["action"] for r in rows]
    n = min(len(x) for x in acts)
    agree = max(float(np.abs(x[:n] - acts[0][:n]).max()) for x in acts)
    jspeed = (np.abs(np.diff(acts[0][:, :7], axis=0)) * FPS).max(axis=0)
    jtxt = ", ".join(f"j{j + 1} {v:.2f}" for j, v in enumerate(jspeed))
    jtop = [int(j) + 1 for j in np.argsort(-jspeed)[:2]]
    vids = "\n\n".join(
        f"### Demo {r['folder']}\n\n![demo {r['folder']} placement](placement/{r['folder']}_head.png)\n\n"
        f"Sim: in the basket, toy at rest at ({r['m']['toy_rest_xyz'][0]:.3f}, {r['m']['toy_rest_xyz'][1]:.3f}); toy left the "
        f"hand {r['m']['release_ms']:.0f} ms after the open command. Sim video ([{nm}]({url}/sim_videos/{nm})):\n\n"
        f"<video controls width=\"100%\" src=\"{url}/sim_videos/{nm}\"></video>" for r, nm in zip(rows, names))
    tx_, ty_ = m["toy_xy"]
    bx, by = m["basket_xy"]
    rel = m.get("release_ms")
    rms = [r["m"].get("release_ms", float("nan")) for r in rows]
    eff = m.get("grip_effort")
    return f"""---
tags:
  - robotis
  - cyclo_intelligence
  - robotics
  - isaac-lab
  - sim-demos
---

# {a.title} (sim, scripted): {len(rows)} sim demos in the ROBOTIS MCAP layout

{len(rows)} Isaac Lab demos of **throwing the small panda plush sideways with the left arm** into a basket in front of the
robot. The whole left arm sweeps from left to right about the shoulder and lets go while the hand is still on the
robot's left side. The toy flies about {100 * m['basket_dist_m']:.0f} cm to the right and drops into the basket at
**({bx:.3f}, {by:.3f})**, between the two hands. The swing peaks at **{m['swing_speed_mps']:.2f} m/s** at the fingertips.

All {len(rows)} demos use the same layout and nearly the same commands: they agree within {1000 * agree:.0f} mrad
({math.degrees(agree):.1f} deg), from small differences in the grasp. The repeats are for checking how repeatable the throw
is on the real robot.

Layout: the same as the real Cyclo Intelligence recordings (`format_version: robotis_v2`, one folder per demo with
`<i>_0.mcap`, `metadata.yaml`, `episode_info.json`, `camera_info/`, `robot.urdf`, `videos/<i>_0/<cam>.mp4`), like the
earlier `*-replay5` sets. Leader command topics = the sim joint targets (16: both arms + grippers; only the left arm and
gripper move). `/joint_states` = the sim joint state. Both are resampled from 15 Hz to 100 Hz, and the videos are
frame-repeated to 30 fps. The sim has no right head camera, so `cam_right_head.mp4` is a copy of the left head video.

{('## What changed' + chr(10) + chr(10) + a.changes + chr(10) + chr(10)) if a.changes else ''}## Before replaying on the real robot

**This is the fastest set so far.** The commands reach **{max(r['cmd_speed'] for r in rows):.2f} rad/s** (joint
{rows[0]['cmd_speed_joint']}). The diagonal hard-grip set peaked at 1.41 rad/s, and the earlier replay sets at about
0.8 rad/s. Peak command speed per left-arm joint [rad/s]: {jtxt}. Joints {jtop[0]} and {jtop[1]} do most of the swing.
The arm sweeps across the front of the robot toward the middle of the table and stops at least
{100 * min(s['midline'] for s in saf):.0f} cm short of the robot's centre line. Keep everyone clear of that sweep and of
the throw path.

- **Replay once without the toy first.** That shows the sweep safely.
- **Arm timing at throwing speed is not measured.** The sim reproduces the real command path as measured at teleop
  speed: 15 Hz commands interpolated in between, arm commands applied 110 ms late and gripper commands 30 ms late on top
  of the drives' own lag. The real throw may land short of or past the basket, and the release timing may need
  adjusting.
- **Grip:** the close command is **{m['grip_close_cmd']:.2f}**, the hard grip of the earlier set.{(' The sim caps the gripper force at ' + format(eff, '.0f') + ' N m. At 6 N m, the real current limit, the rigid sim toy dropped out of the fingers before the release in half of the test throws. The real plush deforms instead, so the real robot grips with up to its current limit.') if eff else ''}
- **Release:** the gripper command opens (to 0.2577) at the arm's peak speed. In the sim the toy leaves
  {min(rms):.0f}-{max(rms):.0f} ms after the open command, at the real gripper's closing speed (1.35 rad/s); the real
  opening speed is not measured.
- **Toy:** the IKEA DJUNGELSKOG mini panda. The sim model has the product page's size (108 mm tall) and weight (27 g,
  from the 1 oz package weight). It is rigid, with a soft contact; its softness is not measured. The sim basket is
  0.28 m wide; the real one is 0.33-0.35 m.
- **Sim reliability at this basket:** in a 12-throw check with the toy's start moved up to 1 cm, 9 throws landed in the
  basket and 1 landed on its rim. In the other 2 the toy slipped out during the grasp; the safety gate caught them, and
  they were not thrown.

## Safety checks in the sim

Every demo passed the throw's safety gate, checked on every physics step (120 Hz) from the start pose to the end:

| check | limit | worst of the {len(rows)} demos |
|---|---|---|
| left-arm joint positions vs `robot.urdf` | >= 0.05 rad inside, planned; >= 0.02 rad, measured | {min(r['cmd_margin'] for r in rows):.2f} rad on the commands, {min(r['state_margin'] for r in rows):.2f} rad on the joint states |
| joint speed | <= 3.84 rad/s commanded, <= 4.32 rad/s measured (URDF 4.8) | {max(r['cmd_speed'] for r in rows):.2f} rad/s commanded (15 Hz commands), {max(s['qd_max'] for s in saf):.2f} rad/s measured |
| command acceleration (smoothness) | <= 40 rad/s^2 | {max(s['cmd_acc_all'] for s in saf):.1f} rad/s^2 |
| joint torque (inverse dynamics incl. gravity and the toy) | <= 70 % of the actuator limit | {max(s['tau_peak_pct'] for s in saf):.0f} % (joint {saf[0]['tau_peak_joint']}) |
| the two arms (upper arm to fingers) | never more than 1 cm closer than at the start pose, and >= 25 cm | {100 * min(s['arms_apart'] for s in saf):.1f} cm, equal to the start pose ({100 * min(s['arms_start'] for s in saf):.1f} cm): **the arms never get closer** |
| left arm vs the robot's centre line | >= 5 cm on its own side | {100 * min(s['midline'] for s in saf):.1f} cm |
| arm above the table | >= 4 cm | {100 * min(s['table_clear'] for s in saf):.1f} cm |
| held toy above the table, from the wind-up on | >= 5 cm | {100 * min(s['toy_clear'] for s in saf):.1f} cm |

## Setup to reproduce on the real robot

![layout](layout.png)

Robot base frame: x forward, y to the robot's left. Table top 29.25 in = 0.743 m, the measured real table (near edge
x 0.131, far edge 0.93, foam board at x 0.92). The robot starts at its home pose with both grippers open (0.2577).

- **Toy**: sitting upright at **x {tx_:.2f}, y {ty_:.2f}**, face toward the robot (the left hand grasps its head from above).
- **Basket**: upright, centre at **x {bx:.3f}, y {by:.3f}**, turned {abs(m['basket_yaw_deg']):.0f} deg clockwise (seen from
  above) to face the throw (optional: the basket is nearly square).
- Nothing else on the table in the throw path. The right arm stays at its home pose.
- Each demo below has the head camera's first frame with the toy and the basket marked: match the real head view to it.

## The motion

Only the left arm and gripper move; lift, head and base stay put.

1. The left hand grasps the toy's head top-down (gripper command {m['grip_close_cmd']:.2f}) and lifts it.
2. It moves to the release point (x {m['release_point'][0]:.2f}, y {ty_:.2f}, {100 * m['release_point'][1]:.0f} cm above
   the table). On the way it turns the hand {abs(m['azimuth_deg']):.0f} deg to the right about the vertical and points
   the fingers straight down.
3. It winds up, back along the throw line toward the robot's left (1 s), pauses 0.27 s, then swings left to right: the
   fingertips speed up over 0.47 s to {m['swing_speed_mps']:.2f} m/s, aimed {m['throw_angle_deg']:.0f} deg above the
   table, and slow down over the next 0.27 s.
4. The gripper command opens at the peak. The toy leaves while the arm slows and flies into the basket. The arm then
   holds its follow-through pose.

## Each demo: placement on the head camera + sim video

Videos: left = the robot's head camera, right = a camera above the far edge of the table, looking back at the robot.
The throw takes about half a second; the overview repeats it 4x slower.

**Overview, then 4x slow motion** ([{OVERVIEW_NAME}]({url}/sim_videos/{OVERVIEW_NAME}))

<video controls width="100%" src="{url}/sim_videos/{OVERVIEW_NAME}"></video>

{vids}

Start frames, 1.6 s in (rows = folders 0-{len(rows) - 1}; columns = head, left wrist, right wrist):

![first frames](first_frames.png)

Last frames (toy in the basket):

![last frames](last_frames.png)

| folder | basket x [m] | basket y [m] | swing speed [m/s] | in basket (sim) | toy at rest (x, y) | min joint margin, commands [rad] | peak joint speed, commands [rad/s] | peak torque [%] | arms apart, min [cm] | length [s] |
|---|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {r['folder']} | {r['m']['basket_xy'][0]:.3f} | {r['m']['basket_xy'][1]:.3f} | {r['m']['swing_speed_mps']:.2f} | yes | "
        f"({r['m']['toy_rest_xyz'][0]:.3f}, {r['m']['toy_rest_xyz'][1]:.3f}) | {r['cmd_margin']:.2f} | {r['cmd_speed']:.2f} | "
        f"{r['m']['safety']['tau_peak_pct']:.0f} | {100 * r['m']['safety']['arms_apart']:.1f} | {r['length']:.1f} |" for r in rows) + f"""

Source: `{a.source_cmd or 'real2sim/tasks/toy_throw/collect_throw.py --style sideways ...'}`
(realistic sim: measured table and board, the look fitted to the real camera frames, the real head-camera lens), exported
with `real2sim/tools/export_robotis_mcap.py`, packaged with `real2sim/tasks/toy_throw/make_replay_upload.py --style
sideways`. The safety gate is `real2sim/tasks/toy_throw/throw_safety.py`.
"""


readme = sideways_readme() if SIDE else f"""---
tags:
  - robotis
  - cyclo_intelligence
  - robotics
  - isaac-lab
  - sim-demos
---

# {a.title} (sim, scripted): {len(rows)} sim demos in the ROBOTIS MCAP layout

{len(rows)} Isaac Lab demos of **throwing a small panda plush into a basket with the left arm**. The basket stands 30 deg
to the left of straight ahead, at two distances. The farther basket gets a faster swing: **{near['swing_speed_mps']:.2f} m/s**
for the near one and **{far['swing_speed_mps']:.2f} m/s** for the far one. Folders {', '.join(seen['near'])} throw at the
near basket, folders {', '.join(seen['far'])} at the far one. Demos at the same basket share the layout and their
commands agree within 2 mrad (0.1 deg); the repeats are for checking how repeatable the throw is on the real robot.

Layout: the same as the real Cyclo Intelligence recordings (`format_version: robotis_v2`, one folder per demo with
`<i>_0.mcap`, `metadata.yaml`, `episode_info.json`, `camera_info/`, `robot.urdf`, `videos/<i>_0/<cam>.mp4`), like the
earlier `*-replay5` sets. Leader command topics = the sim joint targets (16: both arms + grippers; only the left arm and
gripper move). `/joint_states` = the sim joint state. Both are resampled from 15 Hz to 100 Hz, and the videos are
frame-repeated to 30 fps. The sim has no right head camera, so `cam_right_head.mp4` is a copy of the left head video.

{('## What changed' + chr(10) + chr(10) + a.changes + chr(10) + chr(10)) if a.changes else ''}## Before replaying on the real robot

**This is a fast motion**, unlike the earlier sets: the commands reach **{max(r['cmd_speed'] for r in rows):.2f} rad/s**
on the elbow (joint 4) during the far throw, {min(r['cmd_speed'] for r in rows):.2f} rad/s during the near one. The earlier replay sets moved at up to
about 0.8 rad/s. Keep everyone clear of the left arm's swing and of the throw path.

- **Arm timing at throwing speed is not measured.** The sim reproduces the real command path as measured at teleop
  speed: 15 Hz commands interpolated in between, arm commands applied 110 ms late and gripper commands 30 ms late on top
  of the drives' own lag. With a smoother model of the servos' 500/250 ms time-based profile, the same commands land
  13-23 cm short. The real throw may land short of the basket, and the release timing may need adjusting.
- **Try the near-basket demos first** (folders {', '.join(seen['near'])}, slower swing). A first replay **without the toy**
  shows the swing safely.
- Grip: the close command is **{near['grip_close_cmd']:.2f}**{(', simulated with the gripper force capped at ' + format(near['grip_effort'], '.0f') + ' N m (the real current limit)') if near.get('grip_effort') else ''}.
  The gripper command opens {('at the arm' + chr(39) + 's peak speed' if near['open_ticks'] == 0 else str(near['open_ticks']) + ' tick(s) of 67 ms after the arm' + chr(39) + 's peak speed')}; in the sim the toy leaves
  {min(r['m'].get('release_ms', float('nan')) for r in rows):.0f}-{max(r['m'].get('release_ms', float('nan')) for r in rows):.0f} ms after the open command, at the real gripper's closing speed
  (1.35 rad/s); the real opening speed is not measured.
- The toy is an estimate: a rigid sim model of the small panda plush (123 mm tall, 0.08 kg, sizes read from photos,
  +-20 %). The sim basket is 0.28 m wide; the real one is 0.33-0.35 m.

## Safety checks in the sim

Every demo passed the throw's safety gate, checked on every physics step (120 Hz) from the start pose to the end:

| check | limit | worst of the {len(rows)} demos |
|---|---|---|
| left-arm joint positions vs `robot.urdf` | >= 0.05 rad inside, planned; >= 0.02 rad, measured | {min(r['cmd_margin'] for r in rows):.2f} rad on the commands, {min(r['state_margin'] for r in rows):.2f} rad on the joint states |
| joint speed | <= 3.84 rad/s commanded, <= 4.32 rad/s measured (URDF 4.8) | {max(r['cmd_speed'] for r in rows):.2f} rad/s commanded (15 Hz commands), {max(s['qd_max'] for s in saf):.2f} rad/s measured |
| joint torque (inverse dynamics incl. gravity and the toy) | <= 70 % of the actuator limit | {max(s['tau_peak_pct'] for s in saf):.0f} % (shoulder joint 1: the arm's own weight) |
| the two arms (upper arm to fingers) | never more than 1 cm closer than at the start pose, and >= 25 cm | {100 * min(s['arms_apart'] for s in saf):.1f} cm, equal to the start pose ({100 * min(s['arms_start'] for s in saf):.1f} cm): **the arms never get closer** |
| left arm vs the robot's centre line | >= 5 cm on its own side | {100 * min(s['midline'] for s in saf):.1f} cm |
| arm above the table | >= 4 cm | {100 * min(s['table_clear'] for s in saf):.1f} cm |
| held toy above the table, from the wind-up on | >= 5 cm | {100 * min(s['toy_clear'] for s in saf):.1f} cm |

## Setup to reproduce on the real robot

![layout](layout.png)

Robot base frame: x forward, y to the robot's left. Table top 29.25 in = 0.743 m, the measured real table (near edge
x 0.131, far edge 0.93, foam board at x 0.92). The robot starts at its home pose with both grippers open (0.2577).

- **Toy**: sitting upright at **x {tx:.2f}, y {ty:.2f}**, face toward the robot (the left hand grasps its head from above).
- **Near basket** (folders {', '.join(seen['near'])}): upright, centre at **x {near['basket_xy'][0]:.3f}, y {near['basket_xy'][1]:.3f}**.
- **Far basket** (folders {', '.join(seen['far'])}): upright, centre at **x {far['basket_xy'][0]:.3f}, y {far['basket_xy'][1]:.3f}**.
- Both baskets are turned 30 deg to face the throw (optional: the basket is nearly square).
- Nothing else on the table in the throw path. The right arm stays at its home pose.
- Each demo below has the head camera's first frame with the toy and the basket marked: match the real head view to it.

## The motion

Only the left arm and gripper move; lift, head and base stay put.

1. The left hand grasps the toy's head top-down (gripper command {near['grip_close_cmd']:.2f}) and lifts it 12 cm.
2. It moves to the release point (x {near['release_point'][0]:.2f}, y {ty:.2f}, {100 * near['release_point'][1]:.0f} cm above the table). On the way it turns 30 deg about the
   vertical to face the throw and tilts the fingers 45 deg down.
3. It winds up (1 s, back and down along the throw line), pauses 0.27 s, then swings: the fingertips speed up over
   0.27 s to the swing speed, aimed 35 deg above the table along the diagonal, and slow down over the next 0.27 s. The
   shoulder and elbow do most of the work (the wrist is weighted 4x in the swing solve).
4. The gripper command opens (to 0.2577) {('at the peak' if near['open_ticks'] == 0 else str(near['open_ticks']) + ' tick(s) after the peak')}. The toy leaves while the arm slows and flies into
   the basket. The arm then holds its follow-through pose.

## Each demo: placement on the head camera + sim video

Compare the real head camera's view with the image of each demo to place the toy and the basket. Videos: left = the
robot's head camera, right = a side camera looking across the throw. The throw takes about half a second; the overview
below repeats a near and a far throw 4x slower.

**Overview, near and far, then 4x slow motion** ([overview_near_far_slowmo.mp4]({url}/sim_videos/overview_near_far_slowmo.mp4))

<video controls width="100%" src="{url}/sim_videos/overview_near_far_slowmo.mp4"></video>

{videos}

Start frames, 1.6 s in (rows = folders 0-{len(rows) - 1}; columns = head, left wrist, right wrist):

![first frames](first_frames.png)

Last frames (toy in the basket):

![last frames](last_frames.png)

| folder | basket | basket x [m] | basket y [m] | along the throw [cm] | swing speed [m/s] | in basket (sim) | toy at rest (x, y) | min joint margin, commands [rad] | peak joint speed, commands [rad/s] | peak torque [%] | arms apart, min [cm] | length [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{table}

Source: `real2sim/tasks/toy_throw/collect_throw.py --real_sim --n 5 --toy_xy {tx:.2f} {ty:.2f} --hand_pitch -45 --angle 35
--azimuth 30 --release 0.50 0.33 --open_ticks 1 --fixed <speeds and baskets from the calibrated run> --jitter 0 --record ...`
(realistic sim: measured table and board, the look fitted to the real camera frames, the real head-camera lens), exported
with `real2sim/tools/export_robotis_mcap.py`, packaged with `real2sim/tasks/toy_throw/make_replay_upload.py`. The safety
gate is `real2sim/tasks/toy_throw/throw_safety.py`.
"""
open(os.path.join(a.out, "README.md"), "w").write(readme)
print(f"wrote {a.out}/README.md")

if not a.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.out, ignore_patterns=["_tmp_*"],
                      commit_message=(f"{len(rows)} scripted sim demos of a sideways toy throw (one basket), " if SIDE else
                                      f"{len(rows)} scripted sim demos of a diagonal toy throw (near / far basket), ")
                                     + "robotis_v2 MCAP layout")
    print(f"uploaded https://huggingface.co/datasets/{a.repo} ({'public' if a.public else 'private'})")
