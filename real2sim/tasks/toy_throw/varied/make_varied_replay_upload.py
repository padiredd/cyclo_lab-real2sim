"""Package varied toy-throw demos (one panda spot + basket spot + swing per folder) for the real-robot replay.

Each folder is a different setup: the panda somewhere on the left, the basket somewhere on the right, the swing planned
for that basket (throw_opt.py, right arm parked), recorded with collect_throw.py --record --right_park side_near
--park_move. Unlike make_plan_replay_upload.py (one swing, several gripper timings), the folders differ in setup.

    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/tasks/toy_throw/varied/make_varied_replay_upload.py \
        --pick data_local/sim_demos/toy_throw_varied_V0:3 data_local/sim_demos/toy_throw_varied_V1:1 ... \
        --out data_local/hf_upload/toy_throw_varied_replay5 --repo padiredd/toy_throw_varied_replay5 --public

Writes <out>/<i>/ (robotis_v2 MCAP layout via real2sim/tools/export_robotis_mcap.py), layout.png (top view: every
folder's panda and basket), placement/<i>_head.png (head camera at the start with the panda and the basket marked),
sim_videos/<i>.mp4, first/last frame sheets and README.md; then uploads (HF_HOME on scratch3).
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
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
EXPORT = os.path.join(ROOT, "real2sim", "tools", "export_robotis_mcap.py")
VENV_PY = os.path.join(ROOT, "data_local", "scratch_claude", "mcap_venv", "bin", "python")
REF = os.path.join(ROOT, "data_local", "hf_upload", "cup_drawer_within_joint_limits_replay5", "0")
URDF = os.path.join(ROOT, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
TASK = "Throw the panda toy into the basket"
FPS = 15
TABLE_X, TABLE_Y = (0.131, 0.93), (-0.741, 0.821)
BASKET_IN = 0.1225
HOME_R = [-1.5994, -0.4105, 2.3, -1.0982, -2.0193, 0.7225, -0.1107]

ap = argparse.ArgumentParser()
ap.add_argument("--pick", nargs="+", required=True, help="record_dir:episode, one per folder, in folder order")
ap.add_argument("--out", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--title", default="Panda throw, varied panda and basket positions")
ap.add_argument("--task_name", default="toy-throw-varied-sim")
ap.add_argument("--public", action="store_true")
ap.add_argument("--no_upload", action="store_true")
ap.add_argument("--skip_export", action="store_true")
a = ap.parse_args()

# ---------------------------------------------------------------------- gather the chosen episodes into one source
src = os.path.join(ROOT, "data_local", "sim_demos", os.path.basename(os.path.normpath(a.out)) + "_src")
if not a.skip_export:
    if os.path.isdir(src):
        shutil.rmtree(src)
    os.makedirs(src)
    for k, pk in enumerate(a.pick):
        d, e = pk.rsplit(":", 1)
        shutil.copytree(os.path.join(ROOT, d, f"episode_{int(e):04d}") if not os.path.isabs(d) else
                        os.path.join(d, f"episode_{int(e):04d}"), os.path.join(src, f"episode_{k:04d}"))
ep_dir = lambda k: os.path.join(src, f"episode_{k:04d}")
metas = [json.load(open(os.path.join(ep_dir(k), "meta.json"))) for k in range(len(a.pick))]
for k, m in enumerate(metas):
    assert m["safe"], f"folder {k}: not safe"
    assert m.get("basket_xy"), f"folder {k}: no basket in the metadata"
if not a.skip_export:
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    subprocess.run([VENV_PY, EXPORT, src, a.out, "--ref", REF, "--episodes", *map(str, range(len(a.pick))), "--task", TASK,
                    "--task_name", a.task_name], check=True)

# ---------------------------------------------------------------------- numbers per folder
lim = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")}
LO = np.array([float(lim[f"arm_l_joint{i}"].get("lower")) for i in range(1, 8)] +
              [float(lim[f"arm_r_joint{i}"].get("lower")) for i in range(1, 8)])
HI = np.array([float(lim[f"arm_l_joint{i}"].get("upper")) for i in range(1, 8)] +
              [float(lim[f"arm_r_joint{i}"].get("upper")) for i in range(1, 8)])
rows = []
for k, m in enumerate(metas):
    d = np.load(os.path.join(ep_dir(k), "obs.npz"))
    act, st = d["action"], d["state"]
    arms_a = np.concatenate([act[:, :7], act[:, 8:15]], 1)       # leader layout: left 0-6, grip 7, right 8-14, grip 15
    arms_s = np.concatenate([st[:, :7], st[:, 8:15]], 1)
    sp = np.abs(np.diff(arms_a, axis=0)) * FPS
    rest = m["toy_rest_xyz"]
    land = list(m["toy_cross_xy"])
    if math.isnan(land[0]):
        land = rest[:2]
    rows.append(dict(folder=k, m=m, act=act, length=len(act) / FPS, land=land, rest=rest, inb=m.get("in_basket", False),
                     cmd_margin=float(np.minimum(arms_a - LO, HI - arms_a).min()),
                     state_margin=float(np.minimum(arms_s - LO, HI - arms_s).min()),
                     cmd_speed_l=float(sp[:, :7].max()), cmd_speed_r=float(sp[:, 7:].max()),
                     joint_l=int(np.argmax(sp[:, :7].max(0))) + 1))
    print(f"folder {k}: panda {m['toy_xy']}, basket {m['basket_xy']}, opens {m['open_ms_after_top_speed']} ms, "
          f"{'IN' if rows[-1]['inb'] else 'out'} (rest {rest[:2]}), left arm <= {rows[-1]['cmd_speed_l']:.2f} rad/s, "
          f"right arm <= {rows[-1]['cmd_speed_r']:.2f} rad/s, margin {rows[-1]['cmd_margin']:.2f} rad")
saf = [r["m"]["safety"] for r in rows]
park_q = metas[0].get("right_park_q")
via_q = metas[0].get("right_park_via_q")

# ---------------------------------------------------------------------- frames, layout, videos, placement
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
except OSError:
    FONT = BOLD = ImageFont.load_default()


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
    tiles = [[frame(os.path.join(ep_dir(r["folder"]), f"{c}.mp4"), last, None if last else 0)
              for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist")] for r in rows]
    tiles = [[t.resize((round(t.width * h / t.height), h)) for t in row] for row in tiles]
    out = Image.new("RGB", (sum(t.width for t in tiles[0]) + 16, len(tiles) * (h + 8) - 8), (255, 255, 255))
    for i, row in enumerate(tiles):
        x = 0
        for t in row:
            out.paste(t, (x, i * (h + 8)))
            x += t.width + 8
    out.save(os.path.join(a.out, name))


sheet(False, "first_frames.png")
sheet(True, "last_frames.png")

S, Y0 = 520, 0.9
px = lambda x, y: (int(40 + (Y0 - y) * S), int(70 + (1.0 - x) * S))
W_, H_ = px(-0.05, -0.95)
img = Image.new("RGB", (W_, H_ + 24 + 22 * len(rows)), (250, 250, 248))
dr = ImageDraw.Draw(img)
dr.rectangle([px(TABLE_X[1], TABLE_Y[1]), px(TABLE_X[0], TABLE_Y[0])], fill=(226, 228, 230), outline=(120, 120, 120))
dr.line([px(0.92, 0.82), px(0.92, -0.724)], fill=(90, 90, 90), width=5)
dr.text(px(0.985, 0.80), "foam board (x 0.92)", fill=(60, 60, 60), font=FONT)
dr.text(px(0.16, 0.80), "table edge x 0.131 / top 0.743 m", fill=(60, 60, 60), font=FONT)
dr.ellipse([px(0.08, 0.08), px(-0.08, -0.08)], outline=(40, 40, 40), width=2)
dr.text(px(0.02, 0.07), "robot", fill=(40, 40, 40), font=FONT)
COLORS = [(40, 120, 200), (200, 70, 50), (40, 150, 90), (150, 90, 180), (190, 130, 20), (90, 90, 90)]
for r in rows:
    c = COLORS[r["folder"] % len(COLORS)]
    tx, ty = r["m"]["toy_xy"]
    bx, by = r["m"]["basket_xy"]
    dr.rectangle([px(bx + 0.14, by + 0.14), px(bx - 0.14, by - 0.14)], outline=c, width=3)
    dr.text(px(bx + 0.13, by + 0.12), f"B{r['folder']}", fill=c, font=BOLD)
    cx, cy = px(tx, ty)
    dr.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=c, outline=(255, 255, 255), width=2)
    dr.text((cx + 13, cy - 9), f"P{r['folder']}", fill=c, font=BOLD)
    dr.line([px(tx, ty), px(bx, by)], fill=c, width=1)
    lx, ly = r["rest"][:2]
    ex, ey = px(min(max(lx, -0.02), 1.0), min(max(ly, -0.93), 0.88))
    dr.line([ex - 6, ey - 6, ex + 6, ey + 6], fill=c, width=3)
    dr.line([ex - 6, ey + 6, ex + 6, ey - 6], fill=c, width=3)
for i, r in enumerate(rows):
    c = COLORS[r["folder"] % len(COLORS)]
    m = r["m"]
    dr.text((40, H_ + 12 + 22 * i), f"folder {r['folder']}: panda P{r['folder']} ({m['toy_xy'][0]:.2f}, {m['toy_xy'][1]:.2f}), "
            f"basket B{r['folder']} ({m['basket_xy'][0]:.2f}, {m['basket_xy'][1]:.2f}); sim: "
            f"{'in the basket' if r['inb'] else 'missed'} (x = where it came to rest)", fill=c, font=FONT)
dr.text((40, 6), "Top view, robot base frame (x forward = up, y left = left). Units: m. Dot = panda (face to the robot),\n"
        "square = basket (0.28 m), x = where the panda came to rest in the sim. One setup per folder.",
        fill=(40, 40, 40), font=FONT)
img.save(os.path.join(a.out, "layout.png"))

vdir = os.path.join(a.out, "sim_videos")
os.makedirs(vdir, exist_ok=True)
for r in rows:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(ep_dir(r["folder"]), "cam_left_head.mp4"),
                    "-i", os.path.join(ep_dir(r["folder"]), "cam_side.mp4"), "-filter_complex",
                    "[0:v]scale=-2:480[a];[1:v]scale=-2:480[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "21", "-movflags", "+faststart", os.path.join(vdir, f"{r['folder']}.mp4")], check=True)


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(hc, pts):
    K, t, R = np.array(hc["K"]), np.array(hc["pos_env"]), quat_mat(hc["quat_w_ros"])
    uv = (K @ ((np.asarray(pts, float) - t) @ R).T).T
    return uv[:, :2] / uv[:, 2:3]


pdir = os.path.join(a.out, "placement")
os.makedirs(pdir, exist_ok=True)
for r in rows:
    m, hc = r["m"], r["m"].get("head_cam")
    im = frame(os.path.join(ep_dir(r["folder"]), "cam_left_head.mp4"), index=0)
    if hc is not None:
        up = 2
        sx, sy = up * im.width / hc["hw"][1], up * im.height / hc["hw"][0]
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
        d2 = ImageDraw.Draw(im)
        T = m["table_top_z"]
        tx, ty = m["toy_xy"]
        bx, by = m["basket_xy"]
        tc = project(hc, [(tx, ty, T + 0.06)])[0] * [sx, sy]
        rad = abs(project(hc, [(tx, ty + 0.06, T + 0.06)])[0][0] * sx - tc[0])
        d2.ellipse([tc[0] - rad, tc[1] - rad, tc[0] + rad, tc[1] + rad], outline=(20, 20, 20), width=4)
        corners = project(hc, [(bx + sx_ * 0.14, by + sy_ * 0.14, T + 0.001) for sx_, sy_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        corners = [(u * sx, v * sy) for u, v in corners]
        d2.polygon(corners, outline=(200, 40, 40), width=4)

        def label(xy, txt, col):
            box = d2.textbbox(xy, txt, font=BOLD)
            d2.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(255, 255, 255), outline=col, width=2)
            d2.text(xy, txt, fill=col, font=BOLD)
        label((tc[0] + rad + 10, tc[1] - 12), f"panda ({tx:.2f}, {ty:.2f}), face to robot", (20, 20, 20))
        bc = np.mean(corners, 0)
        label((bc[0] - 80, bc[1] + 40), f"basket centre ({bx:.2f}, {by:.2f})", (200, 40, 40))
        d2.rectangle([0, im.height - 30, im.width, im.height], fill=(0, 0, 0))
        d2.text((10, im.height - 24), f"Folder {r['folder']}: head camera at the start (right arm still at home)   "
                "robot base frame, m", fill=(255, 255, 255), font=BOLD)
    im.save(os.path.join(pdir, f"{r['folder']}_head.png"))

# ---------------------------------------------------------------------- README
url = f"https://huggingface.co/datasets/{a.repo}/resolve/main"
demo_md = "\n\n".join(
    f"### Folder {r['folder']}: panda ({r['m']['toy_xy'][0]:.2f}, {r['m']['toy_xy'][1]:.2f}), basket "
    f"({r['m']['basket_xy'][0]:.2f}, {r['m']['basket_xy'][1]:.2f})\n\n"
    f"![folder {r['folder']} placement](placement/{r['folder']}_head.png)\n\n"
    f"Sim: {'in the basket' if r['inb'] else 'missed the basket'}, at rest at ({r['rest'][0]:.2f}, {r['rest'][1]:.2f}). "
    f"Swing `{r['m']['plan']}`, gripper opens {r['m']['open_ms_after_top_speed']} ms after top speed. "
    f"Sim video ([{r['folder']}.mp4]({url}/sim_videos/{r['folder']}.mp4)), left = head camera, right = a camera in front:"
    f"\n\n<video controls width=\"100%\" src=\"{url}/sim_videos/{r['folder']}.mp4\"></video>" for r in rows)
table = "\n".join(
    f"| {r['folder']} | ({r['m']['toy_xy'][0]:.2f}, {r['m']['toy_xy'][1]:.2f}) | ({r['m']['basket_xy'][0]:.2f}, "
    f"{r['m']['basket_xy'][1]:.2f}) | `{r['m']['plan']}` | {r['m']['open_ms_after_top_speed']} | "
    f"{'in' if r['inb'] else 'missed'} ({r['rest'][0]:.2f}, {r['rest'][1]:.2f}) | {r['cmd_margin']:.2f} | "
    f"{r['cmd_speed_l']:.2f} (j{r['joint_l']}) | {r['m']['safety']['tau_peak_pct']:.0f} | "
    f"{100 * r['m']['safety']['arms_apart']:.1f} | {r['length']:.1f} |" for r in rows)
park_txt = ", ".join(f"{v:.3f}" for v in park_q) if park_q else "?"
via_txt = ", ".join(f"{v:.3f}" for v in via_q) if via_q else None
readme = f"""---
tags:
  - robotis
  - cyclo_intelligence
  - robotics
  - isaac-lab
  - sim-demos
---

# {a.title} (sim, scripted): {len(rows)} setups in the ROBOTIS MCAP layout

{len(rows)} Isaac Lab demos of **picking the small panda plush with the left arm and throwing it underhand into a
basket**, each folder a different setup: the panda somewhere on the left side of the table, the basket somewhere on
the right, and **a swing planned for that basket** (the same underhand style as `padiredd/toy_throw_underhand_panda_timing5`,
which landed in the basket on the real robot for all 5 timings). **The right arm first moves out of the way** to a
parked pose beside the table, so the basket can stand anywhere in the middle of the table.

Layout: the same as the real Cyclo Intelligence recordings (`format_version: robotis_v2`, one folder per demo with
`<i>_0.mcap`, `metadata.yaml`, `episode_info.json`, `camera_info/`, `robot.urdf`, `videos/<i>_0/<cam>.mp4`). Leader
command topics = the sim joint targets (16: both arms + grippers). `/joint_states` = the sim joint state. Both are
resampled from 15 Hz to 100 Hz; the videos are frame-repeated to 30 fps. `cam_right_head.mp4` is a copy of the left
head video (the sim has no right head camera).

## Before replaying on the real robot

- **Start every replay at the usual home pose** (both arms home, grippers open 0.2577). Each demo begins by moving the
  **right arm** slowly (<= 0.5 rad/s, cosine profiles) from home {"through a lift pose " if via_txt else ""}to its parked pose and leaves it
  there; then the left arm picks the panda and throws. Right arm parked pose (joints 1-7, rad): **[{park_txt}]** (home:
  [{", ".join(f"{v:.4f}" for v in HOME_R)}]). The parked gripper sits at the table's near-right edge, about
  (0.10, -0.43), 0.16 m above table height. Peak right-arm command speed: {max(r['cmd_speed_r'] for r in rows):.2f} rad/s.
{("- **Why the lift pose:** at home the right gripper hangs about 12 cm above the basket rim for baskets near (0.55, -0.25); a" + chr(10) +
  "  straight move to the parked pose would pass only 3.6 cm above the rim. Through the lift pose **[" + via_txt + "]** the move keeps" + chr(10) +
  "  >= 12 cm above the rim over the whole basket area and >= 13 cm from the table, torso and head." + chr(10) +
  "- **Back to home after a run: go the same way** (parked -> lift pose -> home, e.g. two 4 s moves), not straight, or the right" + chr(10) +
  "  gripper passes low over the basket.") if via_txt else ""}
- **Replay once without the panda first.**
- **This is a fast motion.** Left-arm commands reach {max(r['cmd_speed_l'] for r in rows):.2f} rad/s (the underhand timing set:
  2.42 rad/s; the natural toss set you ran: about 3.0-3.7 rad/s).
- Keep everyone clear of both arms and of the table in front of the robot.
- **Grip:** close command **{metas[0]['grip_close_cmd']:.2f}** (as in the underhand timing set). The sim caps the gripper force at
  {metas[0].get('grip_effort') or 6:.0f} N m (the rigid sim toy; the real plush deforms).
- Arm timing: the sim applies arm commands 110 ms late and gripper commands 30 ms late on top of the drives' own lag;
  your replay of the natural toss measured 155-160 ms total for the arm (the sim: 140-155 ms).

## Safety checks in the sim

Every demo passed the throw's safety gate on every physics step (120 Hz) from home to the end:

| check | limit | worst of the {len(rows)} demos |
|---|---|---|
| joint positions vs `robot.urdf`, both arms | >= 0.05 rad inside, planned; >= 0.02 rad, measured | {min(r['cmd_margin'] for r in rows):.2f} rad on the commands, {min(r['state_margin'] for r in rows):.2f} rad on the joint states |
| joint speed (left arm) | <= 3.84 rad/s commanded, <= 4.32 rad/s measured (URDF 4.8) | {max(r['cmd_speed_l'] for r in rows):.2f} rad/s commanded, {max(s['qd_max'] for s in saf):.2f} rad/s measured |
| command acceleration (smoothness) | <= 40 rad/s^2 | {max(s['cmd_acc_all'] for s in saf):.1f} rad/s^2 |
| joint torque (inverse dynamics incl. gravity and the toy) | <= 70 % of the actuator limit | {max(s['tau_peak_pct'] for s in saf):.0f} % |
| the two arms (upper arm to fingers) | >= 25 cm, and never closer than at the home pose (33.1 cm) | {100 * min(s['arms_apart'] for s in saf):.1f} cm |
| left arm vs the robot's centre line | >= 5 cm on its own side | {100 * min(s['midline'] for s in saf):.1f} cm |
| left arm above the table | >= 4 cm | {100 * min(s['table_clear'] for s in saf):.1f} cm |
| held panda above the table | >= 5 cm | {100 * min(s['toy_clear'] for s in saf):.1f} cm |

The right arm's parked pose and its move were checked offline (`varied/park_right_search.py`,
`varied/park_path_basket_check.py`): through the lift pose the move stays >= 12 cm above the basket rim over the whole
basket area and >= 13 cm from the table, the torso and the head, every joint >= 0.25 rad inside its limits; parked, the
arm is out of the head camera's view of the basket area. Each swing was planned with the
throw rules of the timing set (straight-line release, in-plane wrist flick, flight >= 20 cm from the right arm, head
and height rules).

## Setup per folder

![layout](layout.png)

Robot base frame: x forward, y to the robot's left. Table top 29.25 in = 0.743 m (near edge x 0.131, far edge 0.93,
foam board at x 0.92). Basket: upright, sides along x / y, centre as listed (the sim basket is 0.28 m wide, 8.3 cm tall;
the real one is 0.33-0.35 m). Panda: sitting upright, face toward the robot. Nothing else on the table.

| folder | panda (x, y) | basket centre (x, y) | swing plan | gripper opens after top speed [ms] | sim result (rest x, y) | min joint margin, commands [rad] | peak left-arm speed, commands [rad/s] | peak torque [%] | arms apart, min [cm] | length [s] |
|---|---|---|---|---|---|---|---|---|---|---|
{table}

## Each folder: placement on the head camera + sim video

{demo_md}

Start frames (rows = folders 0-{len(rows) - 1}; columns = head, left wrist, right wrist):

![first frames](first_frames.png)

Last frames:

![last frames](last_frames.png)

Made with `real2sim/tasks/toy_throw/collect_throw.py --real_sim --ikea --right_park side_near --park_move --plan <plan>
--plan_basket X Y --toy_xy X Y --record ...` (realistic sim: the measured table and board, the look fitted to the
real cameras, the real head-camera lens); swings from `real2sim/tasks/toy_throw/throw_opt.py --right_park ...`;
exported with `real2sim/tools/export_robotis_mcap.py`, packaged with
`real2sim/tasks/toy_throw/varied/make_varied_replay_upload.py`. Safety gate: `real2sim/tasks/toy_throw/throw_safety.py`.
"""
open(os.path.join(a.out, "README.md"), "w").write(readme)
print(f"wrote {a.out}/README.md")

if not a.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.out, ignore_patterns=["_tmp_*"],
                      commit_message=f"{len(rows)} scripted sim demos: {a.title}, robotis_v2 MCAP layout")
    print(f"uploaded https://huggingface.co/datasets/{a.repo} ({'public' if a.public else 'private'})")
