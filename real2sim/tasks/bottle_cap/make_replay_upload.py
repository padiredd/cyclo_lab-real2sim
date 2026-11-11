"""Package the open-bottle sim demos for the real robot and upload them: ROBOTIS robotis_v2 MCAP layout (as the earlier
replay5 sets), first_frames.png (rows = folders, columns = head / left wrist / right wrist), README.md dataset card.

    python real2sim/tasks/bottle_cap/make_replay_upload.py --src data_local/sim_demos/open_bottle_replay \
        --out data_local/hf_upload/open_bottle_replay --repo padiredd/open_bottle_replay [--episodes 0 1 2 3 4] [--public] [--no_upload]
Needs: data_local/scratch_claude/mcap_venv/bin/python for the export (mcap, pyarrow, yaml), ffmpeg on PATH, PIL + huggingface_hub here.
"""
import argparse
import json
import os
import subprocess

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXPORT = os.path.join(ROOT, "real2sim", "tools", "export_robotis_mcap.py")
VENV_PY = os.path.join(ROOT, "data_local", "scratch_claude", "mcap_venv", "bin", "python")
REF = os.path.join(ROOT, "data_local", "hf_upload", "sg2_rev1pads_29in_replay5", "0")
TASK = "Open the bottle: hold it by its base with the left hand, unscrew the cap with the right hand"
TASK_NAME = "open-bottle-sim"

MOTION = {"side": """**The motion** (user's plan, 2026-11-06). The bottle stands upright on the table. The **left hand** opens fully, grasps the
bottle by its **lower end** (5 cm up, from the bottle's left, 30 deg down), lifts it 3 cm and levels it. The **right hand**
comes in **level from the side**, half open, centres on the cap, closes to 0.70 (not yet touching), sets its pad's bottom edge
1.5 mm above the cap rim (the cap is 11 mm tall, the pad 26 mm wide), squeezes to 0.79, and **twists the cap 45 deg** about
its axis at 10 deg/s, rising with the thread. It lets go, backs out, rises 6 cm, returns above the bottle to the same start
pose and pinches again, until the thread releases (after 195 deg; the cap then lifts off in the right hand).""",
          "top": """**The motion** (user's plan, 2026-11-07). The bottle stands upright on the table. The **left hand** picks it exactly as in
`open_bottle_replay`: opens fully, grasps the bottle by its **lower end** (5 cm up, from the bottle's left, 30 deg down) and
lifts it 3 cm. It then **carries** the bottle to the opening station on the robot's right (bottle bottom at x 0.36, y -0.08,
14 cm above the table; the right arm can only twist a downward hand on its own side) and **tilts** it: in every demo the bottle
axis leans a random 0-15 deg off vertical (the cone of a hand-held bottle), toward a random direction in the half-cone on the
right arm's side (azimuth 225-315 deg; leaning the top toward the left arm puts the left shoulder at its joint limit, so those
directions are left out of this set). The **right hand** comes down **along the bottle axis** (perpendicular to the cap top),
half open, centres on the cap, closes to 0.70 (not yet touching), sets its pad tips 2.5 mm above the cap rim (the cap is 11 mm
tall), squeezes to 0.79, and **twists the cap 45 deg** about the bottle axis at 10 deg/s, rising with the thread. It lets go,
backs up along the axis, returns to the same pose above the cap and pinches again, until the thread releases: the release angle
is drawn per demo from **170-210 deg** (about half a turn, as on the real cap), and the stroke in which the cap reaches it
**stops right there** (the hand does not finish the 45 deg). Because the real cap still climbs 2-3 mm after
it lets go, the hand then keeps turning a random **0-15 deg tail** while rising 3 mm, and only then lifts the cap off slowly
along the axis.""",
          "v4": """**The motion** (user's plan, 2026-11-08). The bottle stands upright on the table. The **left hand** picks it by its
**lower end** (5 cm up) and lifts it 3 cm (bottle in front of the left hand: approach from the robot's side, then the grasp is spun
about the bottle axis at the station). It **carries** the bottle to the opening station on the robot's right (bottle bottom at
x 0.36, y -0.08, 14 cm above the table) where the bottle **leans a random 0-15 deg in a random direction** (a hand-held bottle is
never straight; directions with the top toward the robot's left, azimuth 30-120, are left out: the right arm cannot reach the cap
there). The **right hand** comes down **along the bottle axis** (perpendicular to the cap top), pinches the cap 2.5 mm above its
rim, and turns it in **50 deg strokes, at most three** (re-grip between strokes), stopping the stroke the moment the thread lets go:
the release angle is drawn per demo from **140-160 deg**. What happens to the cap is drawn per demo too: it **stays in the right
hand** and is lifted off; or it **pops off the loose thread while the hand is up** at its return pose after the last stroke; or it
**slips out of the pads during the stroke**. When it falls, the left carries the bottle clear (+10 cm to its side, +8 cm up) and the
right **picks the cap up from the table** top-down across its diameter and lifts it 10 cm. Every demo ends with the cap in the right
hand and the bottle in the left.""",
}


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repo", default="padiredd/open_bottle_replay")
ap.add_argument("--episodes", type=int, nargs="+", default=None, help="sim episodes to export (default: all successes, in order)")
ap.add_argument("--public", action="store_true")
ap.add_argument("--no_upload", action="store_true")
ap.add_argument("--skip_export", action="store_true")
ap.add_argument("--recipe", choices=list(MOTION), default="side")
ap.add_argument("--r_grip_remap", type=float, nargs=3, default=None, metavar=("FROM", "SIM_CLOSE", "REAL_CLOSE"),
                help="passed to export_robotis_mcap.py: right gripper leader command above FROM stretched so SIM_CLOSE -> REAL_CLOSE")
a = ap.parse_args()

index = json.load(open(os.path.join(a.src, "index.json")))
eps = a.episodes if a.episodes is not None else [e["episode"] for e in index["episodes"] if e["success"]]
metas = {e["episode"]: e for e in index["episodes"]}
if not a.skip_export:
    subprocess.run([VENV_PY, EXPORT, a.src, a.out, "--ref", REF, "--episodes", *map(str, eps), "--task", TASK, "--task_name", TASK_NAME,
                    *(["--r_grip_remap", *map(str, a.r_grip_remap)] if a.r_grip_remap else [])],
                   check=True, cwd=ROOT)

# ---------------------------------------------------------------------- first frames
tiles, W = [], 320
for i in range(len(eps)):
    row = []
    for cam in ("cam_left_head", "cam_left_wrist", "cam_right_wrist"):
        png = os.path.join(a.out, "_tmp_frame.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", os.path.join(a.out, str(i), "videos", f"{i}_0", cam + ".mp4"),
                        "-frames:v", "1", png], check=True)
        im = Image.open(png).convert("RGB")
        im = im.resize((W, round(im.height * W / im.width)))
        row.append(im)
    os.remove(png)
    tiles.append(row)
H = max(im.height for row in tiles for im in row)
sheet = Image.new("RGB", (3 * W + 8, len(tiles) * (H + 4) + 20), (255, 255, 255))
d = ImageDraw.Draw(sheet)
for c, name in enumerate(("head", "left wrist", "right wrist")):
    d.text((c * (W + 4) + 6, 4), name, fill=(0, 0, 0))
for r_, row in enumerate(tiles):
    for c, im in enumerate(row):
        sheet.paste(im, (c * (W + 4), 20 + r_ * (H + 4)))
    d.text((4, 20 + r_ * (H + 4) + 4), str(r_), fill=(255, 255, 0))
sheet.save(os.path.join(a.out, "first_frames.png"))

# ---------------------------------------------------------------------- README
rows = []
v4 = a.recipe == "v4"
top = a.recipe in ("top", "v4")
for i, ep in enumerate(eps):
    m = metas[ep]
    x, y, yaw = m["bottle_init_xy_yaw"]
    st = m.get("strokes_deg", [])
    hand = f"{m['hand_turn_deg']:.0f}" if "hand_turn_deg" in m else "-"
    fl = m.get("fall") or {}
    outcome = ("stayed in the hand" if not fl.get("fell") else
               (("popped off while the hand was up" if fl.get("mode") == "up" else "slipped out during the stroke")
                + f" at {fl['tick'] / m['fps']:.0f} s, picked up ({fl.get('pick_tries', 0)} try)"))
    pk = m.get("pick")
    spot = (f"{'in front of the left hand' if pk['spot'] == 'front' else 'left of the robot'} (approach {pk['l_az_deg']:.0f} / {pk['l_tilt_deg']:.0f} deg)"
            if pk else "left of the robot (approach -90 / 30 deg)")
    extra = (f" {spot} | {m['tilt_deg_achieved']:.1f} (toward {m['tilt_az_deg']:.0f}) | {m['release_deg']:.0f} | {hand} | {outcome} |" if v4 else
             f" {spot} | {m['tilt_deg_achieved']:.1f} (toward {m['tilt_az_deg']:.0f}) | {m['release_deg']:.0f} | {m.get('tail_deg', 0):.0f} | {hand} |" if top else "")
    rows.append(f"| {i} | {ep} | {x:.3f} | {y:.3f} | {yaw:+.0f} |{extra} {m['cap_torque']:.2f} | {len(st)} | "
                f"{', '.join(f'{s:.0f}' for s in st)} | {m['cap_turn_deg']:.0f} | {m['length'] / m['fps']:.1f} | {m['arm_clearance']['min_m'] * 1000:.0f} |")
head_extra = (" bottle spot (left pick) | bottle lean [deg] | release after [deg] | hand turn while gripping [deg] | cap outcome |" if v4 else
              " bottle spot (left pick) | bottle tilt [deg] | release after [deg] | tail turn [deg] | hand turn while gripping [deg] |" if top else "")
sep_extra = "---|---|---|---|---|" if top else ""
fronts = [metas[ep]["pick"] for ep in eps if (metas[ep].get("pick") or {}).get("spot") == "front"]
front_note = (f" In **{len(fronts)} of the {len(eps)} demos the bottle stands right in front of the left gripper's start pose** (x ~0.55, y ~0.18,"
              f" as the user places it on the real robot); there the left hand cannot come from the bottle's left, so it approaches from the"
              f" robot's side, moving forward (azimuth {fronts[0]['l_az_deg']:.0f} deg, 0 = +x) and {fronts[0]['l_tilt_deg']:.0f} deg down, still"
              f" grasping the lower end; after the carry it spins the grasp about the bottle's vertical axis until the hand sits on the"
              f" bottle's left side (approach azimuth {fronts[0]['spin_to_deg']:.0f} deg) as in the other demos, so the left wrist stays"
              f" clear of the right fingers; the other demos use the original spot and pick." if fronts else "")
grip_note = (f" **The leader command of the right gripper is set harder than the sim**: values above {a.r_grip_remap[0]:.2f} are"
             f" stretched so the sim squeeze {a.r_grip_remap[1]:.2f} is commanded as **{a.r_grip_remap[2]:.2f}** on the real robot"
             f" (at 0.79 the real cap did not turn); `/joint_states` stays the sim's." if a.r_grip_remap else "")
readme = f"""---
tags:
  - robotis
  - cyclo_intelligence
  - robotics
  - isaac-lab
  - sim-demos
---

# open-bottle {"top-down v4 (lean cone, 3 x 50 deg, cap may fall)" if v4 else "top-down" if top else "side-pinch"} (sim, scripted): {len(eps)} sim demos in the ROBOTIS MCAP layout

{len(eps)} Isaac Lab demos of **opening a screw-cap bottle with two arms**, written in the same layout as the real Cyclo
Intelligence recordings (`format_version: robotis_v2`, one folder per demo with `<i>_0.mcap`, `metadata.yaml`,
`episode_info.json`, `camera_info/`, `robot.urdf`, `videos/<i>_0/<cam>.mp4`), so they can be replayed on the real robot
like the earlier `*-replay5` sets. Leader command topics = the sim joint targets (16: both arms + grippers),
`/joint_states` = the sim joint state, both resampled from 15 Hz to 100 Hz; videos frame-repeated to 30 fps. The sim has no
right head camera, so `cam_right_head.mp4` is a copy of the left head video.

{MOTION[a.recipe]}{front_note} All {len(eps)}
demos succeeded in sim: the cap came free, stayed between the right pads and was lifted off; the bottle stayed in the left
hand and both arms kept at least 5 cm of surface clearance.

The sim is set up to match the real robot: FFW **SG2**, ROBOTIS RH-P12-RN **CAD gripper** visuals with calibrated wrist
cameras, **29.25 in** table. The bottle is an empty **BODYARMOR LYTE 28 oz** (86 mm body, 212 mm with cap, 45 g) with a
38 mm 3-start screw cap (41.5 mm, 11 mm tall) modelled as a thread joint: it turns at **0.40 N m** (hand-tight), rises
1.91 mm/rad and lets go after {"the per-demo release angle (140-160 deg)" if v4 else "the per-demo release angle (170-210 deg)" if top else "195 deg"}.

Things to check on the real robot before replaying: the left gripper is commanded fully open (0.0, ~107 mm pad gap) for the
86 mm bottle; the right close is 0.79 in sim on the 41.5 mm cap{" (" + format(a.r_grip_remap[2], ".2f") + " in the leader command)" if a.r_grip_remap else ""} (the real cap torque and pad friction set how much the cap slips
per stroke, so the real cap may need more or fewer of the recorded strokes).{grip_note}

First frames (rows = folders 0-{len(eps) - 1}; columns = head, left wrist, right wrist):

![first frames](first_frames.png)

| folder | sim episode | bottle x [m] | bottle y [m] | bottle yaw [deg] |{head_extra} cap torque [N m] | strokes | cap turn per stroke [deg] | cap total [deg] | length [s] | min arm gap [mm] |
|---|---|---|---|---|{sep_extra}---|---|---|---|---|---|
{chr(10).join(rows)}

Source: `real2sim/tasks/bottle_cap/{"collect_open_v4.py" if v4 else "collect_top_open.py" if top else "collect_side_open.py"}` (recorded set `{os.path.basename(os.path.normpath(a.src))}`), exported with
`real2sim/tools/export_robotis_mcap.py`; recipe validated by `real2sim/tasks/bottle_cap/analysis/probe_{"top" if top else "side"}_open.py`.
"""
open(os.path.join(a.out, "README.md"), "w").write(readme)
print(f"packaged {len(eps)} demos in {a.out}")

if not a.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.out, ignore_patterns=["_tmp_*"],
                      commit_message=f"{len(eps)} scripted sim demos of opening the bottle (left holds the base, right {'top-down' if top else 'side-pinch'} + 45 deg twist strokes), robotis_v2 MCAP layout")
    files = api.list_repo_files(a.repo, repo_type="dataset")
    print(len(files), "files;", "private" if api.repo_info(a.repo, repo_type="dataset").private else "public", f"https://huggingface.co/datasets/{a.repo}")
