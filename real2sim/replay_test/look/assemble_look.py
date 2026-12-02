"""Put the fitted pieces together into the look file the scenes use (real2sim/assets/real_look/look.json).

  1. scene = the given look pieces merged in order (cameras, lights + table, colours, ...)
  2. render it on all views (look server), fit each camera's colour response on all of them (matrix in linear light
     with the mixing penalty, then a quadratic per channel) and its blur (the Gaussian sigma that brings the render
     closest to the real frames; the real videos are soft)
  3. bake the lab room + board textures through the inverse of the head camera's response (bake_room.py), one room per
     recording session given with --room name=background.png; the first is the look's default room
  4. write look.json (+ the room folders next to it) and render it once more for the final numbers

Usage (host, replay-tools venv; a look server on --jobs):
    python real2sim/replay_test/look/assemble_look.py --jobs data_local/replay_test/look/jobs --tag v1 \
        --pieces data_local/replay_test/look/cameras_m1.look <lights best>.look <colours best>.look \
        --room cup=data_local/replay_test/look/backgrounds/cup/cam_left_head_median_noarm.png \
        --room rod=data_local/replay_test/look/backgrounds/rod/cam_left_head_median_noarm.png \
        --out real2sim/assets/real_look
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from look_fit import Scorer  # noqa: E402
from real2sim.common.look_post import CAMS, apply_post, distort, merge_looks, srgb_to_linear  # noqa: E402

REGIONS = {"table": 2.0, "board": 1.0, "robot": 1.5, "rod": 1.0, "block": 1.0, "cup": 1.0, "basket": 1.0}
SKIP = ("views", "post", "warm", "warm_look")


def run_job(jobs, name, look, timeout=900):
    tmp = os.path.join(jobs, name + ".tmp")
    json.dump(look, open(tmp, "w"))
    os.rename(tmp, os.path.join(jobs, name + ".json"))
    t0 = time.time()
    while not os.path.exists(os.path.join(jobs, name, "metrics.json")):
        assert not os.path.exists(os.path.join(jobs, name, "error.txt")), f"job {name} failed"
        assert time.time() - t0 < timeout, f"job {name} timed out"
        time.sleep(0.5)
    return json.load(open(os.path.join(jobs, name, "metrics.json")))


def edge_energy(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean() + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def fit_blur(jobs, name, ids, post):
    """Per camera: the Gaussian blur (px) at which the processed render is as sharp as the real frames (same mean
    edge strength). The real videos are compressed and soft; a pixel-difference criterion would over-blur, because
    blur also hides small misalignments."""
    out = {}
    for cam in CAMS:
        real = np.mean([edge_energy(cv2.imread(os.path.join(jobs, "_real", f"{i}_{cam}.png"))) for i in ids[::2]])
        sims = [apply_post(cv2.imread(os.path.join(jobs, name, f"{i}_{cam}.png")), post[cam], cam=cam) for i in ids[::2]]
        best = (1e9, 0.0)
        for sigma in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
            e = np.mean([edge_energy(cv2.GaussianBlur(s, (0, 0), sigma) if sigma else s) for s in sims])
            if abs(e - real) < best[0]:
                best = (abs(e - real), sigma)
        out[cam] = best[1]
    return out


def fit_auto_exposure(jobs, name, ids, post):
    """Per camera: how strongly the real camera's automatic exposure reacts. For every view the gain that brings the
    processed render's table pixels to the real ones (linear light) is set against the render's mean brightness; the
    slope in log-log is the strength (1 = the camera keeps the mean brightness constant), the zero crossing the target."""
    out = {}
    for cam in CAMS:
        lum, gain = [], []
        for i in ids:
            real = cv2.imread(os.path.join(jobs, "_real", f"{i}_{cam}.png"))
            sim = apply_post(cv2.imread(os.path.join(jobs, name, f"{i}_{cam}.png")), post[cam], cam=cam)
            seg = distort(cv2.imread(os.path.join(jobs, name, f"{i}_{cam}_seg.png"), cv2.IMREAD_GRAYSCALE), cam, nearest=True)
            m = (cv2.erode((seg == 1).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (real.max(-1) < 250) & (sim.max(-1) < 250)
            if m.sum() < 2000:
                continue
            rl = srgb_to_linear(real.astype(np.float32) / 255).mean(-1)
            sl = srgb_to_linear(sim.astype(np.float32) / 255).mean(-1)
            lum.append(float(sl.mean()))
            gain.append(float((rl[m] * sl[m]).sum() / (sl[m] ** 2).sum()))
        k, c = np.linalg.lstsq(np.stack([np.log(lum), np.ones(len(lum))], 1), np.log(gain), rcond=None)[0]
        strength = float(np.clip(-k, 0.0, 1.0))
        out[cam] = {"target": round(float(np.exp(-c / k)), 4), "strength": round(strength, 3), "range": [0.5, 2.5],
                    "corr": round(float(np.corrcoef(np.log(lum), np.log(gain))[0, 1]), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pieces", nargs="+", required=True)
    ap.add_argument("--room", action="append", default=[],
                    help="name=clean head background image[,y_right,y_left of the real table top]; first = default")
    ap.add_argument("--poses", default="data_local/replay_test/look/jobs/b00_camposes/camera_poses.json")
    ap.add_argument("--mounts_old", default="data_local/replay_test/look/mount_base.json")
    ap.add_argument("--mounts", default="data_local/replay_test/look/mounts_m1.json")
    ap.add_argument("--room_table", action="append", default=[],
                    help="name=<look json>: bake that room with this look's measured \"table\" entry (bake_room.py "
                         "--table); rooms without one use the scene's own \"table\" entry when it has one")
    ap.add_argument("--mix", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scene = {}
    for p in a.pieces:
        piece = {k: v for k, v in json.load(open(p)).items() if not k.startswith("_") and k not in SKIP}
        scene = merge_looks(scene, piece)
    ids = [v["id"] for v in json.load(open(os.path.join(a.jobs, "_real", "views.json")))]
    run_job(a.jobs, f"{a.tag}_scene", {**scene, "warm": 6})
    sc = Scorer(a.jobs, ids, REGIONS, ridge=0.02, lens=True, response="matrix", mix=a.mix)
    score, detail, post = sc.score(f"{a.tag}_scene")
    print("response fit score", round(score, 2), json.dumps(detail), flush=True)
    for cam, sigma in fit_blur(a.jobs, f"{a.tag}_scene", ids, post).items():
        post[cam]["blur_sigma"] = sigma
    print("blur", {c: post[c]["blur_sigma"] for c in CAMS}, flush=True)
    for cam, ae in fit_auto_exposure(a.jobs, f"{a.tag}_scene", ids, post).items():
        post[cam]["auto_exposure"] = ae
    print("auto exposure", {c: post[c]["auto_exposure"] for c in CAMS}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    look = {**scene, "post": post}
    tmp_look = os.path.join(a.out, "look_noroom.json")
    json.dump(look, open(tmp_look, "w"), indent=1)
    rooms = []
    for spec in a.room:
        name, bg = spec.split("=", 1)
        bg, *edges = bg.split(",")
        room_dir = os.path.join(a.out, f"room_{name}")
        tasks = ["rod_pick"] if name == "rod" else ["block_pick", "cup_basket"]
        table = dict(t.split("=", 1) for t in a.room_table).get(name) or (tmp_look if scene.get("table") else None)
        geometry = ["--table", table] if table else (["--table_y", *edges] if edges else [])
        subprocess.run([sys.executable, os.path.join(HERE, "bake_room.py"), "--poses", a.poses, "--mounts_old",
                        a.mounts_old, "--mounts", a.mounts, "--background", bg, "--tasks", *tasks, "--post", tmp_look,
                        "--out", room_dir, "--stride", "5"] + geometry, check=True)
        rooms.append(room_dir)
    if rooms:
        look["room"] = {**(scene.get("room") or {}), "dir": rooms[0]}      # keeps "gains" / "skip"
        look["rooms"] = {os.path.basename(r)[5:]: r for r in rooms}
    look["_about"] = ("Fitted to the real frames by real2sim/replay_test/look (README there). Colour data under 'post' "
                      "is for BGR images. Built by assemble_look.py from: " + ", ".join(a.pieces))
    json.dump(look, open(os.path.join(a.out, "look.json"), "w"), indent=1)
    os.remove(tmp_look)
    m = run_job(a.jobs, f"{a.tag}_final", {**look, "warm": 6})
    for cam, t in m["cameras"].items():
        print(cam, {r: v["diff"] for r, v in t.items()}, flush=True)


if __name__ == "__main__":
    main()
