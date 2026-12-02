"""Turn render_flythrough.py's frames into the explainer video: the head camera's colour pipeline, the head camera's
picture frustum drawn in 3D (where its photo lands on the room), captions, and the real head frame as a bookend.

Usage (host, replay-tools venv):
    python real2sim/replay_test/look_video/compose_video.py data_local/replay_test/look_video/cup05b \
        --real data_local/replay_test/look/jobs_t2/_real/cup05b_cam_left_head.png --out /path/room_explainer.mp4
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repo root
from real2sim.common.look_post import apply_post, exposure_gain, linear_to_srgb, srgb_to_linear  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ROOM = dict(x=(-1.0, 3.0), y=(-2.5, 2.5), z=(0.003, 2.5))
TABLE = dict(x=(0.131, 0.93), y=(-0.741, 0.821), z=0.743)
ORANGE = (40, 150, 255)          # BGR
CAPTIONS = {
    "hold:head:first": "Sim camera at the real head camera's position: it looks like the real picture",
    "move:behind": "Now the sim camera leaves the head camera and moves back and up",
    "hold:behind": "The lab is a photo painted on a box around the table: back wall, side walls, floor",
    "move:side": "Orange: the head camera's view. Its photo is projected along these lines onto the walls",
    "hold:side": "From the side the lab is clearly flat paint. The table, board, robot and objects are real 3D",
    "move:overview": "The whole box from outside",
    "hold:overview": "Grey = no real camera saw it (the lab's average colour). No ceiling, no wall behind the robot",
    "move:head": "Back to the head camera ...",
    "hold:head:last": "... and every painted pixel lines up with the real picture again",
}


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def lens_K(lens, w, h):
    """Pinhole K of a USD camera's lens attributes on a w x h image (look_apply.set_cameras' offset convention)."""
    hap, vap, f = lens["horizontalAperture"], lens["verticalAperture"], lens["focalLength"]
    fx, fy = f / hap * w, f / vap * h
    cx = (w - 1) / 2 - lens["horizontalApertureOffset"] / (hap / w)
    cy = (h - 1) / 2 + lens["verticalApertureOffset"] / (hap / w)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def hit_room(o, d):
    """First hit of the ray o + t d (t > 0) with the table top or the room's floor and three walls; None if it leaves."""
    best = None

    def consider(t, ok):
        nonlocal best
        if t > 1e-6 and ok and (best is None or t < best):
            best = t
    if abs(d[2]) > 1e-9:
        t = (TABLE["z"] - o[2]) / d[2]
        p = o + t * d
        consider(t, TABLE["x"][0] <= p[0] <= TABLE["x"][1] and TABLE["y"][0] <= p[1] <= TABLE["y"][1])
        t = (ROOM["z"][0] - o[2]) / d[2]
        p = o + t * d
        consider(t, ROOM["x"][0] <= p[0] <= ROOM["x"][1] and ROOM["y"][0] <= p[1] <= ROOM["y"][1])
    if abs(d[0]) > 1e-9:
        t = (ROOM["x"][1] - o[0]) / d[0]
        p = o + t * d
        consider(t, ROOM["y"][0] <= p[1] <= ROOM["y"][1] and ROOM["z"][0] <= p[2] <= ROOM["z"][1])
    for yw in ROOM["y"]:
        if abs(d[1]) > 1e-9:
            t = (yw - o[1]) / d[1]
            p = o + t * d
            consider(t, ROOM["x"][0] <= p[0] <= ROOM["x"][1] and ROOM["z"][0] <= p[2] <= ROOM["z"][1])
    return None if best is None else o + best * d


def frustum(head_pos, head_rot, K, w, h, n=80):
    """Corner rays (camera -> hit) and the picture's border traced on the surfaces it lands on (world points)."""
    Kinv = np.linalg.inv(K)

    def ray(u, v):
        d = head_rot @ (Kinv @ np.array([u, v, 1.0]))
        return d / np.linalg.norm(d)
    border = ([(u, 0) for u in np.linspace(0, w, n)] + [(w, v) for v in np.linspace(0, h, n)]
              + [(u, h) for u in np.linspace(w, 0, n)] + [(0, v) for v in np.linspace(h, 0, n)])
    pts = []
    for u, v in border:
        p = hit_room(head_pos, ray(u, v))
        pts.append(p if p is not None else head_pos + 4.0 * ray(u, v))
    corners = [hit_room(head_pos, ray(u, v)) for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    corners = [c if c is not None else head_pos + 4.0 * ray(u, v) for c, (u, v) in zip(corners, ((0, 0), (w, 0), (w, h), (0, h)))]
    return corners, pts


def project_segment(a, b, pos, rot, K, near=0.05):
    """Clip the world segment a-b to the camera's near plane and project it; None if entirely behind."""
    ca, cb = rot.T @ (a - pos), rot.T @ (b - pos)
    if ca[2] < near and cb[2] < near:
        return None
    if ca[2] < near:
        ca = ca + (near - ca[2]) / (cb[2] - ca[2]) * (cb - ca)
    if cb[2] < near:
        cb = cb + (near - cb[2]) / (ca[2] - cb[2]) * (ca - cb)
    pa, pb = K @ (ca / ca[2]), K @ (cb / cb[2])
    return (pa[:2], pb[:2])


def draw_text(img, text, org, scale, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def caption(img, text, alpha=1.0):
    h, w = img.shape[:2]
    bar = img.copy()
    cv2.rectangle(bar, (0, h - 64), (w, h), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(bar, 0.65 * alpha, img, 1 - 0.65 * alpha, 0)
    scale = 0.85
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    while tw > w - 40 and scale > 0.5:
        scale -= 0.05
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    draw_text(img, text, ((w - tw) // 2, h - 22), scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.run, "path.json")))
    look = json.load(open(os.path.join(REPO, meta["look"])))
    post = (look.get("post") or {}).get("cam_left_head") or {}
    color_only = {k: v for k, v in post.items() if k == "color"}
    W, H = meta["size"]
    hw, hh = meta["head_size"]
    K_viz, K_head = lens_K(meta["head_lens"], W, H), lens_K(meta["head_lens"], hw, hh)
    head_pos, head_rot = np.array(meta["head_pos"]), quat_to_mat(meta["head_quat"])
    corners, border = frustum(head_pos, head_rot, K_head, hw, hh)
    fps = meta.get("fps", 30)

    def colour(bgr, gain):
        x = apply_post(bgr, color_only).astype(np.float32) / 255.0
        x = linear_to_srgb(np.clip(gain * srgb_to_linear(x), 0.0, 1.0))
        return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
    f0 = cv2.imread(os.path.join(a.run, "frames", "f_00000.png"))
    gain = exposure_gain(apply_post(f0, color_only).astype(np.float32) / 255.0, post["auto_exposure"]) \
        if post.get("auto_exposure") else 1.0
    real = cv2.resize(cv2.imread(a.real), (W, H), interpolation=cv2.INTER_CUBIC)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "slow", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)

    def emit(img):
        ff.stdin.write(np.ascontiguousarray(img).tobytes())

    # bookend: the real head frame, then a cross-fade into the sim at the same place
    sim0 = colour(f0, gain)
    for i in range(int(2.0 * fps)):
        img = real.copy()
        caption(img, "Real head camera (recorded frame)")
        draw_text(img, "REAL", (24, 48), 1.2, (120, 230, 120), 3)
        emit(img)
    for i in range(int(0.8 * fps)):
        s = (i + 1) / int(0.8 * fps)
        img = cv2.addWeighted(sim0, s, real, 1 - s, 0)
        caption(img, "Real head camera (recorded frame)" if s < 0.5 else CAPTIONS["hold:head:first"])
        emit(img)

    rows = meta["frames"]
    n_first_hold = next(i for i, r in enumerate(rows) if r["seg"] != "hold:head")
    for i, r in enumerate(rows):
        img = colour(cv2.imread(os.path.join(a.run, "frames", f"f_{i:05d}.png")), gain)
        pos, rot = np.array(r["pos"]), quat_to_mat(r["quat"])
        # overlays fade in once the camera is away from the head camera
        alpha = float(np.clip((np.linalg.norm(pos - head_pos) - 0.15) / 0.6, 0.0, 1.0))
        if alpha > 0:
            over = img.copy()
            for c in corners:
                seg = project_segment(head_pos, c, pos, rot, K_viz)
                if seg:
                    cv2.line(over, tuple(np.int32(np.round(seg[0]))), tuple(np.int32(np.round(seg[1]))), ORANGE, 2, cv2.LINE_AA)
            for p, q in zip(border, border[1:] + border[:1]):
                seg = project_segment(p, q, pos, rot, K_viz)
                if seg:
                    cv2.line(over, tuple(np.int32(np.round(seg[0]))), tuple(np.int32(np.round(seg[1]))), ORANGE, 3, cv2.LINE_AA)
            ch = rot.T @ (head_pos - pos)
            if ch[2] > 0.05:
                u, v = (K_viz @ (ch / ch[2]))[:2]
                cv2.circle(over, (int(u), int(v)), 9, ORANGE, -1, cv2.LINE_AA)
                draw_text(over, "head camera", (int(u) + 14, int(v) - 10), 0.75, ORANGE, 2)
            img = cv2.addWeighted(over, 0.85 * alpha, img, 1 - 0.85 * alpha, 0)
        key = r["seg"]
        if key == "hold:head":
            key = "hold:head:first" if i < n_first_hold else "hold:head:last"
        caption(img, CAPTIONS.get(key, ""))
        if i < n_first_hold:
            draw_text(img, "SIM", (24, 48), 1.2, (120, 200, 255), 3)
        emit(img)
    last = img
    for i in range(int(1.5 * fps)):         # hold the last frame a little longer
        emit(last)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
