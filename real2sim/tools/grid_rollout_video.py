"""All episodes of one rollout run playing at once in a grid: head camera per tile with the left-wrist view inset, labelled
with the block position and PICK/FAIL (green/red border once decided), plus a PNG map of the block positions coloured by
outcome. Made for the fixed-point edge evaluations (rollout_policy.py --points), works for any run with video.
Run (host, lerobot env):
    python real2sim/tools/grid_rollout_video.py --run edge18_dr100k_ddim10 --cols 6 --title "DR policy 100k, DDIM-10"
Outputs: data_local/outputs/real2sim/tasks/block_pick/videos/<run>_grid.mp4 and <run>_map.png
"""
import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--cols", type=int, default=6)
p.add_argument("--tile_w", type=int, default=320)
p.add_argument("--title", default="")
p.add_argument("--fps", type=int, default=15)
p.add_argument("--area", type=float, nargs=4, default=(0.28, 0.48, 0.065, 0.315), help="x0 x1 y0 y1 drawn on the map")
args = p.parse_args()

root = f"rollouts/pick_cube/{args.run}"
eps = sorted(glob.glob(f"{root}/episode_*"))


def read(path):
    c, out = cv2.VideoCapture(path), []
    while True:
        ok, f = c.read()
        if not ok:
            return out
        out.append(f)


tiles = []
for d in eps:
    m = json.load(open(f"{d}/meta.json"))
    head, wrist = read(f"{d}/cam_left_head.mp4"), read(f"{d}/cam_left_wrist.mp4")
    tiles.append(dict(meta=m, head=head, wrist=wrist, n=min(len(head), len(wrist))))

W = args.tile_w
H = int(round(W * tiles[0]["head"][0].shape[0] / tiles[0]["head"][0].shape[1]))
iw = W // 4
ih = int(round(iw * tiles[0]["wrist"][0].shape[0] / tiles[0]["wrist"][0].shape[1]))
rows = (len(tiles) + args.cols - 1) // args.cols
T = max(t["n"] for t in tiles)
bar = 34 if args.title else 0
frames = []
for t in range(T):
    canvas = np.zeros((bar + rows * H, args.cols * W, 3), np.uint8)
    if args.title:
        n_pick = sum(x["meta"]["picked"] for x in tiles)
        cv2.putText(canvas, f"{args.title}   |   picked {n_pick}/{len(tiles)}   |   t = {t / args.fps:4.1f} s",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    for k, x in enumerate(tiles):
        r, c = divmod(k, args.cols)
        i = min(t, x["n"] - 1)
        img = cv2.resize(x["head"][i], (W, H), interpolation=cv2.INTER_AREA)
        img[H - ih - 4:H - 4, W - iw - 4:W - 4] = cv2.resize(x["wrist"][i], (iw, ih), interpolation=cv2.INTER_AREA)
        m = x["meta"]
        done = t >= x["n"] - 1
        if done:
            col = (0, 200, 0) if m["picked"] else (0, 0, 230)
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), col, 4)
        bx, by = m["cube_init_xy_yaw"][:2]
        tag = ("PICK" if m["picked"] else "FAIL") if done else "..."
        cv2.rectangle(img, (0, 0), (W, 20), (0, 0, 0), -1)
        cv2.putText(img, f"ep{m['episode']:02d} x={bx:.3f} y={by:.3f}  {tag}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0) if (done and m["picked"]) else ((80, 80, 255) if done else (0, 255, 255)), 1, cv2.LINE_AA)
        canvas[bar + r * H:bar + (r + 1) * H, c * W:(c + 1) * W] = img
    frames.append(canvas)
for _ in range(2 * args.fps):          # hold the final frame 2 s
    frames.append(frames[-1])

out_dir = os.path.join(HERE, "..", "..", "data_local/outputs/real2sim", "tasks", "block_pick", "videos")
os.makedirs(out_dir, exist_ok=True)
raw = os.path.join(out_dir, f"{args.run}_grid_raw.mp4")
out = os.path.join(out_dir, f"{args.run}_grid.mp4")
vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (frames[0].shape[1], frames[0].shape[0]))
for f in frames:
    vw.write(f)
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                "-movflags", "+faststart", out], check=True)
os.remove(raw)
print("video:", out, f"{len(frames) / args.fps:.0f} s, {frames[0].shape[1]}x{frames[0].shape[0]}")

# map of block positions (x forward = up, y left = left), area rectangle, coloured by outcome
S, pad = 1400, 70        # px per m, margin
x0, x1, y0, y1 = args.area
xs = [t["meta"]["cube_init_xy_yaw"][0] for t in tiles]; ys = [t["meta"]["cube_init_xy_yaw"][1] for t in tiles]
lo_x, hi_x = min(x0, min(xs)) - 0.03, max(x1, max(xs)) + 0.03
lo_y, hi_y = min(y0, min(ys)) - 0.03, max(y1, max(ys)) + 0.03
Wm, Hm = int((hi_y - lo_y) * S) + 2 * pad, int((hi_x - lo_x) * S) + 2 * pad
mp = np.full((Hm, Wm, 3), 255, np.uint8)
def px(x, y):
    return int(pad + (hi_y - y) * S), int(pad + (hi_x - x) * S)
cv2.rectangle(mp, px(x1, y1), px(x0, y0), (120, 120, 120), 2)
cv2.line(mp, px(0.273, hi_y), px(0.273, lo_y), (0, 140, 255), 1)
cv2.putText(mp, "table edge (x 0.273)", (px(0.273, hi_y)[0] + 4, px(0.273, hi_y)[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)
for t in tiles:
    m = t["meta"]; bx, by = m["cube_init_xy_yaw"][:2]
    col = (0, 170, 0) if m["picked"] else (0, 0, 220)
    cv2.circle(mp, px(bx, by), 11, col, -1)
    cv2.putText(mp, str(m["episode"]), (px(bx, by)[0] - 7, px(bx, by)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
cv2.putText(mp, f"{args.title or args.run}: picked {sum(t['meta']['picked'] for t in tiles)}/{len(tiles)}  (green pick, red fail)",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
cv2.putText(mp, "x forward (up), y left (left); grey = 20 x 25 cm training area", (10, Hm - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
map_path = os.path.join(HERE, f"{args.run}_map.png")
cv2.imwrite(map_path, mp)
print("map:", map_path)
