"""Side-by-side comparison of several policies' rollouts recorded on the same block positions (rollout_policy.py
with video, same --seed): one row per policy, episodes back to back, head camera + left wrist camera per row, and a PNG
sheet with the frame at the gripper-close moment (or the last frame) for every policy x episode.
Run (host, lerobot env):
    python real2sim/tools/compare_rollout_videos.py --runs vid_dr_100k:"DR 100k" vid_heavyaug_60k:"heavy-aug 60k" \
        --out topdown_ckpt_compare [--episodes 0 1 2 ...]
Outputs: data_local/outputs/real2sim/tasks/block_pick/videos/<out>.mp4 and <out>.png
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True, help="<rollout name>:<label>")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, nargs="*", help="default: all episodes of the first run")
p.add_argument("--fps", type=int, default=15)
p.add_argument("--tile", type=int, default=240, help="tile height px")
args = p.parse_args()

runs = [(r.split(":")[0], r.split(":", 1)[1] if ":" in r else r) for r in args.runs]
root = "rollouts/pick_cube"
if args.episodes is None:
    args.episodes = sorted(int(os.path.basename(d)[-2:]) for d in glob.glob(f"{root}/{runs[0][0]}/episode_*"))
print("episodes:", args.episodes, "runs:", [r[0] for r in runs])


def read_video(path):
    c = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        frames.append(f)
    return frames


def fit(img, h):
    s = h / img.shape[0]
    return cv2.resize(img, (int(round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def label(img, text, color=(0, 255, 255)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 8 + 7 * len(text)), 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img


T = args.tile
rows_video, sheet_rows = [], []
for name, lab in runs:
    row_frames, sheet_tiles = [], []
    for ep in args.episodes:
        d = f"{root}/{name}/episode_{ep:02d}"
        meta = json.load(open(f"{d}/meta.json"))
        head, wrist = read_video(f"{d}/cam_left_head.mp4"), read_video(f"{d}/cam_left_wrist.mp4")
        n = min(len(head), len(wrist))
        tag = "PICK" if meta["picked"] else "FAIL"
        col = (0, 255, 0) if meta["picked"] else (0, 0, 255)
        x, y = meta["cube_init_xy_yaw"][:2]
        for t in range(n):
            h = label(fit(head[t], T), f"{lab} | ep{ep} {tag} | block ({x:.2f},{y:.2f}) | t={t / args.fps:4.1f}s", col)
            w = label(fit(wrist[t], T), "left wrist", (200, 200, 200))
            row_frames.append(np.hstack([h, w]))
        # sheet tile: frame when the gripper is closing (the wrist view narrows) ~ 2/3 through a pick, else the last frame
        t_sheet = int(n * 0.68) if meta["picked"] else n - 1
        sheet_tiles.append(label(fit(wrist[min(t_sheet, n - 1)], T), f"ep{ep} {tag} t={t_sheet / args.fps:.1f}s", col))
    rows_video.append(row_frames)
    sheet_rows.append((lab, np.hstack(sheet_tiles)))

# pad rows to the same length (hold the last frame) and the same width
L = max(len(r) for r in rows_video)
W = max(r[0].shape[1] for r in rows_video)
def pad(f):
    return f if f.shape[1] == W else np.pad(f, ((0, 0), (0, W - f.shape[1]), (0, 0)))
out_dir = os.path.join(HERE, "..", "..", "data_local/outputs/real2sim", "tasks", "block_pick", "videos")
os.makedirs(out_dir, exist_ok=True)
out_mp4 = os.path.join(out_dir, f"{args.out}.mp4")
try:
    import imageio.v3 as iio
    frames = [np.vstack([pad(r[min(t, len(r) - 1)]) for r in rows_video])[:, :, ::-1] for t in range(L)]
    iio.imwrite(out_mp4, np.stack(frames), fps=args.fps, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=8)
except Exception as e:  # pragma: no cover
    print("imageio failed, using cv2:", e)
    f0 = np.vstack([pad(r[0]) for r in rows_video])
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (f0.shape[1], f0.shape[0]))
    for t in range(L):
        vw.write(np.vstack([pad(r[min(t, len(r) - 1)]) for r in rows_video]))
    vw.release()
print("video:", out_mp4, f"{L / args.fps:.0f} s, {L} frames")

# sheet
Ws = max(r.shape[1] for _, r in sheet_rows)
tiles = []
for lab, r in sheet_rows:
    bar = np.zeros((24, Ws, 3), np.uint8)
    cv2.putText(bar, lab, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    tiles += [bar, np.pad(r, ((0, 0), (0, Ws - r.shape[1]), (0, 0)))]
out_png = os.path.join(HERE, f"{args.out}.png")
cv2.imwrite(out_png, np.vstack(tiles))
print("sheet:", out_png)
