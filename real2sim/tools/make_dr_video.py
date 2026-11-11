"""Grid video of a collected set: one tile per episode for one camera, all playing together, each labelled with
its domain randomization (meta.json "dr") and outcome. Host (needs ffmpeg):
    /usr/bin/python3 real2sim/tools/make_dr_video.py data_local/sim_demos/<set> --camera cam_left_head
Writes data_local/outputs/real2sim/tasks/block_pick/videos/<set>_<camera>_grid.mp4.
"""
import argparse
import os
import json
import math
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("set")
p.add_argument("--camera", default="cam_left_head", help="cam_left_head, cam_left_wrist or cam_right_wrist")
p.add_argument("--episodes", type=int, nargs="*", help="Default: all.")
p.add_argument("--cols", type=int, default=4)
p.add_argument("--tile_w", type=int, default=448, help="Tile width (px); height keeps the camera's aspect.")
p.add_argument("--out_dir", default="data_local/outputs/real2sim/tasks/block_pick/videos")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

root = Path(a.set)
eps = sorted(root.glob("episode_*")) if not a.episodes else [root / f"episode_{e:04d}" for e in a.episodes]


def label(meta):
    d = meta.get("dr", {})
    b, t, l = d.get("backdrop", {}), d.get("table", {}), d.get("lights", {})
    bg = {"real": f"real {b.get('variant')}", "texture": f"{b.get('floor')} + {b.get('walls')}", "off": "grid"}.get(
        b.get("mode"), "-")
    table = t.get("texture") or {"colour": "colour", "nominal": "nominal"}.get(t.get("mode"), "-")
    x, y = meta["cube_init_xy_yaw"][:2]
    outcome = "ok" if meta["success"] else "FAIL " + meta.get("final_phase", "")
    lines = [f"ep {meta['episode']}  x {x:.2f} y {y:.2f}  {outcome}", f"bg {bg}", f"table {table}  lights {l.get('mode', '-')}"]
    return [s.replace(":", " ").replace("'", "") for s in lines]


probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(eps[0] / f"{a.camera}.mp4")], capture_output=True, text=True, check=True)
w0, h0 = map(int, probe.stdout.strip().split(","))
tw = a.tile_w
th = round(tw * h0 / w0 / 2) * 2
rows = math.ceil(len(eps) / a.cols)
inputs, chains, layout = [], [], []
fs = max(11, tw // 34)
for k, ep in enumerate(eps):
    meta = json.loads((ep / "meta.json").read_text())
    inputs += ["-i", str(ep / f"{a.camera}.mp4")]
    box_h = 3 * (fs + 3) + 6
    draw = [f"drawbox=x=0:y={th - box_h}:w={tw}:h={box_h}:color=black@0.6:t=fill"]
    for j, text in enumerate(label(meta)):
        color = "orange" if (j == 0 and not meta["success"]) else "white"
        draw.append(f"drawtext=text='{text}':x=5:y={th - box_h + 3 + j * (fs + 3)}:fontsize={fs}:fontcolor={color}")
    chains.append(f"[{k}:v]scale={tw}:{th},tpad=stop_mode=clone:stop_duration=30,{','.join(draw)}[v{k}]")
    layout.append(f"{(k % a.cols) * tw}_{(k // a.cols) * th}")
n = len(eps)
pad = []
if n < rows * a.cols:   # black tiles to fill the last row
    for k in range(n, rows * a.cols):
        chains.append(f"color=black:s={tw}x{th}:r=15[v{k}]")
        layout.append(f"{(k % a.cols) * tw}_{(k // a.cols) * th}")
    n = rows * a.cols
longest = max(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(ep / f"{a.camera}.mp4")], capture_output=True, text=True).stdout) for ep in eps)
graph = ";".join(chains) + ";" + "".join(f"[v{k}]" for k in range(n)) + \
    f"xstack=inputs={n}:layout={'|'.join(layout)},trim=duration={longest + 1:.1f}"
out = Path(a.out_dir) / f"{root.name}_{a.camera}_grid.mp4"
out.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", graph, "-r", "15", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "21", str(out)], check=True)
print(f"wrote {out} ({len(eps)} episodes, {rows}x{a.cols} tiles of {tw}x{th}, {longest:.1f} s)")
