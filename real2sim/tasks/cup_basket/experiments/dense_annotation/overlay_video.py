"""Review video of a densely annotated episode: the three camera views with the image-space labels drawn on them, and
a text panel with the labels of the current frame. This is the check that the labels line up with the pictures.

    head view     cup box (blue), basket box (orange), both hands' pad points and their path over the next second
    wrist views   cup and basket boxes, the hand points
    text panel    task, the program's step text, who holds the cup, motion phrase per arm, events as they happen,
                  the measured grasp, progress, the question-answer pair of the moment

Run inside the container (after annotate.py):
    /isaac-sim/python.sh real2sim/tasks/cup_basket/experiments/dense_annotation/overlay_video.py \
        --src data_local/sim_demos/<name> --episodes 0,1 --out data_local/dense_annotation/<name>
"""
import argparse
import json
import os
import textwrap

import cv2
import imageio.v3 as iio
import numpy as np

BLUE, ORANGE, GREEN, PINK, WHITE, GREY, YELLOW = (60, 140, 255), (255, 150, 40), (80, 220, 120), (255, 90, 200), (255, 255, 255), (150, 150, 150), (255, 220, 60)
PANEL_W = 560
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_box(img, box, colour, label):
    if box[0] < 0:
        return
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(img, label, (x1 + 2, max(12, y1 - 4)), FONT, 0.45, colour, 1, cv2.LINE_AA)


def draw_point(img, p, colour, label):
    if p[0] < 0:
        return
    c = (int(round(float(p[0]))), int(round(float(p[1]))))
    cv2.circle(img, c, 5, colour, -1); cv2.circle(img, c, 6, (0, 0, 0), 1)
    cv2.putText(img, label, (c[0] + 8, c[1] + 4), FONT, 0.45, colour, 1, cv2.LINE_AA)


def draw_trace(img, trace, colour):
    pts = [(int(round(float(u))), int(round(float(v)))) for u, v in trace if u >= 0]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, colour, 2, cv2.LINE_AA)


def put_lines(img, x, y, text, colour=WHITE, scale=0.5, width=58, gap=19):
    for line in textwrap.wrap(text, width) or [""]:
        cv2.putText(img, line, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)
        y += gap
    return y


def render(ep_dir, out_path):
    d = json.load(open(os.path.join(ep_dir, "dense.json"))); f = np.load(os.path.join(ep_dir, "dense_frames.npz"))
    cams = d["cameras"]
    vids = {k: iio.imread(os.path.join(ep_dir, c["file"])) for k, c in cams.items()}
    n = d["length"]
    seg_of = np.zeros(n, int)
    for j, s in enumerate(d["segments"]):
        seg_of[s["start"]:s["end"]] = j
    events = sorted([(v["frame"], k) for k, v in d["events"].items() if v], key=lambda x: x[0])
    qa = sorted(d["qa"], key=lambda x: x["frame"])
    g = d["grasp"]
    head_h = vids["cam_head"].shape[1]
    wrist_h = vids["cam_left_wrist"].shape[1]
    H = max(head_h, wrist_h) + 0
    H = H + (H % 2)
    frames = []
    for i in range(n):
        tiles = []
        for cname in ("cam_left_wrist", "cam_head", "cam_right_wrist"):
            img = np.ascontiguousarray(vids[cname][min(i, len(vids[cname]) - 1)])
            draw_box(img, f[f"{cname}.basket_box"][i], ORANGE, "basket")
            draw_box(img, f[f"{cname}.cup_box"][i], BLUE, "cup")
            if cname == "cam_head":
                draw_trace(img, f["cam_head.left_hand_trace"][i], GREEN); draw_trace(img, f["cam_head.right_hand_trace"][i], PINK)
            draw_point(img, f[f"{cname}.left_hand_px"][i], GREEN, "L"); draw_point(img, f[f"{cname}.right_hand_px"][i], PINK, "R")
            cv2.putText(img, cname.replace("cam_", "").replace("_", " "), (6, 16), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
            padded = np.zeros((H, img.shape[1], 3), np.uint8); padded[:img.shape[0]] = img
            tiles.append(padded)
        panel = np.full((H, PANEL_W, 3), 18, np.uint8)
        y = put_lines(panel, 10, 20, f"episode {d['episode']}  frame {i}/{n - 1}  t {i / d['fps']:.2f} s  " +
                      ("SUCCESS" if d["outcome"]["success"] else d["outcome"]["status"]), GREY, 0.45)
        seg = d["segments"][seg_of[i]]
        y = put_lines(panel, 10, y + 4, "STEP (from the program):", GREY, 0.42)
        y = put_lines(panel, 10, y, seg["text"], YELLOW, 0.52, 54, 20)
        y = put_lines(panel, 10, y + 4, f"CUP: {d['holders'][int(f['holder'][i])]}", BLUE, 0.5)
        y = put_lines(panel, 10, y + 2, "L arm: " + d["motion_vocab"][int(f["motion_left"][i])], GREEN, 0.46, 62)
        y = put_lines(panel, 10, y, "R arm: " + d["motion_vocab"][int(f["motion_right"][i])], PINK, 0.46, 62)
        past = [(fr, k) for fr, k in events if fr <= i]
        y = put_lines(panel, 10, y + 4, "EVENTS:", GREY, 0.42)
        for fr, k in past[-4:]:
            y = put_lines(panel, 10, y, f"{fr / d['fps']:5.2f} s  {k.replace('_', ' ')}", WHITE if i - fr > 8 else YELLOW, 0.44)
        if "left" in g and i >= g["left"]["frame"]:
            L = g["left"]
            y = put_lines(panel, 10, y + 4, f"LEFT GRASP (measured): {L['kind']}, {L['where']}, {L['side']} of the rim "
                          f"({L['side_deg']:.0f} deg), pad tips {L['pad_tips_below_rim_cm']:.1f} cm below the rim", GREEN, 0.44, 64)
        if "right" in g and i >= g["right"]["frame"]:
            R = g["right"]
            y = put_lines(panel, 10, y + 2, f"RIGHT GRASP (measured): {R['kind']}, {R['where']}, {R['height_cm']:.1f} cm above the "
                          f"cup's bottom", PINK, 0.44, 64)
        cur = [x for x in qa if x["frame"] <= i]
        if cur:
            x = cur[-1]
            y = put_lines(panel, 10, y + 4, f"Q ({x['t']:.1f} s): {x['question']}", GREY, 0.42, 66)
            y = put_lines(panel, 10, y, "A: " + json.dumps(x["answer"]), WHITE, 0.42, 66, 17)
        w = int((PANEL_W - 20) * float(f["progress"][i]))
        cv2.rectangle(panel, (10, H - 16), (PANEL_W - 10, H - 8), (60, 60, 60), -1); cv2.rectangle(panel, (10, H - 16), (10 + w, H - 8), YELLOW, -1)
        row = np.concatenate(tiles + [panel], axis=1)
        if row.shape[1] % 2:
            row = np.concatenate([row, np.zeros((H, 1, 3), np.uint8)], axis=1)
        frames.append(row)
    iio.imwrite(out_path, np.stack(frames), fps=d["fps"], codec="libx264", pixelformat="yuv420p", quality=7, macro_block_size=2)
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--episodes", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", default="", help="Frame numbers to also save as PNG for the first episode, e.g. 40,120,200.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for j, e in enumerate(int(x) for x in args.episodes.split(",")):
        out = os.path.join(args.out, f"dense_ep{e:04d}.mp4")
        frames = render(os.path.join(args.src, f"episode_{e:04d}"), out)
        print(f"[OVERLAY] {out} ({len(frames)} frames)", flush=True)
        if j == 0 and args.stills:
            for k in (int(x) for x in args.stills.split(",")):
                iio.imwrite(os.path.join(args.out, f"dense_ep{e:04d}_f{k:03d}.png"), frames[min(k, len(frames) - 1)])
    print("[OVERLAY] done", flush=True)


if __name__ == "__main__":
    main()
