"""Survey the real wrist-camera views across Omkar's ROBOTIS recordings, to see how consistent the real gripper's
place in the wrist image is (robot, URDF mount, calibration, gripper opening) before comparing it with the sim.

For each episode: robot type / serial / date, the URDF's camera and gripper mounts, the wrist camera intrinsics, the
gripper joint at the first frame (first /joint_states message), and in the first left/right wrist frame (240x424
portrait) the top row of the dark gripper-body band at the bottom and the top rows of the two fingertips.
Run (host): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/calibration/survey_real_wrist.py [per_dataset]
Output: real2sim/assets/real_gripper/calibration/real_wrist_survey/{survey.json, sheet_<cam>.png}, a table on stdout
"""
import io
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = "/mount/scratch4/omkar/datasets"
DATASETS = ("pick-blue-cylinder-left-arm", "pick-blue-cylinder-right-arm", "blue-cylinder-handover", "handover-play",
            "move-soft-toy-left", "put-blocks-in-bowl", "put-bread-in-pan")
OUT = os.path.join(HERE, "real_wrist_survey")
DARK = 45   # max(R, G, B) below this = black gripper (the navy rod / blue objects stay above it)


def first_frame(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True).stdout
    return Image.open(io.BytesIO(raw)).convert("RGB") if raw else None


def measure(im):
    """Band top row (median over columns away from the fingers) and fingertip top rows, portrait 240 x 424."""
    a = np.asarray(im).max(2) < DARK
    H, W = a.shape
    tops = []
    for c in range(70, W - 70, 10):
        r = H - 1
        while r >= 0 and a[r, c]:
            r -= 1
        tops.append(r + 1)
    tips = []
    for c0, c1 in ((0, 70), (W - 70, W)):
        rows = np.where(a[H // 2:, c0:c1].sum(1) > 3)[0]
        tips.append(int(H // 2 + rows.min()) if len(rows) else None)
    return int(np.median(tops)), tips


def gripper_q(mcap_path):
    with open(mcap_path, "rb") as f:
        for _, _, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=["/joint_states"]):
            d = dict(zip(msg.name, msg.position))
            return {k: round(float(d[k]), 3) for k in ("gripper_l_joint1", "gripper_r_joint1") if k in d}
    return {}


def mounts(urdf):
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        if j.get("name") in ("camera_l_joint", "camera_r_joint", "gripper_l_joint", "gripper_r_joint"):
            o = j.find("origin")
            out[j.get("name")] = f"{o.get('xyz')} | {o.get('rpy')}"
    return out


def main():
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    os.makedirs(OUT, exist_ok=True)
    rows, thumbs = [], {"cam_left_wrist": [], "cam_right_wrist": []}
    for ds in DATASETS:
        raw = os.path.join(ROOT, ds, "raw")
        eps = sorted((e for e in os.listdir(raw) if e.isdigit()), key=int)
        for e in eps[:: max(1, len(eps) // per)][:per]:
            d = os.path.join(raw, e)
            info = json.load(open(os.path.join(d, "episode_info.json")))
            row = dict(dataset=ds, ep=int(e), robot=info.get("robot_type"), serial=info.get("device_serial"),
                       date=info.get("timestamp", "")[:10], mounts=mounts(os.path.join(d, "robot.urdf")),
                       q=gripper_q(os.path.join(d, f"{e}_0.mcap")))
            for cam in thumbs:
                k = yaml.safe_load(open(os.path.join(d, "camera_info", f"{cam}.yaml")))["k"]
                row[cam + "_K"] = [round(k[0], 1), round(k[4], 1), round(k[2], 1), round(k[5], 1)]
                im = first_frame(os.path.join(d, "videos", f"{e}_0", f"{cam}.mp4"))
                if im is None:
                    continue
                band, tips = measure(im)
                row[cam] = dict(size=im.size, band_top=band, band_px=im.size[1] - band, tip_tops=tips)
                thumbs[cam].append((f"{ds[:22]} {e} q{row['q'].get('gripper_' + cam[4] + '_joint1', '?')}", im))
            rows.append(row)
            lw, rw = row.get("cam_left_wrist", {}), row.get("cam_right_wrist", {})
            print(f"{ds:30s} ep {e:>3s} {row['robot']} {row['serial']} {row['date']} q {row['q']}  "
                  f"L band {lw.get('band_px')} tips {lw.get('tip_tops')}  R band {rw.get('band_px')} tips {rw.get('tip_tops')}")
    json.dump(rows, open(os.path.join(OUT, "survey.json"), "w"), indent=1)
    for cam, ims in thumbs.items():
        n = len(ims)
        cols = 7
        sheet = Image.new("RGB", (cols * 250, ((n + cols - 1) // cols) * 450), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (t, im) in enumerate(ims):
            x, y = (i % cols) * 250, (i // cols) * 450
            sheet.paste(im.resize((240, 424)), (x, y + 20))
            dr.text((x + 2, y + 4), t, fill="black")
        sheet.save(os.path.join(OUT, f"sheet_{cam}.png"))
    print("[SURVEY] done", OUT)


if __name__ == "__main__":
    main()
