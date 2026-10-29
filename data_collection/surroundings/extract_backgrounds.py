"""Clean images of the real lab background as seen by the fixed head camera, for the sim backdrop textures.

The head (and lift) joints never move in the real recordings, so every frame of a session shows the same lab around
the table; only the arms and the object move. A per-pixel median over frames sampled from many episodes removes
what moves. The arms, however, sit at their start pose for a large part of each episode, so where they rest the plain
median still shows them. The second image ("noarm") takes the median only over the samples that are not arm-black,
falling back to the plain median where too few such samples exist (e.g. a black monitor that is always dark).

Run on the host with the system python (it has numpy + PIL), from the repo root:
    /usr/bin/python3 data_collection/surroundings/extract_backgrounds.py \
        --session right_armx2=data_local/pick-blue-cylinder-right-armx2 \
        --session left_arm=data_local/pick-blue-cylinder-left-arm --out data_local/backgrounds

Writes per session and head camera (cam_left_head, cam_right_head) into <out>/<session>/:
    <cam>_median.png        plain per-pixel median
    <cam>_median_noarm.png  median over the non-arm samples
    <cam>_dark_fraction.png how often each pixel was arm-black (white = always)
    info.json               videos and frame counts used, thresholds
and <out>/contact_sheet.png with one row per session (median | noarm | dark fraction, left head camera).
"""

import argparse
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

HEIGHT, WIDTH = 376, 672        # real ZED head camera (camera_info yaml)
CAMERAS = ("cam_left_head", "cam_right_head")
DARK_LEVEL = 35                 # grey level below which a pixel counts as arm-black (arms measure 4-30 in the head videos)
MIN_CLEAN_FRACTION = 0.15       # use the non-arm median only where at least this share of the samples is not dark
ROW_CHUNK = 32                  # rows per median chunk, to bound memory


def sample_frames(video: Path, n: int) -> np.ndarray:
    """n frames spread evenly over the video, (n, H, W, 3) uint8."""
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True).stdout)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={n / duration:.6f},scale={WIDTH}:{HEIGHT}",
         "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def backgrounds(frames: np.ndarray):
    """Plain median, non-arm median and dark fraction of a (N, H, W, 3) uint8 stack."""
    median = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    noarm = np.empty_like(median)
    dark_fraction = np.empty((HEIGHT, WIDTH), np.float32)
    for r0 in range(0, HEIGHT, ROW_CHUNK):
        chunk = frames[:, r0:r0 + ROW_CHUNK].astype(np.float32)
        median[r0:r0 + ROW_CHUNK] = np.median(chunk, axis=0).round().astype(np.uint8)
        dark = chunk.mean(axis=3) < DARK_LEVEL                                  # (N, rows, W)
        dark_fraction[r0:r0 + ROW_CHUNK] = dark.mean(axis=0)
        clean = np.where(dark[..., None], np.nan, chunk)
        with warnings.catch_warnings():                                        # all-NaN pixels are replaced below
            warnings.simplefilter("ignore", RuntimeWarning)
            clean_median = np.nanmedian(clean, axis=0)
        use_clean = (1.0 - dark.mean(axis=0) >= MIN_CLEAN_FRACTION)[..., None]
        noarm[r0:r0 + ROW_CHUNK] = np.where(use_clean, clean_median, median[r0:r0 + ROW_CHUNK]).round().astype(np.uint8)
    return median, noarm, dark_fraction


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", action="append", required=True, metavar="NAME=DIR",
                        help="a recording session: name and the dataset folder holding <ep>/videos/<ep>_0/cam_*_head.mp4")
    parser.add_argument("--out", default="data_local/backgrounds")
    parser.add_argument("--frames", type=int, default=24, help="frames sampled per video")
    args = parser.parse_args()

    out = Path(args.out)
    sheet_rows = []
    for spec in args.session:
        name, folder = spec.split("=", 1)
        session_dir = out / name
        session_dir.mkdir(parents=True, exist_ok=True)
        info = {"source": folder, "frames_per_video": args.frames, "dark_level": DARK_LEVEL,
                "min_clean_fraction": MIN_CLEAN_FRACTION, "cameras": {}}
        for cam in CAMERAS:
            videos = sorted(Path(folder).glob(f"*/videos/*/{cam}.mp4"))
            if not videos:
                print(f"[{name}] no {cam} videos in {folder}")
                continue
            frames = np.concatenate([sample_frames(v, args.frames) for v in videos])
            median, noarm, dark_fraction = backgrounds(frames)
            Image.fromarray(median).save(session_dir / f"{cam}_median.png")
            Image.fromarray(noarm).save(session_dir / f"{cam}_median_noarm.png")
            Image.fromarray((dark_fraction * 255).round().astype(np.uint8)).save(session_dir / f"{cam}_dark_fraction.png")
            info["cameras"][cam] = {"videos": [str(v) for v in videos], "frames": int(len(frames))}
            print(f"[{name}] {cam}: {len(videos)} videos, {len(frames)} frames")
            if cam == "cam_left_head":
                dark_rgb = np.repeat((dark_fraction * 255).round().astype(np.uint8)[..., None], 3, axis=2)
                sheet_rows.append(np.concatenate([median, noarm, dark_rgb], axis=1))
        (session_dir / "info.json").write_text(json.dumps(info, indent=2))
    if sheet_rows:
        Image.fromarray(np.concatenate(sheet_rows, axis=0)).save(out / "contact_sheet.png")
        print(f"contact sheet: {out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
