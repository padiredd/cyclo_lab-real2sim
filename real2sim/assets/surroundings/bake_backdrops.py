"""Bake the backdrop textures: project each real background image (extract_backgrounds.py) from the sim head camera onto
the backdrop surfaces (geometry.py), so that the head camera renders the real lab around the table.

For every texel, its 3D point on the surface is projected through the sim head camera (head_camera.json, from
probe_head_pose.py) and the real image is sampled there (bilinear; points outside the image take the nearest edge pixel).
The sim intrinsics are used on purpose: the pasted background then lands on the same pixels as in the real image. The
right-lens images are pasted from the left-lens pose too, so they come out shifted by the stereo disparity (~7 px at 3 m),
a small extra variation. Two calibration variants are baked from synthetic "photos" the same way: "ramp" (grey 0..255
from the image's left to right edge, to measure how the renderer maps texture values to pixels) and "magenta" (the mask
of the backdrop pixels). Both carry +-3 grey levels of noise: perfectly flat PNGs did not render (they kept the old texture).
With --lut (fit_tone_lut.py), the real images are passed through the inverse of that mapping first, so the render
reproduces the photo's pixel values.

Run on the host from the repo root:
    /usr/bin/python3 real2sim/assets/surroundings/bake_backdrops.py
Writes data_local/backgrounds/baked/<variant>/<surface>.png and data_local/backgrounds/baked/variants.json.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
from real2sim.common.collect_config import SurroundingsConfig  # noqa: E402
from real2sim.assets.surroundings.geometry import surfaces  # noqa: E402



def calibration_photos(h, w, seed=0):
    noise = np.random.default_rng(seed).integers(-3, 4, (h, w, 3))
    ramp = np.repeat(np.linspace(0, 255, w)[None, :, None], 3, axis=2) + noise
    magenta = np.array([250, 5, 250])[None, None, :] + noise
    return {"ramp": np.clip(ramp, 0, 255).astype(np.uint8), "magenta": np.clip(magenta, 0, 255).astype(np.uint8)}


def texel_points(origin, edge_s, edge_t, size):
    """(H, W, 3) env-frame points at the texel centres; row 0 is the top of the image (t = 1)."""
    w, h = size
    s = (np.arange(w) + 0.5) / w
    t = 1.0 - (np.arange(h) + 0.5) / h
    o, es, et = (np.asarray(v, np.float64) for v in (origin, edge_s, edge_t))
    return o + s[None, :, None] * es + t[:, None, None] * et


def project(points, cam):
    """Pixel coordinates (u, v) of env-frame points; points behind the camera get v = +inf (bottom edge)."""
    pc = (points - np.asarray(cam["pos_env"])) @ np.asarray(cam["R_ros"])     # camera frame: rows are R^T (p - c)
    K = np.asarray(cam["K"])
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[..., 0] / z + K[0, 2]
        v = K[1, 1] * pc[..., 1] / z + K[1, 2]
    behind = z <= 1e-6
    u[behind], v[behind] = K[0, 2], np.inf
    return u, v


def sample(image, u, v):
    """Bilinear sample of an (H, W, 3) uint8 image at (u, v) pixel centres, clamped to the image."""
    h, w = image.shape[:2]
    x = np.clip(u - 0.5, 0, w - 1)
    y = np.clip(v - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    img = image.astype(np.float32)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backgrounds", default="data_local/backgrounds", help="extract_backgrounds.py output")
    parser.add_argument("--camera", default=str(HERE / "head_camera.json"))
    parser.add_argument("--lut", help="tone_lut.json from fit_tone_lut.py, applied to the real images")
    args = parser.parse_args()

    cfg = SurroundingsConfig()
    cam = json.loads(Path(args.camera).read_text())
    out = Path(cfg.baked_dir)
    geo = surfaces(cfg)
    lut = np.asarray(json.loads(Path(args.lut).read_text())["lut"], np.uint8) if args.lut else None
    photos = {}
    for img_path in sorted(Path(args.backgrounds).glob("*/cam_*_head_median_noarm.png")):
        name = f"{img_path.parent.name}_{img_path.name.split('_median')[0].replace('cam_', '').replace('_head', '')}"
        image = np.asarray(Image.open(img_path).convert("RGB"))
        assert image.shape[:2] == (cam["height"], cam["width"]), img_path
        photos[name] = (lut[image] if lut is not None else image,
                        {"kind": "real", "source": str(img_path), "lut": args.lut})
    for name, image in calibration_photos(cam["height"], cam["width"]).items():
        photos[name] = (image, {"kind": "calibration"})
    variants = {}
    for name, (image, info) in photos.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        for surf, (o, es, et, size) in geo.items():
            u, v = project(texel_points(o, es, et, size), cam)
            Image.fromarray(sample(image, u, v)).save(out / name / f"{surf}.png")
        variants[name] = info
        print(f"baked {name}")
    (out / "variants.json").write_text(json.dumps(
        {"camera": cam, "surfaces": {k: {"origin": v[0], "edge_s": v[1], "edge_t": v[2], "px": v[3]} for k, v in geo.items()},
         "variants": variants}, indent=1))
    print(f"{len(variants)} variants in {out}")


if __name__ == "__main__":
    main()
