"""Static preview of the backdrop: one env per variant (env 0 without the backdrop), robot at the yaml start, block at
the sampling centre. Saves every env's head and left wrist image and measures:
  - tone response: the "ramp" variant's rendered grey vs its texture value (0..255 from the image's left to right edge),
    on the backdrop pixels; fit_tone_lut.py inverts it;
  - backdrop mask: the "magenta" variant's pixels;
  - table unchanged: mean |difference| to env 0 outside the mask, per variant (should be ~0);
  - match to the photo: mean |difference| between each real variant's backdrop pixels and its source image.
Run: real2sim/run.sh --gpu 4 --name preview_backdrop real2sim/assets/surroundings/preview_backdrop.py [--scale S]
Output: real2sim/assets/surroundings/preview/ (images.npz, stats.json).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--scale", type=float, help="Override SurroundingsConfig.emissive_scale.")
p.add_argument("--out", default=os.path.join(HERE, "preview"))
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np
import torch
from PIL import Image

from real2sim.common.collect_config import BoardConfig, CollectConfig, SurroundingsConfig
from real2sim.common.scene import PickCubeScene

cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
cfg.scene.surroundings = SurroundingsConfig(p_texture=0.0)   # real backgrounds only
if a.scale is not None:
    cfg.scene.surroundings.emissive_scale = a.scale
index = json.load(open(os.path.join(cfg.scene.surroundings.baked_dir, "variants.json")))["variants"]
names = [None] + sorted(index)
scene = PickCubeScene(len(names), "cuda:0", cfg.cube, cfg.scene)
n = scene.num_envs
scene.reset(torch.tensor([[*cfg.sampling.centre, 0.0]] * n, device=scene.device))
scene.randomizers["backdrop"].show_real(range(n), names)
for _ in range(30):
    scene.step()

head = scene.head_image().cpu().numpy()
wrist = scene.wrist_images()["observation.images.rgb.cam_left_wrist"].cpu().numpy()
os.makedirs(a.out, exist_ok=True)
np.savez_compressed(os.path.join(a.out, "images.npz"), head=head, wrist=wrist, names=np.array([str(x) for x in names]))

idx = {name: i for i, name in enumerate(names)}
mag = head[idx["magenta"]].astype(int)
mask = (mag[..., 0] > 180) & (mag[..., 1] < 90) & (mag[..., 2] > 180)
ramp_in = np.broadcast_to(np.linspace(0, 255, head.shape[2])[None, :], mask.shape)[mask]
ramp_out = head[idx["ramp"]].astype(float).mean(-1)[mask]
response = [[lo, round(float(np.median(ramp_out[(ramp_in >= lo) & (ramp_in < lo + 8)])), 1)]
            for lo in range(0, 256, 8) if ((ramp_in >= lo) & (ramp_in < lo + 8)).any()]
base = head[0].astype(float)
stats = {"emissive_scale": cfg.scene.surroundings.emissive_scale, "backdrop_pixels": int(mask.sum()),
         "ramp_response": response, "variants": {}}
print(f"[PROBE] backdrop covers {mask.sum()} of {mask.size} head pixels")
print(f"[PROBE] ramp response (texture bin start, rendered median): {response}")
for name in names[1:]:
    img = head[idx[name]].astype(float)
    table_diff = np.abs(img - base)[~mask].mean()
    entry = {"table_mean_abs_diff": round(float(table_diff), 2)}
    if index[name]["kind"] == "real":
        photo = np.asarray(Image.open(index[name]["source"]).convert("RGB")).astype(float)
        entry["photo_mean_abs_diff"] = round(float(np.abs(img - photo)[mask].mean()), 1)
        entry["photo_mean"] = round(float(photo[mask].mean()), 1)
        entry["render_mean"] = round(float(img[mask].mean()), 1)
    stats["variants"][name] = entry
    print(f"[PROBE] {name}: {entry}")
json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
print("[PROBE] done")
