"""The real-matched look for any scene: lights, materials, lens and camera mounts fitted to the real frames
(real2sim/replay_test/look/README.md), plus each camera's image pipeline on the frames that leave the sim.

    look = RealLook(env_prim_paths, "real2sim/assets/real_look/look.json", device)   # once, after the env is built
    img = look.image("cam_left_wrist", rgb)      # (N, H, W, 3) uint8 as shown (wrist images already turned to portrait)

The look file is a look dict (common/look_apply.py). Entries for prims a scene does not have (another task's objects,
another robot's cameras) are skipped. "post" holds per camera: lens distortion (wrist cameras), the colour response
(a 3x3 matrix in linear light, then a quadratic per channel), the camera's automatic exposure, optional blur. Import only after the Isaac Sim app is
launched.
"""
import json
import pathlib

import numpy as np
import torch

from real2sim.common.look_apply import LookState
from real2sim.common.look_post import REAL_CAMERAS, distort_maps

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_LOOK = "real2sim/assets/real_look/look.json"
# scene sensor name -> real camera name (the keys of the look's "post")
SENSOR_TO_REAL = {"head_cam": "cam_left_head", "left_wrist_cam": "cam_left_wrist", "right_wrist_cam": "cam_right_wrist"}


def _srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


class CameraPost:
    """One camera's pipeline on a batch of renders, on the GPU. The colour fit is stored for BGR images (it was made
    on OpenCV images); the scenes hand RGB, so the channels are swapped here."""

    def __init__(self, cam, post, device):
        self.cam, self.post = cam, post or {}
        c = REAL_CAMERAS[cam]
        self.rot = c["rot90"]
        self.grid = None
        if self.post.get("distort") and c["D"]:
            mx, my = distort_maps(cam)                     # ideal pinhole pixel of every real (distorted) pixel
            w, h = c["size"]
            g = np.stack([2 * mx / (w - 1) - 1, 2 * my / (h - 1) - 1], -1)
            self.grid = torch.tensor(g, dtype=torch.float32, device=device)[None]
        color = self.post.get("color") or {}
        self.matrix = self.coef = None
        if "matrix" in color:
            m = np.asarray(color["matrix"], np.float32)
            assert np.abs(m[:, 3]).max() < 1e-6, "colour matrices with an offset are not supported here"
            self.matrix = torch.tensor(m[::-1, :3][:, ::-1].copy(), device=device)      # BGR -> RGB
        if "coef" in color:
            self.coef = torch.tensor(np.asarray(color["coef"], np.float32)[::-1].copy(), device=device)  # (3, k)
        self.ae = self.post.get("auto_exposure")
        self.blur = float(self.post.get("blur_sigma") or 0.0)

    def warp(self, x, mode="bilinear"):
        """Lens distortion on (N, C, H, W) float images as shown (wrist: portrait)."""
        if self.grid is None:
            return x
        x = torch.rot90(x, k=-self.rot, dims=(2, 3))
        x = torch.nn.functional.grid_sample(x, self.grid.expand(x.shape[0], -1, -1, -1), mode=mode,
                                            padding_mode="border", align_corners=True)
        return torch.rot90(x, k=self.rot, dims=(2, 3))

    def __call__(self, rgb):
        if not self.post:
            return rgb
        x = self.warp(rgb.permute(0, 3, 1, 2).float() / 255.0)
        if self.matrix is not None:
            lin = torch.einsum("ij,njhw->nihw", self.matrix, _srgb_to_linear(x))
            x = _linear_to_srgb(lin.clamp(min=0.0))
        if self.coef is not None:
            x = x.clamp(0.0, 1.0)
            x = sum(self.coef[None, :, k, None, None] * x ** k for k in range(self.coef.shape[1]))
        if self.ae:                           # the real camera's automatic exposure (look_post.exposure_gain)
            lin = _srgb_to_linear(x.clamp(0.0, 1.0))
            lo, hi = self.ae.get("range", (0.5, 2.5))
            gain = (self.ae["target"] / lin.mean(dim=(1, 2, 3)).clamp(min=1e-4)) ** self.ae["strength"]
            x = _linear_to_srgb((gain.clamp(lo, hi)[:, None, None, None] * lin).clamp(0.0, 1.0))
        if self.blur > 0:
            r = max(1, int(round(2.5 * self.blur)))
            k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2 / (2 * self.blur ** 2))
            k = (k / k.sum())[None, None]
            n, c, h, w = x.shape
            x = torch.nn.functional.pad(x.reshape(n * c, 1, h, w), (r, r, r, r), mode="replicate")
            x = torch.nn.functional.conv2d(torch.nn.functional.conv2d(x, k[..., None]), k[:, :, None]).reshape(n, c, h, w)
        return (x.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).permute(0, 2, 3, 1)


class RealLook:
    def __init__(self, env_paths, look_path=DEFAULT_LOOK, device="cuda:0", only=None):
        """only: apply just these keys of the look to the scene (e.g. ("attrs", "hide", "boxes") = cameras and table
        for the silhouette fits, which do not need the lights and textures); the image pipeline is always available."""
        path = pathlib.Path(look_path)
        self.look = json.loads((path if path.is_absolute() else REPO / path).read_text())
        if only is not None:
            self.look = {k: v for k, v in self.look.items() if k in only or k == "post"}
        self.state = LookState(env_paths, strict=False)
        self.state.apply(self.look)
        post = self.look.get("post") or {}
        self.posts = {cam: CameraPost(cam, post.get(cam), device) for cam in REAL_CAMERAS}

    def mask(self, cam, m):
        """(N, H, W) bool sim masks -> the same through the camera's lens distortion."""
        return self.posts[SENSOR_TO_REAL.get(cam, cam)].warp(m[:, None].float(), mode="nearest")[:, 0] > 0.5

    def image(self, cam, rgb):
        """cam: real camera name ("cam_left_head" / "cam_left_wrist" / "cam_right_wrist") or scene sensor name."""
        return self.posts[SENSOR_TO_REAL.get(cam, cam)](rgb)
