"""Per-episode buffers and files for the collector.

Each tick, add() appends one frame for every active env. save() writes one env's episode as
    <ep_dir>/obs.npz            state (T, 22), action (T, 16), timestamp (T,), cube_pose (T, 7), tcp_pose (T, 7),
                                tcp_target (T, 7), phase (T,)
    <ep_dir>/<camera>.mp4       one H.264 video per camera at the recording fps
    <ep_dir>/meta.json
"""
import json
import os

import imageio.v3 as iio
import numpy as np

ARRAYS = ("state", "action", "cube_pose", "tcp_pose", "tcp_target", "phase")


class EpisodeRecorder:
    def __init__(self, num_envs, camera_files, fps, arrays=ARRAYS):
        """camera_files: {image key: file name}, e.g. {"cam_left_wrist": "cam_left_wrist.mp4"};
        arrays: names of the per-tick arrays saved in obs.npz (default: the pick-cube set)."""
        self.n, self.camera_files, self.fps, self.arrays = num_envs, camera_files, fps, tuple(arrays)
        self.clear()

    def clear(self):
        self.buf = [{**{k: [] for k in self.arrays}, "images": {c: [] for c in self.camera_files}} for _ in range(self.n)]

    def add(self, env_ids, arrays, images):
        """env_ids: list of active env indices; arrays: {name: (len(env_ids), ...) numpy}; images: {key: (len, H, W, 3)}."""
        for j, i in enumerate(env_ids):
            b = self.buf[i]
            for k in self.arrays:
                b[k].append(arrays[k][j])
            for c in self.camera_files:
                b["images"][c].append(images[c][j])

    def length(self, i):
        return len(self.buf[i]["state"])

    def save(self, i, ep_dir, meta):
        os.makedirs(ep_dir, exist_ok=True)
        b = self.buf[i]
        T = self.length(i)
        np.savez_compressed(os.path.join(ep_dir, "obs.npz"),
                            timestamp=(np.arange(T) / self.fps).astype(np.float32),
                            **{k: np.stack(b[k]).astype(np.int8 if k == "phase" else np.float32) for k in self.arrays})
        for c, fname in self.camera_files.items():
            iio.imwrite(os.path.join(ep_dir, fname), np.stack(b["images"][c]), fps=self.fps, codec="libx264",
                        pixelformat="yuv420p", quality=9, macro_block_size=8)
        with open(os.path.join(ep_dir, "meta.json"), "w") as f:
            json.dump({**meta, "length": T, "fps": self.fps}, f, indent=1)
