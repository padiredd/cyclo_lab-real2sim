"""Does video compression of the policy images change what a block-pick DP does? (2026-11-18)

The DPs were trained on AV1-compressed 240x240 frames (LeRobot videos, crf 30, preset 12); the sim eval feeds raw
renders. Offline, on observations dumped by rollout_policy.py (DUMP_OBS=1): predict chunks with the raw images and with
the same images through an AV1 round trip (and a JPEG / blur for scale), same noise, and compare the predicted left-arm
motion and when the gripper closes. Host, lerobot-cyclo env (torch + PyAV with libsvtav1).

Usage: python compress_test.py <checkpoint dir> <obs_dump.npz> [--gpu 5]
"""
import argparse, io, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import av
import cv2
import numpy as np
import torch

from real2sim.common.policy.diffusion_model import OBS_STATE, normalize_state
from real2sim.common.policy.sampler import DDIMSampler


def av1_roundtrip(img, crf=30, preset=12):
    """(H, W, 3) uint8 RGB -> the same frame after a libsvtav1 encode/decode, as LeRobot stores videos."""
    buf = io.BytesIO()
    out = av.open(buf, mode="w", format="mp4")
    st = out.add_stream("libsvtav1", rate=15)
    st.width, st.height, st.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
    st.options = {"crf": str(crf), "preset": str(preset), "g": "2"}
    for frame in (av.VideoFrame.from_ndarray(img, format="rgb24"),):
        for p in st.encode(frame):
            out.mux(p)
    for p in st.encode():
        out.mux(p)
    out.close()
    buf.seek(0)
    inp = av.open(buf, mode="r")
    fr = next(inp.decode(video=0)).to_ndarray(format="rgb24")
    inp.close()
    return fr


def jpeg(img, q=40):
    ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint"); ap.add_argument("dump"); ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--draws", type=int, default=8)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(dev)
    s = DDIMSampler(a.checkpoint, num_steps=10, device=dev, ddpm=False)
    s.n_action_steps = s.horizon
    lo, hi = s.pre[f"{OBS_STATE}.min"], s.pre[f"{OBS_STATE}.max"]
    pins = tuple(int(i) for i in ((hi - lo) < 0.01).nonzero().squeeze(-1).tolist())
    d = np.load(a.dump)
    n_entries = len({k.split("_", 1)[0] for k in d.files})
    keys = list(s.cfg.image_features)
    variants = {"raw": lambda x: x, "av1": av1_roundtrip, "jpeg40": jpeg, "blur1": lambda x: cv2.GaussianBlur(x, (0, 0), 1.0)}
    for e in range(n_entries):
        state = torch.tensor(d[f"{e}_state"], dtype=torch.float32, device=dev)
        t = int(d[f"{e}_t"])
        B = len(state)
        preds = {}
        for name, fn in variants.items():
            ims = []
            for k in keys:
                arr = d[f"{e}_{k}"]
                arr = np.stack([fn(x) for x in arr])
                ims.append(s.normalize_image(k, torch.tensor(arr, device=dev)))
            st = normalize_state(state, s.pre, pinned=pins)
            cond = s.encode(s.make_batch(st, ims))
            g = torch.Generator(device=dev).manual_seed(0)
            out = []
            for _ in range(a.draws):
                x_t = torch.randn(B, *s.noise_shape, device=dev, generator=g)
                out.append(s.unnormalize(s.sample(cond, x_t)))
            preds[name] = torch.stack(out)          # (draws, B, H, 16)
        raw = preds["raw"]
        line = [f"t={t:3d}"]
        for name in ("av1", "jpeg40", "blur1"):
            dq = (preds[name][..., :7] - raw[..., :7]).abs().mean().item() * 1e3
            line.append(f"{name}: arm {dq:5.1f} mrad")
        spread = (raw[..., :7] - raw[..., :7].mean(0)).abs().mean().item() * 1e3
        close = lambda p: ((p[..., 7] > 0.5).float().argmax(-1).float() + 1000 * ((p[..., 7] > 0.5).sum(-1) == 0)).median().item()
        line.append(f"noise spread {spread:4.1f} mrad | close idx raw {close(raw):.0f} av1 {close(preds['av1']):.0f}")
        print("  ".join(line), flush=True)


if __name__ == "__main__":
    main()
