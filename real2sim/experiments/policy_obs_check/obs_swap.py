"""Why do the CaP-trained block-pick DPs fail in sim but work on the robot? Offline checks on the policy itself (2026-11-18).

1. Training data: the policy's chunk predicted from a training frame (3 images + state) vs the demo's own next actions.
2. Same block, sim vs training: for each sim episode (rollout_policy.py DUMP_OBS=1 dump, first chunk call), the training
   episode whose first head frame shows the block at the nearest pixel; predict from the sim frame and from the training
   frame, compare both with that demo's actions.
3. Swaps: sim images + training state, training images + sim state, and one camera at a time from the other source.

Host, lerobot-cyclo env (torch + PyAV). Usage:
    python obs_swap.py <checkpoint> <LeRobot dataset dir (data/, meta/, videos/ file-000)> <obs_dump.npz> [--gpu 5]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import av
import cv2
import numpy as np
import pandas as pd
import torch

from real2sim.common.policy.diffusion_model import OBS_STATE, normalize_state
from real2sim.common.policy.sampler import DDIMSampler

CAMS = ["observation.images.rgb.cam_left_wrist", "observation.images.rgb.cam_right_wrist",
        "observation.images.rgb.cam_left_head"]
IGNORED = tuple(range(8, 22))            # as the robot's deploy patch: idle right arm, head, lift, odometry


def decode_frames(path, wanted):
    """{frame index in the file: (240, 240, 3) RGB} for the wanted frame indices (decodes the file once)."""
    wanted, out = set(wanted), {}
    c = av.open(path)
    for i, f in enumerate(c.decode(video=0)):
        if i in wanted:
            out[i] = f.to_ndarray(format="rgb24")
            if len(out) == len(wanted):
                break
    c.close()
    return out


def block_px(img):
    """Centroid (u, v) of the lime / yellow-green block in a 240x240 RGB head frame, or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 22) & (hsv[..., 0] <= 50) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 80)).astype(np.uint8)
    m[:100] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cen[k] if st[k, cv2.CC_STAT_AREA] >= 6 else None


class Policy:
    def __init__(self, ckpt, dev):
        self.s = DDIMSampler(ckpt, num_steps=10, device=dev, ddpm=False)
        self.s.n_action_steps = self.s.horizon
        lo, hi = self.s.pre[f"{OBS_STATE}.min"], self.s.pre[f"{OBS_STATE}.max"]
        self.pins = tuple(sorted(set(int(i) for i in ((hi - lo) < 0.01).nonzero().squeeze(-1).tolist()) | set(IGNORED)))
        self.dev = dev

    @torch.no_grad()
    def predict(self, state, images, draws=8, seed=0):
        """state (B, 22) raw, images {cam: (B, 240, 240, 3) uint8} -> (draws, B, H, 16) raw chunks."""
        st = normalize_state(torch.tensor(state, dtype=torch.float32, device=self.dev), self.s.pre, pinned=self.pins)
        ims = [self.s.normalize_image(k, torch.tensor(images[k], device=self.dev)) for k in self.s.cfg.image_features]
        cond = self.s.encode(self.s.make_batch(st, ims))
        g = torch.Generator(device=self.dev).manual_seed(seed)
        out = [self.s.unnormalize(self.s.sample(cond, torch.randn(len(st), *self.s.noise_shape, device=self.dev, generator=g)))
               for _ in range(draws)]
        return torch.stack(out).cpu().numpy()


def err_mrad(pred, demo, n=32):
    """Mean |pred - demo| over the left arm's 7 joints and the first n steps (mrad), averaged over draws."""
    n = min(n, demo.shape[-2])
    return 1e3 * np.abs(pred[..., :n, :7] - demo[None, ..., :n, :7]).mean(axis=(0, -1, -2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint"); ap.add_argument("dataset"); ap.add_argument("dump")
    ap.add_argument("--gpu", type=int, default=5); ap.add_argument("--episodes", type=int, default=120)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    pol = Policy(a.checkpoint, dev)
    D = a.dataset
    df = pd.read_parquet(f"{D}/data/chunk-000/file-000.parquet", columns=["episode_index", "frame_index", "action", "observation.state"])
    A, S = np.stack(df["action"].values), np.stack(df["observation.state"].values)
    epi, fri = df["episode_index"].values, df["frame_index"].values
    meta = pd.read_parquet(f"{D}/meta/episodes/chunk-000/file-000.parquet")
    head_file = meta[f"videos/{CAMS[2]}/file_index"].values
    eps = [int(e) for e in meta["episode_index"].values[:450] if all(meta.loc[meta.episode_index == e, f"videos/{c}/file_index"].item() == 0 for c in CAMS)]
    print(f"{len(eps)} episodes in video file 0 of all three cameras", flush=True)

    # frames to decode: t = 0 for all those episodes (matching), t = 0/32/64/96 for the first a.episodes (check 1)
    T = (0, 32, 64, 96)
    want = {c: {} for c in CAMS}
    for e in eps:
        row = meta[meta.episode_index == e].iloc[0]
        L = int(row["length"])
        for t in (T if e in eps[:a.episodes] else (0,)):
            if t + 32 > L:
                continue
            for c in CAMS:
                fi = int(round(row[f"videos/{c}/from_timestamp"] * 15)) + t
                want[c][fi] = (e, t)
    frames = {c: decode_frames(f"{D}/videos/{c}/chunk-000/file-000.mp4", want[c].keys()) for c in CAMS}
    samples = {}
    for c in CAMS:
        for fi, (e, t) in want[c].items():
            samples.setdefault((e, t), {})[c] = frames[c].get(fi)
    def demo_slice(e, t):
        m = epi == e
        return S[m][t], A[m][t:t + 64]

    # ---- 1. the policy on its training frames
    print("\n1) training frames -> predicted chunk vs the demo's next 32 actions (left arm, mrad):", flush=True)
    for t in T:
        keys = [(e, t) for e in eps[:a.episodes] if (e, t) in samples and all(v is not None for v in samples[(e, t)].values())]
        st = np.stack([demo_slice(e, t)[0] for e, _ in keys])
        ims = {c: np.stack([samples[k][c] for k in keys]) for c in CAMS}
        demo = np.stack([demo_slice(e, t)[1][:32] for e, _ in keys])
        p = pol.predict(st, ims)
        print(f"   t={t:3d}: n={len(keys)}  error median {np.median(err_mrad(p, demo)):.1f}  p90 {np.percentile(err_mrad(p, demo), 90):.1f}", flush=True)

    # ---- 2./3. sim episodes matched to training episodes by the block's head-image pixel
    d = np.load(a.dump)
    sim_state = d["0_state"]
    sim_ims = {c: d[f"0_{c}"] for c in CAMS}
    train_px = {e: block_px(samples[(e, 0)][CAMS[2]]) for e in eps if (e, 0) in samples}
    train_px = {e: p for e, p in train_px.items() if p is not None}
    print(f"\n2) {len(train_px)} training episodes with the block found in the first head frame", flush=True)
    rows = []
    for i in range(len(sim_state)):
        sp = block_px(sim_ims[CAMS[2]][i])
        if sp is None:
            continue
        e = min(train_px, key=lambda k: np.hypot(*(train_px[k] - sp)))
        rows.append((i, e, float(np.hypot(*(train_px[e] - sp)))))
    print("   sim ep -> training ep (block pixel distance):", [(i, e, round(dd, 1)) for i, e, dd in rows], flush=True)
    idx = [i for i, _, _ in rows]; teps = [e for _, e, _ in rows]
    t_state = np.stack([demo_slice(e, 0)[0] for e in teps]); demo = np.stack([demo_slice(e, 0)[1][:32] for e in teps])
    t_ims = {c: np.stack([samples[(e, 0)][c] for e in teps]) for c in CAMS}
    s_state = sim_state[idx]; s_ims = {c: sim_ims[c][idx] for c in CAMS}
    cases = {"training images + training state": (t_state, t_ims),
             "sim images + sim state": (s_state, s_ims),
             "sim images + training state": (t_state, s_ims),
             "training images + sim state": (s_state, t_ims)}
    for c in CAMS:
        cases[f"training, but sim {c.split('.')[-1]}"] = (t_state, {**t_ims, c: s_ims[c]})
        cases[f"sim, but training {c.split('.')[-1]}"] = (s_state, {**s_ims, c: t_ims[c]})
    print("\n3) predicted chunk vs the matched demo's first 32 actions (left arm, mrad):", flush=True)
    for name, (st, ims) in cases.items():
        e = err_mrad(pol.predict(st, ims), demo)
        print(f"   {name:45s} median {np.median(e):6.1f}   per episode {np.round(e).astype(int).tolist()}", flush=True)


if __name__ == "__main__":
    main()
