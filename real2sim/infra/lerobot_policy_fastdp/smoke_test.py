"""Smoke test of both policies on a real LeRobot set, CPU, small batch (the full-size DP network):
loss + backward + optimizer step + update(), predict_action_chunk at several step counts, select_action, and a
save_pretrained / from_pretrained round trip that must reproduce the same actions. dpcm uses a randomly initialised DP
saved to a temp dir as its teacher.

    PYTHONPATH=real2sim/infra/lerobot_policy_fastdp/src $LEROBOT_ENV/bin/python real2sim/infra/lerobot_policy_fastdp/smoke_test.py \
        data_local/lerobot/yellow-block-throw-bowl-left-arm-715 [--device cpu]
"""
import argparse
import tempfile
import time

import torch

import lerobot_policy_fastdp  # noqa: F401  (registers dpflow / dpcm)
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.factory import get_policy_class, make_policy, make_pre_post_processors
from lerobot_policy_fastdp import DPCMConfig, DPFlowConfig

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
torch.manual_seed(0)
meta = LeRobotDatasetMetadata("local/smoke", root=a.root)
COMMON = dict(device=a.device, n_obs_steps=1, horizon=64, n_action_steps=32, drop_n_last_frames=7)


def batch_of(cfg, n=2):
    ds = LeRobotDataset("local/smoke", root=a.root, delta_timestamps=resolve_delta_timestamps(cfg, meta), episodes=[0, 1])
    dl = torch.utils.data.DataLoader(ds, batch_size=n, shuffle=True)
    return next(iter(dl))


def check(cfg, steps_list):
    policy = make_policy(cfg, ds_meta=meta)
    pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    raw = batch_of(cfg)
    b = pre(raw)
    policy.train()
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4)
    for i in range(2):
        t0 = time.time()
        loss, _ = policy.forward(b)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if hasattr(policy, "update"):
            policy.update()
        print(f"[{cfg.type}] step {i}: loss {loss.item():.4f} ({time.time() - t0:.1f} s)", flush=True)
    policy.eval()
    obs = {k: v for k, v in b.items() if k.startswith("observation.")}
    obs = {k: (v[:, 0] if v.ndim >= 3 and k == "observation.state" else v) for k, v in obs.items()}
    for n in steps_list:
        policy.reset()
        noise = torch.randn(2, cfg.horizon, cfg.action_feature.shape[0], generator=torch.Generator().manual_seed(1))
        t0 = time.time()
        with torch.no_grad():
            batch = dict(obs)
            for key in cfg.image_features:
                if batch[key].ndim == 4:
                    batch[key] = batch[key].unsqueeze(1)
            batch["observation.images"] = torch.stack([batch[key] for key in cfg.image_features], dim=-4)
            batch["observation.state"] = batch["observation.state"].unsqueeze(1)
            gc = policy.diffusion._prepare_global_conditioning(batch)
            act = policy.diffusion.conditional_sample(2, global_cond=gc, noise=noise.to(a.device), num_steps=n)
        print(f"[{cfg.type}] {n} step(s): chunk {tuple(act.shape)}, range [{act.min():.2f}, {act.max():.2f}], "
              f"{1000 * (time.time() - t0):.0f} ms on {a.device}", flush=True)
    policy.reset()
    single = {k: v[:1] for k, v in obs.items()}
    act = policy.select_action(dict(single))
    print(f"[{cfg.type}] select_action -> {tuple(post(act).shape)} (unnormalized)", flush=True)
    with tempfile.TemporaryDirectory() as d:
        policy.save_pretrained(d)
        cls = get_policy_class(cfg.type)
        p2 = cls.from_pretrained(d).to(a.device).eval()
        policy.reset(); p2.reset()
        g = torch.Generator().manual_seed(3)
        noise = torch.randn(1, cfg.horizon, cfg.action_feature.shape[0], generator=g).to(a.device)
        offline = {k: (v.unsqueeze(1) if k == "observation.state" else v) for k, v in single.items()}
        x1 = policy.predict_action_chunk(dict(offline), noise=noise.clone())
        x2 = p2.predict_action_chunk(dict(offline), noise=noise.clone())
        print(f"[{cfg.type}] save/load round trip: max diff {float((x1 - x2).abs().max()):.2e}, "
              f"keys {len(p2.state_dict())}", flush=True)
        assert torch.allclose(x1, x2, atol=1e-5)
    return policy


check(DPFlowConfig(**COMMON), [1, 4, 10])
dp_cfg = DiffusionConfig(**COMMON)
teacher = make_policy(dp_cfg, ds_meta=meta)
with tempfile.TemporaryDirectory() as tdir:
    teacher.save_pretrained(tdir)
    cm = check(DPCMConfig(**COMMON, teacher_path=tdir), [1, 2, 4])
    t_sd, s_sd = teacher.state_dict(), cm.state_dict()
    print("[dpcm] student keys = teacher keys + cm_initialized:", set(s_sd) - set(t_sd) == {"diffusion.cm_initialized"},
          "| initialised flag:", bool(cm.diffusion.cm_initialized), flush=True)
print("[SMOKE] ok", flush=True)
