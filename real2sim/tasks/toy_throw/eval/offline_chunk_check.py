"""Offline check of a LeRobot checkpoint on training frames: the predicted action chunk against the demo's own next
actions (error) and the chunk's own smoothness (largest tick-to-tick acceleration), with the same inputs the sim eval
sends (raw state, 240 x 240 uint8 images, idle state dims at the robot's home). Tells an eval-pipeline fault (good
offline, bad in the sim) from a policy fault (bad offline too).
    CUDA_VISIBLE_DEVICES=4 /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python \
        real2sim/tasks/toy_throw/eval/offline_chunk_check.py checkpoints_train/<run>/checkpoints/last/pretrained_model
"""
import argparse, pathlib, sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--dataset", default="data_local/lerobot/toy-throw-visual-2k-3cam")
ap.add_argument("--episodes", type=int, nargs="+", default=[3, 700, 1500])
ap.add_argument("--fracs", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.85])
ap.add_argument("--samples", type=int, default=4, help="noise samples per frame (spread between them is reported)")
ap.add_argument("--num_inference_steps", type=int, default=None, help="override (OFP, SmolVLA)")
ap.add_argument("--task", default="pick up the panda with the left arm and throw it underhand into the basket")
a = ap.parse_args()

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
import lerobot_policy_ofp  # noqa: F401
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from safetensors.torch import load_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
from real2sim.common.policy.deploy_queue import ROBOT_HOME

dev = "cuda"
torch.manual_seed(0)
cfg = PreTrainedConfig.from_pretrained(a.checkpoint)
cfg.device = dev
if a.num_inference_steps:
    setattr(cfg, "num_steps" if hasattr(cfg, "num_steps") else "num_inference_steps", a.num_inference_steps)
DP = cfg.type == "diffusion"
if DP:      # the sim eval's own path for diffusion policies: DDIM 10 steps (common/policy/sampler.py)
    from real2sim.common.policy.deploy_queue import deploy_state, widened_dims
    from real2sim.common.policy.sampler import DDIMSampler
    sampler = DDIMSampler(a.checkpoint, num_steps=10, device=dev, ddpm=False)
else:
    policy = get_policy_class(cfg.type).from_pretrained(a.checkpoint, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
st = load_file(str(sorted(pathlib.Path(a.checkpoint).glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))[0]))
lo, hi = st["observation.state.min"].to(dev), st["observation.state.max"].to(dev)
pins = ((hi - lo).abs() < 1e-2).nonzero().squeeze(-1).tolist()
home = torch.tensor(ROBOT_HOME, device=dev)
n_act, adim = int(cfg.n_action_steps), int(cfg.action_feature.shape[0])
ds = LeRobotDataset("local/toy-throw-visual-2k-3cam", root=a.dataset, episodes=a.episodes)
cams = [k for k in ds.meta.features if "image" in k]
ep_col = np.array(ds.hf_dataset["episode_index"])
acts = torch.stack([torch.as_tensor(x) for x in ds.hf_dataset["action"]]).float()
ARMS = [i for i in range(16) if i not in (7, 15)]      # the grippers' open / close commands are steps: left out
accel = lambda c: float((c[2:] - 2 * c[1:-1] + c[:-2])[:, ARMS].abs().max() * 225) if len(c) > 2 else float("nan")   # rad/s^2
print(f"{cfg.type} {a.checkpoint}: chunk {n_act}, cameras {cams}, pinned {pins}")
print("episode frame/len | MAE to the demo (rad) left arm / all | max step-to-step arm accel, predicted vs demo (rad/s^2) "
      "| spread between noise samples (rad) | first action - state (max, rad)")
rows = []
for ep in a.episodes:
    idx = np.nonzero(ep_col == ep)[0]
    for fr in a.fracs:
        k = int(fr * (len(idx) - n_act - 1))
        item = ds[int(idx[k])]
        truth = acts[idx[k]: idx[k] + n_act]
        state = item["observation.state"].to(dev)[None].repeat(a.samples, 1)
        raw = state.clone()
        u8 = {c: (item[c] * 255).round().to(torch.uint8).to(dev)[None].repeat(a.samples, 1, 1, 1) for c in cams}
        if DP:
            s_n = deploy_state(raw, sampler, widened_dims(sampler))
            cond = sampler.encode(sampler.make_batch(s_n, [sampler.normalize_image(c, u8[c].permute(0, 2, 3, 1))
                                                           for c in sampler.cfg.image_features]))
            pred = sampler.unnormalize(sampler.sample(cond, torch.randn(a.samples, *sampler.noise_shape, device=dev)))
            pred = pred[:, :n_act].float().cpu()
        else:
            state[:, pins] = torch.minimum(torch.maximum(home[pins], lo[pins]), hi[pins])
            batch = {"observation.state": state, "task": [a.task] * a.samples}
            for c in cams:      # the eval's path: uint8 image -> float
                batch[c] = u8[c].float() / 255.0
            policy.reset()
            with torch.no_grad():
                pred = post(policy.predict_action_chunk(pre(batch))[:, :n_act, :adim]).float().cpu()
        mae_l = float((pred[..., :8] - truth[None, :, :8]).abs().mean())
        mae = float((pred - truth[None]).abs().mean())
        acc_p = max(accel(p) for p in pred)
        row = (ep, k, len(idx), mae_l, mae, acc_p, accel(truth), float(pred.std(0).mean()),
               float((pred[:, 0] - raw[:, :adim].cpu()).abs().max()))
        rows.append(row)
        print(f"  ep {ep:4d} {k:3d}/{len(idx)} | {mae_l:.3f} / {mae:.3f} | {acc_p:6.1f} vs {row[6]:5.1f} | {row[7]:.3f} | {row[8]:.3f}")
r = np.array(rows)
print(f"mean: MAE left {r[:, 3].mean():.3f}, all {r[:, 4].mean():.3f}; max accel predicted {r[:, 5].max():.0f} (median "
      f"{np.median(r[:, 5]):.0f}), demo {np.nanmax(r[:, 6]):.0f} rad/s^2; spread {r[:, 7].mean():.3f}")
