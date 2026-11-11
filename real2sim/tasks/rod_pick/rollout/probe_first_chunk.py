"""Which arm does the policy move first? Feed it one observation (wrist images + joint state) from the real demo, the
sim rollout, or mixes of both, and report how far each arm moves over the first predicted action chunk.

Images: frame 0 of the real cam_left/right_wrist.mp4 and frame 0 of the rollout's wrist_cameras.mp4 (left | right).
State: the real demo's first /joint_states and the rollout's start_state.json. No simulator needed.

Usage (inside the container, from the repo root):
    /isaac-sim/python.sh real2sim/tasks/rod_pick/rollout/probe_first_chunk.py --checkpoint checkpoints/blue-cylinder-handover-aug-dp-wrist-diffusion \
        --real_episode data_local/blue-cylinder-handover/0 \
        --rollout rollouts/blue-cylinder-handover-aug-dp-wrist-diffusion_real_median_start/seed_00
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys

import json

import imageio.v3 as iio
import numpy as np
import torch

from real2sim.common.policy.diffusion_model import OBS_IMAGES, OBS_STATE, load_diffusion_model, load_stats

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--real_episode", required=True, help="<dataset>/<i>: videos/<i>_0/ and joint_states.npz")
parser.add_argument("--rollout", required=True, help="Rollout dir with wrist_cameras.mp4 and start_state.json.")
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

STATE_JOINTS = (
    [f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
    + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
    + ["head_joint1", "head_joint2", "lift_joint"]
)
KEYS = ["observation.images.rgb.cam_left_wrist", "observation.images.rgb.cam_right_wrist"]

model = load_diffusion_model(args.checkpoint, device=args.device)
pre = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(args.checkpoint, "policy_preprocessor_step_3_normalizer_processor.safetensors")).items()}
post = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(args.checkpoint, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")).items()}

ep = os.path.basename(os.path.normpath(args.real_episode))
vdir = os.path.join(args.real_episode, "videos", f"{ep}_0")
real_imgs = [next(iter(iio.imiter(os.path.join(vdir, f"{c}.mp4"))))[..., :3] for c in ("cam_left_wrist", "cam_right_wrist")]
d = np.load(os.path.join(args.real_episode, "joint_states.npz"))
names = list(d["js_names"])
real_state = np.array([d["js_q"][0][names.index(j)] for j in STATE_JOINTS])

wrist = next(iter(iio.imiter(os.path.join(args.rollout, "wrist_cameras.mp4"))))[:424, :480, :3]
sim_imgs = [wrist[:, :240], wrist[:, 240:480]]
start = json.load(open(os.path.join(args.rollout, "start_state.json")))
sim_state = np.array([start[j]["actual"] for j in STATE_JOINTS])


def first_chunk(imgs, state, seed):
    s = torch.tensor(np.concatenate([state, np.zeros(3)]), dtype=torch.float32, device=args.device)[None]
    lo, hi = pre[f"{OBS_STATE}.min"], pre[f"{OBS_STATE}.max"]
    s = 2 * (s - lo) / (hi - lo + 1e-8) - 1
    ims = []
    for key, im in zip(KEYS, imgs):
        t = torch.from_numpy(np.ascontiguousarray(im)).to(args.device).permute(2, 0, 1)[None].float() / 255.0
        ims.append((t - pre[f"{key}.mean"]) / (pre[f"{key}.std"] + 1e-8))
    batch = {OBS_STATE: s[:, None], OBS_IMAGES: torch.stack(ims, 1)[:, None]}
    torch.manual_seed(seed)
    with torch.inference_mode():
        a = model.generate_actions(batch)[0]  # (n_action_steps, 16), normalized
    lo, hi = post["action.min"], post["action.max"]
    return ((a + 1) / 2 * (hi - lo + 1e-8) + lo).cpu().numpy()


def mix(base, src, idx):
    """base state with the joints at idx taken from src"""
    out = base.copy()
    out[idx] = src[idx]
    return out


GROUPS = {"arm_l": list(range(7)), "gripper_l": [7], "arm_r": list(range(8, 15)), "gripper_r": [15],
          "head+lift": [16, 17, 18]}
cases = {
    "real images + real state": (real_imgs, real_state),
    "sim images + sim state (rollout)": (sim_imgs, sim_state),
    "real images + sim state": (real_imgs, sim_state),
    "sim images + real state": (sim_imgs, real_state),
    "sim images L/R swapped + sim state": (sim_imgs[::-1], sim_state),
    **{f"sim images + sim state, real {g}": (sim_imgs, mix(sim_state, real_state, i)) for g, i in GROUPS.items()},
}
print("joint            real    sim")
for j, r, si in zip(STATE_JOINTS, real_state, sim_state):
    print(f"{j:16} {r:7.3f} {si:7.3f}")
print(f"state real vs sim (abs diff, rad): {np.round(np.abs(real_state - sim_state)[:16], 3)}")
print(f"{'case':38} | arm_l moves (rad) | arm_r moves (rad) | gripper_l end | gripper_r end   (over the first chunk)")
for name, (imgs, state) in cases.items():
    res = []
    for seed in range(args.seeds):
        a = first_chunk(imgs, state, seed)
        res.append((np.abs(a[-1, 0:7] - state[0:7]).sum(), np.abs(a[-1, 8:15] - state[8:15]).sum(), a[-1, 7], a[-1, 15]))
    r = np.array(res)
    print(f"{name:38} | {r[:, 0].mean():6.3f} +- {r[:, 0].std():.3f}    | {r[:, 1].mean():6.3f} +- {r[:, 1].std():.3f}    |"
          f" {r[:, 2].mean():6.3f}        | {r[:, 3].mean():6.3f}")
