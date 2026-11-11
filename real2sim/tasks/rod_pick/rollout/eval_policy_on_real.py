"""Run the diffusion policy on a real recorded episode (no simulator) and compare its actions with the leader commands.

Feeds the real wrist video frames and the real /joint_states through the same model loading and (un)normalization as
rollout_diffusion_policy.py, and compares each predicted action chunk with the leader commands the real robot was
given over the same steps. A "hold" baseline (target = current joint position) shows how large the errors are.

Usage (inside the container, from the repo root):
    /isaac-sim/python.sh real2sim/tasks/rod_pick/rollout/eval_policy_on_real.py --episode data_local/episode0/episode0.npz \
        --videos data_local/episode0/videos/0_0
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys

import imageio.v3 as iio
import numpy as np
import torch

from real2sim.common.policy.diffusion_model import OBS_IMAGES, OBS_STATE, load_diffusion_model, load_stats  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--episode", required=True, help="Episode .npz from extract_episode.py.")
parser.add_argument("--videos", required=True, help="Folder with cam_left_wrist.mp4 and cam_right_wrist.mp4 (30 fps).")
parser.add_argument(
    "--checkpoint", default="checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion", help="Checkpoint dir."
)
parser.add_argument("--every_s", type=float, default=0.5, help="Evaluate a chunk every this many seconds.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cuda")
parser.add_argument(
    "--video", default=None,
    help="Also write this .mp4: the real wrist cameras next to the policy's actions (a new chunk every n_action_steps,"
    " as in the rollout) and the leader commands.",
)
parser.add_argument(
    "--save_actions", default=None,
    help="Also write this .npz: the episode with its leader commands replaced by the policy's actions (same schedule"
    " as --video), so replay_episode.py --source leader plays the policy's actions in the sim.",
)
args = parser.parse_args()

# same layout as rollout_diffusion_policy.py
STATE_JOINTS = (
    [f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
    + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
    + ["head_joint1", "head_joint2", "lift_joint"]
)
NUM_ODOM_DIMS = 3
CAMERAS = {
    "observation.images.rgb.cam_left_wrist": "cam_left_wrist.mp4",
    "observation.images.rgb.cam_right_wrist": "cam_right_wrist.mp4",
}
GROUPS = {"arm_l": slice(0, 7), "gripper_l": slice(7, 8), "arm_r": slice(8, 15), "gripper_r": slice(15, 16)}
VIDEO_FPS, POLICY_FPS = 30.0, 15.0

ep = np.load(args.episode)
js_names = list(ep["js_names"])
frames = {key: iio.imread(os.path.join(args.videos, name)) for key, name in CAMERAS.items()}  # (T, 424, 240, 3)


def interp(t_query, t, q):
    return np.stack([np.interp(t_query, t, q[:, i]) for i in range(q.shape[1])], axis=-1)


def state_at(t):
    js = ep["js_q"][:, [js_names.index(n) for n in STATE_JOINTS]]
    return np.concatenate([interp(np.array([t]), ep["js_t"], js)[0], np.zeros(NUM_ODOM_DIMS)])


def leader_at(times):
    """Leader commands (16: arm_l, gripper_l, arm_r, gripper_r) at the given times."""
    return np.concatenate([interp(times, ep["left_t"], ep["left_q"]), interp(times, ep["right_t"], ep["right_q"])], -1)


checkpoint = os.path.abspath(args.checkpoint)
model = load_diffusion_model(checkpoint, device=args.device)
n_action_steps = model.config.n_action_steps
pre = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(checkpoint, "policy_preprocessor_step_3_normalizer_processor.safetensors")).items()}
post = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(checkpoint, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")).items()}
print("action min:", np.round(post["action.min"].cpu().numpy(), 3))
print("action max:", np.round(post["action.max"].cpu().numpy(), 3))
print("leader min:", np.round(np.concatenate([ep["left_q"].min(0), ep["right_q"].min(0)]), 3))
print("leader max:", np.round(np.concatenate([ep["left_q"].max(0), ep["right_q"].max(0)]), 3))

def observation(t):
    """Policy input from the real recording at time t: normalized state and wrist images."""
    state = torch.tensor(state_at(t), dtype=torch.float32, device=args.device)[None]
    lo, hi = pre[f"{OBS_STATE}.min"], pre[f"{OBS_STATE}.max"]
    state = 2 * (state - lo) / (hi - lo + 1e-8) - 1
    images = []
    k = min(int(round(t * VIDEO_FPS)), len(frames[next(iter(CAMERAS))]) - 1)
    for key in CAMERAS:
        img = torch.from_numpy(frames[key][k]).to(args.device).permute(2, 0, 1).float()[None] / 255.0
        images.append((img - pre[f"{key}.mean"]) / (pre[f"{key}.std"] + 1e-8))
    return {OBS_STATE: state[:, None], OBS_IMAGES: torch.stack(images, dim=1)[:, None]}


def predict(t):
    """Policy action chunk (n_action_steps, 16) in joint units from the real observation at time t."""
    chunk = model.generate_actions(observation(t))[0, :n_action_steps]
    return ((chunk + 1) / 2 * (post["action.max"] - post["action.min"] + 1e-8) + post["action.min"]).cpu().numpy()


torch.manual_seed(args.seed)
duration =min(ep["left_t"][-1], ep["js_t"][-1], (len(frames[next(iter(CAMERAS))]) - 1) / VIDEO_FPS)
horizon_s = (n_action_steps - 1) / POLICY_FPS
rows = []
print(f"\n{'t':>5} | {'policy err (mean abs over chunk, rad)':^44} | {'hold err':^22} | gripper_l pred vs leader")
print(f"{'':>5} | {'arm_l':>10}{'grip_l':>11}{'arm_r':>11}{'grip_r':>11} | {'arm_l':>10}{'grip_l':>11} |")
with torch.inference_mode():
    for t in np.arange(0.0, duration - horizon_s, args.every_s):
        pred = predict(t)
        true = leader_at(t + np.arange(n_action_steps) / POLICY_FPS)
        hold = np.repeat(state_at(t)[None, :16], n_action_steps, axis=0)  # state's first 16 match the action layout
        err = {g: np.abs(pred[:, s] - true[:, s]).mean() for g, s in GROUPS.items()}
        herr = {g: np.abs(hold[:, s] - true[:, s]).mean() for g, s in GROUPS.items()}
        rows.append((err, herr))
        g_idx = [0, 8, 16, 24, 31]
        grip = " ".join(f"{pred[i, 7]:.2f}/{true[i, 7]:.2f}" for i in g_idx)
        print(f"{t:5.1f} | {err['arm_l']:10.3f}{err['gripper_l']:11.3f}{err['arm_r']:11.3f}{err['gripper_r']:11.3f} |"
              f" {herr['arm_l']:10.3f}{herr['gripper_l']:11.3f} | {grip}")

print("\nmean over the episode (rad):")
for g in GROUPS:
    print(f"  {g:10s} policy {np.mean([r[0][g] for r in rows]):.3f}   hold baseline {np.mean([r[1][g] for r in rows]):.3f}")

if args.video or args.save_actions:
    # the rollout's schedule: a new chunk from the real observation every n_action_steps policy steps
    num_steps = int(duration * POLICY_FPS)
    with torch.inference_mode():
        pred = np.concatenate([predict(i / POLICY_FPS) for i in range(0, num_steps, n_action_steps)])[:num_steps]
    times = np.arange(num_steps) / POLICY_FPS
    true = leader_at(times)
    chunk_starts = times[::n_action_steps]

if args.save_actions:
    episode = {k: ep[k] for k in ep.files}
    # the sim holds each 15 Hz action for its whole step, as the rollout does: repeat it until the next one
    hold_t = np.empty(2 * num_steps)
    hold_t[0::2], hold_t[1::2] = times, times + 1 / POLICY_FPS - 1e-6
    episode.update(left_t=hold_t, left_q=np.repeat(pred[:, :8], 2, axis=0),
                   right_t=hold_t, right_q=np.repeat(pred[:, 8:], 2, axis=0))
    np.savez(args.save_actions, **episode)
    print(f"wrote {args.save_actions} ({num_steps} policy actions)")

if args.video:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.24), dpi=100, sharex=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.1, hspace=0.25)
    panels = [("left arm (rad)", range(0, 7)), ("left gripper", [7]), ("right arm (rad)", range(8, 15))]
    for ax, (title, idx) in zip(axes, panels):
        for n, i in enumerate(idx):
            color = f"C{n}"
            ax.plot(times, true[:, i], color=color, lw=1.5)
            ax.plot(times, pred[:, i], color=color, lw=1.2, ls="--")
        for s in chunk_starts:
            ax.axvline(s, color="0.8", lw=0.6, zorder=0)
        ax.set_title(title, fontsize=8, loc="left", pad=2)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("time (s)   solid = real leader command, dashed = policy, grey = new chunk", fontsize=7)
    fig.suptitle("Policy on real episode 0 data", fontsize=9)
    cursors = [ax.axvline(0, color="k", lw=1) for ax in axes]

    out = []
    for i, t in enumerate(times):
        for c in cursors:
            c.set_xdata([t, t])
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        k = min(int(round(t * VIDEO_FPS)), len(frames[next(iter(CAMERAS))]) - 1)
        out.append(np.concatenate([frames[key][k] for key in CAMERAS] + [plot], axis=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
    iio.imwrite(args.video, np.stack(out), fps=POLICY_FPS)
    print(f"wrote {args.video} ({len(out)} frames)")
