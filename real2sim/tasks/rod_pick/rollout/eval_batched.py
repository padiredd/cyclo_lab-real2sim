"""Fast success-rate evaluation of a frozen diffusion policy: all rod poses of a pose set in parallel envs, no videos.

Same scene, robot, cameras, control rate and "picked" rule as rollout_diffusion_policy.py (lib/dsrl_env.py), but one
Isaac process with up to --num_envs rods at once. Reports success overall and, when the pose file carries them, by
"dist" (id / ood) and "ood_mode" (x / y / xy) labels (make_mixed_rod_poses.py, make_ood_rod_poses.py).

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh real2sim/tasks/rod_pick/rollout/eval_batched.py \
        --checkpoint checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion \
        --poses rollouts/rod_alignment/pick-left-arm-mixed_sampled/rod_alignment.json --out rollouts/batched/left_mixed.json
    Right arm from the real median start: --joint_pos_json rollouts/rod_alignment/pick-blue-cylinder-right-arm_median_start.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys


from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--poses", required=True, help="rod_alignment.json (keys '0'..; x, y, z, yaw_deg; optional dist / ood_mode).")
parser.add_argument("--num_envs", type=int, default=25, help="Parallel envs (poses are evaluated in batches of this size).")
parser.add_argument("--repeats", type=int, default=1, help="Evaluate the whole pose set this many times (fresh noise).")
parser.add_argument("--sampler", choices=("ddpm", "ddim"), default="ddpm", help="ddpm = the checkpoint's own sampler.")
parser.add_argument("--ddim_steps", type=int, default=10)
parser.add_argument("--joint_pos", default="", help="Start-pose overrides 'arm_l_joint1=-1.3,...' (gripper_*_joint1 -> all 4 fingers).")
parser.add_argument("--joint_pos_json", default="", help="JSON with a 'joint_pos' string (e.g. *_median_start.json).")
parser.add_argument("--gripper_armature", type=float, default=0.01)
parser.add_argument("--gripper_max", type=float, default=1.10)
parser.add_argument("--env_spacing", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--ticket", default="", help="golden_ticket_search.py best_ticket.pt: constant initial noise for every chunk (use with --sampler ddim).")
parser.add_argument("--dsrl_actor", default="", help="train_dsrl.py ckpt_*.pt: its noise actor picks each chunk's initial noise (use with --sampler ddim).")
parser.add_argument("--actor_mode", choices=("sample", "mean"), default="sample")
parser.add_argument("--n_action_steps", type=int, default=0, help="Execute this many steps per predicted chunk (0 = the checkpoint's own n_action_steps).")
parser.add_argument("--dump_obs_dir", default="", help="Save every env's first wrist images as PNG here (sanity check).")
parser.add_argument("--out", required=True)
parser.add_argument("--real_sim", action="store_true",
                    help="The replay-test scene (real2sim/replay_test/README.md): real command delays and gripper "
                         "(common/env.py RealDynamics), 29.25 in table, far-edge board, 7.5 cm rod, no gripper clamp, lights x0.7; "
                         "use with --poses data_local/replay_test/params/rod_poses_head.json.")
parser.add_argument("--real_look", default="real2sim/assets/real_look/look_rod.json",
                    help="With --real_sim: the look file (picture + the measured table's physics, common/real_table.py).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json
import time

import torch

from real2sim.tasks.rod_pick.env import make_env
from real2sim.common.policy.sampler import DDIMSampler


def run_batch(penv, sampler, poses, gen, noise_fn=None):
    """One episode per pose (<= num_envs; spare envs repeat the last pose and are dropped). Fresh Gaussian noise per
    chunk unless noise_fn(cond, B) returns the initial noise (golden ticket / DSRL actor).
    Returns picked (M,) bool, chunks (M,) int, max_lift (M,) m."""
    n, dev, n_act = penv.num_envs, penv.device, sampler.n_action_steps
    m = len(poses)
    if m < n:
        poses = torch.cat([poses, poses[-1:].expand(n - m, -1)])
    all_ids = torch.arange(n, device=dev)
    with torch.no_grad():
        penv.reset_envs(all_ids, poses)
        queue = torch.zeros(n, n_act, sampler.action_dim, device=dev)
        qpos = torch.full((n,), n_act, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        picked = torch.zeros(n, dtype=torch.bool, device=dev)
        chunks = torch.zeros(n, dtype=torch.long, device=dev)
        while not done.all():
            need = ~done & (penv.settle == 0) & (qpos >= n_act)
            if need.any():
                ids = need.nonzero().squeeze(-1)
                cond = sampler.encode(penv.batch(sampler, ids))
                x_t = noise_fn(cond, len(ids)) if noise_fn else torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=gen)
                queue[ids] = sampler.sample(cond, x_t)
                qpos[ids] = 0
                chunks[ids] += 1
            running = ~done & (penv.settle == 0)
            actions = queue[all_ids, qpos.clamp(max=n_act - 1)]
            env_action = torch.where(done[:, None], penv.hold_action(), penv.to_env_action(sampler, actions))
            pk, to, _ = penv.step(env_action)
            qpos += running.long()
            picked |= pk & ~done
            done |= pk | to
    return picked[:m], chunks[:m], penv.max_lift[:m].clone()


def main():
    dev = args_cli.device
    torch.manual_seed(args_cli.seed)
    gen = torch.Generator(device=dev).manual_seed(args_cli.seed)
    poses_json = json.load(open(args_cli.poses))
    keys = sorted(poses_json, key=int)
    poses = torch.tensor([[poses_json[k][c] for c in ("x", "y", "z", "yaw_deg")] for k in keys], dtype=torch.float32, device=dev)
    joint_pos = {}
    jp = args_cli.joint_pos or (json.load(open(args_cli.joint_pos_json))["joint_pos"] if args_cli.joint_pos_json else "")
    for item in filter(None, jp.split(",")):
        name, value = item.split("=")
        joint_pos[name.strip()] = float(value)
    sampler = DDIMSampler(args_cli.checkpoint, num_steps=args_cli.ddim_steps, device=dev, ddpm=args_cli.sampler == "ddpm")
    if args_cli.n_action_steps:
        sampler.n_action_steps = args_cli.n_action_steps
    noise_fn, noise_src = None, "gaussian"
    if args_cli.ticket:
        tk = torch.load(args_cli.ticket, map_location=dev)
        ticket = tk["ticket"].to(dev)[None]  # (1, horizon, 16)
        noise_fn = lambda cond, b: ticket.expand(b, -1, -1).clone()
        noise_src = f"ticket #{tk['index']} ({args_cli.ticket}, searched with DDIM-{tk['ddim_steps']})"
    elif args_cli.dsrl_actor:
        from real2sim.common.policy.sampler import expand_noise
        from real2sim.tasks.rod_pick.dsrl.sac import load_actor
        actor, noise_rows = load_actor(args_cli.dsrl_actor, dev)
        noise_fn = lambda cond, b: expand_noise(actor(cond, deterministic=args_cli.actor_mode == "mean")[0], noise_rows, sampler.horizon)
        noise_src = f"DSRL actor {args_cli.dsrl_actor} ({noise_rows} rows, {args_cli.actor_mode})"
    n_env = min(args_cli.num_envs, len(poses))
    real = {}
    if args_cli.real_sim:
        from real2sim.common.collect_config import table_raise_for_inches
        from real2sim.common.env import RealDynamics
        from real2sim.common.env import SceneVariation
        # the rod recordings' own session: table layout and lab background of that day (replay_test/look/README.md)
        real = dict(real_dynamics=RealDynamics(), table_raise=table_raise_for_inches(29.25), board=True, rod_radius=0.0375,
                    variation=SceneVariation(), real_robot=True, real_look=args_cli.real_look)
    penv = make_env(n_env, dev, gripper_armature=args_cli.gripper_armature,
                    gripper_max=2.0 if args_cli.real_sim else args_cli.gripper_max,
                    joint_pos=joint_pos or None, env_spacing=args_cli.env_spacing, **real)
    with torch.no_grad():  # renderer warm-up
        penv.reset_envs(torch.arange(n_env, device=dev), poses[:n_env] if len(poses) >= n_env else poses.expand(n_env, -1))
        for _ in range(penv.settle_steps):
            penv.step(penv.hold_action())
    if args_cli.dump_obs_dir:
        import imageio.v3 as iio
        os.makedirs(args_cli.dump_obs_dir, exist_ok=True)
        for cam, rgb in zip(("left", "right"), penv.wrist_rgb()):
            for i in range(n_env):
                iio.imwrite(os.path.join(args_cli.dump_obs_dir, f"env{i:02d}_{cam}.png"), rgb[i].cpu().numpy())
    print(f"[EVAL] {len(poses)} poses x {args_cli.repeats} repeats, {n_env} envs, sampler {args_cli.sampler}, exec {sampler.n_action_steps}/{sampler.horizon}"
          f"{'' if args_cli.sampler == 'ddpm' else '-' + str(args_cli.ddim_steps)}, noise {noise_src}, start overrides {len(joint_pos)} joints", flush=True)
    t0 = time.time()
    episodes = []
    for r in range(args_cli.repeats):
        for start in range(0, len(poses), n_env):
            idx = list(range(start, min(start + n_env, len(poses))))
            picked, chunks, lift = run_batch(penv, sampler, poses[idx], gen, noise_fn)
            for j, i in enumerate(idx):
                p = poses_json[keys[i]]
                episodes.append({"pose": keys[i], "repeat": r, "picked": bool(picked[j]), "chunks": int(chunks[j]),
                                 "max_lift_m": round(float(lift[j]), 4), "dist": p.get("dist"), "ood_mode": p.get("ood_mode"),
                                 "x": p["x"], "y": p["y"], "yaw_deg": p["yaw_deg"]})
            print(f"[EVAL] repeat {r} poses {idx[0]}-{idx[-1]}: {int(picked.sum())}/{len(idx)} picked ({(time.time() - t0) / 60:.1f} min)", flush=True)

    def rate(eps):
        k = sum(e["picked"] for e in eps)
        return {"picked": k, "episodes": len(eps), "success": round(k / len(eps), 4) if eps else None}
    summary = {"all": rate(episodes)}
    for label in ("dist", "ood_mode"):
        vals = sorted({e[label] for e in episodes if e[label] is not None})
        if vals:
            summary[label] = {v: rate([e for e in episodes if e[label] == v]) for v in vals}
    out = {"summary": summary, "episodes": episodes, "args": vars(args_cli), "minutes": round((time.time() - t0) / 60, 2)}
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[EVAL] summary {json.dumps(summary)} in {out['minutes']} min -> {args_cli.out}")


if __name__ == "__main__":
    main()
    simulation_app.close()
