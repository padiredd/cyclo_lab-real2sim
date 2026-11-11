"""Train a DSRL noise actor for the frozen left-arm pick diffusion policy (DDIM-10) in parallel FFW_BG2 envs.

One RL step = one action chunk (32 policy steps at 15 Hz): the SAC actor (dsrl_policy.py) sees the diffusion
policy's global_cond and outputs the chunk's initial noise. Reward -1 per chunk; a pick (rod >= 5 cm up for 1 s)
gives 0 and ends the episode; 240 policy steps time out (bootstrapped). Robot starts at the yaml pose; the rod is at a
real demo's pose (rod_alignment.json) from the TRAIN demos only, jittered. The held-out demos are for eval_dsrl.py.

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 /isaac-sim/python.sh real2sim/tasks/rod_pick/dsrl/train_dsrl.py --out rollouts/dsrl/run0
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works

import argparse
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", ".."))  # repo root

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion"))
parser.add_argument("--alignment", default=os.path.join(ROOT, "rollouts/rod_alignment/pick-blue-cylinder-left-arm_real_start_pose/rod_alignment.json"))
parser.add_argument("--holdout", type=int, nargs="*", default=[3, 7, 12, 16, 21, 24],
                    help="Demo episodes whose rod poses are never used for training.")
parser.add_argument("--jitter_xy", type=float, default=0.015, help="Uniform +- rod x/y jitter (m) around a train pose.")
parser.add_argument("--jitter_yaw", type=float, default=3.0, help="Uniform +- rod yaw jitter (deg).")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--ddim_steps", type=int, default=10)
parser.add_argument("--noise_rows", type=int, default=4,
                    help="Noise action = this many rows of 16, each repeated over horizon / rows steps"
                    " (rollouts/dsrl/noise_param.json).")
parser.add_argument("--action_magnitude", type=float, default=1.0)
parser.add_argument("--total_transitions", type=int, default=60000, help="Stop after this many RL (chunk) steps.")
parser.add_argument("--utd", type=int, default=20, help="Critic updates per new transition.")
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--discount", type=float, default=0.99, help="Per chunk.")
parser.add_argument("--critic_reduction", choices=("mean", "min"), default="mean",
                    help="Critic target over the ensemble: mean (DSRL sim default) or min of 2 random members.")
parser.add_argument("--backup_entropy", action="store_true",
                    help="Put the entropy bonus into the critic target (DSRL: off).")
parser.add_argument("--learning_starts", type=int, default=512)
parser.add_argument("--buffer", type=int, default=200000)
parser.add_argument("--ckpt_every", type=int, default=2000, help="Save a numbered checkpoint every this many transitions.")
parser.add_argument("--no_randomize", action="store_true",
                    help="Train on the nominal scene instead of per-episode randomization (dsrl_env.TrainRandomization:"
                    " rod mass/friction/colour, table colour, lights, +-0.02 rad start-pose noise).")
parser.add_argument("--dump_obs_dir", default="", help="Save every env's first wrist images as PNG here (sanity check).")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
parser.add_argument("--resume", action="store_true", help="Continue from <out>/ckpt_latest.pt.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json
import os
import time

import torch

from real2sim.tasks.rod_pick.env import TrainRandomization, demo_rod_poses, jitter, make_env
from real2sim.common.policy.diffusion_model import OBS_STATE
from real2sim.tasks.rod_pick.dsrl.sac import SAC, ReplayBuffer
from real2sim.common.policy.sampler import DDIMSampler, expand_noise


def main():
    dev = args_cli.device
    os.makedirs(args_cli.out, exist_ok=True)
    torch.manual_seed(args_cli.seed)
    gen = torch.Generator(device=dev).manual_seed(args_cli.seed)
    sampler = DDIMSampler(args_cli.checkpoint, num_steps=args_cli.ddim_steps, device=dev)
    alignment = json.load(open(args_cli.alignment))
    train_eps = [int(e) for e in sorted(alignment, key=int) if int(e) not in args_cli.holdout]
    train_poses = demo_rod_poses(alignment, train_eps, dev)
    print(f"[DSRL] train demos {train_eps}, held out {args_cli.holdout}")

    def sample_poses(k):
        return jitter(train_poses[torch.randint(0, len(train_poses), (k,), device=dev, generator=gen)],
                      args_cli.jitter_xy, args_cli.jitter_yaw, gen)

    rand = None if args_cli.no_randomize else TrainRandomization()
    print(f"[DSRL] randomization: {rand}")
    penv = make_env(args_cli.num_envs, dev, randomization=rand)
    if rand is not None:
        # start-pose noise per arm joint: +-0.02 rad, but at most a quarter of that joint's training range (joint 3 of
        # each arm barely moved in the demos, ~0.01 rad, so full noise there would be far outside what the policy saw)
        lo, hi = sampler.pre[f"{OBS_STATE}.min"], sampler.pre[f"{OBS_STATE}.max"]
        arm_state_dims = list(range(0, 7)) + list(range(8, 15))
        penv.start_noise_amp = torch.minimum(torch.full((14,), rand.start_joint_noise, device=dev),
                                             0.25 * (hi - lo)[arm_state_dims])
        print(f"[DSRL] start noise amplitude (rad) {[round(v, 4) for v in penv.start_noise_amp.tolist()]}")
    n, n_act, rows = penv.num_envs, sampler.n_action_steps, args_cli.noise_rows
    act_dim = rows * sampler.action_dim
    all_ids = torch.arange(n, device=dev)
    with torch.no_grad():
        penv.reset_envs(all_ids, sample_poses(n), gen)
        for _ in range(penv.settle_steps):  # warm up the renderer: the first frames come out black
            penv.step(penv.hold_action())
    obs_dim = sampler.encode(penv.batch(sampler, all_ids[:1])).shape[-1]
    if args_cli.dump_obs_dir:
        import imageio.v3 as iio
        os.makedirs(args_cli.dump_obs_dir, exist_ok=True)
        for cam, rgb in zip(("left", "right"), penv.wrist_rgb()):
            for i in range(n):
                iio.imwrite(os.path.join(args_cli.dump_obs_dir, f"env{i:02d}_{cam}.png"), rgb[i].cpu().numpy())
        print(f"[DSRL] wrote wrist images to {args_cli.dump_obs_dir}")
    sac = SAC(obs_dim, act_dim, dev, action_magnitude=args_cli.action_magnitude, discount=args_cli.discount,
              critic_reduction=args_cli.critic_reduction, backup_entropy=args_cli.backup_entropy)
    buf = ReplayBuffer(obs_dim, act_dim, args_cli.buffer, dev)
    stats = {"transitions": 0, "episodes": 0, "updates": 0}
    history = []  # per finished episode: picked, chunks, max lift
    latest = os.path.join(args_cli.out, "ckpt_latest.pt")
    if args_cli.resume and os.path.exists(latest):
        sd = torch.load(latest, map_location=dev)
        sac.load_state_dict(sd["sac"])
        b = sd["buffer"]
        buf.add(b["obs"].to(dev), b["act"].to(dev), b["rew"].to(dev), b["next_obs"].to(dev), b["done"].to(dev))
        stats, history = sd["stats"], sd["history"]
        print(f"[DSRL] resumed at {stats}")

    def save(path, with_buffer=True):  # numbered checkpoints skip the replay buffer (only for eval)
        torch.save({"sac": sac.state_dict(), "buffer": buf.state_dict() if with_buffer else None, "stats": stats,
                    "history": history, "args": vars(args_cli), "train_eps": train_eps}, path + ".tmp")
        os.replace(path + ".tmp", path)

    with torch.no_grad():
        penv.reset_envs(all_ids, sample_poses(n), gen)
    queue = torch.zeros(n, n_act, sampler.action_dim, device=dev)
    qpos = torch.full((n,), n_act, dtype=torch.long, device=dev)  # n_act = needs a new chunk
    pend_obs = torch.zeros(n, obs_dim, device=dev)
    pend_act = torch.zeros(n, act_dim, device=dev)
    has_pend = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_chunks = torch.zeros(n, dtype=torch.long, device=dev)
    log_f = open(os.path.join(args_cli.out, "log.jsonl"), "a")
    t0, last_log, next_ckpt = time.time(), stats["episodes"], (stats["transitions"] // args_cli.ckpt_every + 1) * args_cli.ckpt_every
    losses = {"critic": 0.0, "q": 0.0, "actor": 0.0, "alpha": 0.0, "entropy": 0.0}

    while stats["transitions"] < args_cli.total_transitions:
        new = 0
        with torch.no_grad():
            need = (penv.settle == 0) & (qpos >= n_act)
            if need.any():
                ids = need.nonzero().squeeze(-1)
                cond = sampler.encode(penv.batch(sampler, ids))
                p = has_pend[ids]
                if p.any():  # the previous chunk of these envs ended without a pick
                    pi = ids[p]
                    buf.add(pend_obs[pi], pend_act[pi], torch.full((len(pi),), -1.0, device=dev), cond[p],
                            torch.zeros(len(pi), device=dev))
                    new += len(pi)
                z = sac.act(cond)
                queue[ids] = sampler.sample(cond, expand_noise(z, rows, sampler.horizon))
                qpos[ids] = 0
                pend_obs[ids], pend_act[ids], has_pend[ids] = cond, z, True
                ep_chunks[ids] += 1
            running = penv.settle == 0
            actions = queue[all_ids, qpos.clamp(max=n_act - 1)]
            picked, timed_out, _ = penv.step(penv.to_env_action(sampler, actions))
            qpos += running.long()
            done = picked | timed_out
            if done.any():
                ids = done.nonzero().squeeze(-1)
                pk, to = picked[ids], timed_out[ids]
                if pk.any():
                    pi = ids[pk]
                    buf.add(pend_obs[pi], pend_act[pi], torch.zeros(len(pi), device=dev), pend_obs[pi],
                            torch.ones(len(pi), device=dev))
                    new += len(pi)
                if to.any():  # time limit: bootstrap from the last observation
                    ti = ids[to]
                    buf.add(pend_obs[ti], pend_act[ti], torch.full((len(ti),), -1.0, device=dev),
                            sampler.encode(penv.batch(sampler, ti)), torch.zeros(len(ti), device=dev))
                    new += len(ti)
                for i in ids.tolist():
                    history.append([bool(picked[i]), int(ep_chunks[i]), round(float(penv.max_lift[i]), 4)])
                stats["episodes"] += len(ids)
                penv.reset_envs(ids, sample_poses(len(ids)), gen)
                qpos[ids], has_pend[ids], ep_chunks[ids] = n_act, False, 0
        stats["transitions"] += new

        if new and buf.size >= args_cli.learning_starts:
            for _ in range(new * args_cli.utd):
                losses["critic"] = sac.update_critic(*buf.sample(args_cli.batch))
                losses["q"] = sac.last_q
                stats["updates"] += 1
            for _ in range(new):
                losses["actor"], losses["alpha"], losses["entropy"] = sac.update_actor(buf.sample(args_cli.batch)[0])

        if stats["episodes"] - last_log >= 50:
            last_log = stats["episodes"]
            recent = history[-200:]
            entry = {**stats, "success_last200": sum(h[0] for h in recent) / len(recent),
                     "chunks_last200": sum(h[1] for h in recent) / len(recent), **losses,
                     "minutes": round((time.time() - t0) / 60, 1)}
            print("[DSRL] " + json.dumps(entry), flush=True)
            log_f.write(json.dumps(entry) + "\n")
            log_f.flush()
        if stats["transitions"] >= next_ckpt:
            save(latest)
            save(os.path.join(args_cli.out, f"ckpt_{next_ckpt:06d}.pt"), with_buffer=False)
            next_ckpt += args_cli.ckpt_every
    save(latest)
    print(f"[DSRL] done: {stats}")


if __name__ == "__main__":
    main()
    simulation_app.close()
