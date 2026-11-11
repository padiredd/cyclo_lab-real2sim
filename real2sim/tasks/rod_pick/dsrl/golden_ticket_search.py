"""Golden ticket search (Patil et al. 2026, arXiv 2603.15757) for the frozen left-arm pick diffusion policy.

A "ticket" is one constant initial-noise tensor x_T (horizon 64 x 16 action dims) used for EVERY chunk of an episode
instead of fresh Gaussian noise. With a deterministic DDIM sampler the ticket fully decides the policy's behaviour, so
plain random search works: sample n tickets from N(0, I), roll each one out on the same set of search environments
(rod poses), and keep the one with the best average return. A ticket is "golden" only if it also beats Gaussian noise
on held-out rod poses (--validate).

Stages (each writes into --out):
  search:   --method random: n tickets x E search envs (train demo poses + a fixed, seeded jitter)
            --method cem: cross-entropy method over the same envs: each generation samples cem_pop tickets from
            N(mu, sigma^2) (per dim, starting at the N(0, I) prior), keeps the cem_elite best by return and moves
            mu / sigma toward them (smoothing cem_alpha, sigma floor cem_sigma_min); the final mu is scored as well.
            Both write results.json (every ticket's score) and tickets.pt (every ticket, in scored order).
  gaussian: R repeats of ordinary per-chunk Gaussian noise on the same search envs -> baseline in results.json
  validate: the top k tickets and Gaussian noise on the held-out demo poses (x jitters) -> validation.json, best_ticket.pt

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1 /isaac-sim/python.sh real2sim/tasks/rod_pick/dsrl/golden_ticket_search.py --out rollouts/golden_ticket/gt0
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
                    help="Demo episodes whose rod poses are kept for validation (same split as train_dsrl.py).")
parser.add_argument("--method", choices=("random", "cem"), default="random")
parser.add_argument("--num_tickets", type=int, default=64, help="random: tickets to sample.")
parser.add_argument("--cem_pop", type=int, default=16, help="cem: tickets per generation.")
parser.add_argument("--cem_gens", type=int, default=8, help="cem: generations.")
parser.add_argument("--cem_elite", type=int, default=4, help="cem: elites per generation.")
parser.add_argument("--cem_alpha", type=float, default=0.5, help="cem: smoothing of the mu / sigma update.")
parser.add_argument("--cem_sigma_min", type=float, default=0.2, help="cem: floor on the per-dim sigma.")
parser.add_argument("--jitter_xy", type=float, default=0.01, help="Fixed (seeded) +- rod x/y jitter (m) per search env.")
parser.add_argument("--jitter_yaw", type=float, default=2.0, help="Fixed (seeded) +- rod yaw jitter (deg) per search env.")
parser.add_argument("--gaussian_repeats", type=int, default=3, help="Gaussian-noise reference runs on the search envs.")
parser.add_argument("--validate", type=int, default=5, help="Validate this many top tickets on the held-out poses.")
parser.add_argument("--validate_jitters", type=int, default=3, help="Jittered copies of each held-out pose.")
parser.add_argument("--ddim_steps", type=int, default=10)
parser.add_argument("--discount", type=float, default=0.99, help="Per chunk, for the return (-1 per chunk, 0 at the pick).")
parser.add_argument("--seed", type=int, default=0, help="Seeds the tickets, the jitters and the Gaussian reference.")
parser.add_argument("--joint_pos", default="", help="Start-pose overrides 'arm_r_joint1=-1.6,...' (as eval_batched.py).")
parser.add_argument("--joint_pos_json", default="", help="JSON with a 'joint_pos' string (e.g. *_median_start.json; right arm).")
parser.add_argument("--out", required=True)
parser.add_argument("--resume", action="store_true", help="Skip tickets already scored in <out>/results.json.")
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

from real2sim.tasks.rod_pick.env import demo_rod_poses, jitter, make_env
from real2sim.common.policy.sampler import DDIMSampler


def run_batch(penv, sampler, poses, noise_fn):
    """One episode per pose (M <= num_envs; the spare envs repeat the last pose and are dropped from the result).
    noise_fn(cond (k, C), env_ids) -> x_T (k, horizon, 16). Returns picked (M,) bool, chunks (M,) int, steps (M,) int
    (policy steps until the pick or the timeout). Isaac Lab cannot build a second env in one process, so one env set
    serves both the search and the validation poses."""
    n, dev, n_act = penv.num_envs, penv.device, sampler.n_action_steps
    m = len(poses)
    assert m <= n, f"{m} poses but only {n} envs"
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
        steps = torch.zeros(n, dtype=torch.long, device=dev)
        while not done.all():
            need = ~done & (penv.settle == 0) & (qpos >= n_act)
            if need.any():
                ids = need.nonzero().squeeze(-1)
                cond = sampler.encode(penv.batch(sampler, ids))
                queue[ids] = sampler.sample(cond, noise_fn(cond, ids))
                qpos[ids] = 0
                chunks[ids] += 1
            running = ~done & (penv.settle == 0)
            actions = queue[all_ids, qpos.clamp(max=n_act - 1)]
            env_action = penv.to_env_action(sampler, actions)
            env_action = torch.where(done[:, None], penv.hold_action(), env_action)  # finished envs just hold
            pk, to, _ = penv.step(env_action)
            qpos += running.long()
            steps += running.long()
            picked |= pk & ~done
            done |= pk | to
    return picked[:m], chunks[:m], steps[:m]


def summarize(picked, chunks, discount):
    """Success rate, mean chunks, mean discounted return (-1 per chunk, 0 for the chunk of the pick)."""
    k = chunks.float()
    ret = -(1 - discount ** (k - picked.float())) / (1 - discount)  # sum_{i<k-1 or k} -discount^i
    return {"success": picked.float().mean().item(), "chunks": k.mean().item(), "return": ret.mean().item(),
            "picked": picked.int().tolist(), "chunks_per_env": chunks.tolist()}


def main():
    dev = args_cli.device
    os.makedirs(args_cli.out, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(args_cli.seed)
    sampler = DDIMSampler(args_cli.checkpoint, num_steps=args_cli.ddim_steps, device=dev)
    alignment = json.load(open(args_cli.alignment))
    train_eps = [int(e) for e in sorted(alignment, key=int) if int(e) not in args_cli.holdout]
    search_poses = jitter(demo_rod_poses(alignment, train_eps, dev), args_cli.jitter_xy, args_cli.jitter_yaw, gen)
    val_base = demo_rod_poses(alignment, args_cli.holdout, dev)
    val_poses = torch.cat([jitter(val_base, args_cli.jitter_xy, args_cli.jitter_yaw, gen)
                           for _ in range(args_cli.validate_jitters)])
    print(f"[GT] search envs {len(search_poses)} (demos {train_eps}), validation envs {len(val_poses)} (demos {args_cli.holdout})")

    tickets_path = os.path.join(args_cli.out, "tickets.pt")
    results_path = os.path.join(args_cli.out, "results.json")
    resume = args_cli.resume and args_cli.method == "random" and os.path.exists(tickets_path) and os.path.exists(results_path)
    if resume:
        tickets = torch.load(tickets_path, map_location=dev)
        results = json.load(open(results_path))
    elif args_cli.method == "random":
        tickets = torch.randn(args_cli.num_tickets, *sampler.noise_shape, device=dev, generator=gen)
        torch.save(tickets.cpu(), tickets_path)
        results = {"tickets": {}, "gaussian": []}
    else:
        tickets = torch.zeros(0, *sampler.noise_shape, device=dev)  # filled generation by generation
        results = {"tickets": {}, "gaussian": [], "cem": []}
    results["args"] = vars(args_cli)
    results["method"] = args_cli.method
    results["search_poses"] = search_poses.tolist()

    def save():
        with open(results_path + ".tmp", "w") as f:
            json.dump(results, f, indent=1)
        os.replace(results_path + ".tmp", results_path)

    # ---- one env set for both stages (a second make_env in the same process hangs)
    joint_pos = {}
    jp = args_cli.joint_pos or (json.load(open(args_cli.joint_pos_json))["joint_pos"] if args_cli.joint_pos_json else "")
    for item in filter(None, jp.split(",")):
        name, value = item.split("=")
        joint_pos[name.strip()] = float(value)
    print(f"[GT] checkpoint {args_cli.checkpoint}, start overrides {len(joint_pos)} joints")
    penv = make_env(max(len(search_poses), len(val_poses)), dev, joint_pos=joint_pos or None)
    with torch.no_grad():  # renderer warm-up
        warm = torch.cat([search_poses, search_poses[-1:].expand(penv.num_envs - len(search_poses), -1)])
        penv.reset_envs(torch.arange(penv.num_envs, device=dev), warm)
        for _ in range(penv.settle_steps):
            penv.step(penv.hold_action())
    t0 = time.time()
    for r in range(len(results["gaussian"]), args_cli.gaussian_repeats):
        g = torch.Generator(device=dev).manual_seed(args_cli.seed * 1000 + r)
        picked, chunks, _ = run_batch(penv, sampler, search_poses,
                                      lambda cond, ids: torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=g))
        results["gaussian"].append(summarize(picked, chunks, args_cli.discount))
        print(f"[GT] gaussian {r}: success {results['gaussian'][-1]['success']:.2f} chunks {results['gaussian'][-1]['chunks']:.2f}"
              f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        save()
    def score(i, extra=None):
        picked, chunks, _ = run_batch(penv, sampler, search_poses,
                                      lambda cond, ids: tickets[i][None].expand(len(ids), -1, -1))
        results["tickets"][str(i)] = {**summarize(picked, chunks, args_cli.discount), **(extra or {})}
        s = results["tickets"][str(i)]
        print(f"[GT] ticket {i:3d}: success {s['success']:.2f} chunks {s['chunks']:.2f} return {s['return']:.2f}"
              f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        save()

    if args_cli.method == "random":
        for i in range(len(tickets)):
            if str(i) not in results["tickets"]:
                score(i)
    else:
        mu = torch.zeros(*sampler.noise_shape, device=dev)
        sigma = torch.ones(*sampler.noise_shape, device=dev)
        for g in range(args_cli.cem_gens):
            pop = mu + sigma * torch.randn(args_cli.cem_pop, *sampler.noise_shape, device=dev, generator=gen)
            first = len(tickets)
            tickets = torch.cat([tickets, pop])
            torch.save(tickets.cpu(), tickets_path)
            for i in range(first, first + args_cli.cem_pop):
                score(i, {"gen": g})
            ret = torch.tensor([results["tickets"][str(i)]["return"] for i in range(first, first + args_cli.cem_pop)], device=dev)
            elite_idx = ret.topk(args_cli.cem_elite).indices
            elites = pop[elite_idx]
            a = args_cli.cem_alpha
            mu = (1 - a) * mu + a * elites.mean(0)
            sigma = ((1 - a) * sigma + a * elites.std(0, unbiased=False)).clamp(min=args_cli.cem_sigma_min)
            stat = {"gen": g, "elite_return": ret[elite_idx].mean().item(), "best_return": ret.max().item(),
                    "mean_return": ret.mean().item(), "elites": [first + int(j) for j in elite_idx],
                    "mu_norm": mu.norm().item(), "sigma_mean": sigma.mean().item()}
            results["cem"].append(stat)
            print(f"[GT] gen {g}: mean return {stat['mean_return']:.2f} elite {stat['elite_return']:.2f} best {stat['best_return']:.2f}"
                  f" | mu norm {stat['mu_norm']:.1f} sigma {stat['sigma_mean']:.3f}", flush=True)
            save()
        tickets = torch.cat([tickets, mu[None]])  # the final mean is itself a candidate ticket
        torch.save(tickets.cpu(), tickets_path)
        score(len(tickets) - 1, {"gen": args_cli.cem_gens, "is_mu": True})
    ranked = sorted(results["tickets"], key=lambda k: -results["tickets"][k]["return"])
    g_succ = sum(g["success"] for g in results["gaussian"]) / max(1, len(results["gaussian"]))
    print(f"[GT] gaussian reference success {g_succ:.3f}; top tickets: " + ", ".join(
        f"#{k} {results['tickets'][k]['success']:.2f}/{results['tickets'][k]['return']:.2f}" for k in ranked[:args_cli.validate]))
    results["ranked"] = ranked
    save()
    if not args_cli.validate:
        return
    # ---- validation on the held-out poses (same env set)
    val = {"poses": val_poses.tolist(), "gaussian": [], "tickets": {}}
    for r in range(args_cli.gaussian_repeats):
        g = torch.Generator(device=dev).manual_seed(args_cli.seed * 1000 + 500 + r)
        picked, chunks, _ = run_batch(penv, sampler, val_poses,
                                      lambda cond, ids: torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=g))
        val["gaussian"].append(summarize(picked, chunks, args_cli.discount))
        print(f"[GT] validation gaussian {r}: success {val['gaussian'][-1]['success']:.2f}", flush=True)
    for k in ranked[:args_cli.validate]:
        picked, chunks, _ = run_batch(penv, sampler, val_poses,
                                      lambda cond, ids: tickets[int(k)][None].expand(len(ids), -1, -1))
        val["tickets"][k] = summarize(picked, chunks, args_cli.discount)
        print(f"[GT] validation ticket #{k}: success {val['tickets'][k]['success']:.2f} chunks {val['tickets'][k]['chunks']:.2f}", flush=True)
    vg = sum(g["success"] for g in val["gaussian"]) / len(val["gaussian"])
    # golden = best validation return among the top-k, provided it beats Gaussian noise on the held-out poses
    best = max(val["tickets"], key=lambda k: val["tickets"][k]["return"])
    val["gaussian_success"], val["best"] = vg, best
    val["golden"] = val["tickets"][best]["success"] > vg
    with open(os.path.join(args_cli.out, "validation.json"), "w") as f:
        json.dump(val, f, indent=1)
    torch.save({"ticket": tickets[int(best)].cpu(), "index": int(best), "ddim_steps": args_cli.ddim_steps,
                "search": results["tickets"][best], "validation": val["tickets"][best], "gaussian_validation": vg},
               os.path.join(args_cli.out, "best_ticket.pt"))
    print(f"[GT] best ticket #{best}: validation success {val['tickets'][best]['success']:.2f} vs gaussian {vg:.2f}"
          f" -> {'GOLDEN' if val['golden'] else 'not better than gaussian on held-out poses'}")


if __name__ == "__main__":
    main()
    simulation_app.close()
