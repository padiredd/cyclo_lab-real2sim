"""Closed-loop eval of a cup-to-basket handover diffusion policy (LeRobot DP, 3 cameras, both arms) in the collector's scene.

Scene = exactly the cup2k_v3 collection (collect2k/run_parts.sh): SG2 + CAD gripper, wrist calibration, table 29.25 in,
foam board, yaml start pose, no DR; the measured 6.25 in hollow cup (cup_handover.usda) and the 3.25 in inverted basket.
Layouts = a fixed file (make_layouts.py -> layouts100.json), episode i uses layout i, so checkpoints are compared on the
same scenes.

Control: the policy's own sampler (DDPM over its 100 train steps unless --sampler ddim), one chunk executed for
n_action_steps ticks at 15 Hz, all 16 action dims applied (left arm 0-6, left grip 7, right arm 8-14, right grip 15).
The collector recorded the left close as 1.14 but EXECUTED 1.40 (--grip_exec_l 1.4, a firm rim pinch on the 12 mm wall);
the same mapping is applied here: a left command >= --grip_exec_thresh is executed as --grip_exec_l. State dims with a
training range below --pin_below (head, lift, odometry) are pinned to their training midpoint, like rollout_policy.py.

Success (SuccessConfig, the collector's rule, checked every tick): cup bottom centre inside the basket's base, upright
(tilt < 15 deg), bottom at basket height +- 1.5 cm, both gripper joints < 0.30 (released), cup speed < 2 cm/s.
  success  = that holds at the LAST tick (--max_steps, default 900; demos are 467-779 ticks) -- the primary number,
             the same as the collector's end-of-program check (a cup knocked over after release is a failure)
  placed   = it held for 15 consecutive ticks at some point (1 s)
Milestones per episode (first tick): lifted (cup bottom > 3 cm above the table), handed_over (cup in the air, right grip
joint > 0.40, left < 0.30), placed; tipped = tilt > 45 deg at any time (NOT a failure sign: the demos tilt the cup 50-75 deg in the rim pinch). Failure status = the furthest milestone reached; rescore.py gives the final breakdown.

--deploy runs the policy exactly as the real robot does (common/policy/deploy_queue.py, the loop validated on the block
DR ablation): DDIM 10, async 32-step chunks spliced and blended at 0.6 s latency, 100 Hz interpolation (needs
--real_dynamics), the deploy patch's widened state dims (head, lift, odometry) at the robot's home value (the old eval put
them at the range midpoint), cv2.resize default interpolation, and the gripper commands sent as predicted (no left
1.14 -> 1.40 / right 0.70 -> 0.50 remap, no clamp: those were the sim collector's execution, the robot sends the raw
commands). --real_sim adds the --real_sim preset's cup flags (real head lens, real dynamics, thin cup, real look +
measured table). Real rollout layouts: experiments/real_rollout_positions/locate_cups.py.

Output: <out_root>/<name>/episode_XXX/{video.mp4 (head on top, left | right wrist below), trace.npz, meta.json} + summary.json.

Usage (host or container, from the repo root): real2sim/run.sh --gpu <N> real2sim/tasks/cup_basket/eval/rollout_cup.py [args]
or directly inside the container:
    CUDA_VISIBLE_DEVICES=5 /isaac-sim/python.sh real2sim/tasks/cup_basket/eval/rollout_cup.py \
        --checkpoint checkpoints/dp-cupbasket-cap1k --name cap1k_100k_ddpm
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import copy
import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
CUP = os.path.join(HERE, "..")

from isaaclab.app import AppLauncher

from real2sim.common.cli import add_real_sim_args, apply_real_sim_args
from real2sim.common.collect_config import BoardConfig, CollectConfig, table_raise_for_inches

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", required=True, help="LeRobot pretrained_model directory.")
parser.add_argument("--name", required=True, help="Output set name under --out_root.")
parser.add_argument("--layouts", default=os.path.join(HERE, "layouts100.json"))
parser.add_argument("--episodes", type=int, default=0, help="0 = every layout in --layouts.")
parser.add_argument("--first", type=int, default=0, help="Start at this layout index.")
parser.add_argument("--num_envs", type=int, default=25)
parser.add_argument("--seed", type=int, default=0, help="Policy noise seed.")
parser.add_argument("--sampler", choices=("ddpm", "ddim"), default="ddpm", help="ddpm = the checkpoint's own sampler.")
parser.add_argument("--ddim_steps", type=int, default=10)
parser.add_argument("--max_steps", type=int, default=900, help="Ticks per episode (60 s); the collector's max_ticks.")
parser.add_argument("--grip_exec_l", type=float, default=1.40, help="Executed left close (collector --grip_exec_l).")
parser.add_argument("--grip_rec_r", type=float, default=0.0,
                    help="Training data recorded the right close as this value (collector --grip_rec_r, e.g. 0.70) while executing "
                         "--grip_exec_r: a right command is mapped back linearly from [open, grip_rec_r] to [open, grip_exec_r]. 0 = off.")
parser.add_argument("--grip_exec_r", type=float, default=0.50, help="Executed right close (collector GRIP_CLOSE['r']).")
add_real_sim_args(parser)
parser.add_argument("--state_rec_r", type=int, default=0,
                    help="1 = the training data also had observation.state[15] remapped to the recorded scale (patch_state_grip.py, "
                         "*-rstate070 sets): map the observed right-gripper joint [open, grip_exec_r] -> [open, grip_rec_r] before the policy sees it.")
parser.add_argument("--grip_open", type=float, default=0.157, help="The collector's open command (the rescaling's fixed point).")
parser.add_argument("--grip_exec_thresh", type=float, default=1.12,
                    help="Left commands >= this are executed as --grip_exec_l (training: close = 1.14, ramp values <= 1.10).")
parser.add_argument("--pin_below", type=float, default=0.01)
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--out_root", default="rollouts/cup_basket")
parser.add_argument("--deploy", action="store_true", help="Run the policy as the real robot does (see the docstring).")
parser.add_argument("--latency_s", type=float, default=0.6, help="--deploy: inference latency (robot: 0.546 s + decode).")
parser.add_argument("--refill_margin_s", type=float, default=0.2)
parser.add_argument("--pin_value", choices=["home", "mid"], default="home",
                    help="--deploy ablation: widened state dims at the robot's home (robot) or the range midpoint (old sim).")
parser.add_argument("--keep_mode", choices=["robot", "after"], default="robot")
parser.add_argument("--real_sim", action="store_true",
                    help="The --real_sim preset's cup flags: --head_calib (real ZED lens on the fitted mount), "
                         "--real_dynamics, --thin_cup, --real_look (incl. the measured table). The scene is already "
                         "--real_setup (SG2, CAD gripper, wrist calib, 29.25 in table, board).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.real_sim:
    from real2sim.common.cli import REAL_LOOK
    args.head_calib = args.head_calib or "real2sim/assets/real_gripper/head_calib/head.json"
    args.real_dynamics, args.thin_cup = True, True
    args.real_look = args.real_look or REAL_LOOK
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from real2sim.common.policy.diffusion_model import OBS_STATE, normalize_state  # noqa: E402
from real2sim.common.policy.sampler import DDIMSampler  # noqa: E402
from real2sim.common.policy.deploy_queue import RobotChunkQueue, deploy_state, widened_dims  # noqa: E402
from real2sim.tasks.cup_basket.cup_basket_config import CupBasketConfig, TRAY_BASE_HALF  # noqa: E402
from real2sim.tasks.cup_basket.scene_cup_basket import CupBasketScene  # noqa: E402

HEAD_KEY = "observation.images.rgb.cam_left_head"
WRIST_L, WRIST_R = "observation.images.rgb.cam_left_wrist", "observation.images.rgb.cam_right_wrist"
LIFTED_Z, TIPPED_DEG, PLACED_TICKS = 0.03, 45.0, 15
GRIP_HELD_R, GRIP_OPEN = 0.40, 0.30
TRACE_COLS = ("cup_x", "cup_y", "cup_z", "cup_bottom_z", "cup_tilt_deg", "cup_speed", "grip_cmd_l", "grip_exec_l", "grip_joint_l",
              "grip_cmd_r", "grip_joint_r", "on_basket")


def build_config():
    """The cup2k_v3 collection scene (collect2k/run_parts.sh COMMON flags; collect_cup_basket.build_config)."""
    cfg = CollectConfig(arm="l")
    cfg.scene.head_camera = True
    cfg.scene.board = BoardConfig()
    cfg.scene.robot = "sg2"
    cfg.scene.table_raise = table_raise_for_inches(29.25)
    cfg.scene.cad_gripper = True
    cfg.scene.wrist_calib = os.path.abspath(os.path.join(CUP, "..", "..", "assets", "real_gripper", "wrist_calib"))
    apply_real_sim_args(args, cfg.scene)
    cfg.grasp.gripper_open = 0.157
    return cfg


def policy_images(scene, sampler):
    """{camera key: (B, H, W, 3) uint8} in the checkpoint's training shape (full view stretched, as to_lerobot.py --resize)."""
    feats = sampler.cfg.image_features
    imgs = {k: v for k, v in scene.wrist_images().items() if k in feats}
    if HEAD_KEY in feats:
        imgs[HEAD_KEY] = scene.head_image()
    for k, img in imgs.items():
        h, w = feats[k].shape[1:]
        if tuple(img.shape[1:3]) != (h, w):
            a = img.cpu().numpy()
            interp = cv2.INTER_LINEAR if args.deploy else cv2.INTER_AREA     # the robot: cv2.resize default
            imgs[k] = torch.from_numpy(np.stack([cv2.resize(x, (w, h), interpolation=interp) for x in a])).to(img.device)
    return imgs


def compose_frames(scene):
    """(N, H, W, 3) uint8 per env: head view on top, left | right wrist (each half the head width, square) below."""
    head = scene.head_image().cpu().numpy()
    wr = scene.wrist_images()
    lw, rw = wr[WRIST_L].cpu().numpy(), wr[WRIST_R].cpu().numpy()
    W = head.shape[2]
    s = W // 2
    out = []
    for i in range(len(head)):
        bottom = np.concatenate([cv2.resize(lw[i], (s, s), interpolation=cv2.INTER_AREA),
                                 cv2.resize(rw[i], (W - s, s), interpolation=cv2.INTER_AREA)], 1)
        out.append(np.concatenate([head[i], bottom], 0))
    return out


def run_batch(scene, sampler, task, pins, gen, ep_dirs):
    """One episode per env over --max_steps ticks. Returns a dict of per-env result tensors and the traces."""
    n, dev, n_act = scene.num_envs, scene.device, sampler.n_action_steps
    sc = task.success
    margin = TRAY_BASE_HALF - task.cup.bottom_radius + sc.inside_slack
    first = {k: torch.full((n,), -1, dtype=torch.long, device=dev) for k in ("lifted", "handed_over", "placed", "tipped")}
    placed_run = torch.zeros(n, dtype=torch.long, device=dev)
    max_tilt = torch.zeros(n, device=dev)
    max_bottom = torch.zeros(n, device=dev)
    queue, chunks = None, 0
    trace = []
    writers = None
    if not args.no_video:
        writers = [imageio.get_writer(os.path.join(d, "video.mp4"), fps=scene.scene_cfg.fps, codec="libx264", quality=7,
                                      macro_block_size=8, pixelformat="yuv420p") for d in ep_dirs]
    dq = None
    if args.deploy:
        def predict(ids):
            imgs = policy_images(scene, sampler)
            state = deploy_state(scene.state22()[ids], sampler, pins, args.pin_value)
            ims = [sampler.normalize_image(k, imgs[k][ids]) for k in sampler.cfg.image_features]
            cond = sampler.encode(sampler.make_batch(state, ims))
            x_t = torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=gen)
            out = sampler.unnormalize(sampler.sample(cond, x_t))
            return out if args.keep_mode == "after" else out[:, :32]
        dq = RobotChunkQueue(n, dev, sampler.action_dim, predict, args.max_steps, latency_s=args.latency_s,
                             refill_margin_s=args.refill_margin_s, keep_mode=args.keep_mode, horizon=sampler.horizon)
    for t in range(args.max_steps):
        if dq is not None:   # the robot's loop: raw commands, no gripper remap or clamp
            a, a_next = dq.actions(t)
            grip_l = grip_l_exec = a[:, 7]
            scene.set_arm_targets("l", a[:, 0:7])
            scene.set_arm_targets("r", a[:, 8:15])
            scene.set_gripper_targets("l", grip_l)
            scene.set_gripper_targets("r", a[:, 15])
            full_next = scene.targets.clone()
            full_next[:, scene.arm_ids["l"]] = a_next[:, 0:7]
            full_next[:, scene.arm_ids["r"]] = a_next[:, 8:15]
            full_next[:, scene.grip_ids["l"]] = a_next[:, 7:8]
            full_next[:, scene.grip_ids["r"]] = a_next[:, 15:16]
            scene.set_next_targets(full_next)
        if dq is None and t % n_act == 0:   # every env replans together (no early stop: success is judged at the last tick)
            imgs = policy_images(scene, sampler)
            s22 = scene.state22()
            if args.state_rec_r and args.grip_rec_r > 0:
                go = args.grip_open
                s22 = s22.clone(); s22[:, 15] = go + (s22[:, 15] - go) * (args.grip_rec_r - go) / (args.grip_exec_r - go)
            state = normalize_state(s22, sampler.pre, pinned=pins)
            ims = [sampler.normalize_image(k, imgs[k]) for k in sampler.cfg.image_features]
            cond = sampler.encode(sampler.make_batch(state, ims))
            x_t = torch.randn(n, *sampler.noise_shape, device=dev, generator=gen)
            queue = sampler.unnormalize(sampler.sample(cond, x_t))     # (n, n_act, 16) raw joint targets
            chunks += 1
        if dq is None:
            a = queue[:, t % n_act]
            grip_l = a[:, 7]
            grip_l_exec = torch.where(grip_l >= args.grip_exec_thresh, torch.full_like(grip_l, args.grip_exec_l), grip_l).clamp(min=0.0)
            scene.set_arm_targets("l", a[:, 0:7])
            scene.set_arm_targets("r", a[:, 8:15])
            scene.set_gripper_targets("l", grip_l_exec)
            grip_r = a[:, 15]
            if args.grip_rec_r > 0:
                go = args.grip_open
                grip_r = go + (grip_r - go) * (args.grip_exec_r - go) / (args.grip_rec_r - go)
            scene.set_gripper_targets("r", grip_r.clamp(min=0.0))
        if writers is not None:
            for w, fr in zip(writers, compose_frames(scene)):
                w.append_data(fr)
        scene.step()
        if dq is not None:
            dq.advance()
        # ---- measurements after the step
        local, tilt, bottom, speed = scene.cup_state(task.cup.height)
        gl, gr = scene.gripper_joint1("l"), scene.gripper_joint1("r")
        inside = (local[:, :2].abs() < margin).all(-1) & (local[:, 2].abs() < 0.03)
        on_basket = inside & (tilt < sc.max_tilt_deg) & (bottom > sc.bottom_z[0]) & (bottom < sc.bottom_z[1])
        placed_now = on_basket & (gl < sc.gripper_open_below) & (gr < sc.gripper_open_below) & (speed < sc.settle_speed)
        placed_run = torch.where(placed_now, placed_run + 1, torch.zeros_like(placed_run))
        hits = {"lifted": (bottom > LIFTED_Z) & ~on_basket,
                "handed_over": (bottom > LIFTED_Z) & ~on_basket & (gr > GRIP_HELD_R) & (gl < GRIP_OPEN),
                "placed": placed_run >= PLACED_TICKS,
                "tipped": tilt > TIPPED_DEG}
        for k, h in hits.items():
            first[k] = torch.where((first[k] < 0) & h, torch.full_like(first[k], t), first[k])
        max_tilt = torch.maximum(max_tilt, tilt)
        max_bottom = torch.maximum(max_bottom, bottom)
        cup = scene.obj.data.root_pos_w - scene.origins
        trace.append(torch.stack([cup[:, 0], cup[:, 1], cup[:, 2], bottom, tilt, speed, grip_l, grip_l_exec, gl, a[:, 15], gr,
                                  on_basket.float()], -1).cpu().numpy())
        if t % 150 == 149:
            print(f"[EVAL]   tick {t + 1}: lifted {int((first['lifted'] >= 0).sum())}, handed over {int((first['handed_over'] >= 0).sum())},"
                  f" placed {int((first['placed'] >= 0).sum())}, on basket + released now {int(placed_now.sum())}/{n}", flush=True)
    if writers is not None:
        for w in writers:
            w.close()
    if dq is not None:
        scene.set_next_targets(None)
        chunks = dq.chunks.cpu().tolist()
    return {"success": placed_now, "first": first, "max_tilt": max_tilt, "max_bottom": max_bottom, "local": local, "tilt": tilt,
            "bottom": bottom, "speed": speed, "gl": gl, "gr": gr, "chunks": chunks}, np.stack(trace, 1)


def status_of(r, i):
    if bool(r["success"][i]):
        return "OK"
    f = {k: int(v[i]) >= 0 for k, v in r["first"].items()}
    if f["placed"]:
        return "PLACED_NOT_OK_AT_END"   # gripper re-closed on air or cup knocked off: rescore.py tells which
    if f["handed_over"]:
        return "HANDED_OVER_NOT_PLACED"
    if f["lifted"]:
        return "LIFTED_NO_HANDOVER"
    return "NEVER_LIFTED"


def main():
    cfg, task = build_config(), CupBasketConfig()
    layouts = json.load(open(args.layouts))["layouts"]
    layouts = layouts[args.first:args.first + args.episodes] if args.episodes else layouts[args.first:]
    n_ep = len(layouts)
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda:0"
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    if args.deploy:                               # the robot's sampler: DDIM, 10 steps
        assert args.real_dynamics, "--deploy interpolates actions in the delayed action terms: use --real_dynamics / --real_sim"
        args.sampler, args.ddim_steps = "ddim", 10
    sampler = DDIMSampler(args.checkpoint, num_steps=args.ddim_steps, device=device, ddpm=args.sampler == "ddpm")
    lo, hi = sampler.pre[f"{OBS_STATE}.min"], sampler.pre[f"{OBS_STATE}.max"]
    pins = tuple(int(i) for i in ((hi - lo) < args.pin_below).nonzero().squeeze(-1).tolist())
    if args.deploy:
        pins = widened_dims(sampler)              # the robot's widened dims, fed at home (deploy_state)
    n = min(args.num_envs, n_ep)
    scene = CupBasketScene(n, device, cfg.scene, hollow_cup=True, cup_usd="cup_handover.usda")
    print(f"[EVAL] {n_ep} episodes (layouts {args.first}-{args.first + n_ep - 1} of {args.layouts}), {n} envs, sampler {args.sampler}"
          f"{'' if args.sampler == 'ddpm' else '-' + str(args.ddim_steps)}, exec {sampler.n_action_steps}/{sampler.horizon},"
          f" cameras {list(sampler.cfg.image_features)}, pinned state dims {pins}, max_steps {args.max_steps},"
          + (f" DEPLOY (robot loop, latency {args.latency_s} s, pins at {args.pin_value}, keep {args.keep_mode}, raw gripper"
             f" commands), real_sim {args.real_sim}, look {args.real_look}" if args.deploy else
             f" left close >= {args.grip_exec_thresh} executed as {args.grip_exec_l}"), flush=True)
    episodes, ep, n_batches, t0 = [], 0, 0, time.time()
    with torch.no_grad():
        while ep < n_ep:
            n_batches += 1
            idx = [min(ep + i, n_ep - 1) for i in range(n)]         # the last layout repeats as filler
            cup_xy_yaw = torch.tensor([layouts[j]["cup_xy_yaw"] for j in idx], dtype=torch.float32, device=device)
            tray_xy_yaw = torch.tensor([layouts[j]["tray_xy_yaw"] for j in idx], dtype=torch.float32, device=device)
            scene.reset(cup_xy_yaw, tray_xy_yaw, gen)
            if n_batches == 1:   # the collector's extra settle after startup (renderer ghosts)
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
            cup0 = (scene.obj.data.root_pos_w - scene.origins).clone()
            ep_dirs = [os.path.join(out_dir, f"episode_{args.first + j:03d}") for j in idx]
            for d in ep_dirs:
                os.makedirs(d, exist_ok=True)
            r, trace = run_batch(scene, sampler, task, pins, gen, ep_dirs)
            for i in range(n):
                if ep >= n_ep:
                    break
                st = status_of(r, i)
                meta = {"episode": args.first + ep, "success": st == "OK", "status": st,
                        "first_tick": {k: int(v[i]) for k, v in r["first"].items()},
                        "real_video": layouts[ep].get("video"), "cup_init_xy_yaw": layouts[ep]["cup_xy_yaw"], "tray_init_xy_yaw": layouts[ep]["tray_xy_yaw"],
                        "cup_settled_pos": [round(float(v), 4) for v in cup0[i]],
                        "cup_end_in_tray_frame": [round(float(v), 4) for v in r["local"][i]],
                        "cup_tilt_end_deg": round(float(r["tilt"][i]), 2), "cup_tilt_max_deg": round(float(r["max_tilt"][i]), 2),
                        "cup_bottom_end_m": round(float(r["bottom"][i]), 4), "cup_bottom_max_m": round(float(r["max_bottom"][i]), 4),
                        "cup_speed_end": round(float(r["speed"][i]), 4),
                        "gripper_l_end": round(float(r["gl"][i]), 3), "gripper_r_end": round(float(r["gr"][i]), 3),
                        "chunks": r["chunks"][i] if isinstance(r["chunks"], list) else r["chunks"], "dr": copy.deepcopy(scene.dr_info[i])}
                np.savez_compressed(os.path.join(ep_dirs[i], "trace.npz"), trace=trace[i], columns=np.array(TRACE_COLS))
                with open(os.path.join(ep_dirs[i], "meta.json"), "w") as f:
                    json.dump(meta, f, indent=1)
                episodes.append(meta)
                ep += 1
            k = sum(e["success"] for e in episodes)
            print(f"[EVAL] batch {n_batches}: {int(r['success'][:min(n, n_ep - ep + n)].sum())} ok, total {k}/{len(episodes)},"
                  f" {(time.time() - t0) / 60:.1f} min", flush=True)
    k = sum(e["success"] for e in episodes)
    counts = {}
    for e in episodes:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    reached = {m: sum(e["first_tick"][m] >= 0 for e in episodes) for m in ("lifted", "handed_over", "placed", "tipped")}
    summary = {"success": k, "episodes": len(episodes), "success_rate": round(k / len(episodes), 4), "reached": reached,
               "status_counts": counts}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"summary": summary, "episodes": episodes, "pinned_state_dims": pins, "config": dataclasses.asdict(cfg),
                   "task": dataclasses.asdict(task), "args": {a: v for a, v in vars(args).items() if not a.startswith("_")},
                   "minutes": round((time.time() - t0) / 60, 2)}, f, indent=1)
    print(f"[EVAL] reached {reached}, statuses {counts}", flush=True)
    print(f"[EVAL] done: {k}/{len(episodes)} success ({100 * k / len(episodes):.0f}%) -> {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
