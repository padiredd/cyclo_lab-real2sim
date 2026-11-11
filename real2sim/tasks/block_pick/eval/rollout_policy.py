"""Roll out a trained LeRobot diffusion policy in the pick-cube scene and measure its success rate, with videos.

Protocol (the same as the rod-pick baseline evals, real2sim/tasks/rod_pick/rollout/eval_batched.py): robot at the yaml start,
the policy's own sampler (DDPM over all its train timesteps unless --sampler ddim), one predicted chunk executed for
n_action_steps ticks at 15 Hz, success = block >= 5 cm above its settled height for 15 consecutive ticks (1 s),
time-out after --max_steps ticks. The block is placed like the training data (sampling.sample_cube_poses: centre
+- jitter, +- yaw jitter, reach-checked); every episode gets a fresh position and fresh noise.
State dims whose training range is below --pin_below (right arm, head, lift, odometry: the constant dims of the
scripted demos) are pinned to their training midpoint, like the rod evals pin the lift/odometry dims.
Cameras: whichever the checkpoint was trained on (wrist only, or head + wrists); a view whose training shape differs from
the render (3-cam policies: every view 240 x 240) is stretched like to_lerobot.py --resize (cv2 INTER_AREA).

Output: <out_root>/<name>/episode_XX/{cam_left_head.mp4, cam_left_wrist.mp4, meta.json} + summary.json.

Usage (inside the container, from the repo root; or real2sim/run.sh --gpu <N> real2sim/tasks/block_pick/eval/rollout_policy.py --name <name> [args]):
    CUDA_VISIBLE_DEVICES=5 /isaac-sim/python.sh real2sim/tasks/block_pick/eval/rollout_policy.py \
        --checkpoint checkpoints/pick-cube-lime-sim-100-leftcam-heavyaug-dp/pretrained_model --name leftcam_50 --episodes 50
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, expand_presets
import argparse
import copy
import dataclasses
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

from real2sim.common.collect_config import table_raise_for_inches, BoardConfig, CameraRandConfig, CollectConfig, CubeRandConfig, LightRandConfig, SurroundingsConfig, TABLE_29IN_RAISE, TableRandConfig

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", default=None, help="LeRobot pretrained_model directory (--policy diffusion).")
parser.add_argument("--policy", choices=("diffusion", "groot"), default="diffusion",
                    help="diffusion = a LeRobot checkpoint loaded here; groot = a GR00T N1.7 checkpoint served by\n"
                         "real2sim/infra/groot/groot_server.py (host, GR00T env), queried over TCP.")
parser.add_argument("--groot_server", default="127.0.0.1:5557", help="host:port of groot_server.py")
parser.add_argument("--groot_exec", type=int, default=16, help="Ticks executed per GR00T chunk (chunk = 16).")
parser.add_argument("--task", default="pick up the lime green block with the left arm", help="Language for GR00T.")
parser.add_argument("--name", required=True, help="Output set name under --out_root.")
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--num_envs", type=int, default=25)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sampler", choices=("ddpm", "ddim"), default="ddpm", help="ddpm = the checkpoint's own sampler.")
parser.add_argument("--ddim_steps", type=int, default=10)
parser.add_argument("--max_steps", type=int, default=240, help="Ticks per episode before time-out (16 s; demos ~153).")
parser.add_argument("--gripper_max", type=float, default=1.10, help="Clamp on the gripper command (joint limit).")
parser.add_argument("--pin_below", type=float, default=0.01, help="Pin state dims with a training range below this (rad).")
parser.add_argument("--centre", type=float, nargs=2, help="Override the block centre x y (m).")
parser.add_argument("--jitter", type=float, help="Override the +- position jitter (m).")
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--trace", action="store_true",
                    help="Save per-tick TCP pos, block pos, gripper command/state and lift to <episode>/trace.npz.")
parser.add_argument("--board", action="store_true", help="Add the foam board on the table's far edge (BoardConfig).")
parser.add_argument("--robot", choices=("bg2", "sg2"), default="bg2",
                    help="Robot model: the env's FFW_BG2 or FFW_SG2, the real robot (real_gripper/).")
parser.add_argument("--rev1_pads", action="store_true",
                    help="RH-P12-RN(A) Rev 1 fingertip pads on the fingers, as on the real gripper (real_gripper/).")
parser.add_argument("--table_29in", action="store_true",
                    help="Raise the table, board and block 1.1 cm so the table top is 29 in, as the real table.")
parser.add_argument("--table_in", type=float, default=None,
                    help="Table-top height in inches (e.g. 29.25); raises the table, board and block accordingly.")
parser.add_argument("--cad_gripper", action="store_true",
                    help="With --robot sg2: ROBOTIS's RH-P12-RN CAD gripper visuals (real_gripper/cad/).")
parser.add_argument("--wrist_calib", type=str, default=None,
                    help="Dir with left.json/right.json wrist camera corrections (real_gripper/analysis/wrist_calib).")
parser.add_argument("--points", default=None,
                    help="JSON file with a list of [x, y, yaw_deg] block poses (env frame); episode i uses point i (overrides\n"
                         "the sampler; --episodes defaults to the number of points).")
parser.add_argument("--area", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                    help="Place the block uniformly over this rectangle (m, env frame) instead of centre +- jitter.")
parser.add_argument("--dr", action="store_true",
                    help="Domain randomization: backdrop, table look, lights, cameras, block look (collect.py --dr minus the trajectory).")
parser.add_argument("--dr_split", choices=("train", "heldout", "all"), default="train",
                    help="Library textures for --dr: the training ones, or the held-out ones the policy never saw.")
parser.add_argument("--out_root", default="rollouts/pick_cube")
parser.add_argument("--force_miss_dz", type=float, default=0.0,
                    help="Recovery test (2026-11-03): on the policy's FIRST gripper close (cmd > 0.45) hold the arm this many m ABOVE "
                         "its TCP (+ 1 cm random sideways) with IK for --force_miss_ticks, so the close misses the block like the CaP "
                         "training misses (cap/noise.py InducedMiss: executed 2.5-3.5 cm high); then the policy has control again. 0 = off.")
parser.add_argument("--force_miss_ticks", type=int, default=25)
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import cv2
import imageio.v3 as iio
import numpy as np
import torch

from real2sim.common.policy.diffusion_model import OBS_STATE, normalize_state
from real2sim.common.policy.sampler import DDIMSampler
from real2sim.common.sampling import sample_cube_poses
from real2sim.common.scene import PickCubeScene
from real2sim.common.arm_ik import ArmIK


class GrootClient:
    """rollout_policy's view of a GR00T checkpoint served by groot_server.py: same attributes run_batch uses
    (n_action_steps, action_dim, horizon, cfg.image_features) and predict(state22, images) -> raw action chunk."""

    class _Feat:
        def __init__(self, shape): self.shape = shape

    class _Cfg:
        def __init__(self, feats): self.image_features = feats

    def __init__(self, addr, exec_steps, task, device):
        import pickle, socket, struct
        self._pickle, self._struct = pickle, struct
        host, port = addr.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=600)
        self.info = self._call({"info": True})
        self.video_keys, self.state_keys = self.info["video_keys"], self.info["state_keys"]
        self.language_key, self.horizon = self.info["language_key"], int(self.info["action_horizon"])
        self.n_action_steps = min(exec_steps, self.horizon)
        self.action_dim, self.device, self.task = 16, device, task
        feats = {f"observation.images.rgb.{k}": GrootClient._Feat((3, 240, 240)) for k in self.video_keys}  # training frames
        self.cfg = GrootClient._Cfg(feats)

    def _call(self, obj):
        data = self._pickle.dumps(obj, protocol=4)
        self.sock.sendall(self._struct.pack("!Q", len(data)) + data)
        n = self._struct.unpack("!Q", self._recv(8))[0]
        return self._pickle.loads(self._recv(n))

    def _recv(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("groot server closed")
            buf += chunk
        return buf

    def predict(self, state22, images):
        """state22 (B, 22) raw joints, images {key: (B, H, W, 3) uint8 at the training size} -> (B, n_action_steps, 16)."""
        st = state22.detach().cpu().numpy().astype(np.float32)
        slices = {"arm_left": st[:, 0:8], "arm_right": st[:, 8:16]}
        req = {"video": {k: images[f"observation.images.rgb.{k}"].detach().cpu().numpy()[:, None] for k in self.video_keys},
               "state": {k: slices[k][:, None] for k in self.state_keys},
               "language": {self.language_key: [[self.task]] * len(st)}}
        out = self._call(req)["action"][:, :self.n_action_steps]
        return torch.from_numpy(out).to(self.device)

WRIST_KEY = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist",
             "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}
HEAD_KEY = "observation.images.rgb.cam_left_head"
LIFT_THRESH, LIFT_TICKS = 0.05, 15  # the rod evals' "picked" rule


def policy_images(scene, sampler, ids):
    """{camera key: (B, H, W, 3) uint8} for the checkpoint's cameras, in its training image shape."""
    feats = sampler.cfg.image_features
    imgs = {k: v[ids] for k, v in scene.wrist_images().items() if k in feats}
    if HEAD_KEY in feats:
        imgs[HEAD_KEY] = scene.head_image()[ids]
    for k, img in imgs.items():
        h, w = feats[k].shape[1:]
        if tuple(img.shape[1:3]) != (h, w):   # stretch the full view, as the converter did
            a = img.cpu().numpy()
            imgs[k] = torch.from_numpy(np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in a])).to(img.device)
    return imgs


def pinned_dims(sampler, below):
    lo, hi = sampler.pre[f"{OBS_STATE}.min"], sampler.pre[f"{OBS_STATE}.max"]
    return tuple(int(i) for i in ((hi - lo) < below).nonzero().squeeze(-1).tolist())


def save_video(path, frames, fps):
    iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264", pixelformat="yuv420p", quality=9, macro_block_size=8)


DUMP = []
FM = {}   # forced-miss test: {"ik": ArmIK} when --force_miss_dz > 0


def run_batch(scene, sampler, cfg, pins, gen, side, record, ik=None):
    """One episode per env. Returns picked (N,) bool, steps (N,), chunks (N,), max_lift (N,) m and the recorded frames."""
    n, dev, n_act = scene.num_envs, scene.device, sampler.n_action_steps
    fm_state = torch.zeros(n, dtype=torch.long, device=dev)        # 0 armed, 1 holding the arm up, 2 released
    fm_t = torch.zeros(n, dtype=torch.long, device=dev)
    fm_pos, fm_quat = torch.zeros(n, 3, device=dev), torch.zeros(n, 4, device=dev)
    fm_stats = {"triggered": torch.zeros(n, dtype=torch.bool, device=dev), "trigger_tick": torch.full((n,), -1, device=dev),
                "lift_at_release": torch.zeros(n, device=dev), "grip_at_release": torch.zeros(n, device=dev),
                "reopened": torch.zeros(n, dtype=torch.bool, device=dev), "closes": torch.zeros(n, dtype=torch.long, device=dev)}
    prev_closed = torch.zeros(n, dtype=torch.bool, device=dev)
    queue = torch.zeros(n, n_act, sampler.action_dim, device=dev)
    qpos = torch.full((n,), n_act, dtype=torch.long, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    picked = torch.zeros(n, dtype=torch.bool, device=dev)
    chunks = torch.zeros(n, dtype=torch.long, device=dev)
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    lift_run = torch.zeros(n, dtype=torch.long, device=dev)
    max_lift = torch.zeros(n, device=dev)
    frames = {"cam_left_head": [[] for _ in range(n)], "cam_left_wrist": [[] for _ in range(n)]}
    trace = [[] for _ in range(n)]   # per tick: tcp xyz (env frame), block xyz, gripper cmd, gripper joint1, lift
    for _ in range(args.max_steps):
        need = ~done & (qpos >= n_act)
        if need.any():
            ids = need.nonzero().squeeze(-1)
            imgs = policy_images(scene, sampler, ids)
            if isinstance(sampler, GrootClient):
                queue[ids] = sampler.predict(scene.state22()[ids], imgs)          # raw joint targets
            else:
                state = normalize_state(scene.state22()[ids], sampler.pre, pinned=pins)
                ims = [sampler.normalize_image(k, imgs[k]) for k in sampler.cfg.image_features]
                cond = sampler.encode(sampler.make_batch(state, ims))
                x_t = torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=gen)
                queue[ids] = sampler.sample(cond, x_t)
                if os.environ.get("DUMP_OBS"):   # debug: raw state + policy images + predicted chunk per chunk call
                    DUMP.append({"t": int(steps[ids[0]]), "ids": ids.cpu().numpy(), "state": scene.state22()[ids].cpu().numpy(),
                                 "chunk": sampler.unnormalize(queue[ids]).cpu().numpy(),
                                 **{k: imgs[k].cpu().numpy() for k in imgs}})
            qpos[ids] = 0
            chunks[ids] += 1
        targets = queue[torch.arange(n, device=dev), qpos.clamp(max=n_act - 1)]
        if not isinstance(sampler, GrootClient):
            targets = sampler.unnormalize(targets)
        keep = done[:, None]  # finished envs hold their last targets
        arm_l = targets[:, 0:7]
        if FM:
            closed = targets[:, 7] > 0.45
            fm_stats["closes"] += (closed & ~prev_closed & ~done).long(); prev_closed = closed
            trig = (fm_state == 0) & ~done & closed
            if trig.any():
                p, q = FM["ik"].tcp_pose_w()
                ang = torch.rand(n, device=dev, generator=gen) * 2 * math.pi
                off = torch.stack([0.01 * ang.cos(), 0.01 * ang.sin(), torch.full_like(ang, args.force_miss_dz)], -1)
                fm_pos = torch.where(trig[:, None], p + off, fm_pos); fm_quat = torch.where(trig[:, None], q, fm_quat)
                fm_state[trig] = 1; fm_stats["triggered"] |= trig; fm_stats["trigger_tick"][trig] = steps[trig]
            act = (fm_state == 1) & ~done
            if act.any():
                arm_l = torch.where(act[:, None], FM["ik"].step(fm_pos, fm_quat), arm_l)
            fm_t += act.long()
            rel = act & (fm_t >= args.force_miss_ticks)
            if rel.any():
                fm_state[rel] = 2
                fm_stats["lift_at_release"][rel] = scene.cube_lift()[rel]; fm_stats["grip_at_release"][rel] = scene.gripper_joint1("l")[rel]
            fm_stats["reopened"] |= (fm_state == 2) & ~rel & ~done & (targets[:, 7] < 0.40)
        scene.set_arm_targets("l", torch.where(keep, scene.targets[:, scene.arm_ids["l"]], arm_l))
        scene.set_arm_targets("r", torch.where(keep, scene.targets[:, scene.arm_ids["r"]], targets[:, 8:15]))
        for s, i in (("l", 7), ("r", 15)):
            cur = scene.targets[:, scene.grip_ids[s][0]]
            scene.set_gripper_targets(s, torch.where(done, cur, targets[:, i].clamp(max=args.gripper_max)))
        if record:
            head = scene.head_image().cpu().numpy()
            lw = scene.wrist_images()["observation.images.rgb.cam_left_wrist"].cpu().numpy()
            for i in (~done).nonzero().squeeze(-1).tolist():
                frames["cam_left_head"][i].append(head[i])
                frames["cam_left_wrist"][i].append(lw[i])
        scene.step()
        running = ~done
        if ik is not None:
            tcp = ik.tcp_pose_w()[0] - scene.origins
            row = torch.cat([tcp, scene.cube_pose_env()[:, :3], targets[:, 7:8], scene.gripper_joint1("l")[:, None],
                             scene.cube_lift()[:, None]], -1).cpu().numpy()
            for i in running.nonzero().squeeze(-1).tolist():
                trace[i].append(row[i])
        qpos += running.long()
        steps += running.long()
        lift = scene.cube_lift()
        max_lift = torch.where(running, torch.maximum(max_lift, lift), max_lift)
        lift_run = torch.where(running & (lift >= LIFT_THRESH), lift_run + 1, torch.zeros_like(lift_run))
        picked |= running & (lift_run >= LIFT_TICKS)
        done |= picked | (steps >= args.max_steps)
        if done.all():
            break
    run_batch.fm_stats = {k: v.cpu().tolist() for k, v in fm_stats.items()}
    return picked, steps, chunks, max_lift, frames, trace


def main():
    cfg = CollectConfig(arm="l")
    if args.centre: cfg.sampling.centre = tuple(args.centre)
    if args.jitter is not None: cfg.sampling.jitter = args.jitter
    if args.board: cfg.scene.board = BoardConfig()
    cfg.scene.robot = args.robot
    if args.rev1_pads: cfg.scene.rev1_pads = True
    if args.table_29in: cfg.scene.table_raise = TABLE_29IN_RAISE
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.cad_gripper: cfg.scene.cad_gripper = True
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    if args.area: cfg.sampling.area = tuple(args.area)
    if args.dr:
        cfg.scene.surroundings = SurroundingsConfig(texture_split=args.dr_split)
        cfg.scene.table_rand = TableRandConfig(texture_split=args.dr_split)
        cfg.scene.light_rand = LightRandConfig()
        cfg.scene.camera_rand = CameraRandConfig()
        cfg.scene.cube_rand = CubeRandConfig()
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda:0"
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    if args.policy == "groot":
        sampler = GrootClient(args.groot_server, args.groot_exec, args.task, device)
        pins = ()
        args.checkpoint = sampler.info["checkpoint"]
        print(f"[ROLLOUT] GR00T server {args.groot_server}: {sampler.info}", flush=True)
    else:
        assert args.checkpoint, "--checkpoint is required with --policy diffusion"
        sampler = DDIMSampler(args.checkpoint, num_steps=args.ddim_steps, device=device, ddpm=args.sampler == "ddpm")
        pins = pinned_dims(sampler, args.pin_below)
    cfg.scene.head_camera = HEAD_KEY in sampler.cfg.image_features or not args.no_video
    points = None
    if args.points:
        points = [list(map(float, p)) + [0.0] * (3 - len(p)) for p in json.load(open(args.points))]
        args.episodes = len(points)
    n_env = min(args.num_envs, args.episodes)
    scene = PickCubeScene(n_env, device, cfg.cube, cfg.scene)
    ik = ArmIK(scene.robot, "l", device) if args.trace else None   # FK only, for the TCP trace
    if args.force_miss_dz > 0:
        FM["ik"] = ArmIK(scene.robot, "l", device, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
                         damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
    n, side = scene.num_envs, cfg.arm
    print(f"[ROLLOUT] {args.episodes} episodes, {n} envs, policy {args.policy}, sampler {args.sampler}"
          f"{'' if args.sampler == 'ddpm' else '-' + str(args.ddim_steps)}, exec {sampler.n_action_steps}/{sampler.horizon},"
          f" cameras {list(sampler.cfg.image_features)}, pinned state dims {pins}", flush=True)
    episodes, ep_id, n_batches = [], 0, 0
    t0 = time.time()
    with torch.no_grad():
        while ep_id < args.episodes:
            n_batches += 1
            if points is not None:   # fixed poses, episode ep_id + i gets point ep_id + i (the last one repeats as filler)
                idx = [min(ep_id + i, len(points) - 1) for i in range(n)]
                cube_xy_yaw = torch.tensor([points[i] for i in idx], dtype=torch.float32, device=device)
            else:
                cube_xy_yaw = sample_cube_poses(n, scene, cfg, side, gen, device)
            cube_pos, _ = scene.reset(cube_xy_yaw, gen)
            if n_batches == 1:  # renderer ghost of the block at its spawn position fades slowest after startup
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
            picked, steps, chunks, max_lift, frames, trace = run_batch(scene, sampler, cfg, pins, gen, side, not args.no_video, ik)
            final_pos = scene.cube_pose_env()[:, :3]
            for i in range(n):
                if ep_id >= args.episodes:
                    break
                meta = {"episode": ep_id, "picked": bool(picked[i]), "steps": int(steps[i]), "chunks": int(chunks[i]),
                        "max_lift_m": round(float(max_lift[i]), 4), "cube_init_xy_yaw": cube_xy_yaw[i].tolist(),
                        "cube_settled_pos": (cube_pos[i] - scene.origins[i]).tolist(),
                        "cube_final_pos": final_pos[i].tolist(), "gripper_l_joint1_end": float(scene.gripper_joint1("l")[i]),
                        "dr": copy.deepcopy(scene.dr_info[i])}
                if FM:
                    meta["force_miss"] = {k: v[i] for k, v in run_batch.fm_stats.items()}
                ep_dir = os.path.join(out_dir, f"episode_{ep_id:02d}")
                os.makedirs(ep_dir, exist_ok=True)
                if not args.no_video:
                    for cam, fr in frames.items():
                        save_video(os.path.join(ep_dir, f"{cam}.mp4"), fr[i], cfg.scene.fps)
                if args.trace:
                    np.savez(os.path.join(ep_dir, "trace.npz"), trace=np.stack(trace[i]),
                             columns=np.array(["tcp_x", "tcp_y", "tcp_z", "cube_x", "cube_y", "cube_z", "grip_cmd", "grip_joint1", "lift"]))
                with open(os.path.join(ep_dir, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=1)
                episodes.append(meta)
                ep_id += 1
            k = sum(e["picked"] for e in episodes)
            print(f"[ROLLOUT] batch {n_batches}: {int(picked[:ep_id].sum())}/{min(n, ep_id)} picked, total {k}/{ep_id},"
                  f" {(time.time() - t0) / 60:.1f} min", flush=True)
    k = sum(e["picked"] for e in episodes)
    summary = {"picked": k, "episodes": len(episodes), "success": round(k / len(episodes), 4),
               "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 1),
               "picked_x": [round(e["cube_settled_pos"][0], 3) for e in episodes if e["picked"]],
               "failed_x": [round(e["cube_settled_pos"][0], 3) for e in episodes if not e["picked"]]}
    if FM:
        tr = [e for e in episodes if e["force_miss"]["triggered"]]
        missed = [e for e in tr if e["force_miss"]["lift_at_release"] < 0.01]
        summary["force_miss"] = {"triggered": len(tr), "missed": len(missed),
                                 "reopened_after_miss": sum(e["force_miss"]["reopened"] for e in missed),
                                 "picked_after_miss": sum(e["picked"] for e in missed),
                                 "never_closed": len(episodes) - len(tr)}
        print(f"[ROLLOUT] force_miss: {summary['force_miss']}", flush=True)
    if DUMP:
        np.savez_compressed(os.path.join(out_dir, "obs_dump.npz"), **{f"{i}_{k}": v for i, d in enumerate(DUMP) for k, v in d.items()})
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"summary": summary, "episodes": episodes, "pinned_state_dims": pins,
                   "config": dataclasses.asdict(cfg), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
                   "minutes": round((time.time() - t0) / 60, 2)}, f, indent=1)
    print(f"[ROLLOUT] done: {k}/{len(episodes)} picked ({100 * k / len(episodes):.0f}%) -> {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
