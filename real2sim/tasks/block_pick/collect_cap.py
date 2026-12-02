"""Collect pick-cube demonstrations with a code-as-policy PROGRAM instead of the fixed GraspPlanner (cap/README.md).

Same scene, IK, recorder, randomization flags, output layout and success check as collect.py; the per-tick targets come
from cap/scheduler.py running one `play_once(api, rng)` generator per env (cap/programs/*.py). Extra arrays/meta: the
recorded `phase` is the skill tag index (TAGS in index.json), meta has program_result / params / skills / noise /
induced_miss and the program's sha. Executed-only perturbations: --noise_scale (TagNoise) and --p_miss (InducedMiss).

Usage (inside the container, from the repo root; or real2sim/run.sh --gpu <N> real2sim/tasks/block_pick/collect_cap.py --name <name> [args]):
    CUDA_VISIBLE_DEVICES=5 /isaac-sim/python.sh real2sim/tasks/block_pick/collect_cap.py --name cap_test \
        --program real2sim/tasks/block_pick/programs/block_pick_v0.py --episodes 100 --num_envs 16 [collect.py flags]
    --parity_rng  burns the same random numbers GraspPlanner.plan() would, so a run with the same seed and flags places
                  the blocks exactly as collect.py does (pairwise comparison, cap/compare_parity.py).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import copy
import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

from real2sim.common.collect_config import BoardConfig, CameraRandConfig, CollectConfig, CubeRandConfig, LightRandConfig, SurroundingsConfig, TABLE_29IN_RAISE, TableRandConfig, TrajectoryRandConfig, table_raise_for_inches

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, help="Output set name under --out_root.")
parser.add_argument("--program", required=True, help="Program file defining play_once(api, rng) (cap/programs/).")
parser.add_argument("--episodes", type=int, default=100, help="Successful episodes to collect.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--arm", choices=("l", "r"), default="l")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--keep_failed", action="store_true", help="Also save failed episodes (flagged in meta.json).")
parser.add_argument("--no_head", action="store_true", help="Do not record the head camera.")
parser.add_argument("--max_batches", type=int, default=0, help="Stop after this many batches (0 = until --episodes).")
parser.add_argument("--max_ticks", type=int, default=450, help="Give up on a batch after this many ticks (a two-attempt episode is ~360).")
parser.add_argument("--out_root", default="data_local/sim_demos")
# cap
parser.add_argument("--noise_scale", type=float, default=0.0, help="Executed-only joint pushes in reach/lift (cap/noise.py TagNoise); 0 = off.")
parser.add_argument("--noise_tags", default="reach,lift", help="Skill tags the pushes may land in.")
parser.add_argument("--p_miss", type=float, default=0.0, help="Share of envs whose first close is executed 3 cm too high so the grasp misses (InducedMiss).")
parser.add_argument("--parity_rng", action="store_true", help="Consume the generator exactly as collect.py's planner does (same block placements).")
# scene / sampling / DR flags, as collect.py
parser.add_argument("--centre", type=float, nargs=2); parser.add_argument("--jitter", type=float)
parser.add_argument("--tilt", type=float, nargs=2); parser.add_argument("--azimuth", type=float, nargs=2)
parser.add_argument("--board", action="store_true"); parser.add_argument("--robot", choices=("bg2", "sg2"), default="bg2")
parser.add_argument("--rev1_pads", action="store_true"); parser.add_argument("--table_in", type=float, default=None)
parser.add_argument("--cad_gripper", action="store_true"); parser.add_argument("--wrist_calib", type=str, default=None)
parser.add_argument("--table_29in", action="store_true"); parser.add_argument("--max_shoulder_dist", type=float, default=None)
parser.add_argument("--ring", type=float, nargs=4, default=None); parser.add_argument("--reach_centre", type=float, nargs=2, default=None)
parser.add_argument("--exclude_live_profile", action="store_true"); parser.add_argument("--reach_profile", default=None)
parser.add_argument("--area", type=float, nargs=4)
parser.add_argument("--yaw_abs_range", type=float, nargs=2, default=None, help="block |yaw| uniform in [LO, HI] deg, random sign")
parser.add_argument("--surroundings", action="store_true"); parser.add_argument("--rand_table", action="store_true")
parser.add_argument("--rand_lights", action="store_true"); parser.add_argument("--rand_cameras", action="store_true")
parser.add_argument("--rand_cube", action="store_true"); parser.add_argument("--rand_traj", action="store_true")
parser.add_argument("--dr", action="store_true")
parser.add_argument("--start_pose_rand", action="store_true"); parser.add_argument("--gripper_rand", action="store_true")
parser.add_argument("--motion_noise", action="store_true", help="dr2 pushes (ignored here: use --noise_scale).")
parser.add_argument("--spot_lights", action="store_true"); parser.add_argument("--table_dz", type=float, default=0.0)
parser.add_argument("--dr2", action="store_true")
# visual / physical ablation (real2sim/tasks/block_pick/experiments/ablation_vp/README.md, user 2026-11-06)
parser.add_argument("--dr_visual", action="store_true", help="Visual-only DR: --surroundings --rand_table --rand_cube + dr2 room"
                    " lights (DR2_LIGHTS) + spot lights. No start-pose / camera / table-height changes.")
parser.add_argument("--dr_physical", action="store_true", help="Physical-only DR: --start_pose_rand + dr2 camera mount/FOV jitter"
                    " (DR2_CAMERAS); table height via --table_dz. Looks and lights stay nominal.")
parser.add_argument("--split_rng", action="store_true", help="One generator per random stream (placement, program, gripper,"
                    " start pose, each scene randomizer) so runs with the same seed but different DR get the same block poses,"
                    " motion params and gripper commands per (batch, env). Placement reach check uses the table without --table_dz.")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.recorder import ARRAYS, EpisodeRecorder  # noqa: E402
from real2sim.common.sampling import sample_cube_poses  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP  # noqa: E402
from real2sim.common.randomization.dr2_config import DR2_CAMERAS, DR2_LIGHTS, GripperCmdRandConfig, SpotLightConfig, StartPoseRandConfig  # noqa: E402
from real2sim.common.cap.noise import InducedMiss, TagNoise  # noqa: E402
from real2sim.common.cap.program import load_program  # noqa: E402
from real2sim.common.cap.scheduler import CapScheduler  # noqa: E402
from real2sim.common.cap.skills import TAGS  # noqa: E402

CAMERA_FILES = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist",
              "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}


class OwnGen:
    """A scene randomizer that always draws from its own generator (--split_rng), whatever scene.reset passes."""
    def __init__(self, inner, gen):
        self.inner, self.gen = inner, gen

    def randomize(self, env_ids, generator=None):
        return self.inner.randomize(env_ids, self.gen)

    def __getattr__(self, k):
        return getattr(self.inner, k)


def build_config():
    cfg = CollectConfig(arm=args.arm)
    cfg.scene.head_camera = not args.no_head
    if args.centre: cfg.sampling.centre = tuple(args.centre)
    if args.jitter is not None: cfg.sampling.jitter = args.jitter
    if args.board: cfg.scene.board = BoardConfig()
    cfg.scene.robot = args.robot
    if args.rev1_pads: cfg.scene.rev1_pads = True
    if args.table_29in: cfg.scene.table_raise = TABLE_29IN_RAISE
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.cad_gripper: cfg.scene.cad_gripper = True
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    apply_real_sim_args(args, cfg.scene, cfg.cube)
    if args.area: cfg.sampling.area = tuple(args.area)
    if args.max_shoulder_dist is not None: cfg.sampling.max_shoulder_dist = args.max_shoulder_dist
    if args.ring: cfg.sampling.ring = tuple(args.ring)
    if args.reach_centre: cfg.sampling.reach_centre = tuple(args.reach_centre)
    if args.exclude_live_profile: cfg.sampling.exclude_live_profile = True
    if args.yaw_abs_range: cfg.sampling.yaw_abs_range = tuple(args.yaw_abs_range)
    if args.reach_profile:
        cfg.sampling.reach_profile = tuple(tuple(float(v) for v in kv.split(":")) for kv in args.reach_profile.split(","))
    if args.surroundings or args.dr: cfg.scene.surroundings = SurroundingsConfig()
    if args.rand_table or args.dr: cfg.scene.table_rand = TableRandConfig()
    if args.rand_lights or args.dr: cfg.scene.light_rand = LightRandConfig()
    if args.rand_cameras or args.dr: cfg.scene.camera_rand = CameraRandConfig()
    if args.rand_cube or args.dr: cfg.scene.cube_rand = CubeRandConfig()
    if args.rand_traj or args.dr: cfg.traj_rand = TrajectoryRandConfig()
    if args.dr2:
        cfg.scene.light_rand, cfg.scene.camera_rand, cfg.traj_rand = DR2_LIGHTS, DR2_CAMERAS, TrajectoryRandConfig()
    if args.dr_visual:
        cfg.scene.surroundings, cfg.scene.table_rand, cfg.scene.cube_rand = SurroundingsConfig(), TableRandConfig(), CubeRandConfig()
        cfg.scene.light_rand = DR2_LIGHTS
    if args.dr_physical:
        cfg.scene.camera_rand = DR2_CAMERAS
    cfg.scene.table_raise += args.table_dz
    if args.tilt: cfg.grasp.tilt_deg = tuple(args.tilt)
    if args.azimuth: cfg.grasp.azimuth_deg = tuple(args.azimuth)
    return cfg


def main():
    cfg = build_config()
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda:0"
    scene = PickCubeScene(args.num_envs, device, cfg.cube, cfg.scene)
    n, side = scene.num_envs, cfg.arm
    ik = ArmIK(scene.robot, side, device, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
               damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
    gen = torch.Generator(device=device).manual_seed(args.seed)             # placements + scene DR, as collect.py
    gen_prog = torch.Generator(device=device).manual_seed(args.seed + 7919)  # program params, noise, misses
    if args.split_rng:   # each stream its own generator: changing which DR is on leaves the others' draws unchanged
        mk = lambda k: torch.Generator(device=device).manual_seed(args.seed * 1000 + k)
        gen_noise, gen_grip, gen_pose = mk(11), mk(12), mk(13)
        sample_cfg = copy.deepcopy(cfg)
        sample_cfg.scene.table_raise -= args.table_dz    # same reach check (same placements) at every table height
    else:
        gen_noise = gen_grip = gen_pose = gen_prog
        sample_cfg = cfg
    src, sha, consts, params = load_program(args.program)
    sched = CapScheduler({side: ik}, scene, cfg.grasp, cfg.success, cfg.scene.fps, device, src, params, consts, gen_prog,
                         args.seed)
    noise = TagNoise(ik.active, cfg.scene.fps, device, gen_noise, tags=tuple(args.noise_tags.split(",")),
                     scale=args.noise_scale) if args.noise_scale > 0 else None
    miss = InducedMiss(n, device, gen_noise, p_miss=args.p_miss) if args.p_miss > 0 else None
    # ---- dr2 (each None = off); motion_noise is replaced by TagNoise
    dr2 = {"start_pose": StartPoseRandConfig() if args.start_pose_rand or args.dr2 or args.dr_physical else None,
           "gripper_cmd": GripperCmdRandConfig() if args.gripper_rand or args.dr2 else None,
           "spot_lights": SpotLightConfig() if args.spot_lights or args.dr2 or args.dr_visual else None, "table_dz": args.table_dz}
    index_dr2 = {k: (dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k, v in dr2.items()}
    sampler = grip_sampler = None
    if args.split_rng:   # start pose and gripper commands from separate generators (gripper values shared across DR sets)
        from real2sim.common.randomization.start_pose import StartPoseSampler
        sampler = StartPoseSampler(scene, side, dr2["start_pose"], None, cfg.grasp, device, gen_pose)
        if dr2["gripper_cmd"]:
            grip_sampler = StartPoseSampler(scene, side, None, dr2["gripper_cmd"], cfg.grasp, device, gen_grip)
    elif dr2["start_pose"] or dr2["gripper_cmd"]:
        from real2sim.common.randomization.start_pose import StartPoseSampler
        sampler = StartPoseSampler(scene, side, dr2["start_pose"], dr2["gripper_cmd"], cfg.grasp, device, gen)
    if dr2["spot_lights"]:
        from real2sim.common.randomization.spot_lights import SpotLightRandomizer
        scene.randomizers["spots"] = SpotLightRandomizer(scene.unwrapped.scene.env_prim_paths,
                                                         SCANNED_TABLE_TOP + cfg.scene.table_raise, dr2["spot_lights"], device)
    if args.split_rng:
        for name in sorted(scene.randomizers):
            scene.randomizers[name] = OwnGen(scene.randomizers[name], torch.Generator(device=device).manual_seed(
                args.seed * 1000 + 20 + sum(map(ord, name))))
    cameras = dict(CAMERA_FILES)
    if cfg.scene.head_camera:
        cameras["cam_left_head"] = "cam_left_head.mp4"
    extra = (("exec_push",) if (noise or miss) else ())
    rec = EpisodeRecorder(n, cameras, cfg.scene.fps, arrays=ARRAYS + extra)
    parity_cols = 2 + (len(cfg.grasp.durations_s) + 1 + 7 if cfg.traj_rand is not None else 0)
    print(f"[COLLECT] {n} envs, arm {side}, program {os.path.basename(args.program)} sha {sha}, params {sorted(params)},"
          f" noise_scale {args.noise_scale}, p_miss {args.p_miss}, TCP offset {[round(v, 4) for v in ik.offset_pos.tolist()]}",
          flush=True)
    index = {"config": dataclasses.asdict(cfg), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
             "dr2": index_dr2, "program": {"path": args.program, "sha": sha, "source": src, "params": params,
                                           "nominal": consts}, "tags": list(TAGS), "episodes": []}
    n_ok = n_fail = ep_id = n_batches = 0
    status_counts = {}
    t0 = time.time()
    while n_ok < args.episodes and (not args.max_batches or n_batches < args.max_batches):
        n_batches += 1
        cube_xy_yaw = sample_cube_poses(n, scene, sample_cfg, side, gen, device)
        with torch.no_grad():
            offsets = None
            if sampler is not None:
                offsets, sched.grip_open[side], sched.grip_close[side] = sampler.sample(n)
            if grip_sampler is not None:
                g_off, sched.grip_open[side], sched.grip_close[side] = grip_sampler.sample(n)
                offsets = offsets.clone()
                offsets[:, grip_sampler.grip_ids] = g_off[:, grip_sampler.grip_ids]
            cube_pos, cube_quat = scene.reset(cube_xy_yaw, gen, joint_offsets=offsets)
            if n_batches == 1:
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
            if args.parity_rng:
                torch.rand(n, parity_cols, device=device, generator=gen)
            sched.start(scene.table_top_z)
            if noise is not None:
                noise.start(n)
            if miss is not None:
                miss.start()
            rec.clear()
            for tick in range(args.max_ticks):
                pos, quat, grip, tag = sched.targets()[side]
                active = sched.active
                q_clean = ik.step(pos, quat)
                scene.set_arm_targets(side, q_clean)
                scene.set_gripper_targets(side, grip)
                push = None
                if miss is not None:
                    tags = sched.tags()
                    pos_exec = miss.perturbed_target(pos, tags, tick)
                    if pos_exec is not None:
                        push = ik.step(pos_exec, quat) - q_clean
                if noise is not None:
                    off = noise.offset(sched.tags())
                    if off is not None:
                        push = off if push is None else push + off
                if push is not None:
                    scene.set_arm_exec_offset(side, push)
                elif extra:
                    scene.set_arm_exec_offset(side, None)
                    push = torch.zeros(n, 7, device=device)
                tcp_pos, tcp_quat = ik.tcp_pose_w()
                ids = active.nonzero().squeeze(-1).tolist()
                arrays = {"state": scene.state22(), "action": scene.action16(), "cube_pose": scene.cube_pose_env(),
                          "tcp_pose": torch.cat([tcp_pos - scene.origins, tcp_quat], -1),
                          "tcp_target": torch.cat([pos - scene.origins, quat], -1), "phase": tag}
                if extra:
                    arrays["exec_push"] = push
                arrays = {k: v[ids].cpu().numpy() for k, v in arrays.items()}
                wrist = scene.wrist_images()
                images = {WRIST_KEYS[k]: v[ids].cpu().numpy() for k, v in wrist.items()}
                if cfg.scene.head_camera:
                    images["cam_left_head"] = scene.head_image()[ids].cpu().numpy()
                rec.add(ids, arrays, images)
                scene.step()
                sched.advance()
                if sched.done.all():
                    break
            lift = scene.cube_lift()
            grip_q = scene.gripper_joint1(side)
            held = grip_q < sched.grip_close[side] - cfg.success.closed_margin
            done = torch.as_tensor(sched.done, device=device)
            success = done & (lift >= cfg.success.lift_thresh) & held
        # ---- save
        for i in range(n):
            ok = bool(success[i])
            n_ok += ok
            n_fail += not ok
            info = sched.info(i)
            st = info["program_result"].get("status", "?") if not ok else "OK"
            status_counts[st] = status_counts.get(st, 0) + 1
            if (ok and n_ok > args.episodes) or (not ok and not args.keep_failed):
                continue
            meta = {"episode": ep_id, "success": ok, "arm": side, "cube_init_xy_yaw": cube_xy_yaw[i].tolist(),
                    "cube_settled_pos": (cube_pos[i] - scene.origins[i]).tolist(),
                    "cube_lift": float(lift[i]), "gripper_joint1_end": float(grip_q[i]),
                    "final_phase": sched.tags()[i], "table_top_z": scene.table_top_z,
                    "program_sha": sha, **info, "dr": copy.deepcopy(scene.dr_info[i])}
            if sampler is not None:
                meta["start_pose"] = sampler.info(i)
            if grip_sampler is not None:
                gi = grip_sampler.info(i)
                meta["start_pose"]["gripper_open"], meta["start_pose"]["gripper_close"] = gi["gripper_open"], gi["gripper_close"]
            if args.split_rng:
                meta["pair_key"] = [args.seed, n_batches, i]    # same key = same block pose, params, gripper in every DR set
            if noise is not None:
                meta["noise"] = noise.info(i)
            if miss is not None:
                meta.update(miss.info(i))
            rec.save(i, os.path.join(out_dir, f"episode_{ep_id:04d}"), meta)
            index["episodes"].append({**meta, "length": rec.length(i)})
            ep_id += 1
        index["status_counts"] = status_counts
        with open(os.path.join(out_dir, "index.json"), "w") as f:
            json.dump(index, f, indent=1)
        print(f"[COLLECT] batch {n_batches}: {n_ok} ok / {n_fail} failed so far, {ep_id} saved, statuses {status_counts},"
              f" {time.time() - t0:.0f} s", flush=True)
    print(f"[COLLECT] done: {ep_id} episodes in {out_dir} ({n_ok} successes, {n_fail} failures)", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
