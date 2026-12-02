"""Collect pick-cube demonstrations in the simulator with the scripted grasp planner (left arm by default).

Each batch: every env gets the robot at the yaml start pose and the block just below the left wrist camera (+- jitter);
the planner reaches, approaches, closes, lifts; every tick is recorded at 15 Hz in the real datasets' layout
(observation.state 22, action 16 = the joint targets sent, wrist cameras 424x240 portrait, head camera 672x376).
An episode succeeds when the cube is lifted >= lift_thresh and still held; only successes are kept unless
--keep_failed. Output: data_local/sim_demos/<name>/episode_XXXX/ + index.json. Convert with to_lerobot.py.

Usage (inside the container, from the repo root; or real2sim/run.sh --gpu <N> real2sim/tasks/block_pick/collect.py --name <name> [args]):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh real2sim/tasks/block_pick/collect.py --name pick_cube_left --episodes 200 --num_envs 16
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


from isaaclab.app import AppLauncher

from real2sim.common.collect_config import BoardConfig, CameraRandConfig, CollectConfig, CubeRandConfig, LightRandConfig, SurroundingsConfig, TABLE_29IN_RAISE, TableRandConfig, TrajectoryRandConfig, table_raise_for_inches

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, help="Output set name under --out_root.")
parser.add_argument("--episodes", type=int, default=100, help="Successful episodes to collect.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--arm", choices=("l", "r"), default="l")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--keep_failed", action="store_true", help="Also save failed episodes (flagged in meta.json).")
parser.add_argument("--no_head", action="store_true", help="Do not record the head camera.")
parser.add_argument("--max_batches", type=int, default=0, help="Stop after this many batches (0 = until --episodes).")
parser.add_argument("--max_ticks", type=int, default=300, help="Give up on a batch after this many ticks.")
parser.add_argument("--out_root", default="data_local/sim_demos")
parser.add_argument("--centre", type=float, nargs=2, help="Override the block centre x y (m).")
parser.add_argument("--jitter", type=float, help="Override the +- position jitter (m).")
parser.add_argument("--tilt", type=float, nargs=2, help="Override the approach tilt range (deg).")
parser.add_argument("--azimuth", type=float, nargs=2, help="Override the approach azimuth range (deg).")
parser.add_argument("--board", action="store_true", help="Add the foam board on the table's far edge (BoardConfig).")
parser.add_argument("--robot", choices=("bg2", "sg2"), default="bg2",
                    help="Robot model: the env's FFW_BG2 or FFW_SG2, the real robot (real_gripper/).")
parser.add_argument("--rev1_pads", action="store_true",
                    help="RH-P12-RN(A) Rev 1 fingertip pads on the fingers, as on the real gripper (real_gripper/).")
parser.add_argument("--table_in", type=float, default=None,
                    help="Table-top height in inches (e.g. 29.25); raises the table, board and block accordingly.")
parser.add_argument("--cad_gripper", action="store_true",
                    help="With --robot sg2: ROBOTIS's RH-P12-RN CAD gripper visuals (real_gripper/cad/).")
parser.add_argument("--wrist_calib", type=str, default=None,
                    help="Dir with left.json/right.json wrist camera corrections (real_gripper/analysis/wrist_calib).")
parser.add_argument("--table_29in", action="store_true",
                    help="Raise the table, board and block 1.1 cm so the table top is 29 in, as the real table.")
parser.add_argument("--max_shoulder_dist", type=float, default=None,
                    help="override the 0.80 m reach check (block centre to shoulder, 3-D); for reach tests")
parser.add_argument("--ring", type=float, nargs=4, default=None, metavar=("RMIN", "RMAX", "AMIN", "AMAX"),
                    help="also sample only where the block is RMIN-RMAX m (horizontal) from the shoulder at bearing AMIN-AMAX deg")
parser.add_argument("--reach_centre", type=float, nargs=2, default=None, metavar=("SX", "SY"),
                    help="measure --reach_profile from this (x, y) instead of the live shoulder (SamplingConfig.reach_centre)")
parser.add_argument("--yaw_abs_range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="block |yaw| uniform in [LO, HI] deg, random sign (default: uniform +-yaw_jitter_deg = +-10)")
parser.add_argument("--exclude_live_profile", action="store_true",
                    help="also drop blocks inside the profile around the live shoulder (region10k top-up strip)")
parser.add_argument("--reach_profile", default=None,
                    help="'deg:r,deg:r,...' sample only inside the measured pickable region (see SamplingConfig.reach_profile)")
parser.add_argument("--area", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                    help="Place the block uniformly over this rectangle (m, env frame) instead of centre +- jitter.")
parser.add_argument("--surroundings", action="store_true",
                    help="Randomized backdrop around the table: real lab backgrounds or library textures (SurroundingsConfig).")
parser.add_argument("--rand_table", action="store_true", help="Randomized table look per episode (TableRandConfig).")
parser.add_argument("--rand_lights", action="store_true", help="Randomized lights per episode (LightRandConfig).")
parser.add_argument("--rand_cameras", action="store_true", help="Jittered camera mounts and FOV per episode (CameraRandConfig).")
parser.add_argument("--rand_cube", action="store_true", help="Jittered block colour and roughness per episode (CubeRandConfig).")
parser.add_argument("--rand_traj", action="store_true",
                    help="Varied grasp timing, pre-close pause, pre-grasp distance, lift height, reach path (TrajectoryRandConfig).")
parser.add_argument("--dr", action="store_true", help="All domain randomization: --surroundings --rand_table --rand_lights"
                    " --rand_cameras --rand_cube --rand_traj.")
# dr2 (dr2/README.md, user plan 2026-10-31)
parser.add_argument("--start_pose_rand", action="store_true", help="dr2 item 1: small start-pose offset per episode (StartPoseRandConfig).")
parser.add_argument("--gripper_rand", action="store_true", help="dr2 item 2b: gripper open/close commands per episode (GripperCmdRandConfig).")
parser.add_argument("--motion_noise", action="store_true",
                    help="dr2 item 2c: pushes on the executed arm command in reach/approach; recorded actions stay clean (MotionNoiseConfig).")
parser.add_argument("--spot_lights", action="store_true", help="dr2 item 4: light pools on the table (SpotLightConfig).")
parser.add_argument("--table_dz", type=float, default=0.0, help="dr2 item 3: extra table-top offset (m) on top of --table_in.")
parser.add_argument("--dr2", action="store_true", help="All of dr2: --start_pose_rand --gripper_rand --motion_noise --spot_lights"
                    " --rand_traj + the wider lights (DR2_LIGHTS) and camera jitter (DR2_CAMERAS). Backdrop / table look /"
                    " block colour stay nominal unless --surroundings / --rand_table / --rand_cube (or --dr) are given.")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

from real2sim.common.arm_ik import ArmIK
from real2sim.common.grasp_planner import DONE, PHASES, GraspPlanner
from real2sim.common.recorder import ARRAYS, EpisodeRecorder
from real2sim.common.sampling import sample_cube_poses
from real2sim.common.scene import PickCubeScene
from real2sim.common.collect_config import SCANNED_TABLE_TOP
from real2sim.common.randomization.dr2_config import DR2_CAMERAS, DR2_LIGHTS, GripperCmdRandConfig, MotionNoiseConfig, SpotLightConfig, StartPoseRandConfig

CAMERA_FILES = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist",
              "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}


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
    gen = torch.Generator(device=device).manual_seed(args.seed)
    planner = GraspPlanner(ik, cfg.grasp, cfg.scene.fps, device, gen, rand=cfg.traj_rand)
    # ---- dr2 (each None = off)
    dr2 = {"start_pose": StartPoseRandConfig() if args.start_pose_rand or args.dr2 else None,
           "gripper_cmd": GripperCmdRandConfig() if args.gripper_rand or args.dr2 else None,
           "motion_noise": MotionNoiseConfig() if args.motion_noise or args.dr2 else None,
           "spot_lights": SpotLightConfig() if args.spot_lights or args.dr2 else None, "table_dz": args.table_dz}
    index_dr2 = {k: (dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k, v in dr2.items()}
    sampler = noise = None
    if dr2["start_pose"] or dr2["gripper_cmd"]:
        from real2sim.common.randomization.start_pose import StartPoseSampler
        sampler = StartPoseSampler(scene, side, dr2["start_pose"], dr2["gripper_cmd"], cfg.grasp, device, gen)
    if dr2["motion_noise"]:
        from real2sim.common.randomization.motion_noise import MotionNoise
        noise = MotionNoise(dr2["motion_noise"], ik.active, cfg.scene.fps, device, gen)
    if dr2["spot_lights"]:
        from real2sim.common.randomization.spot_lights import SpotLightRandomizer
        scene.randomizers["spots"] = SpotLightRandomizer(scene.unwrapped.scene.env_prim_paths,
                                                         SCANNED_TABLE_TOP + cfg.scene.table_raise, dr2["spot_lights"], device)
    cameras = dict(CAMERA_FILES)
    if cfg.scene.head_camera:
        cameras["cam_left_head"] = "cam_left_head.mp4"
    rec = EpisodeRecorder(n, cameras, cfg.scene.fps, arrays=ARRAYS + (("exec_push",) if noise else ()))
    print(f"[COLLECT] {n} envs, arm {side}, TCP offset in link7 {[round(v, 4) for v in ik.offset_pos.tolist()]},"
          f" fingertip gap {ik.tip_gap:.3f} m", flush=True)
    index = {"config": dataclasses.asdict(cfg), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
             "dr2": index_dr2, "episodes": []}
    n_ok = n_fail = ep_id = n_batches = 0
    t0 = time.time()
    while n_ok < args.episodes and (not args.max_batches or n_batches < args.max_batches):
        n_batches += 1
        # ---- place the cube, plan the grasps
        cube_xy_yaw = sample_cube_poses(n, scene, cfg, side, gen, device)
        with torch.no_grad():
            offsets = None
            if sampler is not None:
                offsets, planner.grip_open, planner.grip_close = sampler.sample(n)
            cube_pos, cube_quat = scene.reset(cube_xy_yaw, gen, joint_offsets=offsets)
            if n_batches == 1:  # the renderer's ghost of the block at its spawn position fades slowest after startup
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
            planner.plan(cube_pos, cube_quat, table_top_w=scene.table_top_z + scene.origins[:, 2])
            if noise is not None:
                noise.plan(planner)
            rec.clear()
            active = torch.ones(n, dtype=torch.bool, device=device)
            # ---- run the batch
            for tick in range(args.max_ticks):
                pos, quat, grip = planner.targets()
                scene.set_arm_targets(side, ik.step(pos, quat))
                scene.set_gripper_targets(side, grip)
                if noise is not None:   # executed only; action16() below records the clean IK target
                    push = noise.offset(planner)
                    scene.set_arm_exec_offset(side, push)
                tcp_pos, tcp_quat = ik.tcp_pose_w()
                ids = active.nonzero().squeeze(-1).tolist()
                arrays = {"state": scene.state22(), "action": scene.action16(), "cube_pose": scene.cube_pose_env(),
                          "tcp_pose": torch.cat([tcp_pos - scene.origins, tcp_quat], -1),
                          "tcp_target": torch.cat([pos - scene.origins, quat], -1), "phase": planner.phase}
                if noise is not None:
                    arrays["exec_push"] = push
                arrays = {k: v[ids].cpu().numpy() for k, v in arrays.items()}
                wrist = scene.wrist_images()
                images = {WRIST_KEYS[k]: v[ids].cpu().numpy() for k, v in wrist.items()}
                if cfg.scene.head_camera:
                    images["cam_left_head"] = scene.head_image()[ids].cpu().numpy()
                rec.add(ids, arrays, images)
                scene.step()
                if noise is not None:
                    noise.advance(planner)
                planner.advance()
                active &= planner.phase < DONE
                if not active.any():
                    break
            lift = scene.cube_lift()
            grip_q = scene.gripper_joint1(side)
            held = grip_q < planner.grip_close - cfg.success.closed_margin
            success = (planner.phase == DONE) & (lift >= cfg.success.lift_thresh) & held
        # ---- save
        for i in range(n):
            ok = bool(success[i])
            n_ok += ok
            n_fail += not ok
            if (ok and n_ok > args.episodes) or (not ok and not args.keep_failed):
                continue
            meta = {"episode": ep_id, "success": ok, "arm": side, "cube_init_xy_yaw": cube_xy_yaw[i].tolist(),
                    "cube_settled_pos": (cube_pos[i] - scene.origins[i]).tolist(),
                    "grasp_tilt_deg": float(planner.tilt_deg[i]), "grasp_azimuth_deg": float(planner.azimuth_deg[i]),
                    "cube_lift": float(lift[i]), "gripper_joint1_end": float(grip_q[i]),
                    "final_phase": PHASES[int(planner.phase[i])], "table_top_z": scene.table_top_z,
                    "dr": copy.deepcopy(scene.dr_info[i])}
            if sampler is not None:
                meta["start_pose"] = sampler.info(i)
            if noise is not None:
                meta["motion_noise"] = noise.info(i)
            if cfg.traj_rand is not None:
                meta["traj"] = planner.traj_info(i)
            rec.save(i, os.path.join(out_dir, f"episode_{ep_id:04d}"), meta)
            index["episodes"].append({**meta, "length": rec.length(i)})
            ep_id += 1
        with open(os.path.join(out_dir, "index.json"), "w") as f:
            json.dump(index, f, indent=1)
        print(f"[COLLECT] batch {n_batches}: {n_ok} ok / {n_fail} failed so far, {ep_id} saved, {time.time() - t0:.0f} s",
              flush=True)
    print(f"[COLLECT] done: {ep_id} episodes in {out_dir} ({n_ok} successes, {n_fail} failures)", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
