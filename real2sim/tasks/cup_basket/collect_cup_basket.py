"""Collect cup-to-basket HANDOVER demonstrations with a two-arm code-as-policy program (cap/, programs/cup_handover_v0.py).

Each batch: robot at the yaml start (+ dr2 start-pose offsets), the cup upright on the robot's left and the woven tray
upside down on the right (LayoutConfig, from the real demos); the program drives both arms through cap/scheduler.py:
left pinches the rim, hands over to the right, right sets the cup on the tray. Recorded at 15 Hz in the real datasets'
layout (observation.state 22, action 16 = both arms + grippers, 3 cameras) plus obj/tray poses, both TCPs and targets,
and both arms' skill tags (phase = left, phase_r = right). Success (SuccessConfig): the cup stands upright on the
tray's upturned base, both grippers open, cup at rest, program finished.

Usage (inside the container, from the repo root; or real2sim/run.sh --gpu <N> real2sim/tasks/cup_basket/collect_cup_basket.py --name <name> [args]):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh real2sim/tasks/cup_basket/collect_cup_basket.py --name cup_smoke \
        --episodes 4 --num_envs 4 --keep_failed --robot sg2 --cad_gripper --wrist_calib ... --table_in 29.25 --board --dr2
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
parser.add_argument("--name", required=True)
parser.add_argument("--program", default=os.path.join(HERE, "programs", "cup_handover_v6.py"),
                    help="Code-as-policy program (default: v6, the program every cup dataset since 2026-11-04 used).")
parser.add_argument("--planner", action="store_true",
                    help="Use the scripted motion planner (cup_planner.CupHandoverPlanner) instead of the CaP --program.")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--keep_failed", action="store_true")
parser.add_argument("--no_head", action="store_true")
parser.add_argument("--max_batches", type=int, default=0)
parser.add_argument("--max_ticks", type=int, default=600, help="A handover episode is ~350-450 ticks.")
parser.add_argument("--out_root", default="data_local/sim_demos")
parser.add_argument("--noise_scale", type=float, default=0.0, help="Executed-only joint pushes on both arms (cap/noise.py TagNoise).")
parser.add_argument("--noise_tags", default="reach,carry")
parser.add_argument("--nominal_layout", action="store_true", help="Cup at (0.52, 0.20), tray at (0.47, -0.44) in every env.")
parser.add_argument("--grip_close_r", type=float, default=0.0, help="Override GRIP_CLOSE['r'] (the right body-grasp close).")
parser.add_argument("--pen_check", action="store_true",
                    help="Log how deep the right gripper's visual + collision meshes go inside the cup (analysis/penetration.py).")
parser.add_argument("--solid_cup", action="store_true", help="The solid-collider cup instead of the pinchable hollow one.")
parser.add_argument("--old_cup", action="store_true",
                    help="The old 5.5 in cup (cup_hollow.usda, the v0-v2 runs) instead of the measured 6.25 in cup_handover.usda.")
parser.add_argument("--min_arm_clearance", type=float, default=0.02,
                    help="m; an episode whose left and right arm came closer than this anywhere (analysis/arm_clearance.py, all "
                         "link + gripper meshes) fails as ARMS_TOO_CLOSE. 0 = do not measure.")
parser.add_argument("--grip_exec_l", type=float, default=0.0,
                    help="Execute the LEFT full-close command (GRIP_CLOSE['l']) as this value while RECORDING GRIP_CLOSE['l'] "
                         "(e.g. 1.40: a firm rim pinch on the 12 mm collider wall; the real robot's close is 1.135). 0 = off.")
# scene / DR flags, as collect.py / region10k
parser.add_argument("--grip_rec_r", type=float, default=0.0,
                    help="RECORD the right close as this value while executing GRIP_CLOSE['r'] (e.g. 0.70 = the real robot's maximum; "
                         "the rigid sim cup stops the fingers at ~0.48, the real cup flexes). The whole open->close ramp is rescaled "
                         "linearly from [open, GRIP_CLOSE['r']] to [open, grip_rec_r], so the recorded command stays continuous. 0 = off.")
parser.add_argument("--board", action="store_true"); parser.add_argument("--robot", choices=("bg2", "sg2"), default="sg2")
parser.add_argument("--rev1_pads", action="store_true"); parser.add_argument("--table_in", type=float, default=None)
parser.add_argument("--cad_gripper", action="store_true"); parser.add_argument("--wrist_calib", type=str, default=None)
parser.add_argument("--table_29in", action="store_true")
parser.add_argument("--surroundings", action="store_true"); parser.add_argument("--rand_table", action="store_true")
parser.add_argument("--rand_lights", action="store_true"); parser.add_argument("--rand_cameras", action="store_true")
parser.add_argument("--rand_cube", action="store_true"); parser.add_argument("--rand_traj", action="store_true")
parser.add_argument("--dr", action="store_true")
parser.add_argument("--start_pose_rand", action="store_true"); parser.add_argument("--gripper_rand", action="store_true")
parser.add_argument("--motion_noise", action="store_true", help="dr2 pushes (use --noise_scale here).")
parser.add_argument("--spot_lights", action="store_true"); parser.add_argument("--table_dz", type=float, default=0.0)
parser.add_argument("--dr2", action="store_true")
# visual / physical ablation (real2sim/tasks/cup_basket/experiments/ablation_vp/README.md, user 2026-11-07), same design as cap/collect_cap.py
parser.add_argument("--dr_visual", action="store_true", help="Visual-only DR: --surroundings --rand_table + dr2 room lights + spot"
                    " lights aimed over the whole cup/handover/basket area + cup colour jitter. No start-pose/camera/table-height changes.")
parser.add_argument("--dr_physical", action="store_true", help="Physical-only DR: start pose +-2 deg (both arms) + dr2 camera"
                    " mount/FOV jitter; table height via --table_dz. Looks and lights nominal.")
parser.add_argument("--split_rng", action="store_true", help="One generator per random stream (layout, program params, start pose,"
                    " gripper l/r, each scene randomizer) so runs with the same seed and different DR share layouts, program params"
                    " and gripper values per (batch, env). meta.json gets pair_key.")
parser.add_argument("--cup_gripper_rand", action="store_true", help="Cup-safe gripper randomization (the ablation's common gripper"
                    " variance): both arms' open command uniform 0.10-0.157 (only wider than the real 0.157: the 89 mm rim), left"
                    " EXECUTED full close uniform 1.3-1.5 (recorded stays GRIP_CLOSE['l']); right close fixed. Needs --grip_exec_l.")
parser.add_argument("--layout", type=str, default="", help="JSON overrides of LayoutConfig, e.g. '{\"cup_x\": [0.36, 0.62]}'"
                    " or a JSON file path (visual10k_wide/README.md, 2026-11-08: wider cup/basket placement). Empty = the real-demo ranges.")
parser.add_argument("--params", type=str, default="", help="JSON overrides of the program's PARAMS bands, e.g. '{\"PINCH_SIDE_DEG\":"
                    " {\"dist\": \"choice\", \"options\": [180, 0, 90, 270]}}' (a name must already be in the program's PARAMS;"
                    " env 0 of each batch keeps the nominal). Empty = the program's own bands.")
parser.add_argument("--dense", action="store_true", help="Dense annotation inputs (experiments/dense_annotation/README.md): record on"
                    " every frame the label the program set with api.step() (obs.npz subtask = index into meta subtask_vocab) and"
                    " the three cameras' poses (cam_head / cam_left_wrist / cam_right_wrist, env frame, ROS axes); meta.json gets"
                    " each camera's intrinsics. Nothing else changes: the motions and the other arrays are the same without it.")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.recorder import EpisodeRecorder  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP  # noqa: E402
from real2sim.common.randomization.dr2_config import DR2_CAMERAS, DR2_LIGHTS, GripperCmdRandConfig, SpotLightConfig, StartPoseRandConfig  # noqa: E402
from real2sim.common.cap.noise import TagNoise  # noqa: E402
from real2sim.common.cap.program import load_program  # noqa: E402
from real2sim.common.cap.scheduler import CapScheduler  # noqa: E402
from real2sim.common.cap.skills import TAGS  # noqa: E402
from real2sim.tasks.cup_basket.cup_basket_config import CUP_OLD, CupBasketConfig, TRAY_BASE_HALF  # noqa: E402
from real2sim.tasks.cup_basket.scene_cup_basket import CupBasketScene  # noqa: E402
from real2sim.tasks.cup_basket.preview_scene_layout import sample_layout  # noqa: E402

CAMERA_FILES = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist",
              "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}
ARRAYS = ("state", "action", "obj_pose", "tray_pose", "tcp_pose", "tcp_target", "phase", "tcp_pose_r", "tcp_target_r", "phase_r")
DENSE_CAMS = {"cam_head": "head_cam", "cam_left_wrist": "left_wrist_cam", "cam_right_wrist": "right_wrist_cam"}   # obs.npz name -> sensor
# + "arm_clearance" (m, closest left-right arm distance per tick) when --min_arm_clearance > 0
GRIP_CLOSE = {"l": 1.14, "r": 0.45}   # r 0.45 (2026-11-03): at 0.60 the fingers stopped on the cup at ~0.52 and the drive kept squeezing
                                      # them 4-8 mm INTO the rigid cup (seen through the cup in the videos); 0.50 -> ~2 mm, 0.45 -> <= 0.5 mm,
                                      # same 7/8 success (analysis/penetration.py, logs cup_pen_cap60/50/45). Real reads 0.53: the real cup flexes
GRIP_CLOSE_R_HANDOVER_CUP = 0.50     # measured 6.25 in cup (default, not --old_cup), 2026-11-03 sweep cup_v3_base45/grip50-70: 0.45 ->
                                     # the cup slid 24 cm out of the right hand after the left let go (10/16 HANDOVER_FAILED, the fingers
                                     # only touched it: joint 0.450); 0.50 -> slip 0.9 mm, penetration 0.9 mm, joint 0.48; 0.55-0.70 hold
                                     # no better (slip 2-3 mm) and push the pads 3-12 mm into the rigid cup
_OLD_GRIP_CLOSE_R = 0.79     # left: pinch the rim wall (real 1.14; the fingers stop on the wall at ~1.05-1.07, an empty close goes past 1.10); right: the body


class OwnGen:
    """A scene randomizer that always draws from its own generator (--split_rng), whatever scene.reset passes."""
    def __init__(self, inner, gen):
        self.inner, self.gen = inner, gen

    def randomize(self, env_ids, generator=None):
        return self.inner.randomize(env_ids, self.gen)

    def __getattr__(self, k):
        return getattr(self.inner, k)


def build_config():
    cfg = CollectConfig(arm="l")
    cfg.scene.head_camera = not args.no_head
    if args.board: cfg.scene.board = BoardConfig()
    cfg.scene.robot = args.robot
    if args.rev1_pads: cfg.scene.rev1_pads = True
    if args.table_29in: cfg.scene.table_raise = TABLE_29IN_RAISE
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.cad_gripper: cfg.scene.cad_gripper = True
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    apply_real_sim_args(args, cfg.scene)
    if args.surroundings or args.dr: cfg.scene.surroundings = SurroundingsConfig()
    if args.rand_table or args.dr: cfg.scene.table_rand = TableRandConfig()
    if args.rand_lights or args.dr: cfg.scene.light_rand = LightRandConfig()
    if args.rand_cameras or args.dr: cfg.scene.camera_rand = CameraRandConfig()
    if args.rand_cube or args.dr: cfg.scene.cube_rand = CubeRandConfig()
    if args.rand_traj or args.dr: cfg.traj_rand = TrajectoryRandConfig()
    if args.dr2:
        cfg.scene.light_rand, cfg.scene.camera_rand, cfg.traj_rand = DR2_LIGHTS, DR2_CAMERAS, TrajectoryRandConfig()
    if args.dr_visual:
        cfg.scene.surroundings, cfg.scene.table_rand, cfg.scene.light_rand = SurroundingsConfig(), TableRandConfig(), DR2_LIGHTS
    if args.dr_physical:
        cfg.scene.camera_rand = DR2_CAMERAS
    cfg.scene.table_raise += args.table_dz
    cfg.grasp.gripper_open = 0.157           # the real demos' open command (95 mm pad gap: clears the 89 mm rim)
    return cfg


def main():
    if args.grip_close_r > 0:
        GRIP_CLOSE["r"] = args.grip_close_r
    elif not args.old_cup:
        GRIP_CLOSE["r"] = GRIP_CLOSE_R_HANDOVER_CUP
    cfg, task = build_config(), CupBasketConfig()
    if args.old_cup:
        task.cup = CUP_OLD
    if args.layout:
        for k, v in json.loads(open(args.layout).read() if os.path.isfile(args.layout) else args.layout).items():
            assert hasattr(task.layout, k), f"--layout: LayoutConfig has no field {k}"
            setattr(task.layout, k, tuple(v) if isinstance(v, list) else v)
        print(f"[COLLECT] layout override: {dataclasses.asdict(task.layout)}", flush=True)
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda:0"
    scene = CupBasketScene(args.num_envs, device, cfg.scene, hollow_cup=not args.solid_cup,
                           cup_usd="cup_hollow.usda" if args.old_cup else "cup_handover.usda")
    n = scene.num_envs
    iks = {s: ArmIK(scene.robot, s, device, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
                    damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain) for s in ("l", "r")}
    gen = torch.Generator(device=device).manual_seed(args.seed)
    gen_prog = torch.Generator(device=device).manual_seed(args.seed + 7919)
    if args.split_rng:   # same scheme as cap/collect_cap.py --split_rng
        mk = lambda k: torch.Generator(device=device).manual_seed(args.seed * 1000 + k)
        gen_noise, gen_pose, gen_grip_l, gen_grip_r, gen_exec_l = mk(11), mk(13), mk(14), mk(15), mk(16)
    else:
        gen_noise = gen_prog; gen_pose = gen
    if args.planner:
        from real2sim.tasks.cup_basket.cup_planner import CupHandoverPlanner
        src = open(os.path.join(HERE, "cup_planner.py")).read()
        import hashlib
        sha, consts, params = hashlib.sha256(src.encode()).hexdigest()[:12], {}, {}
        sched = CupHandoverPlanner(iks, scene, cfg.grasp, cfg.success, cfg.scene.fps, device, gen_prog, scene.obj, scene.tray, GRIP_CLOSE)
    else:
        src, sha, consts, params = load_program(args.program)
        if args.params:
            for k, spec in json.loads(args.params).items():
                assert k in params, f"--params: {k} is not in the program's PARAMS ({sorted(params)})"
                params[k] = spec
            print(f"[COLLECT] PARAMS override: {args.params}", flush=True)
        sched = CapScheduler(iks, scene, cfg.grasp, cfg.success, cfg.scene.fps, device, src, params, consts, gen_prog, args.seed,
                             obj=scene.obj, tray=scene.tray, grip_close=GRIP_CLOSE)
    noises = {s: TagNoise(iks[s].active, cfg.scene.fps, device, gen_noise, tags=tuple(args.noise_tags.split(",")), scale=args.noise_scale)
              for s in ("l", "r")} if args.noise_scale > 0 else None
    dr2 = {"start_pose": StartPoseRandConfig() if args.start_pose_rand or args.dr2 or args.dr_physical else None,
           "gripper_cmd": GripperCmdRandConfig() if args.gripper_rand or args.dr2 else None,
           "spot_lights": (SpotLightConfig(aim_y=(-0.60, 0.55)) if args.dr_visual else SpotLightConfig())   # dr_visual: cover the basket
                          if args.spot_lights or args.dr2 or args.dr_visual else None, "table_dz": args.table_dz}
    CUP_GRIP = GripperCmdRandConfig(open=(0.10, 0.157), close=(0.0, 0.0))   # close unused (left close = pinch value, right fixed)
    EXEC_L = (1.3, 1.5)
    index_dr2_extra = {"cup_gripper_rand": {"open": CUP_GRIP.open, "exec_l": EXEC_L} if args.cup_gripper_rand else None,
                       "cup_colour": dataclasses.asdict(CubeRandConfig()) if args.dr_visual else None}
    assert not args.cup_gripper_rand or args.grip_exec_l > 0, "--cup_gripper_rand needs --grip_exec_l"
    index_dr2 = {k: (dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k, v in dr2.items()}
    sampler = grip_l = grip_r = None
    if args.split_rng:
        from real2sim.common.randomization.start_pose import StartPoseSampler
        sampler = StartPoseSampler(scene, "l", dr2["start_pose"], None, cfg.grasp, device, gen_pose)   # arm offsets, both arms
        if args.cup_gripper_rand:
            grip_l = StartPoseSampler(scene, "l", None, CUP_GRIP, cfg.grasp, device, gen_grip_l)
            grip_r = StartPoseSampler(scene, "r", None, CUP_GRIP, cfg.grasp, device, gen_grip_r)
    elif dr2["start_pose"] or dr2["gripper_cmd"]:
        from real2sim.common.randomization.start_pose import StartPoseSampler
        sampler = StartPoseSampler(scene, "l", dr2["start_pose"], dr2["gripper_cmd"], cfg.grasp, device, gen)
    exec_l = torch.full((n,), args.grip_exec_l, device=device)
    if args.dr_visual:   # cup colour jitter = the block-colour jitter of the block-pick ablation, on the cup's plastic shader
        from real2sim.common.randomization.scene_rand import CubeLookRandomizer
        scene.randomizers["cup"] = CubeLookRandomizer(scene.unwrapped.scene.env_prim_paths, (0.004, 0.09, 0.4), CubeRandConfig(),
                                                      device, cube_name="Cup")
    if dr2["spot_lights"]:
        from real2sim.common.randomization.spot_lights import SpotLightRandomizer
        scene.randomizers["spots"] = SpotLightRandomizer(scene.unwrapped.scene.env_prim_paths,
                                                         SCANNED_TABLE_TOP + cfg.scene.table_raise, dr2["spot_lights"], device)
    if args.split_rng:   # every scene randomizer draws from its own generator (seeded by its name)
        for name in sorted(scene.randomizers):
            scene.randomizers[name] = OwnGen(scene.randomizers[name], torch.Generator(device=device).manual_seed(
                args.seed * 1000 + 20 + sum(map(ord, name))))
    cameras = dict(CAMERA_FILES)
    if cfg.scene.head_camera:
        cameras["cam_left_head"] = "cam_left_head.mp4"
    extra = ("exec_push",) if noises else ()
    pen = None
    if args.pen_check:
        from real2sim.common.penetration import CupPenetration
        from real2sim.assets.objects.geometry import CUP as G_CUP, CUP_HANDOVER as G_CUP_HANDOVER
        pen = CupPenetration(scene, "r", cup=G_CUP if args.old_cup else G_CUP_HANDOVER)
        if args.planner:
            from real2sim.tasks.cup_basket.cup_planner import PHASES
            phase_name = lambda i, tags: PHASES[sched.phase[i]][0] if not sched.done[i] else "DONE"
        else:
            phase_name = lambda i, tags: str(tags[i])
        print(f"[PEN] mesh points per right-gripper body: {pen.summary}", flush=True)
    clear = None
    if args.min_arm_clearance > 0:
        from real2sim.common.arm_clearance import ArmClearance, MAX_BODY_RADIUS
        clear = ArmClearance(scene)
        extra = extra + ("arm_clearance",)
        print(f"[ARMS] surface points per body: {clear.summary}; dropped (> {MAX_BODY_RADIUS} m from the body): {clear.dropped}", flush=True)
    cam_poses, subtask_vocab = None, [""]
    if args.dense:
        assert not args.planner, "--dense needs a CaP --program (the planner has no api.step() labels)"
        from real2sim.common.camera_poses import CameraPoses
        cam_poses = CameraPoses(scene, DENSE_CAMS)
        extra = extra + ("subtask",) + tuple(cam_poses.cams)
        print(f"[COLLECT] dense: cameras {({k: c['body'] for k, c in cam_poses.cams.items()})}", flush=True)
    rec = EpisodeRecorder(n, cameras, cfg.scene.fps, arrays=ARRAYS + extra)
    print(f"[COLLECT] {n} envs, handover {'MOTION PLANNER cup_planner.py' if args.planner else 'program ' + os.path.basename(args.program)} sha {sha}, params {sorted(params)},"
          f" noise_scale {args.noise_scale}, hollow cup {not args.solid_cup}", flush=True)
    index = {"config": dataclasses.asdict(cfg), "task": dataclasses.asdict(task), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
             "dr2": {**index_dr2, **index_dr2_extra}, "program": {"path": "cup_planner.py (motion planner)" if args.planner else args.program, "sha": sha, "source": src, "params": params, "nominal": consts},
             "tags": list(TAGS), "grip_close": GRIP_CLOSE, "grip_exec_l": args.grip_exec_l, "grip_rec_r": args.grip_rec_r, "episodes": []}
    n_ok = n_fail = ep_id = n_batches = 0
    status_counts = {}
    t0 = time.time()
    table_top_env = scene.table_z - 0.001
    while n_ok < args.episodes and (not args.max_batches or n_batches < args.max_batches):
        n_batches += 1
        cup_xy_yaw, tray_xy_yaw = sample_layout(n, task, gen, device)
        if args.nominal_layout:
            cup_xy_yaw[:, 0], cup_xy_yaw[:, 1], cup_xy_yaw[:, 2] = 0.52, 0.20, 0.0
            tray_xy_yaw[:, 0], tray_xy_yaw[:, 1], tray_xy_yaw[:, 2] = 0.47, -0.44, 0.0
        with torch.no_grad():
            offsets = None
            if sampler is not None and not args.split_rng:
                offsets, sched.grip_open["l"], _ = sampler.sample(n)      # the real open values; the close stays the pinch value
            elif sampler is not None:
                offsets = sampler.sample(n)[0].clone()                    # start-pose arm offsets (grip cols = nominal open)
                if grip_l is not None:
                    for s_, gs in (("l", grip_l), ("r", grip_r)):
                        g_off, sched.grip_open[s_], _ = gs.sample(n)
                        offsets[:, gs.grip_ids] = g_off[:, gs.grip_ids]   # the episode starts at its open value
                    exec_l = EXEC_L[0] + (EXEC_L[1] - EXEC_L[0]) * torch.rand(n, device=device, generator=gen_exec_l)
            (cup_pos, cup_quat), (tray_pos, tray_quat) = scene.reset(cup_xy_yaw, tray_xy_yaw, gen, joint_offsets=offsets)
            if cam_poses is not None:
                cam_poses.refresh()                   # the camera randomizer moves the mounts at reset
            if n_batches == 1:
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
                cup_pos = scene.obj.data.root_pos_w.clone()
            sched.start(table_top_env, obj_z0=cup_pos[:, 2].clone())
            if noises:
                for nz in noises.values():
                    nz.start(n)
            rec.clear()
            if clear is not None:
                clr_min = torch.full((n,), 9.0, device=device)
                clr_at = [("", "", "", "", 0)] * n
            if pen is not None:
                pen_max = {k: torch.full((n,), -1.0, device=device) for k in pen.parts}
                pen_at = {k: [("", "", 0)] * n for k in pen.parts}
            for tick in range(args.max_ticks):
                tg = sched.targets()
                active = sched.active
                arrays = {"state": None, "action": None, "obj_pose": scene.pose_env(scene.obj), "tray_pose": scene.pose_env(scene.tray)}
                push_all = torch.zeros(n, 14, device=device) if extra else None
                for j, s in enumerate(("l", "r")):
                    pos, quat, grip, tag = tg[s]
                    q_clean = iks[s].step(pos, quat)
                    scene.set_arm_targets(s, q_clean)
                    if s == "l" and args.grip_exec_l > 0:
                        grip_l_cmd = grip
                        grip = torch.where(grip >= GRIP_CLOSE["l"] - 1e-4, exec_l, grip)
                    if s == "r" and args.grip_rec_r > 0:                 # executed as commanded; recorded rescaled to grip_rec_r
                        go = sched.grip_open["r"] if grip_r is not None else cfg.grasp.gripper_open
                        grip_r_rec = go + (grip - go) * (args.grip_rec_r - go) / (GRIP_CLOSE["r"] - go)
                    scene.set_gripper_targets(s, grip)
                    if noises:
                        off = noises[s].offset(sched.tags(s))
                        if off is not None:
                            scene.set_arm_exec_offset(s, off); push_all[:, 7 * j:7 * j + 7] = off
                        else:
                            scene.set_arm_exec_offset(s, torch.zeros(n, 7, device=device))
                    tcp_pos, tcp_quat = iks[s].tcp_pose_w()
                    sfx = "" if s == "l" else "_r"
                    arrays["tcp_pose" + sfx] = torch.cat([tcp_pos - scene.origins, tcp_quat], -1)
                    arrays["tcp_target" + sfx] = torch.cat([pos - scene.origins, quat], -1)
                    arrays["phase" + sfx] = tag
                arrays["state"], arrays["action"] = scene.state22(), scene.action16()
                if args.grip_exec_l > 0:
                    arrays["action"] = arrays["action"].clone(); arrays["action"][:, 7] = grip_l_cmd   # recorded = commanded
                if args.grip_rec_r > 0:
                    arrays["action"] = arrays["action"].clone(); arrays["action"][:, 15] = grip_r_rec
                if noises:
                    arrays["exec_push"] = push_all
                if clear is not None:
                    dcl, bl, br = clear.distance()
                    arrays["arm_clearance"] = dcl
                    closer = (dcl < clr_min) & active
                    if closer.any():
                        tl, tr = sched.tags("l"), sched.tags("r")
                        for i in closer.nonzero().squeeze(-1).tolist():
                            clr_at[i] = (scene.robot.body_names[int(bl[i])], scene.robot.body_names[int(br[i])], str(tl[i]), str(tr[i]), tick)
                        clr_min = torch.where(closer, dcl, clr_min)
                if args.dense:
                    labels = sched.subtasks()
                    for lab in labels:
                        if lab not in subtask_vocab:
                            subtask_vocab.append(lab)
                    arrays["subtask"] = torch.tensor([subtask_vocab.index(lab) for lab in labels], device=device)
                    arrays.update(cam_poses.poses())      # the poses this frame's images are rendered from
                ids = active.nonzero().squeeze(-1).tolist()
                arrays = {k: v[ids].cpu().numpy() for k, v in arrays.items()}
                wrist = scene.wrist_images()
                images = {WRIST_KEYS[k]: v[ids].cpu().numpy() for k, v in wrist.items()}
                if cfg.scene.head_camera:
                    images["cam_left_head"] = scene.head_image()[ids].cpu().numpy()
                rec.add(ids, arrays, images)
                scene.step()
                if pen is not None:
                    tag_r = sched.tags("r")
                    for k, (m, b) in pen.depth().items():
                        better = (m > pen_max[k]) & active
                        for i in better.nonzero().squeeze(-1).tolist():
                            pen_at[k][i] = (scene.robot.body_names[int(b[i])], phase_name(i, tag_r), tick)
                        pen_max[k] = torch.where(better, m, pen_max[k])
                sched.advance()
                if sched.done.all():
                    break
            local, tilt, bottom, speed = scene.cup_state(task.cup.height)
            sc = task.success
            margin = TRAY_BASE_HALF - task.cup.bottom_radius + sc.inside_slack
            inside = (local[:, :2].abs() < margin).all(-1) & ((local[:, 2]).abs() < 0.03)   # on the upturned base (tray z points down)
            released = (scene.gripper_joint1("l") < sc.gripper_open_below) & (scene.gripper_joint1("r") < sc.gripper_open_below)
            done = torch.as_tensor(sched.done, device=device)
            success = (done & inside & (tilt < sc.max_tilt_deg) & (bottom > sc.bottom_z[0]) & (bottom < sc.bottom_z[1])
                       & released & (speed < sc.settle_speed))
            arms_ok = clr_min >= args.min_arm_clearance if clear is not None else torch.ones(n, dtype=torch.bool, device=device)
            placed = success.clone()
            success = success & arms_ok
        for i in range(n):
            ok = bool(success[i])
            n_ok += ok
            n_fail += not ok
            info = sched.info(i)
            st = "OK" if ok else ("ARMS_TOO_CLOSE" if placed[i] else info["program_result"].get("status", "?") if not info["program_result"].get("success") else
                                   ("NOT_ON_TRAY" if not inside[i] else "TILTED" if tilt[i] >= sc.max_tilt_deg else
                                    "HEIGHT" if not (sc.bottom_z[0] < bottom[i] < sc.bottom_z[1]) else "NOT_RELEASED" if not released[i] else "MOVING"))
            status_counts[st] = status_counts.get(st, 0) + 1
            if (ok and n_ok > args.episodes) or (not ok and not args.keep_failed):
                continue
            if rec.length(i) == 0:   # program ended before the first frame (cup tipped at spawn): nothing to save; saving
                print(f"[COLLECT] env {i} {st}: 0 frames, not saved", flush=True)   # crashed the whole batch (cup2k_v3_p009)
                continue
            meta = {"episode": ep_id, "success": ok, "status": st, "cup_init_xy_yaw": cup_xy_yaw[i].tolist(),
                    "tray_init_xy_yaw": tray_xy_yaw[i].tolist(), "cup_end_in_tray_frame": [round(float(v), 4) for v in local[i]],
                    "cup_tilt_deg": float(tilt[i]), "cup_bottom_z": float(bottom[i]), "cup_speed": float(speed[i]),
                    "gripper_l_end": float(scene.gripper_joint1("l")[i]), "gripper_r_end": float(scene.gripper_joint1("r")[i]),
                    "final_tags": {"l": sched.tags("l")[i], "r": sched.tags("r")[i]}, "table_top_z": table_top_env,
                    "program_sha": sha, **info, "dr": copy.deepcopy(scene.dr_info[i])}
            if clear is not None:
                meta["arm_clearance"] = {"min_m": round(float(clr_min[i]), 4), "body_l": clr_at[i][0], "body_r": clr_at[i][1],
                                         "tag_l": clr_at[i][2], "tag_r": clr_at[i][3], "tick": clr_at[i][4]}
                print(f"[ARMS] ep {ep_id} {st}: closest {100 * float(clr_min[i]):.1f} cm, {clr_at[i][0]} <-> {clr_at[i][1]}"
                      f" (l {clr_at[i][2]}, r {clr_at[i][3]}, tick {clr_at[i][4]})", flush=True)
            if pen is not None:
                meta["penetration_r"] = {k: {"depth_mm": round(1000 * float(pen_max[k][i]), 2), "body": pen_at[k][i][0],
                                             "tag": pen_at[k][i][1],
                                             "tick": pen_at[k][i][2]} for k in pen_max}
                print(f"[PEN] ep {ep_id} {st}: " + " | ".join(f"{k} {v['depth_mm']:+.1f} mm {v['body']} {v['tag']} t{v['tick']}"
                                                              for k, v in meta["penetration_r"].items()), flush=True)
            if sampler is not None:
                meta["start_pose"] = sampler.info(i)
            if grip_l is not None:
                meta["gripper_rand"] = {"open_l": grip_l.info(i)["gripper_open"], "open_r": grip_r.info(i)["gripper_open"],
                                        "exec_close_l": round(float(exec_l[i]), 4)}
            if args.split_rng:
                meta["pair_key"] = [args.seed, n_batches, i]
            if args.dense:
                meta["subtask_vocab"] = list(subtask_vocab)
                meta["cameras"] = {k: {**cam_poses.intrinsics(k, i), "rot90": 0 if k == "cam_head" else int(cfg.scene.wrist_rot90),
                                       "file": k.replace("cam_head", "cam_left_head") + ".mp4"} for k in cam_poses.cams}
            if noises:
                meta["noise"] = {s: nz.info(i) for s, nz in noises.items()}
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
