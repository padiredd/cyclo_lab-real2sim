"""collect_throw_yb.py = collect_throw.py + --object yellow, --container bowl, --block_yaw, --bowl_yaw, --aim_json,
--left_only_record, --no_right_cam, --no_side_cam (made by make_collect_throw_yb.py on 2026-11-27).

Toy-throw demo (sim only, scripted, no policy): the left arm picks the panda plush up by the head, aims, winds up and
throws it underhand into an upright basket on the table. A farther basket gets a faster swing.

What it keeps of the real robot (common/env.py RealDynamics, replay_test/README.md, experiments/policy_obs_check):
  - arm joints capped at the URDF's 4.8 rad/s (the sim's robot cfg allows 15);
  - gripper at the real top speed 1.35 rad/s; physics at 120 Hz;
  - 15 Hz commands, linearly interpolated over the physics steps in between (the robot interpolates them to 100 Hz);
  - command delays, two arm models:
      "delay"   arm +110 ms, gripper +30 ms on top of the sim drives' ~50 ms (measured on teleop-speed replays)
      "smooth"  arm 300 ms moving average + 10 ms, gripper +30 ms (a stand-in for the servos' 500/250 ms time-based
                profile; same ~160 ms lag on slow motion, but it also cuts fast swings).
Not modelled: how the real servo profile behaves at throwing speed (never measured), the toy squashing, air drag. The toy's
size (+-20 %) and mass (0.08 kg) are photo estimates (assets/softtoy/README.md); the basket is the sim's 0.28 m tray,
upright (the real one is 0.33-0.35 m).

Throw: the hand goes to the release point (TCP release_x, release_h above the table, above the toy's y) and the arm
Jacobian there gives the joint speeds qdot for a hand velocity v at `angle` deg above +x (no hand rotation). The arm
winds back to q_r - qdot * T_acc / 2, then swings with joint speed qdot * s(t): s rises 0 -> 1 over T_acc (half cosine),
so the arm passes q_r at full speed, and falls back to 0 over T_dec (follow-through). The gripper open command
reaches full open `open_ticks` ticks after the peak (0 = at the peak; it starts opening one tick earlier because the
15 Hz commands are interpolated).

Steps (all envs in parallel):
  1. sweep: one swing speed per env (basket parked away), both arm models -> where the toy's centre of mass comes
     down through the basket's rim height ([THROW] sweep lines);
  2. calibration: the swing speed for each basket, interpolated from the "delay" sweep;
  3. video run ("delay" model): half the envs throw at the near basket, half at the far one, the toy start jittered
     +-1 cm; toy_throw_demo.mp4 = side view + head camera of one near and one far env, real time, then the throw again
     4x slower. results.json has all numbers.
Run: real2sim/run.sh --gpu 4 --name toy_throw real2sim/tasks/toy_throw/collect_throw.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import dataclasses
import json
import math
import os
import subprocess
from collections import deque

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=12, help="parallel envs (even)")
p.add_argument("--toy_xy", type=float, nargs=2, default=[0.36, 0.20], help="toy start, env frame (m)")
p.add_argument("--baskets", type=float, nargs=2, default=[0.66, 0.86], help="near / far basket centre x (m)")
p.add_argument("--release", type=float, nargs=2, default=[0.42, 0.33],
               help="release point: TCP x (m) and height above the table (m)")
p.add_argument("--angle", type=float, default=40.0, help="hand velocity at release, deg above +x")
p.add_argument("--azimuth", type=float, default=0.0,
               help="throw direction on the table, deg from +x (negative = toward the robot's right, across the table); "
                    "the hand turns to face it before the swing")
p.add_argument("--basket_dist", type=float, nargs=2, default=None,
               help="near / far basket: m along the throw direction from the release point (instead of --baskets); "
                    "each basket goes where the calibrated throws come down")
p.add_argument("--hand_pitch", type=float, default=None,
               help="fingers' direction at release, deg above +x (default = --angle: the toy leaves past the fingertips)")
p.add_argument("--sweep_video", action="store_true", help="also record the 'delay' sweep (envs 0 and n/2)")
p.add_argument("--free_j3", action="store_true", help="let the IK and the throw use arm joint 3 (locked by default)")
p.add_argument("--joint_cost", type=float, nargs=7, default=None,
               help="weights on squared joint speed in the swing solve, joints 1-7 (default 1 1 1 1 4 4 4); e.g. a cheap\n"
                    "joint 2 = a sidearm swing about the shoulder")
p.add_argument("--models", nargs="+", default=["delay", "smooth"],
               help="arm models for the speed sweep (the calibration uses delay): delay, smooth, real (fitted to the\n"
                    "2026-11-20 real replay), or real_g<ms> = the real arm with the gripper command <ms> late (release scatter)")
p.add_argument("--redistribute", type=int, default=0,
               help="rounds of re-weighting the swing solve away from joints that would pass a limit (0 = one solve)")
p.add_argument("--swing_lock_j3", action="store_true",
               help="with --free_j3: joint 3 helps the IK reach the release pose but stays still during the swing")
p.add_argument("--fixed", type=float, nargs=6, default=None,
               metavar=("V_NEAR", "X_NEAR", "Y_NEAR", "V_FAR", "X_FAR", "Y_FAR"),
               help="skip the sweep: swing speed (m/s) and basket x y (m) for the near and far group, from a calibrated run")
p.add_argument("--record", default=None,
               help="also record every env's episode in the collector format (common/recorder.py: obs.npz state + action "
                    "at 15 Hz, head / wrist / side videos, meta.json) to this set folder, for export_robotis_mcap.py")
p.add_argument("--jitter", type=float, default=0.01, help="m, toy start jitter (+-) in the demo run (0 = exact layout)")
p.add_argument("--grip_effort", type=float, default=None,
               help="N m, cap on the sim gripper's drive (None = the robot cfg's 30). The real gripper is current-limited "
                    "at ~6 N m (661 mA); the sim gripper is a stiffness-100 spring, so 0.79 squeezes with ~4 N m and 1.1 "
                    "with up to 30 unless capped")
p.add_argument("--basket_xy", type=float, nargs=4, default=None, metavar=("XN", "YN", "XF", "YF"),
               help="keep the near / far basket centres here (the real setup) and only fit the swing speeds")
p.add_argument("--grip_close", type=float, default=0.79,
               help="gripper close command for the toy grasp (recorded as the leader command). 0.79 = the usual real close; "
                    "the soft toy slipped out on the real robot at 0.79 (2026-11-19), 1.1 = the URDF's upper limit")
p.add_argument("--object", choices=("toy", "block", "yellow"), default="toy",
               help="what is thrown: the panda toy, or the green block (the lime foam block of the block-pick task, measured: an object the sim models well, to tell arm / release errors from the plush's)")
p.add_argument("--container", choices=("basket", "bowl"), default="basket",
               help="what the object is thrown into: the woven basket, or the blue slanted bowl (data_local/throw_objects)")
p.add_argument("--block_yaw", type=float, default=0.0,
               help="--object block/yellow with --collect: the block's yaw uniform in +-this (deg); the grasp closes across "
                    "the block's short side, so keep it < 45")
p.add_argument("--bowl_yaw", type=float, nargs=2, default=[0.0, 0.0], metavar=("LO", "HI"),
               help="--container bowl with --collect: the bowl's yaw uniform in [LO, HI] deg (0 = the rim's high side along +x)")
p.add_argument("--aim_json", default=None,
               help="--collect: {plan path: [x, y]} where each grid swing lands THIS object (from a --grid_check run); the "
                    "container is centred there (+- --basket_jitter) instead of at the plan's basket")
p.add_argument("--left_only_record", action="store_true",
               help="--record: no right-arm data and no right-wrist camera (state = left arm + left gripper + head + lift + "
                    "base, 14; action = left arm + left gripper, 8; cameras head + left wrist [+ side unless --no_side_cam])")
p.add_argument("--no_right_cam", action="store_true", help="do not render the right wrist camera at all")
p.add_argument("--no_side_cam", action="store_true", help="no side (viewing) camera: no videos, less rendering")
p.add_argument("--ikea", action="store_true",
               help="the real toy's size and mass: IKEA DJUNGELSKOG mini panda, 108 mm, ~27 g (build_ikea_panda.py)")
p.add_argument("--toy_dir", default=None, help="--ikea: toy_throw_assets/<this> (default ikea)")
p.add_argument("--deformable", action="store_true",
               help="the FEM soft-body panda (assets/softtoy panda_plush_deformable.usda): it squashes in the gripper. "
                    "Heavy: no physics replication, use few envs")
p.add_argument("--real_sim", action="store_true",
               help="the realistic sim (common/cli.py --real_sim): measured real table + board, real look, real head lens")
p.add_argument("--probe_aim", action="store_true",
               help="only check which release poses the arm reaches safely (16 envs: finger direction x release x x "
                    "joint 3), then exit")
p.add_argument("--cam_eye", type=float, nargs=3, default=None, help="side camera eye x y (m) and height above the table")
p.add_argument("--cam_target", type=float, nargs=3, default=[0.55, 0.10, 0.12], help="side camera target x y height")
p.add_argument("--collect", action="store_true",
               help="varied data collection (varied/README.md): per env a panda spot on the left, a basket from the --grid\n"
                    "plans (+- --basket_jitter) with its swing, the right arm parked (--right_park side_near); records every env")
p.add_argument("--grid", default=None, help="--collect: folder of basket-grid plans (varied/plan_grid.py)")
p.add_argument("--batches", type=int, default=1, help="--collect: batches of --n envs")
p.add_argument("--toy_area", type=float, nargs=4, default=[0.30, 0.46, 0.26, 0.58], metavar=("X0", "X1", "Y0", "Y1"),
               help="--collect: panda spots (env frame) ...")
p.add_argument("--toy_shoulder_max", type=float, default=0.45,
               help="--collect: ... no farther than this from the left shoulder (0.006, 0.228); the sim's panda grasp failed at "
                    "(0.44, 0.40) = 0.467 m (the block-pick reach profile allows 0.48-0.49 for the 4 cm block)")
p.add_argument("--basket_gap", type=float, default=0.12, help="--collect: m between the panda and the basket's left side")
p.add_argument("--basket_jitter", type=float, default=0.03, help="--collect: m, uniform, around each grid plan's target")
p.add_argument("--min_joint_margin", type=float, default=0.20, help="--collect: use only grid plans with this joint margin (rad)")
p.add_argument("--collect_open", type=int, default=0, help="--collect: gripper opens this many ticks after top speed")
p.add_argument("--grid_check", action="store_true",
               help="--collect without recording: episode j uses grid plan j %% len(grid) and gripper offset\n"
                    "--check_opens[(j // len(grid)) %% len], the basket exactly at the plan's target (no jitter), a random\n"
                    "panda spot; writes <out_dir>/grid_check.json (landing per plan and offset)")
p.add_argument("--check_opens", type=int, nargs="+", default=[0], help="--grid_check: gripper offsets (ticks) to cycle")
p.add_argument("--eval_policy", default=None,
               help="evaluate a LeRobot diffusion-policy checkpoint (a pretrained_model dir) the way the real robot runs it\n"
                    "(block_pick/eval/rollout_policy.py --deploy, common/policy/deploy_queue.py): DDIM 10 steps, 32-step\n"
                    "chunks requested --refill_margin_s + --latency_s before the queue runs out, spliced + blended, idle state\n"
                    "dims at the robot's home, cv2 linear resize; the arm path as in the collection ('delay' model). Both arms\n"
                    "start at home; the layouts are --eval_points; no randomization unless --dr_visual. See eval/README.md")
p.add_argument("--eval_points", default="real2sim/tasks/toy_throw/eval/points_throw25.json")
p.add_argument("--eval_server", type=int, default=None,
               help="--eval_policy: port of common/policy/policy_server.py serving that checkpoint with LeRobot's own "
                    "code (OFP, SmolVLA, ...); without it the checkpoint is a diffusion policy sampled here (DDIM 10)")
p.add_argument("--eval_loop", choices=("robot", "sync"), default="robot",
               help="--eval_policy: robot = the robot's chunk queue (latency, splice, blend); sync = LeRobot's "
                    "select_action loop: a new chunk from the current images when the last one is used up, no latency")
p.add_argument("--sync_hold_s", type=float, default=0.0,
               help="--eval_loop sync: the arm holds its last target this long between chunks (the inference latency)")
p.add_argument("--sync_drop_last", action="store_true",
               help="--eval_loop sync: a chunk's last waypoint is not run (the robot runtime's interpolation)")
p.add_argument("--eval_keep", type=int, default=None,
               help="--eval_policy (diffusion policy): actions kept per prediction (default 32 of 64)")
p.add_argument("--eval_placement", action="store_true",
               help="save the head camera's start image of every --eval_points layout (+ camera, for the placement "
                    "images of eval/make_placement.py) to --out_dir, then exit")
p.add_argument("--max_steps", type=int, default=400, help="--eval_policy: 15 Hz ticks per episode (demos: 332)")
p.add_argument("--latency_s", type=float, default=0.6, help="--eval_policy: the robot's inference latency")
p.add_argument("--refill_margin_s", type=float, default=0.2, help="--eval_policy: request margin")
p.add_argument("--dr_visual", action="store_true",
               help="visual-only DR as the cup ablation set: backdrop, table textures, DR2 room lights, spot lights over the\n"
                    "panda + basket area (no camera / start-pose / table-height changes)")
p.add_argument("--look_off", action="store_true",
               help="--real_sim without the fitted real look (the env table / room, nominal, as the --dr_visual training\n"
                    "images with no randomization); the real head lens stays")
p.add_argument("--dr_keep_look", action="store_true",
               help="--dr_visual with --real_sim: keep the fitted real look (it hides the env table and draws its own top with a\n"
                    "fixed material, so the table textures do not show); default: the cup set's recipe, the look off, the real\n"
                    "head lens kept")
p.add_argument("--right_park", nargs="+", default=None,
               help="park the RIGHT arm clear of the throwing space for the whole episode (the episode starts there): a\n"
                    "name from RIGHT_PARK (side_low, raised, out) or 7 joint values; several names = one per env, cycled")
p.add_argument("--park_move", action="store_true",
               help="with --right_park: start at home and move the right arm to the parked pose first, slowly (replays)")
p.add_argument("--park_speed", type=float, default=0.5, help="rad/s: top joint speed of the --park_move move")
p.add_argument("--park_preview", action="store_true",
               help="render the parked right-arm pose(s) (head camera + the side camera, one image pair per env) and exit")
p.add_argument("--grip_loosen", type=float, default=None,
               help="ease the gripper command to this value in the pause before the swing (a short final release)")
p.add_argument("--bowl_usd", default=None,
               help="--container bowl: this bowl USD instead of data_local/throw_objects/blue_bowl.usda (same geometry and\n"
                    "physics, another look: real2sim/tasks/toy_throw/bowl_look/make_bowl_looks.py)")
p.add_argument("--translucency", action="store_true",
               help="turn on the RTX renderer's translucency (/rtx/translucency/enabled; off in Isaac Lab's render presets),\n"
                    "needed for a see-through bowl material (without it a transmissive material renders black)")
p.add_argument("--tick_log", default=None,
               help="--eval_policy: save to this .npz, per physics step, the left arm + gripper command and the left arm's joint\n"
                    "positions / velocities, and per 15 Hz tick the chunk number and position in the chunk (chunk-join analysis)")
p.add_argument("--handover_log", default=None,
               help="--eval_policy --eval_loop robot: run the queue of handover_check/handover_queue.py (the robot's queue\n"
                    "with the hand-over parts switchable) and save every chunk hand-over to this .npz: observation / arrival\n"
                    "tick, chunk index taken, the full predicted chunk, the final queue (handover_check/README.md)")
p.add_argument("--ho_match", choices=("pos", "seg", "time"), default="pos",
               help="--handover_log: how the new chunk is lined up with the queue (pos = the robot's nearest-pose search)")
p.add_argument("--ho_window", type=int, default=5, help="--handover_log: search range, +- chunk indices")
p.add_argument("--ho_no_blend", action="store_true", help="--handover_log: append the new actions without the 0.2 s blend")
p.add_argument("--ho_per_env", action="store_true",
               help="--handover_log: each env requests its own chunks (one robot's timing) instead of one shared request")
p.add_argument("--ho_commit", action="store_true",
               help="--handover_log: no hand-over inside a fast move: a chunk whose kept steps would reach a fast run (the\n"
                    "swing) is kept through it, and the next request waits until it has been executed (needs --ho_per_env)")
p.add_argument("--ho_from_start", action="store_true",
               help="--ho_commit: a chunk whose fast run has already begun by the splice index, while the queue has not\n"
                    "run it, is taken from the run's start (the swing is executed whole)")
p.add_argument("--state_cmd", action="store_true",
               help="--eval_policy: the policy's left-arm joint state = the joint targets now commanded, not the measured\n"
                    "joint positions (which trail the command in a fast move)")
p.add_argument("--trace", action="store_true",
               help="print the toy's position / turn in the hand through the swing (envs 0-2, every 1/30 s)")
p.add_argument("--toy_arm_clear", type=float, default=0.05,
               help="m: throws whose toy passes closer than this to the right arm are not used for the calibration")
p.add_argument("--cam_probe", default=None,
               help="only write the head camera's intrinsics and pose at the start pose to this JSON, then exit")
p.add_argument("--probe_azimuths", type=float, nargs=4, default=None,
               help="--probe_aim: 4 throw directions (deg) x the 4 --probe_pitches instead of release x x joint 3")
p.add_argument("--probe_pitches", type=float, nargs=4, default=[-90.0, 0.0, 20.0, 40.0],
               help="--probe_aim: the 4 finger directions (deg above +x; -90 = pointing down, the grasp)")
p.add_argument("--v0", type=float, default=1.5, help="m/s, nominal hand speed at release")
p.add_argument("--scales", type=float, nargs=2, default=[0.45, 1.45], help="sweep: v0 x linspace(lo, hi, n)")
p.add_argument("--acc_ticks", type=int, default=4, help="15 Hz ticks of the speed-up (4 = 0.27 s)")
p.add_argument("--dec_ticks", type=int, default=4, help="15 Hz ticks of the follow-through")
p.add_argument("--open_ticks", type=int, default=0, help="gripper fully open this many ticks after the peak")
p.add_argument("--open_sweep", type=int, nargs="*", default=[],
               help="first try these open offsets (ticks) x --timing_speeds and keep the one that throws farthest")
p.add_argument("--timing_speeds", type=float, nargs="*", default=[1.2, 1.7, 2.2], help="m/s, for --open_sweep")
p.add_argument("--plan", default=None,
               help="throw_opt.py plan JSON: play its joint-space swing (every joint, a constant top-speed phase, the "
                    "gripper opening in it) instead of the aimed swing; no sweep / calibration / basket")
p.add_argument("--plan_scales", type=float, nargs=2, default=[1.0, 1.0],
               help="--plan: the plan's joint speeds x linspace(lo, hi) over the envs (the swing shrinks with it)")
p.add_argument("--plan_open", type=int, nargs="+", default=[0],
               help="--plan: gripper open command this many 15 Hz ticks after the arm reaches top speed; the envs cycle "
                    "through the values (one speed scale per group)")
p.add_argument("--plan_lead", type=float, default=0.04,
               help="s: quad plans open the gripper in the tick that ends this long before the plan's nominal release")
p.add_argument("--plan_basket", type=float, nargs=2, default=None, metavar=("X", "Y"),
               help="--plan: stand the basket here (default: off the table)")
p.add_argument("--move_speed", type=float, default=0.8,
               help="rad/s: top joint speed of the slow move from the grasp to the plan's wind-up pose")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--skip_video", action="store_true")
p.add_argument("--out_dir", default="data_local/outputs/real2sim/tasks/toy_throw")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(a.out_dir, exist_ok=True)
app = AppLauncher(a).app
if a.translucency:
    import carb
    carb.settings.get_settings().set_bool("/rtx/translucency/enabled", True)

import imageio_ffmpeg            # noqa: E402
import numpy as np               # noqa: E402
import torch                     # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402

import isaaclab.sim as sim_utils             # noqa: E402
import isaaclab.utils.math as mu             # noqa: E402
from isaaclab.sensors import CameraCfg       # noqa: E402

from real2sim.assets.objects.geometry import BASKET                               # noqa: E402
from real2sim.assets.objects.objects import tray_cfg                              # noqa: E402
from real2sim.assets.softtoy.softtoy_assets import HEAD_CENTRE, softtoy_cfg       # noqa: E402
from real2sim.common.arm_ik import ArmIK                                          # noqa: E402
from real2sim.common.collect_config import BoardConfig, CollectConfig, table_raise_for_inches   # noqa: E402
from real2sim.common.env import RealDynamics                                      # noqa: E402
from real2sim.common.grasp_planner import DONE, GraspPlanner                      # noqa: E402
from real2sim.common.scene import PickCubeScene                                   # noqa: E402
from real2sim.tasks.toy_throw.throw_safety import Margins, SafetyMonitor                  # noqa: E402

torch.manual_seed(a.seed)
dev = "cuda:0"
REPO = pathlib.Path(__file__).resolve().parents[3]
# Private copies of the plush (assets/softtoy) and the basket (can_tray_assets) + their textures: other sessions rebuild
# the shared files, and a texture rewritten under a running sim crashes it (2026-11-19, 2026-11-17).
ASSETS = REPO / "data_local" / "toy_throw_assets"
TOY_DIR = ASSETS / (a.toy_dir or "ikea") if a.ikea else ASSETS
N = a.n
TABLE0 = 0.7256
RAISE = table_raise_for_inches(29.25)
URDF_ARM_VEL = 4.8                       # rad/s, every arm joint in ffw_sg2_follower.urdf
# the toy (assets/softtoy, or --ikea: IKEA DJUNGELSKOG mini panda 706.061.09, 4 1/4 in = 108 mm, 1 oz package, built by
# build_ikea_panda.py at scale 108/126 into toy_throw_assets/ikea): centre of mass in its asset frame, mass, head centre
TOY_SCALE = 108.0 / 126.0 if a.ikea else 1.0
COM_LOCAL = (-0.0034, 0.0, 0.0411) if a.ikea else (-0.004, 0.0, 0.034)
TOY_MASS = 0.027 if a.ikea else 0.08
BLOCK = a.object in ("block", "yellow")   # --object block / yellow: a block is thrown (grasped at its centre)
YELLOW = a.object == "yellow"            # the yellow foam block (data_local/throw_objects/yellow_block.usda)
BOWL = a.container == "bowl"             # the blue slanted bowl (data_local/throw_objects/blue_bowl.usda)
THROW_OBJ = REPO / "data_local" / "throw_objects"   # built by real2sim/tasks/toy_throw/sol62/throw_objects/build_throw_objects.py
YELLOW_SIZE, YELLOW_MASS = (0.1238, 0.0476, 0.0381), 0.030   # 4 7/8 x 1 7/8 x 1 1/2 in (user); mass estimated
BOWL_R0, BOWL_TAN, BOWL_RIM_LO = 0.0508, 0.3122, 0.127       # base radius, wall taper, low side of the slanted rim (m)
BLOCK_YAW = None                         # (N,) deg per env, set per batch (--block_yaw)
BOWL_YAW_T = None                        # (N,) deg per env, set per batch (--bowl_yaw)
AIM = None if not a.aim_json else json.load(open(a.aim_json))
BASKET_H = 0.152 if BOWL else BASKET["height"]   # basket 0.0826 m; bowl: mid height of its slanted rim (0.127-0.178)
BASKET_IN = BASKET["base"] / 2           # 0.1225 m: inside half-width at the bottom
# Parking spots (env frame) for the basket during the sweep and for the scene's unused block. --real_sim: the measured real
# table (x 0.131-0.93, y -0.741..0.821, board at x 0.92) is much smaller than the env's cloth table, and the scene reads
# the table height from where the parked block settles, so both stay on the real table, far from the throw (y ~0.2).
PARK_BASKET = (0.70, -0.50) if a.real_sim else (1.05, -0.75)
PARK_BLOCK = (0.80, -0.62) if a.real_sim else (1.15, 0.90)
PLAN = None
if a.plan:   # --plan: the toy flies across the whole table to the right: basket off the table, block in the far-left corner
    PLAN = json.load(open(a.plan))
    PARK_BASKET, PARK_BLOCK = (tuple(a.plan_basket) if a.plan_basket else (2.5, -2.5)), (0.88, 0.78)
GRID = None       # --collect: [(path, plan)] basket-grid swings (same profile: T_a, t_release, number of commands)
if a.collect:
    import glob
    GRID = []
    for _p in sorted(glob.glob(os.path.join(a.grid, "*", "plan_target_*.json"))):
        _g = json.load(open(_p))
        _jm = _g["margins"]["pos"] + 0.05           # throw_opt's joint rule = margin - 0.05 rad (Margins.pos_plan)
        if _g.get("swing") != "quad" or _jm < a.min_joint_margin:
            print(f"[THROW] grid plan {_p}: skipped (swing {_g.get('swing')}, joint margin {_jm:.2f} rad)", flush=True)
            continue
        _g.setdefault("basket", _g["target"])       # re-aimed plans (plan_grid.py --aim_json): basket != aim target
        GRID.append((_p, _g))
    assert GRID, f"no usable plans in {a.grid}"
    PLAN = GRID[0][1]
    for _p, _g in GRID:
        assert len(_g["cmd_15hz"]) == len(PLAN["cmd_15hz"]) and abs(_g["t_release"] - PLAN["t_release"]) < 1e-9, _p
    PARK_BASKET, PARK_BLOCK = (0.62, -0.20), (0.88, 0.78)
    print(f"[THROW] --collect: {len(GRID)} grid plans, baskets {[_g['basket'] for _, _g in GRID]}", flush=True)
PLAN_CMDS = None  # --collect: (N, K, 7) each env's swing commands
BASKET_USD = "basket_round_opaque.usda" if a.real_sim else "basket.usda"   # the real look's basket (round, opaque weave)
if BOWL:
    BASKET_USD = str(THROW_OBJ / "blue_bowl.usda") if not a.bowl_usd else str(REPO / a.bowl_usd)
YAW180 = (0.0, 0.0, 0.0, 1.0)            # wxyz: the toy's face toward the robot
SIDE = (640, 480)
HEAD_W, HEAD_H = 640, 360
MODELS = {"delay": (0.110, 0.030, 0.0), "smooth": (0.010, 0.030, 0.300)}   # arm delay, gripper delay, arm moving average (s)
# "real": fitted to the real replay of toy_throw_natural_timing5 folder 0 (3 runs, 2026-11-20, /joint_states vs the leader
# commands): arm 155-160 ms behind its commands (sim "delay" gave 140-155) -> +120 ms; the gripper reaches 0.85 / 0.65 /
# 0.45 about 85 / 87 / 98 ms later than the "delay" sim (it squeezes the plush to 1.09 vs the rigid sim toy's 1.01 and
# starts ~55 ms after the command) -> gripper +120 ms. real_g<ms>: the same arm, the gripper <ms> late (the real panda
# left the fingers 285-400 ms after the open command in the 3 runs: release scatter +-60 ms).
MODELS["real"] = (0.120, 0.120, 0.0)
for _m in a.models:
    if _m.startswith("real_g"):
        MODELS[_m] = (0.120, int(_m[6:]) / 1000.0, 0.0)
    assert _m in MODELS, f"unknown --models entry {_m}"
TOY_ARM_CLEAR = a.toy_arm_clear
JOINT_COST = (1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0)   # weights on squared joint speed in the swing solve: wrist joints 4x


def add(env_cfg):
    env_cfg.scene.cube.spawn.visible = BLOCK
    if YELLOW:   # its own rigid body, mass, foam contact and box collider (build_throw_objects.py)
        env_cfg.scene.cube.spawn = sim_utils.UsdFileCfg(usd_path=str(THROW_OBJ / "yellow_block.usda"), visible=True)
    if a.no_right_cam:
        env_cfg.scene.right_wrist_cam = None
    env_cfg.scene.cube.init_state.pos = (*PARK_BLOCK, env_cfg.scene.cube.init_state.pos[2])
    z = TABLE0 + RAISE + 0.001
    if a.deformable:
        from real2sim.assets.softtoy.softtoy_assets import softtoy_deformable_cfg
        env_cfg.scene.toy = softtoy_deformable_cfg(tuple(a.toy_xy), 180.0, z=z,
                                                   usd=str(TOY_DIR / "panda_plush_deformable.usda"))
        env_cfg.scene.replicate_physics = False       # deformables do not replicate
    else:
        env_cfg.scene.toy = softtoy_cfg(tuple(a.toy_xy), 180.0, z=z, usd=str(TOY_DIR / "panda_plush.usda"))
    env_cfg.scene.basket = tray_cfg(xy=PARK_BASKET, z=z, usd=str(ASSETS / BASKET_USD))
    if BLOCK:   # the panda stays parked in the far-left corner (place_toy): hide it, it is not part of a block throw
        env_cfg.scene.toy.spawn.visible = False
    if not a.no_side_cam:
      env_cfg.scene.cam_side = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_side", update_period=0.0, height=SIDE[1], width=SIDE[0], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))
    acts = env_cfg.scene.robot.actuators
    for name, act in list(acts.items()):
        if any(e.startswith("arm_") for e in act.joint_names_expr):
            v = act.velocity_limit_sim
            acts[name] = act.replace(velocity_limit_sim=URDF_ARM_VEL if v is None else min(v, URDF_ARM_VEL))
            print(f"[THROW] actuator {name}: velocity limit {v} -> {acts[name].velocity_limit_sim} rad/s", flush=True)


cfg = CollectConfig(arm="l")
if BLOCK:   # the real lime block is foam: soft contact as in common/cli.py --foam_block (the gripper sinks in like the robot's)
    from real2sim.common.collect_config import FOAM_BLOCK
    cfg.cube = dataclasses.replace(cfg.cube, compliance=FOAM_BLOCK)
    if YELLOW:
        cfg.cube = dataclasses.replace(cfg.cube, size=YELLOW_SIZE, mass=YELLOW_MASS)
BLOCK_MASS = cfg.cube.mass
cfg.scene = dataclasses.replace(cfg.scene, robot="sg2", cad_gripper=True, head_camera=True, table_raise=RAISE,
                                board=BoardConfig(),
                                wrist_calib=str(REPO / "real2sim/assets/real_gripper/wrist_calib"),
                                real_dynamics=RealDynamics(arm_delay_ms=0.0, gripper_delay_ms=0.0,       # delays done here
                                                           gripper_effort=a.grip_effort))
if a.real_sim:   # the rest of common/cli.py --real_sim: real ZED head lens on its fitted mount + the look fitted to the real
    # frames (lights, materials, lab room, measured table + board physics, per-camera lens and colour response)
    cfg.scene = dataclasses.replace(cfg.scene, head_calib=str(REPO / "real2sim/assets/real_gripper/head_calib/head.json"),
                                    real_look=(None if ((a.dr_visual and not a.dr_keep_look) or a.look_off)
                                               else str(REPO / "real2sim/assets/real_look/look.json")))
    if a.dr_visual and not a.dr_keep_look:
        print("[THROW] --dr_visual: the real look is off (the cup set's visual DR: the env table with random textures,"
              " backdrops, lights); the real head lens stays", flush=True)
if a.dr_visual:   # the cup ablation's visual-only DR (cup_basket/collect_cup_basket.py --dr_visual)
    from real2sim.common.collect_config import SurroundingsConfig, TableRandConfig
    from real2sim.common.randomization.dr2_config import DR2_LIGHTS
    cfg.scene = dataclasses.replace(cfg.scene, surroundings=SurroundingsConfig(), table_rand=TableRandConfig(),
                                    light_rand=DR2_LIGHTS)
scene = PickCubeScene(N, dev, cfg.cube, cfg.scene, cfg_hook=add)
U = scene.unwrapped
if a.translucency:                       # again after the sim context is up (it may re-apply the render preset)
    carb.settings.get_settings().set_bool("/rtx/translucency/enabled", True)
    print(f"[THROW] translucency on: {carb.settings.get_settings().get('/rtx/translucency/enabled')}, bowl {BASKET_USD}", flush=True)
isc, sim, org, robot = U.scene, U.sim, scene.origins, scene.robot
if a.dr_visual:   # spot-light pools over the panda + basket area (the cup set aimed them over its whole work area)
    from real2sim.common.randomization.dr2_config import SpotLightConfig
    from real2sim.common.randomization.spot_lights import SpotLightRandomizer
    scene.randomizers["spots"] = SpotLightRandomizer(U.scene.env_prim_paths, TABLE0 + RAISE,
                                                     SpotLightConfig(aim_x=(0.25, 0.80), aim_y=(-0.45, 0.65)), dev)
toy, basket, cube = isc["toy"], isc["basket"], scene.cube
DT = sim.get_physics_dt()
SUB = int(U.cfg.decimation)
FPS = cfg.scene.fps
assert abs(SUB * DT * FPS - 1.0) < 1e-6, (SUB, DT, FPS)
ARM = scene.arm_ids["l"] + scene.arm_ids["r"]
GRIP = scene.grip_ids["l"] + scene.grip_ids["r"]
LARM = scene.arm_ids["l"]
RARM = scene.arm_ids["r"]
# Right-arm poses clear of the whole throwing space (varied/park_right_search.py, 2026-11-20): every right-arm point out
# of the box above the table up to 0.90 m, >= 0.20 m from the torso, >= 0.15 m from the head, outside the head camera's
# image, joints >= 0.25 rad inside the limits; the straight joint move from home keeps >= 8 cm above the table.
RIGHT_PARK = {
    # user 2026-11-20: "A, but do not move it very away from the table; just enough that the basket can be randomized":
    # clears the column above every basket footprint (centre x 0.45-0.76, y -0.45..0.05, +-0.14, +10 cm) up to 1 m and
    # the head camera's view of it; move 0.70 rad from home (varied/park_right_search.py PARK_MODE=near PARK_TOP=1.0)
    "side_near": [-1.385, -1.112, 2.714, -1.317, -2.513, 1.073, 0.263],   # folded beside the robot at the table's near-right edge, gripper (0.10, -0.43, 0.90)
    "side_low": [-1.256, -1.653, 2.758, -1.905, -1.333, 1.139, -0.961],   # folded down beside the robot, gripper (-0.13, -0.60, 0.95)
    "raised": [-2.738, -1.664, 1.173, -1.882, -2.233, 0.215, 0.15],       # raised beside the head, gripper (0.01, -0.43, 1.81)
    "out": [-0.912, -1.572, 2.765, -0.257, -0.875, -0.206, 0.792],        # straight out sideways, gripper (-0.10, -0.93, 1.17)
}
HOME_GAP = 0.331   # m: the arms' gap at the home pose (the gate's measurement in every run); with the right arm parked
                   # the gate keeps this as the limit (Margins.arms_cap): never closer than at home
# --park_move goes home -> via -> park (two cosine moves): the straight move from home passes only 3.6 cm above the rim
# of a basket at (0.52, -0.30) (the home gripper hangs over the basket region); via the lift pose the whole move keeps
# >= 12.3 cm above the rim over the whole basket region and >= 13 cm from the table / torso / head
# (varied/park_path_basket_check.py). The return to home goes the same way back.
RIGHT_PARK_VIA = {"side_near": [-1.886, -0.905, 2.571, -1.497, -2.104, 1.163, 0.082]}
PARK_OFFS, PARK_NAMES = None, None
if a.right_park:
    _rp = a.right_park
    try:
        _vals = [float(v) for v in _rp]
        assert len(_vals) == 7, "--right_park: 7 joint values or pose names"
        PARK_NAMES, _poses = ["custom"], [_vals]
    except ValueError:
        PARK_NAMES, _poses = list(_rp), [RIGHT_PARK[n] for n in _rp]
    _q0 = robot.data.default_joint_pos
    PARK_OFFS = torch.zeros_like(_q0)
    for _i in range(N):
        PARK_OFFS[_i, RARM] = torch.tensor(_poses[_i % len(_poses)], device=dev) - _q0[_i, RARM]
PARK_MOVE = (robot.data.default_joint_pos + PARK_OFFS)[:, RARM].clone() if (PARK_OFFS is not None and a.park_move) else None
PARK_VIA = None
if PARK_MOVE is not None and PARK_NAMES and all(n in RIGHT_PARK_VIA for n in PARK_NAMES):
    PARK_VIA = torch.stack([torch.tensor(RIGHT_PARK_VIA[PARK_NAMES[i % len(PARK_NAMES)]], device=dev) for i in range(N)])
PARK = torch.tensor([[*PARK_BLOCK, 0.0]] * N, device=dev)
print(f"[THROW] {N} envs, physics {1 / DT:.0f} Hz, {SUB} physics steps per 15 Hz tick", flush=True)
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
except OSError:
    FONT = ImageFont.load_default()

# ---------------------------------------------------------------- the robot's command path: delays + interpolation
MODEL = MODELS["delay"]
hist = deque(maxlen=160)
REC = None
PHASE = ""


def prime():
    hist.clear()
    for _ in range(hist.maxlen):
        hist.append(scene.targets.clone())


def head_cam_info(i):
    """Env i's head camera (fixed during an episode): intrinsics and pose in the env frame (ROS convention: x right,
    y down, z forward), to mark the toy and basket on the head image (make_replay_upload.py placement images)."""
    # The camera's own pose data (and its USD transform) stay at the robot's spawn pose (head level, lift at 0): the
    # physics moves the links in Fabric only, while the renderer draws the live pose. So: the head link's live pose from
    # the physics x the camera's fixed offset on that link, read from USD (stale for both prims, so consistent).
    import omni.usd
    from pxr import UsdGeom

    from real2sim.common.cameras import HEAD_CAMERA
    cam = isc[HEAD_CAMERA["name"]]
    stage = omni.usd.get_context().get_stage()
    cam_path = cam._view.prim_paths[i]
    link_path = cam_path[:cam_path.index("head_link2") + len("head_link2")]
    xc = UsdGeom.XformCache()
    mc = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(cam_path))).T          # column convention
    ml = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(link_path))).T
    rel = np.linalg.inv(ml) @ mc                                                          # camera in the link frame
    bid = robot.find_bodies("head_link2")[0][0]
    tl = np.eye(4)
    tl[:3, :3] = mu.matrix_from_quat(robot.data.body_quat_w[i:i + 1, bid])[0].cpu().numpy()
    tl[:3, 3] = robot.data.body_pos_w[i, bid].cpu().numpy()
    tc = tl @ rel
    r_gl = tc[:3, :3] / np.linalg.norm(tc[:3, :3], axis=0)                               # USD camera: -z forward, +y up
    r_ros = r_gl @ np.diag([1.0, -1.0, -1.0])                                             # ROS: +z forward, +y down
    q_ros = mu.quat_from_matrix(torch.tensor(r_ros[None], dtype=torch.float32))[0]
    return dict(K=cam.data.intrinsic_matrices[i].tolist(), pos_env=(tc[:3, 3] - org[i].cpu().numpy()).tolist(),
                quat_w_ros=q_ros.tolist(), hw=list(cam.data.image_shape),
                stale_pos_env=(cam.data.pos_w[i] - org[i]).tolist())


EPREC = None      # common.recorder.EpisodeRecorder while --record runs an episode
RENDER_TICK = False   # --eval_policy: render at the end of every 15 Hz tick (the policy's cameras)
PHYS_N = 0        # physics steps since the episode's start; every SUB-th one ends a 15 Hz tick


def ep_capture():
    """One 15 Hz record for every env at the end of a tick: the joint state, the joint targets of this tick (what the
    leader commands become in the export) and the cameras."""
    wrist = scene.wrist_images()
    st, ac = scene.state22(), scene.action16()
    if a.left_only_record:      # no right-arm data: state 14 = left arm 7, left gripper, head 2, lift, base 3; action 8
        st, ac = torch.cat([st[:, :8], st[:, 16:]], -1), ac[:, :8]
    arrays = {"state": st.cpu().numpy(), "action": ac.cpu().numpy()}
    images = {"cam_left_wrist": wrist["observation.images.rgb.cam_left_wrist"].cpu().numpy(),
              "cam_left_head": scene.head_image().cpu().numpy()}
    if "cam_right_wrist" in EPREC.camera_files:
        images["cam_right_wrist"] = wrist["observation.images.rgb.cam_right_wrist"].cpu().numpy()
    if "cam_side" in EPREC.camera_files:
        images["cam_side"] = isc["cam_side"].data.output["rgb"][..., :3].cpu().numpy()
    EPREC.add(list(range(N)), arrays, images)


def phys():
    """One physics step: the arm / gripper targets of arm_delay / grip_delay ago (arm averaged over the smoothing
    window), render + record a frame if the recorder wants one."""
    global PHYS_N
    hist.append(scene.targets.clone())
    arm_d, grip_d, smooth = MODEL
    na, ng, ns = round(arm_d / DT), round(grip_d / DT), max(1, round(smooth / DT))
    L = len(hist)
    out = hist[-1].clone()
    ia = L - 1 - na
    out[:, ARM] = torch.stack([hist[i][:, ARM] for i in range(ia - ns + 1, ia + 1)]).mean(0)
    out[:, GRIP] = hist[L - 1 - ng][:, GRIP]
    robot.set_joint_position_target(out)
    isc.write_data_to_sim()
    sim.step(render=False)
    want = REC is not None and REC.want()
    tick_end = EPREC is not None and PHYS_N % SUB == SUB - 1
    if want or tick_end or (RENDER_TICK and PHYS_N % SUB == SUB - 1):     # --eval_policy: fresh images every tick
        sim.render()
    isc.update(DT)
    if want:
        REC.capture()
    if tick_end:
        ep_capture()
    if SAFETY is not None and PHYS_N % SUB == SUB - 1:     # the 15 Hz commands, for the smoothness check
        SAFETY.log_cmd(scene.targets[:, LARM])
    if REC is not None:
        REC.k += 1
    PHYS_N += 1
    for f in TRACKERS:
        f()


def tick(next_arm=None):
    """One 15 Hz control step. next_arm (N, 7): the left arm's next command; the physics steps move linearly from the
    current command toward it (as the robot does), and it is the command at the end of the tick."""
    cur = scene.targets[:, LARM].clone()
    for j in range(SUB):
        if next_arm is not None:
            scene.targets[:, LARM] = cur + (next_arm - cur) * ((j + 1) / SUB)
        phys()


# ---------------------------------------------------------------- toy measurements
TRACKERS = []


TOY_BASE_W = None   # --deformable: where the toy was placed (world, (N, 3)); a soft body has no pose of its own


def com_w():
    if BLOCK:                   # --object block: the block's centre (uniform foam)
        return cube.data.root_pos_w
    if a.deformable:            # uniform density: the centre of mass = the mean of the simulation nodes
        return toy.data.nodal_pos_w.mean(1)
    return toy.data.root_pos_w + mu.quat_apply(toy.data.root_quat_w, torch.tensor([COM_LOCAL], device=dev).expand(N, 3))


def toy_vel_w():
    if BLOCK:
        return cube.data.root_lin_vel_w
    return toy.data.nodal_vel_w.mean(1) if a.deformable else toy.data.root_lin_vel_w


def toy_quat_w():
    if BLOCK:
        return cube.data.root_quat_w
    return torch.tensor([YAW180], device=dev).expand(N, 4) if a.deformable else toy.data.root_quat_w


def toy_point_w(local):
    if BLOCK:
        return cube.data.root_pos_w + mu.quat_apply(cube.data.root_quat_w, torch.tensor([local], device=dev).expand(N, 3))
    base = TOY_BASE_W if a.deformable else toy.data.root_pos_w
    return base + mu.quat_apply(toy_quat_w(), torch.tensor([local], device=dev).expand(N, 3))


def in_container(c, d, T):
    """c (N, 3) the object's centre, d (N, 2) its offset from the container's centre (env frame), T the table top."""
    if BOWL:   # below the slanted rim's low side and inside the wall at that height
        zr = (c[:, 2] - T).clamp(0.0, BOWL_RIM_LO)
        return (d.norm(dim=-1) < BOWL_R0 + zr * BOWL_TAN - 0.004) & (c[:, 2] - T < BOWL_RIM_LO + 0.01)
    return (d.abs() < BASKET_IN).all(-1) & (c[:, 2] < T + BASKET_H + 0.02)


def place_toy(xy, z):
    """Toy sitting at xy (N, 2, env frame), bottom at z, face to the robot. --object block: the green block goes there
    instead (sides along x / y, like the block-pick demos) and the toy sits in the far-left corner, out of the way."""
    global TOY_BASE_W
    if BLOCK:
        if BLOCK_YAW is not None:
            place_q(cube, xy, z + cfg.cube.size[2] / 2, yaw_quats(BLOCK_YAW))
        else:
            place(cube, xy, z + cfg.cube.size[2] / 2, (1.0, 0.0, 0.0, 0.0))
        place(toy, torch.tensor([[0.85, 0.74]] * N, device=dev), z, YAW180)
        return
    if not a.deformable:
        place(toy, xy, z, YAW180)
        return
    # the soft body's rest nodes were made at the spawn pose (--toy_xy, yaw 180, the same z): shift them
    st = toy.data.default_nodal_state_w.clone()
    shift = torch.zeros(N, 3, device=dev)
    shift[:, :2] = xy - torch.tensor([a.toy_xy], device=dev)
    st[..., :3] += shift[:, None]
    st[..., 3:] = 0.0
    toy.write_nodal_state_to_sim(st)
    TOY_BASE_W = org + torch.cat([xy, torch.full((N, 1), z, device=dev)], -1)


def yaw_quats(deg):
    """(N,) yaw in deg -> (N, 4) quaternions (w, x, y, z) about world z (Isaac Lab 2.3 order)."""
    h = torch.deg2rad(deg.to(dev).float()) / 2
    return torch.stack([torch.cos(h), torch.zeros_like(h), torch.zeros_like(h), torch.sin(h)], -1)


def place_q(obj, xy, z, q_xyzw):
    """place() with a quaternion (x, y, z, w) per env."""
    pose = torch.zeros(N, 7, device=dev)
    pose[:, 0:2] = xy + org[:, 0:2]
    pose[:, 2] = z + org[:, 2]
    pose[:, 3:] = q_xyzw
    ids = torch.arange(N, device=dev)
    obj.write_root_pose_to_sim(pose, env_ids=ids)
    obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)


def place(obj, xy, z, quat):
    pose = torch.zeros(N, 7, device=dev)
    pose[:, 0:2] = xy + org[:, 0:2]
    pose[:, 2] = z + org[:, 2]
    pose[:, 3:] = torch.tensor([quat], device=dev)
    ids = torch.arange(N, device=dev)
    obj.write_root_pose_to_sim(pose, env_ids=ids)
    obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)


class SlipTrace:
    """--trace: the toy in the hand through the swing, for envs 0-2, every 1/30 s: its centre in the TCP frame (x = the
    closing axis, z = palm -> fingertips, mm) and how far it has turned relative to the hand since the swing started (deg)
    and about which axis (TCP frame). Shows whether the toy slides out, pivots in the pinch, or stays until the gripper
    opens (under_E1c left the hand at the same point whatever the gripper timing)."""

    def __init__(self, open_k):
        self.envs = list(range(min(3, N)))
        self.open_k, self.t, self.q0 = open_k, 0, None
        self.t_end = (int(open_k.max()) + 5) * SUB

    def __call__(self):
        self.t += 1
        if self.t % (SUB // 2) or self.t > self.t_end:
            return
        tcp, tq = ik.tcp_pose_w()
        rel = mu.quat_apply(mu.quat_inv(tq), com_w() - tcp)
        qrel = mu.quat_mul(mu.quat_inv(tq), toy_quat_w())
        if self.q0 is None:
            self.q0 = qrel.clone()
        dq = mu.quat_mul(qrel, mu.quat_inv(self.q0))
        dq = dq * torch.sign(dq[:, :1] + 1e-12)
        ang = 2 * torch.acos(dq[:, 0].clamp(-1.0, 1.0))
        axis = dq[:, 1:] / torch.sin(ang / 2).clamp(min=1e-6)[:, None]
        g = scene.gripper_joint1("l")
        v = robot.data.body_lin_vel_w[:, ik.body_id].norm(dim=-1)
        for i in self.envs:
            print(f"[TRACE] env {i} t {1000 * self.t * DT:4.0f} ms (gripper command open by {1000 * int(self.open_k[i]) * SUB * DT:.0f} ms) "
                  f"grip {float(g[i]):.3f}, toy in hand x {1000 * rel[i, 0]:+6.1f} y {1000 * rel[i, 1]:+6.1f} z {1000 * rel[i, 2]:+6.1f} mm, "
                  f"turned {math.degrees(float(ang[i])):5.1f} deg about ({float(axis[i, 0]):+.2f}, {float(axis[i, 1]):+.2f}, "
                  f"{float(axis[i, 2]):+.2f}), wrist {float(v[i]):.2f} m/s", flush=True)


class Flight:
    """After the gripper opens: when the toy leaves the hand, its velocity just after, and where its centre of mass comes
    down through z_cross (env frame)."""

    def __init__(self, z_cross, t_open, z_rim=None):
        self.z_cross, self.t_open, self.t, self.z_rim = z_cross, t_open, 0, z_rim
        self.rim = torch.full((N, 2), float("nan"), device=dev)   # where the flying toy comes down through z_rim
        self.rel0 = None
        self.release_t = torch.full((N,), float("nan"), device=dev)
        self.release_v = torch.full((N, 3), float("nan"), device=dev)
        self.release_p = torch.full((N, 3), float("nan"), device=dev)      # toy centre when it leaves (env frame)
        self.cross = torch.full((N, 2), float("nan"), device=dev)
        self.prev = None
        self.tcp_v_peak = torch.zeros(N, device=dev)
        self.qd_peak = torch.zeros(N, device=dev)
        self.rarm_clear = torch.full((N,), float("inf"), device=dev)   # toy centre to the right arm, after release

    def __call__(self):
        self.t += 1
        tcp, _ = ik.tcp_pose_w()
        c = com_w() - org
        flying = ~self.release_t.isnan()
        if flying.any():          # the toy flies across in front of the right arm: how close does it pass?
            arm = robot.data.body_pos_w[:, SAFETY.other] - org[:, None]
            d = (arm - c[:, None]).norm(dim=-1).amin(-1)
            self.rarm_clear = torch.where(flying, torch.minimum(self.rarm_clear, d), self.rarm_clear)
        self.tcp_v_peak = torch.maximum(self.tcp_v_peak, robot.data.body_lin_vel_w[:, ik.body_id].norm(dim=-1))
        self.qd_peak = torch.maximum(self.qd_peak, robot.data.joint_vel[:, LARM].abs().max(-1).values)
        rel = c - (tcp - org)
        if self.rel0 is None:
            self.rel0 = rel.clone()
        if bool((self.t >= self.t_open).any()):              # t_open: (N,) physics steps
            gone = ((rel - self.rel0).norm(dim=-1) > 0.015) & self.release_t.isnan() & (self.t >= self.t_open)
            if gone.any():
                self.release_t[gone] = self.t * DT
                self.release_v[gone] = toy_vel_w()[gone]
                self.release_p[gone] = c[gone]
        if self.prev is not None:
            down = (self.prev[:, 2] >= self.z_cross) & (c[:, 2] < self.z_cross) & self.cross[:, 0].isnan()
            if down.any():
                w = ((self.prev[:, 2] - self.z_cross) / (self.prev[:, 2] - c[:, 2]).clamp(min=1e-9))[:, None]
                xy = self.prev[:, :2] + w * (c[:, :2] - self.prev[:, :2])
                self.cross[down] = xy[down]
            if self.z_rim is not None:
                down = flying & (self.prev[:, 2] >= self.z_rim) & (c[:, 2] < self.z_rim) & self.rim[:, 0].isnan()
                if down.any():
                    w = ((self.prev[:, 2] - self.z_rim) / (self.prev[:, 2] - c[:, 2]).clamp(min=1e-9))[:, None]
                    xy = self.prev[:, :2] + w * (c[:, :2] - self.prev[:, :2])
                    self.rim[down] = xy[down]
        self.prev = c.clone()


# ---------------------------------------------------------------- video
SHOW = [0, N // 2]


class Recorder:
    def __init__(self, labels, name="toy_throw_demo"):
        self.k, self.slow, self.labels, self.name = 0, False, labels, name
        self.paths = [f"{a.out_dir}/_{name}_realtime.mp4", f"{a.out_dir}/_{name}_slow.mp4"]
        self.w = [None, None]

    def want(self):
        return self.slow or self.k % 4 == 0

    def _send(self, i, img):
        if self.w[i] is None:
            self.w[i] = imageio_ffmpeg.write_frames(self.paths[i], img.size, fps=30, codec="libx264", pix_fmt_in="rgb24",
                                                    quality=8, macro_block_size=8)
            self.w[i].send(None)
        self.w[i].send(np.ascontiguousarray(np.asarray(img)))

    def capture(self):
        side = isc["cam_side"].data.output["rgb"][SHOW, ..., :3].cpu().numpy()
        head = scene.head_image()[SHOW].cpu().numpy()
        out = Image.new("RGB", (2 * SIDE[0] + 8, SIDE[1] + HEAD_H), (255, 255, 255))
        for i in range(2):
            col = Image.new("RGB", (SIDE[0], SIDE[1] + HEAD_H))
            col.paste(Image.fromarray(side[i]), (0, 0))
            col.paste(Image.fromarray(head[i]).resize((HEAD_W, HEAD_H)), (0, SIDE[1]))
            d = ImageDraw.Draw(col)
            d.rectangle([0, 0, SIDE[0], 28], fill=(0, 0, 0)); d.text((8, 5), self.labels[i], fill=(255, 255, 255), font=FONT)
            d.rectangle([0, SIDE[1], 250, SIDE[1] + 26], fill=(0, 0, 0))
            d.text((8, SIDE[1] + 4), "head camera (policy input)", fill=(255, 255, 255), font=FONT)
            out.paste(col, (i * (SIDE[0] + 8), 0))
        d = ImageDraw.Draw(out)
        txt = f"{'4x SLOW MOTION' if self.slow else 'real time'}   {PHASE}   t {self.k * DT:5.2f} s"
        d.rectangle([2 * SIDE[0] + 8 - 420, SIDE[1] - 28, 2 * SIDE[0] + 8, SIDE[1]], fill=(0, 0, 0))
        d.text((2 * SIDE[0] + 8 - 412, SIDE[1] - 24), txt, fill=(255, 230, 120), font=FONT)
        if self.k % 4 == 0:
            self._send(0, out)
        if self.slow:
            self._send(1, out)

    def close(self):
        for w in self.w:
            if w is not None:
                w.close()
        final = f"{a.out_dir}/{self.name}.mp4"
        lst = f"{a.out_dir}/_{self.name}_concat.txt"
        with open(lst, "w") as f:
            for pth in self.paths:
                f.write(f"file '{os.path.abspath(pth)}'\n")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                        lst, "-c", "copy", final], check=True)
        for pth in self.paths + [lst]:
            os.remove(pth)
        return final


# ---------------------------------------------------------------- one throw per env
ik = None
ik_free = None      # the same IK with arm joint 3 free
SAFETY = None


def safe_step():
    SAFETY.step(DT, com_w() - org)


def start(toy_xy, basket_xy):
    """Reset, place toy and basket, arm the safety gate. Returns the table top z (env frame)."""
    global ik, ik_free, SAFETY, TRACKERS, PHYS_N
    TRACKERS = []
    PHYS_N = 0
    scene.reset(PARK, joint_offsets=None if a.park_move else PARK_OFFS)   # yaml start (gripper open; --right_park: right arm parked), block parked
    if ik is None:
        kw = dict(max_joint_step=cfg.ik.max_joint_step, damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
        ik = ArmIK(robot, "l", dev, locked_joints=cfg.ik.locked_joints, **kw)
        ik_free = ArmIK(robot, "l", dev, locked_joints=(), **kw)
    # The table top is known: 29.25 in = 0.743 m, also the measured real table's top_z (look.json). scene.table_top_z
    # comes from where the parked block settles, but the env's own episode timeout fires on the last settle tick and puts
    # the block back at its spawn height (it read 0.752), so it is only printed.
    T = TABLE0 + RAISE
    if SAFETY is None:
        print(f"[THROW] table top z {T:.4f} (scene's block-based value {scene.table_top_z:.4f})"
              f"{' -- real_sim: measured table + look' if a.real_sim else ''}", flush=True)
        SAFETY = SafetyMonitor(robot, org, T, dev, toy_mass=BLOCK_MASS if BLOCK else TOY_MASS,
                               margins=Margins(arms_cap=HOME_GAP) if PARK_OFFS is not None else Margins())
    SAFETY.reset()
    SAFETY.table = T
    SAFETY.toy_held = torch.ones(N, dtype=torch.bool, device=dev)    # the toy's load counted from the start: conservative
    place_toy(toy_xy, T + 0.001)
    az2 = math.radians(a.azimuth) / 2                    # the basket turned to face the throw
    if BOWL_YAW_T is not None:
        place_q(basket, basket_xy, T + 0.001, yaw_quats(BOWL_YAW_T))
    else:
        place(basket, basket_xy, T + 0.001, (math.cos(az2), 0.0, 0.0, math.sin(az2)))
    prime()
    TRACKERS = [safe_step]
    return T


def pick(T):
    """Grasp the toy's head top-down and lift it (common/grasp_planner.py). Returns the gripper close command (N,)."""
    global PHASE
    PHASE = "pick up"
    for _ in range(6):
        tick()
    if BLOCK:   # the block-pick grasp: top-down at the block's centre, the collectors' pad depth (collect_config.GraspConfig)
        gcfg = dataclasses.replace(cfg.grasp, gripper_close=a.grip_close)
        point = toy_point_w((0.0, 0.0, 0.0))
    else:       # the toy's head
        gcfg = dataclasses.replace(cfg.grasp, pad_tip_below_centre=0.012, gripper_close=a.grip_close)
        point = toy_point_w(tuple(c * TOY_SCALE for c in HEAD_CENTRE))
    planner = GraspPlanner(ik, gcfg, FPS, dev)
    planner.plan(point, toy_quat_w().clone(), table_top_w=T + org[:, 2])
    t = 0
    while bool((planner.phase < DONE).any()) and t < 400:
        pos_t, quat_t, grip = planner.targets()
        scene.set_arm_targets("l", ik.step(pos_t, quat_t))
        scene.set_gripper_targets("l", grip)
        tick()
        planner.advance()
        t += 1
    return scene.targets[:, scene.grip_ids["l"][0]].clone()


def aim(pitch_deg, rel_pos, free, ticks=45, settle=8, yaw_deg=None):
    """Move the hand along a smooth path to rel_pos (N, 3, world) while turning the fingers from pointing down to
    pointing pitch_deg (N,) above +x (a turn about world y; the closing axis stays along y). free (N,) bool: IK with
    joint 3 free for those envs. Returns the position error (m) and angle error (deg) after settling."""
    global PHASE
    PHASE = "aim"
    tcp0, quat0 = ik.tcp_pose_w()
    turn_full = -torch.deg2rad(90.0 + pitch_deg)
    # --azimuth: first turn the hand about the vertical to face the throw (the closing axis stays across the throw),
    # then pitch it about its own sideways axis (world y turned by the azimuth)
    yaw = (torch.full((N,), math.radians(a.azimuth), device=dev) if yaw_deg is None
           else torch.deg2rad(yaw_deg.to(dev).float()))     # per env (probe) or --azimuth
    zax = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(N, 3)
    yax = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
    turn = lambda s: mu.quat_mul(mu.quat_from_angle_axis(turn_full * s, yax),
                                 mu.quat_mul(mu.quat_from_angle_axis(yaw * s, zax), quat0))
    quat_aim = turn(1.0)
    for k in range(1, ticks + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / ticks)
        pos = tcp0 + (rel_pos - tcp0) * s
        quat = turn(s)
        q_l, q_f = ik.step(pos, quat), ik_free.step(pos, quat)
        scene.set_arm_targets("l", torch.where(free[:, None], q_f, q_l))
        tick()
    for _ in range(settle):
        q_l, q_f = ik.step(rel_pos, quat_aim), ik_free.step(rel_pos, quat_aim)
        scene.set_arm_targets("l", torch.where(free[:, None], q_f, q_l))
        tick()
    for _ in range(6):
        tick()
    tcp, tq = ik.tcp_pose_w()
    return (tcp - rel_pos).norm(dim=-1), torch.rad2deg(mu.quat_error_magnitude(tq, quat_aim))


def episode(speed, toy_xy, basket_xy, model, video_labels=None, video_name="toy_throw_demo", open_off=None):
    """speed (N,) m/s, toy_xy / basket_xy (N, 2) env frame. Returns per-env numbers. Every env is watched by the
    safety gate (throw_safety.py) from the start; a throw whose plan fails it is not executed (the arm holds the toy at
    the release pose instead)."""
    global MODEL, REC, PHASE, TRACKERS
    MODEL = MODELS[model]
    T = start(toy_xy, basket_xy)
    if video_labels is not None:
        if PLAN is None:       # --plan: the video starts after the pick (below), on envs that hold the toy
            REC = Recorder(video_labels, video_name)
        if a.cam_eye:            # given view (x, y, height above the table), e.g. the elevated front view over the board
            eye, tgt = (a.cam_eye[0], a.cam_eye[1], T + a.cam_eye[2]), (a.cam_target[0], a.cam_target[1], T + a.cam_target[2])
        elif a.azimuth == 0.0:
            eye, tgt = (0.52, a.toy_xy[1] + 1.10, T + 0.32), (0.52, a.toy_xy[1], T + 0.16)
        else:   # look across the throw path from its left, kept in front of the board (x 0.92) so it does not block
            azr = math.radians(a.azimuth)
            mx, my = a.release[0] + 0.15 * math.cos(azr), a.toy_xy[1] + 0.15 * math.sin(azr)
            eye = (min(mx - 1.05 * math.sin(azr), 0.85), my + 1.05 * math.cos(azr), T + 0.42)
            tgt = (mx, my, T + 0.14)
        isc["cam_side"].set_world_poses_from_view(org + torch.tensor([eye], device=dev),
                                                  org + torch.tensor([tgt], device=dev))
    if PARK_MOVE is not None:   # --park_move: from home, the right arm moves to its parked pose first (cosine, <= park_speed)
        PHASE = "park right arm"
        for q_to in ([PARK_VIA] if PARK_VIA is not None else []) + [PARK_MOVE]:     # via the lift pose when there is one
            q_from = scene.targets[:, RARM].clone()
            n_mv = max(15, math.ceil(0.5 * math.pi * float((q_to - q_from).abs().max()) / a.park_speed * FPS))
            for k in range(1, n_mv + 1):
                scene.targets[:, RARM] = q_from + (q_to - q_from) * (0.5 - 0.5 * math.cos(math.pi * k / n_mv))
                tick()
        for _ in range(4):
            tick()
    # 1. grasp the head, lift (common/grasp_planner.py, top-down)
    grip_close = pick(T)
    held_z = (com_w() - org)[:, 2] - T
    if PLAN is not None:
        if video_labels is not None:
            # video_labels: one per env. Show the first env of each gripper-open timing whose grasp held (the sim's rigid
            # toy drops out of ~1 in 6 grasps; the gate stops those before the swing)
            held = (held_z > 0.08).tolist()
            offs = (open_off if open_off is not None else torch.zeros(N)).tolist()
            pick_show = [next(i for i in range(N) if offs[i] == o and held[i]) for o in sorted(set(offs))
                         if any(offs[i] == o and held[i] for i in range(N))]
            SHOW[:] = (pick_show + [i for i in range(N) if i not in pick_show])[:2]
            REC = Recorder([video_labels[i] for i in SHOW], video_name)
            print(f"[THROW] video shows envs {SHOW} (grasp held in {sum(held)} of {N})", flush=True)
        plan, q_r, qdot, acc_k = plan_swing(speed)
        aim_err = aim_ang = torch.zeros(N, device=dev)
    else:
        plan, q_r, qdot, acc_k, aim_err, aim_ang = aimed_swing(speed, toy_xy, T)
    return run_swing(T, plan, q_r, qdot, acc_k, grip_close, held_z, aim_err, aim_ang, speed, basket_xy, open_off)


def plan_swing(scale):
    """--plan: the optimized joint-space swing (throw_opt.py), joint speeds x scale (N,). Returns the 15 Hz commands, the
    pose at top speed, the joint speeds, and the tick the arm reaches top speed."""
    if "cmd_15hz" in PLAN and PLAN.get("swing") == "quad":
        # timing-invariant swing: the plan carries its 15 Hz commands and the nominal release time. In the sim's command
        # path the toy leaves ~--plan_lead after the tick in which the gripper command opens (measured on the cruise
        # plans: open at +67 / +133 ms -> releases ~115 / ~170 ms into the top-speed phase).
        assert bool((scale == 1.0).all()), "--plan_scales only applies to cruise plans"
        cmds = PLAN_CMDS if PLAN_CMDS is not None else torch.tensor(PLAN["cmd_15hz"], device=dev)[None].expand(N, -1, -1)
        plan = [cmds[:, k].clone() for k in range(cmds.shape[1])]
        k_r = int(round((PLAN["t_release"] - a.plan_lead) * FPS))
        kk = min(max(int(round(PLAN["t_release"] * FPS)), 1), cmds.shape[1] - 1)
        return plan, plan[kk], (plan[kk] - plan[kk - 1]) * FPS, k_r
    T_a, T_c, T_d = PLAN["T_a"], PLAN["T_c"], PLAN["T_d"]

    def S(t):
        if t <= T_a:
            return t / 2 - T_a / (2 * math.pi) * math.sin(math.pi * t / T_a)
        if t <= T_a + T_c:
            return T_a / 2 + (t - T_a)
        u = min(t - T_a - T_c, T_d)
        return T_a / 2 + T_c + u / 2 + T_d / (2 * math.pi) * math.sin(math.pi * u / T_d)

    q_r = torch.tensor([PLAN["q_r"]], device=dev).expand(N, 7).clone()
    qdot = torch.tensor([PLAN["qd"]], device=dev) * scale[:, None]
    n = int(math.ceil((T_a + T_c + T_d) * FPS - 1e-6))
    plan = [q_r + qdot * (S(k / FPS) - T_a / 2) for k in range(n + 1)]
    return plan, q_r, qdot, int(round(T_a * FPS))


def aimed_swing(speed, toy_xy, T):
    """The aimed swing (v1-v6): hand to the release point, then the TCP-Jacobian solve for the release velocity."""
    # 2. aim: hand to the release point, fingers turned to point hand_pitch above +x, so the toy can leave past the
    #    fingertips and the palm pushes it while the arm speeds up
    pitch = a.angle if a.hand_pitch is None else a.hand_pitch
    rel_pos = torch.stack([torch.full((N,), a.release[0], device=dev), toy_xy[:, 1],
                           torch.full((N,), T + a.release[1], device=dev)], -1) + org
    aim_err, aim_ang = aim(torch.full((N,), float(pitch), device=dev), rel_pos,
                           torch.full((N,), a.free_j3, dtype=torch.bool, device=dev))
    q_r = ik.q().clone()
    # 3. joint speeds for the release velocity: hand velocity v, no roll / yaw of the hand (its pitch is free, so the
    #    shoulder and elbow do the work instead of the wrist cancelling them); wind-up and swing profile
    th = math.radians(a.angle)
    az = math.radians(a.azimuth)
    v_w = torch.stack([speed * math.cos(th) * math.cos(az), speed * math.cos(th) * math.sin(az),
                       speed * math.sin(th)], -1)
    v_b = mu.quat_apply(mu.quat_inv(robot.data.root_quat_w), v_w)
    # joint 3 takes part in the swing only with --free_j3 and without --swing_lock_j3 (it may help the IK reach the
    # release pose, but near its limit the wind-up would push it over)
    act = ik_free.active if (a.free_j3 and not a.swing_lock_j3) else ik.active
    # The PhysX Jacobian is the wrist link's (arm_l_link7). With the hand's pitch free the fingers move differently
    # from the wrist, so the linear rows are moved to the TCP: v_tcp = v_wrist + w x r = (J_v - [r]x J_w) qdot.
    Jw = ik._jacobian_b()                                                     # (N, 6, 7), base frame
    tcp_w, _ = ik.tcp_pose_w()
    r_b = mu.quat_apply(mu.quat_inv(robot.data.root_quat_w), tcp_w - robot.data.body_pos_w[:, ik.body_id])
    Jv = Jw[:, :3] - torch.bmm(mu.skew_symmetric_matrix(r_b), Jw[:, 3:])
    J7 = torch.cat([Jv, Jw[:, 3:4], Jw[:, 5:6]], 1) * act.float()            # (N, 5, 7): v_tcp, w_x, w_z; locked = 0
    T_acc, T_dec = a.acc_ticks / FPS, a.dec_ticks / FPS

    def S(tt):                                          # integral of the speed profile s(t), in seconds
        if tt <= T_acc:
            return tt / 2 - T_acc / (2 * math.pi) * math.sin(math.pi * tt / T_acc)
        u = min(tt - T_acc, T_dec)
        return T_acc / 2 + u / 2 + T_dec / (2 * math.pi) * math.sin(math.pi * u / T_dec)

    ks = range(a.acc_ticks + a.dec_ticks + 1)
    lam = 0.01
    rhs = torch.cat([v_b, torch.zeros(N, 2, device=dev)], -1)[..., None]
    # Weighted least norm over the arm's joints (7 with --free_j3): the wrist joints (5-7) start JOINT_COST more
    # expensive, so the shoulder and elbow do the swing. The arm is redundant, so when a joint's wind-up / follow-through
    # would come near its limit or its step speed would pass the cap, that joint gets 4x more expensive and the solve is
    # repeated: the other joints take over its share (--redistribute rounds; 0 = one solve).
    w = torch.tensor(a.joint_cost or JOINT_COST, device=dev).repeat(N, 1)
    lo_m, hi_m = SAFETY.lo + SAFETY.m.pos_plan + 0.02, SAFETY.hi - SAFETY.m.pos_plan - 0.02
    vcap = 0.95 * SAFETY.m.vel_cmd * 4.8
    for rnd in range(a.redistribute + 1):
        A = J7 / w[:, None, :]                                                # J W^-1
        qdot = torch.bmm(A.transpose(1, 2), torch.linalg.solve(torch.bmm(A, J7.transpose(1, 2)) + lam ** 2 *
                                                               torch.eye(5, device=dev), rhs))[..., 0]
        q_back = q_r - qdot * S(T_acc)
        plan = [q_back + qdot * S(k / FPS) for k in ks]
        P = torch.stack(plan)                                                 # (K, N, 7)
        bad = ((P < lo_m) | (P > hi_m)).any(0) | ((P[1:] - P[:-1]).abs().amax(0) * FPS > vcap)
        if not bad.any():
            break
        w = torch.where(bad, w * 4.0, w)
    if a.redistribute:
        print(f"[THROW] swing solve: {rnd} redistribution round(s); joint weights env 0 "
              f"{[round(float(x), 1) for x in w[0]]}; envs still over a limit: {int(bad.any(-1).sum())}", flush=True)
    return plan, q_r, qdot, a.acc_ticks, aim_err, aim_ang


def run_swing(T, plan, q_r, qdot, acc_k, grip_close, held_z, aim_err, aim_ang, speed, basket_xy, open_off):
    """Gate the plan, move to its first command, swing, release, watch the flight."""
    global REC, PHASE, TRACKERS
    # safety gate on the plan: every command inside the limits with margin, every 15 Hz step below the speed margin
    # (the 1 s wind-up to plan[0] is slow; the measured checks cover it). Envs that fail do not throw: they hold the toy
    # at the release pose.
    plan_ok, cmd_peak = SAFETY.check_plan(plan, FPS)
    hold = ~plan_ok
    if hold.any():
        plan = [torch.where(hold[:, None], q_r, q) for q in plan]
    # 4. wind up (1 s, smooth; --plan: slow, at most --move_speed rad/s on any joint), pause
    PHASE = "wind up"
    SAFETY.toy_check = True
    q0 = scene.targets[:, LARM].clone()
    n_move = 15
    if PLAN is not None:
        n_move = max(15, math.ceil(0.5 * math.pi * float((plan[0] - q0).abs().max()) / a.move_speed * FPS))
    for k in range(1, n_move + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n_move)
        tick(q0 + (plan[0] - q0) * s)
    if a.grip_loosen is not None:
        # --grip_loosen: ease the grip during the pause before the swing (the command ramps over it, the gripper follows at
        # its 1.35 rad/s), so the final opening to where the squeezed toy lets go (~0.65 for the panda at 1.1 / 4 N m) is
        # short. At 1.1 the panda left ~250 ms after the open command, after the hand's top speed (trace, 2026-11-20).
        g_l = torch.minimum(grip_close, torch.full_like(grip_close, a.grip_loosen))
        for k in range(1, 5):
            scene.set_gripper_targets("l", grip_close + (g_l - grip_close) * (k / 4))
            tick()
        grip_close = g_l
    else:
        for _ in range(4):
            tick()
    # 5. swing + release, then hold the follow-through pose while the toy flies and settles
    PHASE = "throw"
    if REC is not None:
        REC.slow = True
    # per env: the gripper command ramps open over tick open_k (like the arm, interpolated over the tick) and is fully
    # open at its end; open_k = acc_ticks + offset, offset 0 = at the commanded peak, > 0 = while the arm slows down
    off = torch.full((N,), a.open_ticks, device=dev) if open_off is None else open_off.to(dev).long()
    open_k = acc_k + off
    # the toy's centre comes down to the basket rim (aimed throws) or to the table (--plan: where it lands)
    rest_z = cfg.cube.size[2] / 2 if BLOCK else COM_LOCAL[2]      # the thrown object's centre when it sits on the table
    fl = Flight(z_cross=T + (rest_z + 0.01 if PLAN is not None else BASKET_H + rest_z),
                t_open=(open_k - 1) * SUB, z_rim=T + BASKET_H)
    TRACKERS = [safe_step, fl] + ([SlipTrace(open_k)] if a.trace else [])
    g_open = torch.where(hold, grip_close, torch.full_like(grip_close, cfg.grasp.gripper_open))
    last = len(plan) - 1
    for k in range(1, max(len(plan), int(open_k.max()) + 1)):
        SAFETY.toy_held = hold | (k < open_k)
        a0, a1 = plan[min(k - 1, last)], plan[min(k, last)]
        for j in range(SUB):
            ramp = (k - open_k + (j + 1) / SUB).clamp(0.0, 1.0)
            scene.set_gripper_targets("l", grip_close + (g_open - grip_close) * ramp)
            scene.targets[:, LARM] = a0 + (a1 - a0) * ((j + 1) / SUB)
            phys()
    SAFETY.toy_held = hold.clone()
    PHASE = "flight"
    for k in range(int(2.2 * FPS)):
        if REC is not None and k == int(0.9 * FPS):
            REC.slow = False
        tick()
    TRACKERS = []
    c = com_w() - org
    d = c[:, :2] - basket_xy
    in_basket = in_container(c, d, T)
    path = REC.close() if REC is not None else None
    REC = None
    res = dict(speed=speed, qdot_max=qdot.abs().max(-1).values, qd_peak=fl.qd_peak, wrist_v_peak=fl.tcp_v_peak,
               open_off=off, release_t=fl.release_t - (open_k - 1) * SUB * DT, release_v=fl.release_v.norm(dim=-1),
               release_angle=torch.rad2deg(torch.atan2(fl.release_v[:, 2], fl.release_v[:, :2].norm(dim=-1))),
               cross_x=fl.cross[:, 0], cross_y=fl.cross[:, 1], rim_x=fl.rim[:, 0], rim_y=fl.rim[:, 1], final_x=c[:, 0], final_y=c[:, 1], final_z=c[:, 2] - T,
               toy_rarm_clear=fl.rarm_clear, release_px=fl.release_p[:, 0], release_py=fl.release_p[:, 1],
               release_pz=fl.release_p[:, 2] - T, ballistic_dist=ballistic(fl.release_p, fl.release_v, T),
               in_basket=in_basket, aim_err=aim_err, aim_ang=aim_ang, held_z=held_z, plan_ok=plan_ok,
               cmd_peak=cmd_peak, qdot=qdot)
    out = {k: v.detach().cpu().tolist() for k, v in res.items()}
    out["safety"] = SAFETY.report()
    out["safe"] = [s["ok"] for s in out["safety"]]
    out["safety_notes"] = list(SAFETY.notes)
    return out, path


def ballistic(p, v, T):
    """Distance along the throw direction (from the release point, m) at which a point launched from p (N, 3, env) with
    velocity v (N, 3) comes down to the table top T: no drag, nothing in the way."""
    g = 9.81
    z0 = p[:, 2] - T
    vz = v[:, 2]
    t = (vz + torch.sqrt((vz * vz + 2 * g * z0).clamp(min=0))) / g
    land = p[:, :2] + v[:, :2] * t[:, None]
    az = math.radians(a.azimuth)
    d = torch.tensor([math.cos(az), math.sin(az)], device=dev)
    rel = torch.tensor([a.release[0], 0.0], device=dev)
    return ((land - rel - torch.stack([torch.zeros_like(p[:, 1]), torch.full_like(p[:, 1], a.toy_xy[1])], -1)) * d).sum(-1)


def show(tag, r):
    for i in range(N):
        print(f"[THROW] {tag} env {i:2d}: cmd {r['speed'][i]:.2f} m/s (qdot max {r['qdot_max'][i]:.2f}, measured joint "
              f"{r['qd_peak'][i]:.2f} rad/s, wrist {r['wrist_v_peak'][i]:.2f} m/s), toy left the hand "
              f"{1000 * r['release_t'][i]:.0f} ms after the open command (open +{int(r['open_off'][i])} ticks) at "
              f"{r['release_v'][i]:.2f} m/s "
              f"{r['release_angle'][i]:.0f} deg, down through rim height at x {r['cross_x'][i]:.3f} y {r['cross_y'][i]:.3f}, "
              f"rest x {r['final_x'][i]:.3f} y {r['final_y'][i]:.3f} z {r['final_z'][i]:.3f}"
              f"{', IN BASKET' if r['in_basket'][i] else ''}, toy >= {100 * r['toy_rarm_clear'][i]:.1f} cm from the right arm, "
              f"ballistic range {r['ballistic_dist'][i]:.3f} m along the throw"
              f"{'' if r['plan_ok'][i] else ', NOT THROWN (unsafe plan)'} (aim err "
              f"{1000 * r['aim_err'][i]:.0f} mm {r['aim_ang'][i]:.0f} deg, held {100 * r['held_z'][i]:.0f} cm up; qdot "
              f"{' '.join(f'{x:+.1f}' for x in r['qdot'][i])})", flush=True)
        s = r["safety"][i]
        print(f"[SAFETY] {tag} env {i:2d}: {'SAFE' if s['ok'] else 'UNSAFE: ' + '; '.join(s['why'])} | whole-episode "
              f"commands: speed <= {s['cmd_speed_all']:.2f} rad/s, acceleration <= {s['cmd_acc_all']:.1f} rad/s^2, "
              f">= {s['cmd_limit_all']:.2f} rad from the limits | joint speed max "
              f"{s['qd_max']:.2f} rad/s (cmd {r['cmd_peak'][i]:.2f}), closest to a joint limit {s['pos_margin']:.2f} rad, "
              f"torque peak j{s['tau_peak_joint']} {s['tau_peak']:.1f} N m = {s['tau_peak_pct']:.0f} % "
              f"(per joint % {s['tau_pct_per_joint']}), arm >= {100 * s['table_clear']:.1f} cm above the table, "
              f"torso y {s['torso_y']:.2f}, arms >= {100 * s['arms_apart']:.1f} cm apart (start pose "
              f"{100 * s['arms_start']:.1f}), arm >= {100 * s['midline']:.1f} cm from the centre line, held toy >= "
              f"{100 * s['toy_clear']:.1f} cm", flush=True)
    if r["safety_notes"]:
        print(f"[SAFETY] notes: {r['safety_notes']}", flush=True)


if a.eval_placement:   # --eval_placement: the start view of every eval layout (eval/make_placement.py draws on these)
    os.makedirs(a.out_dir, exist_ok=True)
    pts = json.load(open(a.eval_points))["points"]
    meta = []
    for b in range(math.ceil(len(pts) / N)):
        chunk = pts[b * N:(b + 1) * N]
        nv = len(chunk)
        chunk = chunk + [chunk[-1]] * (N - nv)
        T = start(torch.tensor([q_["toy_xy"] for q_ in chunk], device=dev),
                  torch.tensor([q_["basket_xy"] for q_ in chunk], device=dev))     # both arms at home, as the eval starts
        RENDER_TICK = True                         # a render per tick: the renderer's temporal filter forgets the
        for _ in range(30):                        # previous layout (one render alone leaves ghosts of it)
            tick()
        for _ in range(8):
            sim.render()
        isc.update(DT)
        heads = scene.head_image().cpu().numpy()
        c = com_w() - org
        for i in range(nv):
            Image.fromarray(heads[i]).save(f"{a.out_dir}/head_{chunk[i]['id']:02d}.png")
            meta.append(dict(id=chunk[i]["id"], toy_xy=chunk[i]["toy_xy"], basket_xy=chunk[i]["basket_xy"],
                             table_top_z=float(T), toy_com=[round(float(v), 4) for v in c[i].tolist()],
                             head_cam=head_cam_info(i)))
            print(f"[THROW] placement {chunk[i]['id']:2d}: panda {chunk[i]['toy_xy']} basket {chunk[i]['basket_xy']}", flush=True)
    json.dump(dict(points=a.eval_points, basket=BASKET, real_look=bool(cfg.scene.real_look), layouts=meta),
              open(f"{a.out_dir}/placement_meta.json", "w"), indent=1)
    print("[THROW] done", flush=True)
    os._exit(0)

if a.eval_policy:   # --eval_policy: a trained policy run the way the real robot runs it (eval/README.md)
    import time as _time
    import cv2
    from real2sim.common.policy.deploy_queue import RobotChunkQueue, SyncChunkQueue, deploy_state, widened_dims
    if a.handover_log:
        from real2sim.tasks.toy_throw.handover_check.handover_queue import META, HandoverQueue
        assert a.eval_loop == "robot", "--handover_log is for --eval_loop robot"
    from real2sim.common.policy.sampler import DDIMSampler
    os.makedirs(a.out_dir, exist_ok=True)
    HEAD_KEY = "observation.images.rgb.cam_left_head"
    if a.eval_server:      # a LeRobot policy served from the host (common/policy/policy_server.py): OFP, SmolVLA
        from real2sim.common.policy.remote_policy import RemotePolicy
        remote = RemotePolicy(a.eval_server)
        pins, feats = remote.pins, {k: remote.image_hw for k in remote.image_keys}
        KEEP, HOR, ADIM, SAMPLER = remote.n_action_steps, remote.horizon, remote.action_dim, remote.type
    else:
        sampler = DDIMSampler(a.eval_policy, num_steps=10, device=dev, ddpm=False)     # the robot's sampler: DDIM, 10 steps
        pins = widened_dims(sampler)
        feats = {k: tuple(f.shape[1:]) for k, f in sampler.cfg.image_features.items()}
        KEEP, HOR, ADIM, SAMPLER = a.eval_keep or 32, sampler.horizon, sampler.action_dim, "ddim-10"
        sampler.n_action_steps = KEEP
    pts = json.load(open(a.eval_points))["points"]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    print(f"[EVAL] {a.eval_policy}: {len(pts)} layouts ({a.eval_points}), {N} envs, {SAMPLER}, chunk {KEEP}"
          f"/{HOR}, loop {a.eval_loop}, latency {a.latency_s} s, refill margin {a.refill_margin_s} s, idle state dims at home "
          f"{list(pins)}, cameras {list(feats)}, real look {'on' if cfg.scene.real_look else 'off'}, "
          f"DR {'visual' if a.dr_visual else 'none'}", flush=True)

    def pol_images(ids):
        """{camera key: (k, H, W, 3) uint8} in the checkpoint's image shape: the full view stretched with cv2.resize's
        default (linear) interpolation, as the robot does."""
        imgs = {k: v[ids] for k, v in scene.wrist_images().items() if k in feats}
        if HEAD_KEY in feats:
            imgs[HEAD_KEY] = scene.head_image()[ids]
        for k, img in imgs.items():
            h, w = feats[k]
            if tuple(img.shape[1:3]) != (h, w):
                arr = img.cpu().numpy()
                imgs[k] = torch.from_numpy(np.stack([cv2.resize(f_, (w, h), interpolation=cv2.INTER_LINEAR)
                                                     for f_ in arr])).to(img.device)
        return imgs

    def pol_state(ids):
        """(k, 22) raw state; with --state_cmd the left arm's 7 joints are the targets commanded now."""
        st = scene.state22()[ids]
        if a.state_cmd:
            st = st.clone()
            st[:, 0:7] = scene.targets[ids][:, LARM]
        return st

    def predict(ids):
        """(k, 32, 16) raw joint targets: the first 32 of the 64-step DDIM-10 prediction (the robot's chunk); with
        --handover_log everything the server returns (all 64 steps if it runs with --full_horizon)."""
        imgs = pol_images(ids)
        if a.eval_server:                          # the server pins the idle state dims and normalizes
            out = remote.predict(pol_state(ids), imgs)
            return out if a.handover_log else out[:, :KEEP]
        state = deploy_state(pol_state(ids), sampler, pins)
        cond = sampler.encode(sampler.make_batch(state, [sampler.normalize_image(k, imgs[k]) for k in feats]))
        x_t = torch.randn(len(ids), *sampler.noise_shape, device=dev, generator=gen)
        return sampler.unnormalize(sampler.sample(cond, x_t))[:, :KEEP]

    T0_ = TABLE0 + RAISE
    if a.cam_eye:                                   # the side camera (for viewing only)
        isc["cam_side"].set_world_poses_from_view(
            org + torch.tensor([(a.cam_eye[0], a.cam_eye[1], T0_ + a.cam_eye[2])], device=dev),
            org + torch.tensor([(a.cam_target[0], a.cam_target[1], T0_ + a.cam_target[2])], device=dev))
    MODEL = MODELS["delay"]                         # the arm / gripper path of the collection
    RENDER_TICK = True
    rows, t_start = [], _time.time()
    TICKLOG, HANDOVER = {}, {}
    for b in range(math.ceil(len(pts) / N)):
        chunk = pts[b * N:(b + 1) * N]
        nv = len(chunk)
        chunk = chunk + [chunk[-1]] * (N - nv)     # pad the last batch (extra envs are not scored)
        txy = torch.tensor([q_["toy_xy"] for q_ in chunk], device=dev)
        bxy = torch.tensor([q_["basket_xy"] for q_ in chunk], device=dev)
        if "block_yaw_deg" in chunk[0]:            # yellow-block layouts (eval/make_points_yb.py): the yaws too
            BLOCK_YAW = torch.tensor([q_["block_yaw_deg"] for q_ in chunk], dtype=torch.float32)
            BOWL_YAW_T = torch.tensor([q_["bowl_yaw_deg"] for q_ in chunk], dtype=torch.float32)
        T = start(txy, bxy)                        # both arms at home (the demos' start), toy + basket placed
        tick()                                     # one held tick: the cameras' first images
        RHOLD = scene.targets[:, RARM].clone()     # left-arm-only policy: the right arm stays here (--right_park)
        Q = (SyncChunkQueue(N, dev, predict, KEEP, hold_ticks=round(a.sync_hold_s * 15), drop_last=a.sync_drop_last)
             if a.eval_loop == "sync" else
             HandoverQueue(N, dev, ADIM, predict, a.max_steps, latency_s=a.latency_s, refill_margin_s=a.refill_margin_s,
                           horizon=HOR, keep=KEEP, window=a.ho_window, match=a.ho_match, match_dims=range(7),
                           blend=not a.ho_no_blend, per_env=a.ho_per_env, log=True, commit=a.ho_commit, from_start=a.ho_from_start)
             if a.handover_log else
             RobotChunkQueue(N, dev, ADIM, predict, a.max_steps, latency_s=a.latency_s,
                             refill_margin_s=a.refill_margin_s, horizon=HOR, keep=KEEP))
        lift = torch.zeros(N, device=dev)
        frames = [[] for _ in range(nv)]
        tl = dict(cmd=[], q=[], qd=[], chunk=[], pos=[], com=[]) if a.tick_log else None
        for t in range(a.max_steps):
            tg, nx = Q.actions(t)
            if tl is not None:                     # chunk number / index in the chunk of this tick's target
                tl["chunk"].append(Q.chunks.clone())
                tl["pos"].append(Q.qpos.clone() if hasattr(Q, "qpos") else torch.full((N,), int(Q.pos), device=dev))
            for j in range(SUB):                   # the 15 Hz targets interpolated to the physics rate
                v = tg + (nx - tg) * ((j + 1) / SUB)
                scene.targets[:, LARM] = v[:, 0:7]
                scene.set_gripper_targets("l", v[:, 7])          # no clamp, as on the robot
                if ADIM >= 16:
                    scene.targets[:, RARM] = v[:, 8:15]
                    scene.set_gripper_targets("r", v[:, 15])
                else:                                            # 8-dim action: left arm + gripper only
                    scene.targets[:, RARM] = RHOLD
                phys()
                if tl is not None:
                    tl["cmd"].append(v[:, :8].clone()); tl["q"].append(robot.data.joint_pos[:, LARM].clone())
                    tl["qd"].append(robot.data.joint_vel[:, LARM].clone())
            if tl is not None:
                tl["com"].append(com_w() - org)
            Q.advance()
            lift = torch.maximum(lift, (com_w() - org)[:, 2] - T)
            side = isc["cam_side"].data.output["rgb"][:nv, ..., :3].cpu().numpy()
            head = scene.head_image()[:nv].cpu().numpy()
            for i in range(nv):
                frames[i].append((cv2.resize(side[i], (320, 240), interpolation=cv2.INTER_AREA),
                                  cv2.resize(head[i], (336, 188), interpolation=cv2.INTER_AREA)))
        c = com_w() - org
        d = c[:, :2] - bxy
        in_b = in_container(c, d, T)
        if tl is not None:
            st_ = {k: torch.stack(v_, 1).cpu().numpy() for k, v_ in tl.items()}
            for i in range(nv):
                TICKLOG.update({f"{k}_{chunk[i]['id']:02d}": st_[k][i] for k in st_})
        if a.handover_log:
            for i in range(nv):
                HANDOVER.update({f"{k}_{chunk[i]['id']:02d}": v_ for k, v_ in Q.records(i).items()})
        rep = SAFETY.report()
        for i in range(nv):
            s_ = rep[i]
            row = dict(id=chunk[i]["id"], toy_xy=chunk[i]["toy_xy"], basket_xy=chunk[i]["basket_xy"],
                       in_basket=bool(in_b[i]), picked_up=bool(lift[i] > 0.06), max_lift_m=round(float(lift[i]), 3),
                       toy_final=[round(float(x_), 4) for x_ in (c[i, 0], c[i, 1], c[i, 2] - T)],
                       miss_cm=[round(100 * float(d[i, 0]), 1), round(100 * float(d[i, 1]), 1)],
                       safe=bool(s_["ok"]), why=s_["why"], tau_peak_pct=round(float(s_["tau_peak_pct"]), 1),
                       joint_margin=round(float(s_["pos_margin"]), 3), cmd_speed=round(float(s_["cmd_speed_all"]), 2),
                       arms_apart=round(float(s_["arms_apart"]), 3), chunks=int(Q.chunks[i]))
            rows.append(row)
            res = "IN" if row["in_basket"] else ("picked, missed" if row["picked_up"] else "not picked")
            print(f"[EVAL] ep {row['id']:2d}: {res}{'' if row['safe'] else ' UNSAFE ' + str(row['why'])}, panda "
                  f"{row['toy_xy']} basket {row['basket_xy']}, lift {100 * row['max_lift_m']:.0f} cm, final "
                  f"{row['toy_final']}, chunks {row['chunks']}", flush=True)
            col = (38, 112, 74) if row["in_basket"] else (180, 50, 40)
            w_ = imageio_ffmpeg.write_frames(f"{a.out_dir}/ep{row['id']:02d}.mp4", (656, 268), fps=15, codec="libx264",
                                             pix_fmt_in="rgb24", quality=8, macro_block_size=8)
            w_.send(None)
            for sf, hf in frames[i]:
                im = Image.new("RGB", (656, 268), (0, 0, 0))
                im.paste(Image.fromarray(sf), (0, 28))
                im.paste(Image.fromarray(hf), (320, 28 + 26))
                dr_ = ImageDraw.Draw(im)
                dr_.rectangle([0, 0, 656, 27], fill=col)
                dr_.text((6, 4), f"ep {row['id']}  {res}  panda ({row['toy_xy'][0]:.2f}, {row['toy_xy'][1]:.2f})  basket "
                                 f"({row['basket_xy'][0]:.2f}, {row['basket_xy'][1]:+.2f})", fill=(255, 255, 255), font=FONT)
                dr_.text((326, 32), "head camera", fill=(255, 255, 255), font=FONT)
                w_.send(np.ascontiguousarray(np.asarray(im)))
            w_.close()
        n_in = sum(r_["in_basket"] for r_ in rows)
        print(f"[EVAL] batch {b + 1}: in the basket {n_in} of {len(rows)} so far, {_time.time() - t_start:.0f} s", flush=True)
    summ = dict(policy=a.eval_policy, points=a.eval_points, episodes=len(rows), in_basket=sum(r_["in_basket"] for r_ in rows),
                picked_up=sum(r_["picked_up"] for r_ in rows), safe=sum(r_["safe"] for r_ in rows), sampler=SAMPLER,
                chunk=[KEEP, HOR], loop=a.eval_loop, latency_s=a.sync_hold_s if a.eval_loop == "sync" else a.latency_s,
                sync_drop_last=bool(a.sync_drop_last), refill_margin_s=a.refill_margin_s, real_look=bool(cfg.scene.real_look),
                dr_visual=bool(a.dr_visual), arm_model="delay", max_steps=a.max_steps, pinned_state_dims=list(pins), rows=rows)
    json.dump(summ, open(f"{a.out_dir}/summary.json", "w"), indent=1)
    if a.tick_log:
        np.savez_compressed(a.tick_log, sub=SUB, fps=15, physics_dt=DT, keep=KEEP, loop=a.eval_loop,
                            latency_s=a.sync_hold_s if a.eval_loop == "sync" else a.latency_s, **TICKLOG)
        print(f"[EVAL] tick log -> {a.tick_log}", flush=True)
    if a.handover_log:
        np.savez_compressed(a.handover_log, meta_names=np.array(META), keep=KEEP, horizon=HOR, latency_s=a.latency_s,
                            refill_margin_s=a.refill_margin_s, match=a.ho_match, window=a.ho_window,
                            blend=not a.ho_no_blend, per_env=bool(a.ho_per_env), state_cmd=bool(a.state_cmd), commit=bool(a.ho_commit), from_start=bool(a.ho_from_start),
                            **HANDOVER)
        print(f"[EVAL] hand-over log -> {a.handover_log}", flush=True)
    print(f"[EVAL] summary: in the basket {summ['in_basket']}/{len(rows)}, picked up {summ['picked_up']}, safe {summ['safe']}"
          f" -> {a.out_dir}/summary.json", flush=True)
    print("[THROW] done", flush=True)
    os._exit(0)

if a.collect:   # --collect: per env a panda spot, a grid basket (+ jitter) and its swing; every env recorded (varied/README.md)
    import time as _time
    from real2sim.common.recorder import EpisodeRecorder
    assert a.record or a.grid_check, "--collect needs --record DIR"
    if a.record:
        os.makedirs(a.record, exist_ok=True)
    CHECK = []                                      # --grid_check: one row per episode
    gen_ = torch.Generator().manual_seed(a.seed)
    SHOULDER = (0.006, 0.228)                       # the left shoulder (memory left-arm-pick-region)
    T0_ = TABLE0 + RAISE
    if a.cam_eye and not a.no_side_cam:             # the recorded side camera (for viewing only), once
        isc["cam_side"].set_world_poses_from_view(
            org + torch.tensor([(a.cam_eye[0], a.cam_eye[1], T0_ + a.cam_eye[2])], device=dev),
            org + torch.tensor([(a.cam_target[0], a.cam_target[1], T0_ + a.cam_target[2])], device=dev))
    n_ok = n_safe = 0
    t_start = _time.time()
    for b in range(a.batches):
        if a.grid_check:
            jj = torch.arange(b * N, (b + 1) * N)
            gi = jj % len(GRID)
            offs = torch.tensor([a.check_opens[int(j) // len(GRID) % len(a.check_opens)] for j in jj], device=dev)
            bxy = torch.tensor([GRID[int(i)][1]["basket"] for i in gi], dtype=torch.float32)
        else:
            gi = torch.randint(len(GRID), (N,), generator=gen_)
            offs = torch.full((N,), a.collect_open, device=dev)
            centre = (torch.tensor([AIM[os.path.relpath(GRID[int(i)][0], str(REPO))] for i in gi], dtype=torch.float32)
                      if AIM is not None else torch.tensor([GRID[int(i)][1]["basket"] for i in gi], dtype=torch.float32))
            bxy = centre + (torch.rand(N, 2, generator=gen_) * 2 - 1) * a.basket_jitter
        BLOCK_YAW = (torch.rand(N, generator=gen_) * 2 - 1) * a.block_yaw if (BLOCK and not a.grid_check) else None
        BOWL_YAW_T = ((a.bowl_yaw[0] + torch.rand(N, generator=gen_) * (a.bowl_yaw[1] - a.bowl_yaw[0]))
                      if (BOWL and not a.grid_check) else None)
        txy = torch.zeros(N, 2)
        for i in range(N):
            for _ in range(10000):
                x = a.toy_area[0] + (a.toy_area[1] - a.toy_area[0]) * float(torch.rand(1, generator=gen_))
                y = a.toy_area[2] + (a.toy_area[3] - a.toy_area[2]) * float(torch.rand(1, generator=gen_))
                if math.hypot(x - SHOULDER[0], y - SHOULDER[1]) <= a.toy_shoulder_max and y >= float(bxy[i, 1]) + 0.14 + a.basket_gap:
                    break
            txy[i] = torch.tensor([x, y])
        PLAN_CMDS = torch.stack([torch.tensor(GRID[int(i)][1]["cmd_15hz"]) for i in gi]).to(dev)
        EPREC = (None if a.grid_check else
                 EpisodeRecorder(N, {c: f"{c}.mp4" for c in ("cam_left_head", "cam_left_wrist")
                                     + (() if (a.left_only_record or a.no_right_cam) else ("cam_right_wrist",))
                                     + (() if a.no_side_cam else ("cam_side",))},
                                 FPS, arrays=("state", "action")))
        labels = [f"basket ({float(bxy[i, 0]):.2f}, {float(bxy[i, 1]):+.2f}), panda ({float(txy[i, 0]):.2f}, {float(txy[i, 1]):.2f})"
                  for i in range(N)]
        r, path = episode(torch.ones(N, device=dev), txy.to(dev), bxy.to(dev), "delay",
                          video_labels=labels if (b == 0 and not a.skip_video) else None, video_name="collect_preview",
                          open_off=offs)
        ok_b = 0
        for i in range(N):
            ok = bool(r["safe"][i]) and bool(r["in_basket"][i])
            ok_b += int(ok)
            n_safe += int(bool(r["safe"][i]))
            pth, pl = GRID[int(gi[i])]
            if a.grid_check:
                CHECK.append(dict(plan=os.path.relpath(pth, str(REPO)), target=pl["basket"], aim=pl["target"], open=int(offs[i]),
                                  toy_xy=[round(float(v), 4) for v in txy[i].tolist()], ok=ok,
                                  safe=bool(r["safe"][i]), in_basket=bool(r["in_basket"][i]),
                                  why=r["safety"][i]["why"], cross=[r["cross_x"][i], r["cross_y"][i]],
                                  rim=[r["rim_x"][i], r["rim_y"][i]],
                                  rest=[r["final_x"][i], r["final_y"][i], r["final_z"][i]],
                                  release_v=r["release_v"][i], release_angle=r["release_angle"][i],
                                  release_t=r["release_t"][i], held_z=r["held_z"][i],
                                  tau_pct=r["safety"][i]["tau_peak_pct"], pos_margin=r["safety"][i]["pos_margin"]))
                continue
            meta = dict(task="toy_throw", group="collect", success=ok, safe=bool(r["safe"][i]),
                        in_basket=bool(r["in_basket"][i]), safety=r["safety"][i],
                        toy_xy=[round(float(v), 4) for v in txy[i].tolist()], toy_yaw_deg=180.0,
                        basket_xy=[round(float(v), 4) for v in bxy[i].tolist()], plan=os.path.relpath(pth, str(REPO)),
                        plan_target=pl["target"], plan_basket=pl["basket"], swing="quad", open_ticks=int(offs[i]),
                        open_ms_after_top_speed=round(1000 * int(offs[i]) / FPS), t_top_speed_s=PLAN["T_a"],
                        table_top_z=round(T0_, 4), toy_cross_xy=[round(r["cross_x"][i], 4), round(r["cross_y"][i], 4)],
                        toy_rim_xy=[round(r["rim_x"][i], 4), round(r["rim_y"][i], 4)],
                        toy_rest_xyz=[round(r["final_x"][i], 4), round(r["final_y"][i], 4), round(r["final_z"][i], 4)],
                        real_sim=a.real_sim, arm_model="delay", grip_close_cmd=a.grip_close, grip_effort=a.grip_effort,
                        grip_open_cmd=cfg.grasp.gripper_open,
                        object={"toy": "panda", "block": "green block",
                                "yellow": "yellow foam block 123.8 x 47.6 x 38.1 mm, 0.03 kg"}[a.object],
                        container=("blue slanted bowl (base 4 in, rim 5 / 7 in high)" if BOWL else "woven basket"),
                        block_yaw_deg=(round(float(BLOCK_YAW[i]), 2) if BLOCK_YAW is not None else None),
                        container_yaw_deg=(round(float(BOWL_YAW_T[i]), 2) if BOWL_YAW_T is not None else None),
                        record_layout=("left arm only: state 14 = arm_l_joint1-7, gripper_l_joint1, head_joint1-2, "
                                       "lift_joint, linear_x, linear_y, angular_z; action 8 = arm_l_joint1-7, "
                                       "gripper_l_joint1" if a.left_only_record else "both arms: state 22, action 16"),
                        toy_usd="ikea panda (rigid, 108 mm, 0.027 kg)" if a.ikea else "panda_plush.usda (rigid, 0.08 kg)",
                        head_cam=head_cam_info(i),
                        right_park=(PARK_NAMES[i % len(PARK_NAMES)] if PARK_NAMES else None),
                        right_park_q=([round(float(v), 4) for v in (robot.data.default_joint_pos[i, RARM]
                                                                     + PARK_OFFS[i, RARM]).tolist()]
                                      if PARK_OFFS is not None else None),
                        park_move=bool(a.park_move),
                        right_park_via_q=(RIGHT_PARK_VIA.get(PARK_NAMES[i % len(PARK_NAMES)]) if PARK_NAMES else None),
                        dr_visual=bool(a.dr_visual), dr_info=json.loads(json.dumps(scene.dr_info[i], default=str)),
                        seed=a.seed, batch=b)
            EPREC.save(i, os.path.join(a.record, f"episode_{b * N + i:06d}"), meta)
        n_ok += ok_b
        print(f"[COLLECT] batch {b + 1}/{a.batches}: in the basket + safe {ok_b} of {N}; total {n_ok} of {(b + 1) * N} "
              f"(safe {n_safe}), {_time.time() - t_start:.0f} s{'; video ' + str(path) if path else ''}", flush=True)
        EPREC = None
        if a.grid_check:
            os.makedirs(a.out_dir, exist_ok=True)
            with open(os.path.join(a.out_dir, "grid_check.json"), "w") as f_:
                json.dump(CHECK, f_, indent=1, default=float)
    print("[THROW] done", flush=True)
    os._exit(0)

if a.park_preview:      # --park_preview: the parked right arm(s), head camera + side camera per env, then exit
    os.makedirs(a.out_dir, exist_ok=True)
    T = start(torch.tensor([a.toy_xy] * N, device=dev), torch.tensor([[0.62, -0.35]] * N, device=dev))
    eye, tgt = (a.cam_eye[0], a.cam_eye[1], T + a.cam_eye[2]), (a.cam_target[0], a.cam_target[1], T + a.cam_target[2])
    isc["cam_side"].set_world_poses_from_view(org + torch.tensor([eye], device=dev), org + torch.tensor([tgt], device=dev))
    for _ in range(30):
        tick()
    sim.render()
    isc.update(DT)
    heads, sides = scene.head_image().cpu().numpy(), isc["cam_side"].data.output["rgb"][..., :3].cpu().numpy()
    for i in range(N):
        nm = PARK_NAMES[i % len(PARK_NAMES)] if PARK_NAMES else "home"
        Image.fromarray(heads[i]).save(f"{a.out_dir}/park_{i}_{nm}_head.png")
        Image.fromarray(sides[i]).save(f"{a.out_dir}/park_{i}_{nm}_side.png")
        print(f"[THROW] park preview env {i} ({nm}): right arm q {[round(float(v), 3) for v in robot.data.joint_pos[i, RARM]]}",
              flush=True)
    print("[THROW] done", flush=True)
    os._exit(0)

# ---------------------------------------------------------------- 1. sweep
results = dict(args=vars(a))
toy0 = torch.tensor([a.toy_xy] * N, device=dev)
park_b = torch.tensor([PARK_BASKET] * N, device=dev)
speeds = a.v0 * torch.linspace(a.scales[0], a.scales[1], N, device=dev)

# ---------------------------------------------------------------- --plan: the optimized swing (throw_opt.py)
if PLAN is not None:
    m = len(a.plan_open)
    assert N % m == 0, "--n must be a multiple of the number of --plan_open values"
    sc = torch.linspace(a.plan_scales[0], a.plan_scales[1], N // m, device=dev).repeat_interleave(m)
    offs = torch.tensor(a.plan_open * (N // m), device=dev)
    print(f"[THROW] plan {a.plan}: profile {PLAN['T_a']}/{PLAN['T_c']}/{PLAN['T_d']} s, joint speeds "
          f"{[round(x, 2) for x in PLAN['qd']]}, predicted landings {[[round(c, 2) for c in l] for l in PLAN['landings']]}",
          flush=True)
    for mi, model in enumerate(a.models):
        labels = [f"{model} arm: joint speeds x{float(sc[i]):.2f}, gripper opens {67 * int(offs[i])} ms after top speed"
                  for i in range(N)]
        rec = bool(a.record) and mi == 0            # --record: every env of the first model's run, collector format
        if rec:
            from real2sim.common.recorder import EpisodeRecorder
            EPREC = EpisodeRecorder(N, {c: f"{c}.mp4" for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist",
                                                                  "cam_side")}, FPS, arrays=("state", "action"))
        r, path = episode(sc, toy0, park_b, model, video_labels=None if a.skip_video else labels,
                          video_name=f"plan_{model}", open_off=offs)
        if rec:
            os.makedirs(a.record, exist_ok=True)
            for i in range(N):
                thrown = bool(r["held_z"][i] > 0.08) and not math.isnan(r["cross_x"][i])
                meta = dict(task="toy_throw", group=f"open+{int(offs[i])}", success=thrown, safe=bool(r["safe"][i]),
                            safety=r["safety"][i], toy_xy=[round(float(v), 4) for v in toy0[i].tolist()],
                            toy_yaw_deg=180.0, plan=os.path.basename(os.path.dirname(a.plan)) + "/" + os.path.basename(a.plan),
                            swing=PLAN.get("swing", "cruise"), speed_scale=round(float(sc[i]), 3),
                            open_ticks=int(offs[i]), open_ms_after_top_speed=round(1000 * int(offs[i]) / FPS),
                            t_top_speed_s=PLAN["T_a"], table_top_z=round(TABLE0 + RAISE, 4),
                            toy_cross_xy=[round(r["cross_x"][i], 4), round(r["cross_y"][i], 4)],
                            toy_rest_xyz=[round(r["final_x"][i], 4), round(r["final_y"][i], 4), round(r["final_z"][i], 4)],
                            real_sim=a.real_sim, arm_model=model, grip_close_cmd=a.grip_close,
                            grip_effort=a.grip_effort, grip_open_cmd=cfg.grasp.gripper_open,
                            toy_usd="ikea panda (rigid, 108 mm, 0.027 kg)" if a.ikea else "panda_plush.usda (rigid, 0.08 kg)",
                            head_cam=head_cam_info(i),
                            object="block" if BLOCK else "panda",
                            basket_xy=list(a.plan_basket) if a.plan_basket else None,
                            in_basket=bool(a.plan_basket) and bool(r["in_basket"][i]),
                            right_park=(PARK_NAMES[i % len(PARK_NAMES)] if PARK_NAMES else None),
                            right_park_q=([round(float(v), 4) for v in (robot.data.default_joint_pos[i, RARM]
                                                                         + PARK_OFFS[i, RARM]).tolist()]
                                          if PARK_OFFS is not None else None),
                            park_move=bool(a.park_move),
                            right_park_via_q=(RIGHT_PARK_VIA.get(PARK_NAMES[i % len(PARK_NAMES)]) if PARK_NAMES else None))
                EPREC.save(i, os.path.join(a.record, f"episode_{i:04d}"), meta)
                print(f"[THROW] recorded episode_{i:04d}: {EPREC.length(i)} ticks, {meta['group']}, thrown {thrown}, "
                      f"safe {meta['safe']}", flush=True)
            EPREC = None
        show(f"plan {model}", r)
        results[f"plan_{model}"] = r
        for i in range(N):
            print(f"[THROW] plan {model} env {i:2d}: x{float(sc[i]):.2f}, open +{int(offs[i])}: "
                  f"{'SAFE' if r['safe'][i] else 'UNSAFE'}, toy left at {r['release_v'][i]:.2f} m/s "
                  f"{r['release_angle'][i]:+.0f} deg from ({r['release_px'][i]:.2f}, {r['release_py'][i]:.2f}, "
                  f"{r['release_pz'][i]:.2f} up), lands ({r['cross_x'][i]:.2f}, {r['cross_y'][i]:.2f}), rests "
                  f"({r['final_x'][i]:.2f}, {r['final_y'][i]:.2f}, z {r['final_z'][i]:.2f})"
                  f"{', IN BASKET' if (a.plan_basket and r['in_basket'][i]) else ''}", flush=True)
        if path:
            print(f"[THROW] plan {model} video {path}", flush=True)
    json.dump(results, open(f"{a.out_dir}/results.json", "w"), indent=1, default=str)
    print(f"[THROW] wrote {a.out_dir}/results.json", flush=True)
    print("[THROW] done", flush=True)
    os._exit(0)

# ---------------------------------------------------------------- probe: the head camera's real pose at the start pose
if a.cam_probe:
    T = start(toy0, park_b)
    for _ in range(4):
        tick()
    info = head_cam_info(0)
    json.dump(info, open(a.cam_probe, "w"), indent=1)
    print(f"[PROBE] head camera: {info}", flush=True)
    print(f"[PROBE] wrote {a.cam_probe}", flush=True)
    print("[PROBE] done", flush=True)
    os._exit(0)

# ---------------------------------------------------------------- probe: which release poses are reachable and safe
if a.probe_aim:
    assert N == 16, "--probe_aim needs --n 16"
    pitches = torch.tensor(a.probe_pitches, device=dev).repeat_interleave(4)    # -90 = fingers down (no turn)
    if a.probe_azimuths:     # grid: finger direction x throw direction, joint 3 free, release x = --release
        yaws = torch.tensor(a.probe_azimuths, device=dev).repeat(4)
        rx = torch.full((N,), a.release[0], device=dev)
        free = torch.ones(N, dtype=torch.bool, device=dev)
    else:
        yaws = torch.full((N,), a.azimuth, device=dev)
        rx = torch.tensor([0.42, 0.50], device=dev).repeat_interleave(2).repeat(4)
        free = torch.tensor([False, True], device=dev).repeat(8)
    T = start(toy0, park_b)
    pick(T)
    SAFETY.toy_check = True
    rel = torch.stack([rx, toy0[:, 1], torch.full((N,), T + a.release[1], device=dev)], -1) + org
    err, ang = aim(pitches, rel, free, yaw_deg=yaws)
    for _ in range(15):                                  # hold 1 s at the release pose
        tick()
    rep = SAFETY.report()
    q = ik.q()
    lo_m, hi_m = q - SAFETY.lo, SAFETY.hi - q
    probe = []
    for i in range(N):
        marg = torch.minimum(lo_m[i], hi_m[i])
        j = int(marg.argmin())
        row = dict(fingers_deg=float(pitches[i]), azimuth_deg=float(yaws[i]), release_x=float(rx[i]), joint3="free" if bool(free[i]) else "locked",
                   aim_err_mm=1000 * float(err[i]), aim_err_deg=float(ang[i]), q=[round(float(x), 3) for x in q[i]],
                   closest_limit_joint=j + 1, closest_limit_rad=float(marg[j]), safety=rep[i])
        probe.append(row)
        print(f"[PROBE] env {i:2d}: fingers {row['fingers_deg']:+4.0f} deg, throw {row['azimuth_deg']:+4.0f} deg, release x {row['release_x']:.2f}, joint 3 "
              f"{row['joint3']:6s}: aim err {row['aim_err_mm']:5.0f} mm {row['aim_err_deg']:4.0f} deg, q "
              f"{' '.join(f'{x:+.2f}' for x in row['q'])}, closest limit j{j + 1} {row['closest_limit_rad']:.2f} rad, "
              f"{'SAFE' if rep[i]['ok'] else 'UNSAFE: ' + '; '.join(rep[i]['why'])} (arm >= "
              f"{100 * rep[i]['table_clear']:.1f} cm over the table, torso y {rep[i]['torso_y']:.2f}, torque peak "
              f"{rep[i]['tau_peak_pct']:.0f} %)", flush=True)
    tag = "_".join(f"{x:g}" for x in a.probe_pitches) + ("_az_" + "_".join(f"{x:g}" for x in a.probe_azimuths) if a.probe_azimuths else "")
    json.dump(probe, open(f"{a.out_dir}/probe_aim_{tag}.json", "w"), indent=1, default=str)
    print(f"[PROBE] wrote {a.out_dir}/probe_aim_{tag}.json", flush=True)
    print("[PROBE] done", flush=True)
    os._exit(0)

# ---------------------------------------------------------------- 0. release timing: open offset x speed, pick the best
if a.open_sweep:
    offs = torch.tensor(a.open_sweep, device=dev).repeat_interleave(len(a.timing_speeds))
    tsp = torch.tensor(a.timing_speeds, device=dev).repeat(len(a.open_sweep))
    assert len(offs) == N, f"--open_sweep x --timing_speeds must give {N} envs"
    r, _ = episode(tsp, toy0, park_b, "delay", open_off=offs)
    show("timing", r)
    results["timing"] = r
    best, best_x = a.open_ticks, -1.0
    for o in a.open_sweep:
        grp = [(x, y, t) for x, y, t, oo, s in zip(r["cross_x"], r["cross_y"], r["release_t"], r["open_off"], r["safe"])
               if int(oo) == o and s and x == x]
        xs = [g[0] for g in grp]
        far = max(xs) if xs else float("nan")
        # released BY the opening gripper (the toy leaves >= 40 ms after the open command), not flung out of a still
        # closed grip: that depends on the grip friction, which the sim only guesses
        by_open = bool(grp) and min(g[2] for g in grp) >= 0.04
        print(f"[THROW] timing: open {o:+d} ticks -> safe throws come down at x {', '.join(f'{x:.3f}' for x in xs)} "
              f"y {', '.join(f'{g[1]:.3f}' for g in grp)}, released {', '.join(f'{1000 * g[2]:.0f}' for g in grp)} ms after "
              f"the open command (farthest {far:.3f}){'' if by_open else ' -- not released by the opening'}", flush=True)
        if xs and by_open and far > best_x:
            best, best_x = o, far
    a.open_ticks = best
    print(f"[THROW] timing: using open +{best} ticks", flush=True)
    results["open_ticks"] = best

# ---------------------------------------------------------------- 2. calibration
# Distances are measured from the release point along the throw direction (--azimuth). Each basket's swing speed is
# interpolated from the safe sweep throws, and the basket goes where those throws come down at that speed (their x and
# y interpolated), so a throw that drifts sideways still has the basket under it.
REL_XY = np.array([a.release[0], a.toy_xy[1]])
AZ = math.radians(a.azimuth)
DIR, PERP = np.array([math.cos(AZ), math.sin(AZ)]), np.array([-math.sin(AZ), math.cos(AZ)])
TABLE_XY = ((0.131, 0.92), (-0.741, 0.821)) if a.real_sim else ((0.25, 1.24), (-0.98, 0.98))   # real table / env table


def landings(r):
    """Safe throws that came down: (downrange m, sideways m, speed, x, y)."""
    out = []
    clear = r.get("toy_rarm_clear", [float("inf")] * len(r["speed"]))
    for x, y, v, s, cl in zip(r["cross_x"], r["cross_y"], r["speed"], r["safe"], clear):
        if x == x and s and cl >= TOY_ARM_CLEAR:          # safe, and the toy did not pass close to the right arm
            p = np.array([x, y]) - REL_XY
            out.append((float(p @ DIR), float(p @ PERP), v, x, y))
    return out


if a.fixed is None:
    for model in a.models:
        lab = None
        if a.sweep_video and model == "delay":
            lab = [f"sweep: swing {float(speeds[i]):.2f} m/s (no basket)" for i in SHOW]
        r, _ = episode(speeds, toy0, park_b, model, video_labels=lab, video_name="sweep_delay")
        show(f"sweep {model}", r)
        results[f"sweep_{model}"] = r

    pairs = landings(results["sweep_delay"])
    if a.basket_xy:     # keep these basket centres (the real setup) and only fit the swing speeds
        keep = [(a.basket_xy[0], a.basket_xy[1]), (a.basket_xy[2], a.basket_xy[3])]
        targets = [float((np.array(k) - REL_XY) @ DIR) for k in keep]
    else:
        keep = None
        targets = list(a.basket_dist) if a.basket_dist else [x - a.release[0] for x in a.baskets]
    calib = []
    if len(pairs) >= 2:
        by_d = sorted(pairs)
        ds = [q[0] for q in by_d]
        side = [q[1] for q in pairs]
        print(f"[THROW] safe throws come down {ds[0]:.3f}..{ds[-1]:.3f} m along the throw ({len(pairs)} of {N} sweep speeds "
              f"safe), sideways {100 * min(side):+.1f}..{100 * max(side):+.1f} cm", flush=True)
        by_v = sorted(pairs, key=lambda q: q[2])
        vv = [q[2] for q in by_v]
        sm = landings(results["sweep_smooth"]) if "sweep_smooth" in results else []
        sm_v = sorted(sm, key=lambda q: q[2])
        half_w = BASKET["top"] / 2
        for ti, d in enumerate(targets):
            if not ds[0] <= d <= ds[-1]:
                new = round(min(max(d, ds[0] + 0.01), ds[-1] - 0.01), 3)
                print(f"[THROW] basket {d:.2f} m along the throw is outside the safe range: using {new:.3f}", flush=True)
                d = new
            v = float(np.interp(d, ds, [q[2] for q in by_d]))
            bx, by = float(np.interp(v, vv, [q[3] for q in by_v])), float(np.interp(v, vv, [q[4] for q in by_v]))
            if keep is not None:
                print(f"[THROW] basket kept at {keep[ti]}: the calibrated throw comes down at ({bx:.3f}, {by:.3f}), "
                      f"{100 * math.hypot(bx - keep[ti][0], by - keep[ti][1]):.1f} cm from its centre", flush=True)
                bx, by = keep[ti]
            (x0, x1), (y0, y1) = TABLE_XY
            on_table = x0 + half_w <= bx <= x1 - half_w and y0 + half_w <= by <= y1 - half_w
            d_sm = float(np.interp(v, [q[2] for q in sm_v], [q[0] for q in sm_v])) if len(sm_v) >= 2 else float("nan")
            calib.append(dict(dist=d, speed=v, x=bx, y=by, on_table=on_table, smooth_dist=d_sm))
            print(f"[THROW] calibration: basket {d:.2f} m along the throw -> {v:.2f} m/s, basket at ({bx:.3f}, {by:.3f})"
                  f"{'' if on_table else ' NOT ON THE TABLE'}; with the 'smooth' arm model the same command comes down "
                  f"{d_sm:.3f} m along ({100 * (d_sm - d):+.1f} cm)", flush=True)
    else:
        print(f"[THROW] only {len(pairs)} safe throws in the sweep: no calibration", flush=True)
    results["calibration"] = calib
else:   # --fixed: speeds and basket positions from a calibrated run, no sweep
    calib = []
    for v, bx, by in (a.fixed[0:3], a.fixed[3:6]):
        d = float((np.array([bx, by]) - REL_XY) @ DIR)
        calib.append(dict(dist=d, speed=v, x=bx, y=by, on_table=True, smooth_dist=float("nan")))
        print(f"[THROW] fixed: basket ({bx:.3f}, {by:.3f}), {d:.3f} m along the throw -> {v:.3f} m/s", flush=True)
    pairs = [None, None]
    results["calibration"] = calib

# ---------------------------------------------------------------- 3. video run
if not a.skip_video and len(pairs) < 2:
    print("[THROW] no video run: fewer than 2 safe throws in the sweep", flush=True)
elif not a.skip_video:
    half = N // 2
    g = torch.Generator(device=dev).manual_seed(a.seed + 1)
    jit = (torch.rand(N, 2, device=dev, generator=g) * 2 - 1) * a.jitter
    toy_v = toy0 + jit
    cn, cf = calib[0], calib[1]
    basket_v = torch.tensor([[cn["x"], cn["y"]]] * half + [[cf["x"], cf["y"]]] * (N - half), device=dev)
    sp = torch.tensor([cn["speed"]] * half + [cf["speed"]] * (N - half), device=dev)
    where = (lambda c: f"{c['dist']:.2f} m along the {abs(a.azimuth):.0f} deg diagonal") if a.azimuth else \
            (lambda c: f"x {c['x']:.2f} m")
    labels = [f"near basket ({where(cn)}): swing {cn['speed']:.2f} m/s",
              f"far basket ({where(cf)}): swing {cf['speed']:.2f} m/s"]
    if a.record:
        from real2sim.common.recorder import EpisodeRecorder
        EPREC = EpisodeRecorder(N, {c: f"{c}.mp4" for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist",
                                                              "cam_side")}, FPS, arrays=("state", "action"))
    r, path = episode(sp, toy_v, basket_v, "delay", video_labels=labels)
    show("video", r)
    results["video"] = r
    if a.record:
        os.makedirs(a.record, exist_ok=True)
        for i in range(N):
            c = cn if i < half else cf
            meta = dict(task="toy_throw", group="near" if i < half else "far", success=bool(r["in_basket"][i]),
                        safe=bool(r["safe"][i]), safety=r["safety"][i],
                        toy_xy=[round(float(v), 4) for v in toy_v[i].tolist()], toy_yaw_deg=180.0,
                        basket_xy=[round(c["x"], 4), round(c["y"], 4)], basket_yaw_deg=a.azimuth,
                        basket_dist_m=round(c["dist"], 4), swing_speed_mps=round(c["speed"], 4), azimuth_deg=a.azimuth,
                        throw_angle_deg=a.angle, hand_pitch_deg=a.hand_pitch, release_point=list(a.release),
                        open_ticks=a.open_ticks, table_top_z=round(TABLE0 + RAISE, 4),
                        toy_rest_xyz=[round(r["final_x"][i], 4), round(r["final_y"][i], 4), round(r["final_z"][i], 4)],
                        toy_cross_xy=[round(r["cross_x"][i], 4), round(r["cross_y"][i], 4)],
                        real_sim=a.real_sim, arm_model="delay", grip_close_cmd=a.grip_close,
                        grip_effort=a.grip_effort, release_ms=round(1000 * r["release_t"][i], 1),
                        grip_open_cmd=cfg.grasp.gripper_open, toy_usd="panda_plush.usda (rigid, 0.08 kg, sizes estimated)",
                        basket_usd=BASKET_USD, basket_height=BASKET_H, basket_top=BASKET["top"],
                        head_cam=head_cam_info(i))
            EPREC.save(i, os.path.join(a.record, f"episode_{i:04d}"), meta)
            print(f"[THROW] recorded episode_{i:04d}: {EPREC.length(i)} ticks, {meta['group']}, in basket "
                  f"{meta['success']}, safe {meta['safe']}", flush=True)
        EPREC = None
    near, far = sum(r["in_basket"][:half]), sum(r["in_basket"][half:])
    sn, sf = sum(r["safe"][:half]), sum(r["safe"][half:])
    print(f"[THROW] video run: near basket {near}/{half} in ({sn} safe), far basket {far}/{N - half} in ({sf} safe); "
          f"shown envs {SHOW} safe {[r['safe'][i] for i in SHOW]}; video {path}", flush=True)
json.dump(results, open(f"{a.out_dir}/results.json", "w"), indent=1, default=str)
print(f"[THROW] wrote {a.out_dir}/results.json", flush=True)
print("[THROW] done", flush=True)
os._exit(0)
