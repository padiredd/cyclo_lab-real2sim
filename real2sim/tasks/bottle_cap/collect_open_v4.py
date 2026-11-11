# v4 (user 2026-11-08): bottle leans a random 0-15 deg in ANY direction at the station; the right hand comes down the leaning axis,
# pinches the cap and turns EXACTLY up to three 50 deg strokes (thread release drawn from 140-160 deg); per episode the cap
# either stays in the right hand (hold), pops off the loose thread while the hand is up at its return pose (up), or slips out of
# the pads during the stroke (stroke) -> falls to the table -> the left carries the bottle clear and the right picks the cap up.
# Goal state of every demo: cap in the right hand, bottle in the left. The fall = the articulated cap link is hidden and
# retracted into the bottle while a free rigid-body cap (cap_lyte.usda, parked on the floor behind the robot) takes its place.
"""Collect bottle-OPENING demos with the TOP-DOWN recipe (analysis/probe_top_open.py, user's plan of 2026-11-07), recorded
like every other set (recorder.EpisodeRecorder): observation.state 22, action 16 (both arms + grippers, the joint targets
sent each tick), cam_left_wrist / cam_right_wrist / cam_left_head videos at 15 Hz, plus the bottle and cap poses, the
screw state, both TCPs and targets, both arms' phase tags and the closest left-right arm surface gap per tick.

The user's plan (2026-11-07):
  0 PARK       right hand out of the way
  1 LEFT       UNCHANGED pick: open fully, side grasp 5 cm up the bottle from its left (30 deg down), close, lift 3 cm
  1b CARRY     the left carries the bottle to the opening station on the robot's right (the right hand can only twist a
               downward hand there) and TILTS it: the bottle axis leans --tilt_range deg off vertical toward a random
               direction (a hand-held bottle is never exactly straight: the 15 deg cone)
  2 RIGHT      comes down ALONG THE BOTTLE AXIS (perpendicular to the cap top), half open, centres on the cap, closes to
               0.70 (not touching), sets its pad TIPS --pad_clear mm above the cap rim (measured, corrected), squeezes to 0.79
  3 TWIST      the hand's actual pose rotated rigidly about the bottle axis by --stroke deg at --speed deg/s, rising with
               the thread (1.91 mm/rad)
  4 RE-GRIP    open to 0.5, back up along the axis, return in joint space to the recorded pose above the cap, down, pinch
               again; until the thread releases (--release_range deg, drawn per episode: ~180 on the real cap), then the
               right hand lifts the cap off along the axis
Success: released, cap >= --off_m up, cap still between the right pads, bottle still in the left hand, arms never closer
than --min_arm_clearance. One env, episodes run one after another until --episodes successes.

Usage (host or container, repo root):
  real2sim/run.sh --gpu 4 real2sim/tasks/bottle_cap/collect_open_v4.py --name open_bottle_v4_a --seed 60 --episodes 3 --max_attempts 8 --observer
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import copy
import dataclasses
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher   # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--name", required=True)
p.add_argument("--episodes", type=int, default=5, help="successes to collect")
p.add_argument("--max_attempts", type=int, default=12)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--keep_failed", action="store_true")
p.add_argument("--out_root", default="data_local/sim_demos")
p.add_argument("--area", type=float, nargs=4, default=[0.36, 0.40, 0.10, 0.14], help="bottle x0 x1 y0 y1 (env frame, m): the left pick spots")
p.add_argument("--yaw", type=float, nargs=2, default=[-180.0, 180.0], help="bottle yaw range (deg): where the label faces")
p.add_argument("--torque", type=float, nargs=2, default=[0.40, 0.40], help="cap turning torque range (N m)")
p.add_argument("--release_range", type=float, nargs=2, default=[140.0, 149.0], help="the thread lets go after this turn (deg), drawn per episode")
p.add_argument("--tilt_range", type=float, nargs=2, default=[0.0, 15.0], help="bottle axis off vertical at the station (deg), drawn per episode")
p.add_argument("--tilt_az_range", type=float, nargs=2, default=[120.0, 390.0], help="direction the TOP leans toward (deg, 0 = +x away from the robot, 90 = +y robot's left), drawn per episode; "
               "default = the half-cone toward the right arm, the directions that opened the cap on 2026-11-07 (toward the left arm the left runs out of reach)")
p.add_argument("--l_tilt", type=float, default=30.0, help="left approach below horizontal (deg)")
p.add_argument("--l_az", type=float, default=-90.0, help="left approach azimuth (deg): the direction the hand MOVES in; -90 = -y (from the "
                                                        "bottle's left, the original pick), 0 = +x (from the robot's side, for a bottle in front of the hand)")
p.add_argument("--front_area", type=float, nargs=4, default=None, help="second bottle area x0 x1 y0 y1: 'in front of the left gripper' (user photo "
                                                                        "2026-11-07, ~0.55 0.18); used for the first --front_n successes, then --area")
p.add_argument("--front_n", type=int, default=3, help="successes to collect in --front_area before switching to --area")
p.add_argument("--front_l_az", type=float, default=-30.0, help="left approach azimuth for --front_area (reach map analysis/probe_front_pick_reach.py; 0 put the left wrist under the right fingers)")
p.add_argument("--front_l_tilt", type=float, default=30.0, help="left approach tilt for --front_area (user 2026-11-07: tilt 30; 45 leaves the left wrist under the right fingers)")
p.add_argument("--front_spin_to", type=float, default=-90.0, help="after the carry, spin the front-pick grasp about the bottle's vertical axis "
                                                                   "until the hand approaches along this azimuth (-90 = the original pick's side); "
                                                                   "nan = no spin")
p.add_argument("--grip_h", type=float, default=0.05)
p.add_argument("--lift", type=float, default=0.03)
p.add_argument("--station", type=float, nargs=3, default=[0.40, -0.08, 0.10], help="bottle BOTTOM x y (env) and height above the table (m) for the opening")
p.add_argument("--park", type=float, nargs=2, default=[0.10, 0.12])
p.add_argument("--slack_mm", type=float, default=12.0, help="left IK miss allowed after the tilt; above it the station is shifted by --shift and the tilt redone (up to 3x)")
p.add_argument("--shift", type=float, nargs=3, default=[0.0, 0.02, 0.0], help="station shift per retry (m): toward the left arm's side")
p.add_argument("--psi0", type=float, default=150.0, help="right closing-axis azimuth at the stroke start (deg; 0 = +x, 90 = +y)")
p.add_argument("--stroke", type=float, default=50.0)
p.add_argument("--speed", type=float, default=10.0, help="twist speed (deg/s)")
p.add_argument("--max_strokes", type=int, default=3, help="user: three 50 deg strokes, nothing more")
p.add_argument("--pad_clear", type=float, default=2.5, help="pad tips above the cap rim (mm), set at half-closure")
p.add_argument("--pad_min", type=float, default=0.5, help="pad tips below this (mm) after the squeeze = on the tamper band: re-open, raise, squeeze again")
p.add_argument("--pre", type=float, default=0.08)
p.add_argument("--over", type=float, default=0.10, help="extra height of the first move over the station (m)")
p.add_argument("--r_open", type=float, default=0.5)
p.add_argument("--close_mid", type=float, default=0.70)
p.add_argument("--r_close", type=float, default=0.79)
p.add_argument("--r_close_ticks", type=int, default=24)
p.add_argument("--pinch_tries", type=int, default=3)
p.add_argument("--align_mm", type=float, default=1.5)
p.add_argument("--tail_range", type=float, nargs=2, default=[0.0, 0.0], help="after the thread releases keep turning this much (deg, drawn per episode) while rising --tail_mm: the real cap still climbs 2-3 mm")
p.add_argument("--tail_mm", type=float, default=3.0)
p.add_argument("--off_m", type=float, default=0.04)
p.add_argument("--min_arm_clearance", type=float, default=0.05)
p.add_argument("--no_couple", action="store_true", help="v4 default couples the cap to the hand during a stroke (screw.force_turn): a 50 deg "
                                                        "stroke turns the cap 50 deg, as a firmly held real cap does; without it the sim pads slip "
                                                        "(2.5 g cap) and three strokes never reach the release")
p.add_argument("--fall_probs", type=float, nargs=3, default=[0.34, 0.33, 0.33], metavar=("HOLD", "UP", "STROKE"),
               help="per-episode probability of: cap stays in the hand / pops off while the hand is up / slips out during a stroke")
p.add_argument("--fall_mode", choices=["hold", "up", "stroke"], default=None, help="force one outcome (tests)")
p.add_argument("--drop_h_up", type=float, nargs=2, default=[0.02, 0.04], help="mode up: the pinch lifts the loose cap this far off the thread (m, drawn) "
                                                                             "before it lets go and the cap falls")
p.add_argument("--drop_h_stroke", type=float, nargs=2, default=[0.005, 0.02], help="mode stroke: lift while finishing the interrupted stroke's rotation, then the cap slips out")
p.add_argument("--psi0_range", type=float, nargs=2, default=[150.0, 185.0], help="right closing-axis azimuth drawn per episode (deg; reach window ~110-240)")
p.add_argument("--pick_psi", type=float, default=150.0, help="closing-axis azimuth of the top-down cap pick from the table (retry +90)")
p.add_argument("--pick_clear_mm", type=float, default=4.0, help="pad tips above the table when closing on the fallen cap")
p.add_argument("--clear_move", type=float, nargs=3, default=[0.0, 0.15, 0.10], help="left carries the bottle this far (m) before the right picks the cap")
p.add_argument("--letgo_swing", action="store_true", help="mode up: the pinch lets go DURING the lateral swing to the return pose (the cap "
                                                           "drifts off-axis and lands 30-40 cm away on the table; run 7: 36 %% success, far picks "
                                                           "fail). Default: let go on the axis (the loose cap mostly re-seats on the neck and is "
                                                           "picked off the bottle; ~1/4 fall to the table; run 3: 70 %% success)")
p.add_argument("--shed_deg", type=float, default=0.0, help="a loose cap still on the bottle: the left tips the bottle this much further toward the right side")
p.add_argument("--shed_max", type=float, default=32.0, help="max lean when shedding (deg)")
p.add_argument("--cap_ang_damping", type=float, default=4.0, help="free cap angular damping (rolling resistance stand-in)")
p.add_argument("--cap_lin_damping", type=float, default=0.5, help="free cap linear damping")
p.add_argument("--cap_park", type=float, nargs=3, default=[-0.70, 0.0, 0.03], help="where the free cap waits (env frame, floor behind the robot)")
p.add_argument("--observer", action="store_true", help="also record an outside view (cam_observer.mp4)")
p.add_argument("--dr_visual", action="store_true", help="the ablation's VISUAL randomization (collect_cap.py --dr_visual): table look, backdrop, "
                                                        "block colour, dr2 room lights, spot lights; cameras / physics nominal; bottle look fixed")
p.add_argument("--table_in", type=float, default=29.25)
p.add_argument("--wrist_calib", default="real2sim/assets/real_gripper/wrist_calib")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app

import torch   # noqa: E402
import isaaclab.sim as sim_utils   # noqa: E402
import isaaclab.utils.math as mu   # noqa: E402
from isaaclab.sensors import CameraCfg   # noqa: E402
from real2sim.common.arm_clearance import ArmClearance   # noqa: E402
from real2sim.common.arm_ik import ArmIK   # noqa: E402
from real2sim.common.collect_config import CubeRandConfig, TableRandConfig, SurroundingsConfig, SCANNED_TABLE_TOP, CollectConfig, table_raise_for_inches   # noqa: E402
from real2sim.common.randomization.dr2_config import DR2_LIGHTS, SpotLightConfig   # noqa: E402
from real2sim.common.randomization.spot_lights import SpotLightRandomizer   # noqa: E402
from real2sim.common.grasp_planner import quat_slerp   # noqa: E402
from real2sim.assets.bottle.lyte_assets import bottle_cap_cfg, cap_cfg, enable_glass   # noqa: E402
from real2sim.common.recorder import EpisodeRecorder   # noqa: E402
from real2sim.common.scene import PickCubeScene   # noqa: E402
from real2sim.assets.bottle.screw import ScrewModel   # noqa: E402

dev = "cuda:0"
N = 1
PAD_C, CLOSE_L, LEAD = 0.02, 0.79, 0.012     # left pick pad centre (probe_bimanual.py); left close; thread lead (m / turn)
CAP_Q = 0.756                                # gripper joint1 at which the pad gap = the 41.5 mm cap
_FK_Q = [0.0, 0.3, 0.5, 0.7, 0.75, 0.79]     # tip-link midpoint along the approach vs joint1 (mm, gripper base frame): the
_FK_Z = [76.5, 89.8, 96.7, 101.6, 102.5, 103.1]   # fingers translate on a 57 mm circle, closing moves the pads FORWARD
OBS_W, OBS_H = 560, 420
CAMERA_FILES = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4", "cam_left_head": "cam_left_head.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist", "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}
ARRAYS = ("state", "action", "obj_pose", "cap_pose", "screw", "tcp_pose", "tcp_target", "phase", "tcp_pose_r", "tcp_target_r",
          "phase_r", "arm_clearance", "cap_free_pose", "fall")
TAGS = {"l": ["idle", "open", "reach", "pre_grasp", "approach", "close", "lift", "carry", "tilt", "hold", "spin", "clear"],
        "r": ["idle", "park", "open", "over", "above", "down", "centre", "pinch", "pad_height", "squeeze", "twist", "back_up",
              "return", "lift_cap", "pop", "clear_wait", "to_cap", "pick", "lift_pick"]}

cfg = CollectConfig(arm="l")
cfg.scene.robot, cfg.scene.cad_gripper, cfg.scene.head_camera = "sg2", True, True
cfg.scene.wrist_calib = os.path.abspath(a.wrist_calib)
cfg.scene.table_raise = table_raise_for_inches(a.table_in)
if a.dr_visual:
    cfg.scene.surroundings, cfg.scene.table_rand, cfg.scene.cube_rand = SurroundingsConfig(), TableRandConfig(), CubeRandConfig()
    cfg.scene.light_rand = DR2_LIGHTS
TABLE = SCANNED_TABLE_TOP + cfg.scene.table_raise
out_dir = os.path.join(a.out_root, a.name)
os.makedirs(out_dir, exist_ok=True)
sx, sy, sh = a.station


def hook(env_cfg):
    enable_glass(env_cfg)
    env_cfg.scene.bottle_cap = bottle_cap_cfg((0.38, 0.12), yaw_quat=(0.0, 0.0, 0.0, 1.0), z=TABLE + 0.001, fixed=False)
    env_cfg.scene.cap_free = cap_cfg((a.cap_park[0], a.cap_park[1]), z=a.cap_park[2])          # the cap that can fall
    # rolling resistance: the smooth convex-hull cap rolled on its edge for 0.8-1.1 m and off the table (run 2); a real knurled PP
    # cap wobbles and topples within a few cm. Damping on the free cap only (a 0.3 s free fall is barely affected).
    env_cfg.scene.cap_free.spawn.rigid_props.angular_damping = a.cap_ang_damping
    env_cfg.scene.cap_free.spawn.rigid_props.linear_damping = a.cap_lin_damping
    if a.observer:
        env_cfg.scene.observer_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/observer_cam", update_period=0.0, height=OBS_H, width=OBS_W, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.01, 100.0)))


scene = PickCubeScene(N, dev, cfg.cube, cfg.scene, cfg_hook=hook)
isc, org, fps = scene.unwrapped.scene, scene.origins, cfg.scene.fps
art = isc["bottle_cap"]
model = ScrewModel(art); model.attach(isc)
cap_id, bot_id = art.find_bodies("Cap")[0][0], art.find_bodies("Bottle")[0][0]
capf = isc["cap_free"]
import omni.usd                                                   # noqa: E402
from pxr import Usd, UsdGeom                                      # noqa: E402
_stage = omni.usd.get_context().get_stage()
try:                                                              # the Cap link's prim: from the PhysX view (env 0)
    _cap_path = str(art.root_physx_view.link_paths[0][cap_id])
except Exception:                                                 # noqa: BLE001
    _cap_path = ""
CAP_PRIM = _stage.GetPrimAtPath(_cap_path) if _cap_path else None
if CAP_PRIM is None or not CAP_PRIM.IsValid():
    CAP_PRIM = next(pr for pr in _stage.Traverse() if pr.GetName() == "Cap" and "BottleCap" in str(pr.GetPath()))
from pxr import UsdPhysics                                        # noqa: E402
CAP_COLS = [UsdPhysics.CollisionAPI(pr) for pr in Usd.PrimRange(CAP_PRIM) if pr.HasAPI(UsdPhysics.CollisionAPI)]
print(f"[V4] cap link prim: {CAP_PRIM.GetPath()} ({len(CAP_COLS)} colliders)", flush=True)
CAP_IMG = UsdGeom.Imageable(CAP_PRIM)


def cap_link_active(on):
    """the articulated cap link: visible + colliding (threaded phase) or hidden + collision-free (after the free cap took over)"""
    (CAP_IMG.MakeVisible if on else CAP_IMG.MakeInvisible)()
    for c in CAP_COLS:
        c.GetCollisionEnabledAttr().Set(bool(on))
if a.observer:
    isc["observer_cam"].set_world_poses_from_view(org + torch.tensor([sx + 0.50, sy - 0.45, TABLE + 0.55], device=dev),
                                                 org + torch.tensor([(sx + 0.38) / 2, (sy + 0.12) / 2, TABLE + 0.20], device=dev))
if a.dr_visual:
    scene.randomizers["spots"] = SpotLightRandomizer(scene.unwrapped.scene.env_prim_paths, TABLE, SpotLightConfig(), dev)
r = scene.robot
ik = {s: ArmIK(r, s, dev, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
               damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain) for s in ("l", "r")}
Zv = torch.tensor([[0.0, 0.0, 1.0]], device=dev)
X1 = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
grip_j = {s: r.find_joints(f"gripper_{s}_joint1")[0][0] for s in ("l", "r")}
CLEAR = ArmClearance(scene)
cameras = dict(CAMERA_FILES)
if a.observer:
    cameras["cam_observer"] = "cam_observer.mp4"
rec = EpisodeRecorder(N, cameras, fps, arrays=ARRAYS)
gen = torch.Generator(device=dev).manual_seed(a.seed)


def _fk_z(q):
    q = min(max(q, _FK_Q[0]), _FK_Q[-1])
    for i in range(len(_FK_Q) - 1):
        if q <= _FK_Q[i + 1]:
            t = (q - _FK_Q[i]) / (_FK_Q[i + 1] - _FK_Q[i])
            return _FK_Z[i] + t * (_FK_Z[i + 1] - _FK_Z[i])
    return _FK_Z[-1]


def hand_top(psi_deg, ax):
    """hand pointing DOWN the bottle axis ax; closing axis = azimuth psi projected onto the plane normal to the axis"""
    av = -ax
    ps = math.radians(psi_deg)
    c0 = torch.tensor([[math.cos(ps), math.sin(ps), 0.0]], device=dev)
    c = c0 - av * (c0 * av).sum(-1, keepdim=True); c = c / c.norm(dim=-1, keepdim=True)
    return av, mu.quat_from_matrix(torch.stack([c, torch.linalg.cross(av, c), av], -1))


class Episode:
    """One scripted opening with per-tick recording."""

    def __init__(self, ep_id, xy, yaw_deg, torque, release_deg, tilt_deg, tilt_az, tail_deg, l_az=None, l_tilt=None, spin_to=None,
                 fall_mode="hold"):
        self.fall_mode = fall_mode                               # hold / up / stroke (see the header)
        self.fallen, self.fall_tick, self.cap_land, self.pick_tries, self.turn_at_fall = False, None, None, 0, float("nan")
        u_ = torch.rand(2, generator=gen, device=dev).tolist()
        self.psi0 = a.psi0_range[0] + u_[0] * (a.psi0_range[1] - a.psi0_range[0])          # pinch azimuth of this episode
        lo, hi = a.drop_h_up if fall_mode == "up" else a.drop_h_stroke
        self.drop_h = lo + u_[1] * (hi - lo)                                                # how far the loose cap is lifted before it falls
        self.cap_from = "hand"                                                              # where the cap was finally taken from
        self.l_az = a.l_az if l_az is None else l_az          # left approach direction for this episode (deg)
        self.l_tilt = a.l_tilt if l_tilt is None else l_tilt
        self.spin_to = spin_to                                  # hand approach azimuth to spin to at the station (None = keep)
        self.ep_id, self.xy, self.yaw_deg, self.torque = ep_id, xy, yaw_deg, torque
        self.release_deg, self.tilt_deg, self.tilt_az, self.tail_deg = release_deg, tilt_deg, tilt_az, tail_deg
        self.cmd = {s: list(ik[s].tcp_pose_w()) for s in ("l", "r")}
        self.grip = {s: torch.full((N,), 0.2577, device=dev) for s in ("l", "r")}
        self.tag = {"l": 0, "r": 0}
        self.r_joint = None                       # (1, 7): the right arm driven in joint space (not by the IK) while set
        self.q_up = None
        self.clr_min, self.clr_at, self.ticks = 9.0, ("", "", 0), 0
        self.log, self.strokes, self.hand_turns, self.tilt_achieved, self.station_used = [], [], [], float("nan"), list(a.station)

    # ------------------------------------------------------------------ sim helpers
    def bottle(self):
        return art.data.body_pos_w[:, bot_id].clone(), art.data.body_quat_w[:, bot_id].clone()

    def axis(self):
        return mu.quat_apply(self.bottle()[1], Zv)

    def rim(self):
        return art.data.body_pos_w[:, cap_id].clone()

    def tilt(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(self.axis()[0, 2])))))

    def fingers(self, side):
        return float(r.data.joint_pos[0, grip_j[side]])

    def slide(self):
        return max(0.0, _fk_z(CAP_Q) - _fk_z(self.fingers("r"))) / 1000

    def tip_points(self):
        """right finger-tip link surface points, world (P, 3)"""
        P, B, _ = CLEAR.sides["r"]
        tipb = torch.tensor(ik["r"].tip_ids, device=dev)
        sel = (B[:, None] == tipb[None]).any(-1)
        return mu.quat_apply(r.data.body_quat_w[0, B[sel]], P[sel]) + r.data.body_pos_w[0, B[sel]]

    def tip_ext(self):
        """(m) farthest finger-tip link point along the hand approach, from the TCP"""
        tp, tq = ik["r"].tcp_pose_w()
        return float(mu.quat_apply(mu.quat_inv(tq).expand(1, 4), self.tip_points() - tp)[:, 2].max())

    def pad_low(self):
        """lowest right tip-link point near the cap axis, mm above the rim along the bottle axis (nan if the hand is away)"""
        ax, c = self.axis()[0], self.rim()[0]
        d = self.tip_points() - c
        along = (d * ax).sum(-1)
        near = (d - along[:, None] * ax).norm(dim=-1) < 0.035
        return float(along[near].min() * 1000) if bool(near.any()) else float("nan")

    def grasp_tcp(self, extra=0.0):
        """TCP position for the pinch: pad tips --pad_clear above the rim once closed on the cap (+ extra up the axis)"""
        return self.rim() + self.axis() * (a.pad_clear / 1000 + self.tip_ext() + self.slide() + extra)

    def pose_miss(self, side):
        tp, tq = ik[side].tcp_pose_w()
        dq = mu.quat_mul(mu.quat_inv(tq), self.cmd[side][1])
        return float((tp - self.cmd[side][0]).norm()) * 1000, math.degrees(2 * math.acos(min(1.0, abs(float(dq[0, 0])))))

    # ------------------------------------------------------------------ tick + recording
    def tick(self):
        for s in ("l", "r"):
            if s == "r" and self.r_joint is not None:
                scene.set_arm_targets(s, self.r_joint)
            else:
                scene.set_arm_targets(s, ik[s].step(self.cmd[s][0], self.cmd[s][1]))
            scene.set_gripper_targets(s, self.grip[s])
        tw, rise, rel = model.state()
        bp, bq = self.bottle()
        dcl, bl, br = CLEAR.distance()
        if float(dcl[0]) < self.clr_min:
            self.clr_min, self.clr_at = float(dcl[0]), (r.body_names[int(bl[0])], r.body_names[int(br[0])], self.ticks)
        arrays = {"obj_pose": torch.cat([bp - org, bq], -1), "screw": torch.stack([tw, rise, rel.float()], -1),
                  "cap_pose": (torch.cat([capf.data.root_pos_w - org, capf.data.root_quat_w], -1) if self.fallen else
                               torch.cat([art.data.body_pos_w[:, cap_id] - org, art.data.body_quat_w[:, cap_id]], -1)),
                  "cap_free_pose": torch.cat([capf.data.root_pos_w - org, capf.data.root_quat_w], -1),
                  "fall": torch.tensor([1.0 if self.fallen else 0.0], device=dev),
                  "arm_clearance": dcl, "state": scene.state22(), "action": scene.action16()}
        for s in ("l", "r"):
            sfx = "" if s == "l" else "_r"
            tp, tq = ik[s].tcp_pose_w()
            arrays["tcp_pose" + sfx] = torch.cat([tp - org, tq], -1)
            arrays["tcp_target" + sfx] = torch.cat([self.cmd[s][0] - org, self.cmd[s][1]], -1)
            arrays["phase" + sfx] = torch.tensor([self.tag[s]], device=dev)
        images = {WRIST_KEYS[k]: v.cpu().numpy() for k, v in scene.wrist_images().items()}
        images["cam_left_head"] = scene.head_image().cpu().numpy()
        if a.observer:
            images["cam_observer"] = isc["observer_cam"].data.output["rgb"][:, ..., :3].cpu().numpy()
        rec.add([0], {k: v.cpu().numpy() for k, v in arrays.items()}, images)
        scene.step()
        self.ticks += 1

    def move(self, side, tag, ticks, goal_p, goal_q, settle=6):
        self.tag[side] = TAGS[side].index(tag)
        p0, q0 = self.cmd[side][0].clone(), self.cmd[side][1].clone()
        for k in range(ticks + settle):
            s = min(1.0, (k + 1) / ticks); s = s * s * (3 - 2 * s)
            self.cmd[side] = [p0 + s * (goal_p - p0), quat_slerp(q0, goal_q, torch.full((N,), s, device=dev))]
            self.tick()

    def ramp_grip(self, side, tag, value, ticks=8, hold=8):
        self.tag[side] = TAGS[side].index(tag)
        g0 = self.grip[side].clone()
        for k in range(ticks + hold):
            self.grip[side] = g0 + min(1.0, (k + 1) / ticks) * (torch.full((N,), float(value), device=dev) - g0)
            self.tick()

    def say(self, msg):
        self.log.append(msg)
        print(f"[EP {self.ep_id}] {msg}", flush=True)

    # ------------------------------------------------------------------ v4: the cap comes free and falls
    def cap_free_pos(self):
        return capf.data.root_pos_w.clone()

    def swap_cap(self, why):
        """the loose cap becomes a free rigid body: the articulated cap link is hidden and stops colliding, the free cap takes its
        exact pose and velocity (nothing added); what happens next is physics (the pads hold it until they open)"""
        pos, quat = art.data.body_pos_w[:, cap_id], art.data.body_quat_w[:, cap_id]
        vel = torch.cat([art.data.body_lin_vel_w[:, cap_id], art.data.body_ang_vel_w[:, cap_id]], -1)
        cap_link_active(False)
        capf.write_root_pose_to_sim(torch.cat([pos, quat], -1))
        capf.write_root_velocity_to_sim(vel)
        self.fallen, self.fall_tick = True, self.ticks
        self.turn_at_fall = float(model.state()[0][0])
        self.say(f"CAP COMES FREE ({why}) at tick {self.ticks}: free cap at {[round(float(v), 3) for v in (pos - org)[0]]}, "
                 f"{(float(pos[0, 2] - org[0, 2]) - TABLE) * 1000:.0f} mm over the table, velocity {[round(float(v), 2) for v in vel[0, :3]]}")

    def settle_cap(self, ticks=30):
        """wait for the fallen cap to come to rest; 'OK' flat on the table within reach, else 'CAP_LOST' / 'CAP_ON_EDGE'"""
        for rnd in range(3):                                     # an on-edge cap usually topples; give it up to 3 rounds
            for _ in range(ticks):
                self.tick()
            p = self.cap_free_pos()[0] - org[0]
            axz = float(mu.quat_apply(capf.data.root_quat_w, Zv)[0, 2])
            if abs(axz) > 0.8 or float(capf.data.root_lin_vel_w.norm()) < 0.01 and rnd == 2:
                break
        self.cap_land = [round(float(v), 4) for v in p] + [round(axz, 3)]
        on_table = abs(float(p[2]) - TABLE) < 0.03 and 0.28 < float(p[0]) < 0.62 and -0.40 < float(p[1]) < 0.40
        on_mouth = float((self.cap_free_pos() - self.rim()).norm()) < 0.08 and float(p[2]) - TABLE > 0.10 and not on_table   # still on the bottle
        flat = abs(axz) > 0.8
        st = "ON_MOUTH" if on_mouth else "OK" if on_table and flat else "CAP_LOST" if not on_table else "CAP_ON_EDGE"
        self.say(f"cap landed at {self.cap_land[:3]} (axis z {axz:+.2f} = {'flat' if flat else 'ON EDGE'}), "
                 f"{float((self.cap_free_pos() - self.rim()).norm()) * 1000:.0f} mm from the mouth -> {st}")
        return st

    def shed_cap(self):
        """a loose cap still sitting on the bottle: the left tips the bottle a further --shed_deg toward the robot's right (away from
        the robot and the left arm) so it slides off onto the table, as a person would; returns settle_cap()'s verdict"""
        self.tag["l"] = TAGS["l"].index("tilt")
        ax = self.axis()
        az_now = math.atan2(float(ax[0, 1]), float(ax[0, 0]))
        az_t = az_now if math.cos(az_now - math.radians(270)) > 0.5 else math.radians(270)   # keep a right-side lean, else go right
        th = min(math.radians(self.tilt() + a.shed_deg), math.radians(a.shed_max))
        ax_t = torch.tensor([[math.sin(th) * math.cos(az_t), math.sin(th) * math.sin(az_t), math.cos(th)]], device=dev)
        for it in range(5):
            ax = self.axis()
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float((ax * ax_t).sum())))))
            if ang <= 1.5:
                break
            rax = torch.linalg.cross(ax, ax_t); rs = rax.norm(dim=-1, keepdim=True)
            corr = mu.quat_from_angle_axis(torch.atan2(rs[:, 0], (ax * ax_t).sum(-1)), rax / rs.clamp(min=1e-9))
            piv = self.bottle()[0] + ax * a.grip_h
            self.move("l", "tilt", 15, piv + mu.quat_apply(corr, self.cmd["l"][0] - piv), mu.quat_mul(corr, self.cmd["l"][1]), settle=8)
        self.tag["l"] = TAGS["l"].index("hold")
        self.say(f"cap still on the bottle: tipped it to {self.tilt():.1f} deg toward {math.degrees(az_t):.0f} to shed it")
        return self.settle_cap()

    def pick_from_mouth(self):
        """the loose cap stayed on the bottle (mouth or shoulder): pinch it there, down the bottle axis, and lift it off"""
        self.cap_from = "mouth"
        ax = self.axis()
        av, rq = hand_top(self.psi0, ax)
        self.ramp_grip("r", "open", a.r_open, ticks=6, hold=2)
        for tr in range(2):
            c_start = self.cap_free_pos().clone()                # where the cap sits now (mouth or shoulder)
            goal = self.cap_free_pos() + ax * (a.pad_clear / 1000 + self.tip_ext() + self.slide())
            self.move("r", "to_cap", 30, goal + ax * a.pre, rq, settle=6)
            self.move("r", "to_cap", 20, goal, rq, settle=6)
            for it in range(4):
                goal = self.cap_free_pos() + ax * (a.pad_clear / 1000 + self.tip_ext() + self.slide())
                err = goal - ik["r"].tcp_pose_w()[0]
                if float(err.norm()) * 1000 <= a.align_mm:
                    break
                self.move("r", "to_cap", 6, self.cmd["r"][0] + err, rq, settle=4)
            self.ramp_grip("r", "pick", a.close_mid, ticks=6, hold=2)
            self.ramp_grip("r", "pick", a.r_close, ticks=a.r_close_ticks, hold=10)
            self.move("r", "lift_pick", 25, self.cmd["r"][0] + ax * 0.10, rq, settle=12)
            rise = float((self.cap_free_pos() - c_start)[0] @ ax[0])          # the cap's own rise along the axis
            held = self.fingers("r") < 0.785 and rise > 0.05
            self.pick_tries = tr + 1
            self.say(f"cap pick from the bottle {tr + 1}: fingers {self.fingers('r'):.3f}, cap rose {rise * 1000:.0f} mm -> {'PICKED' if held else 'MISSED'}")
            if held:
                return True
            self.ramp_grip("r", "open", a.r_open, ticks=6, hold=2)
        return False

    def pick_cap(self):
        """right hand picks the fallen cap from the table, top-down across its diameter; the left first carries the bottle clear"""
        self.cap_from = "table"
        self.move("l", "clear", 25, self.cmd["l"][0] + torch.tensor([a.clear_move], device=dev), self.cmd["l"][1], settle=8)
        self.tag["l"] = TAGS["l"].index("hold")
        for tr in range(2):
            psi = a.pick_psi + 90.0 * tr
            av, rq = hand_top(psi, Zv)
            self.ramp_grip("r", "open", a.r_open, ticks=6, hold=2)
            tcp_z = float(org[0, 2]) + TABLE + a.pick_clear_mm / 1000 + self.tip_ext() + self.slide()
            c = self.cap_free_pos()
            goal = torch.tensor([[float(c[0, 0]), float(c[0, 1]), tcp_z]], device=dev)
            self.move("r", "to_cap", 40, goal + Zv * 0.12, rq, settle=8)
            self.move("r", "to_cap", 25, goal + Zv * 0.04, rq, settle=6)
            for it in range(4):                                  # centre on the cap (it may have rolled)
                c = self.cap_free_pos(); t = ik["r"].tcp_pose_w()[0]
                err = torch.tensor([[float(c[0, 0] - t[0, 0]), float(c[0, 1] - t[0, 1]), 0.0]], device=dev)
                if float(err.norm()) * 1000 <= a.align_mm:
                    break
                self.move("r", "to_cap", 6, self.cmd["r"][0] + err, rq, settle=4)
            self.move("r", "pick", 20, torch.tensor([[float(self.cmd["r"][0][0, 0]), float(self.cmd["r"][0][0, 1]), tcp_z]], device=dev), rq, settle=8)
            self.ramp_grip("r", "pick", a.close_mid, ticks=6, hold=2)
            self.ramp_grip("r", "pick", a.r_close, ticks=a.r_close_ticks, hold=10)
            self.move("r", "lift_pick", 25, self.cmd["r"][0] + Zv * 0.10, rq, settle=12)
            rise = float(self.cap_free_pos()[0, 2] - org[0, 2]) - TABLE
            held = self.fingers("r") < 0.785 and rise > 0.05
            self.pick_tries = tr + 1
            self.say(f"cap pick {tr + 1} (closing azimuth {psi:.0f}): fingers {self.fingers('r'):.3f}, cap {rise * 1000:.0f} mm above the table "
                     f"-> {'PICKED' if held else 'MISSED'}")
            if held:
                return True
        return False

    # ------------------------------------------------------------------ the opening
    def run(self):
        # 0 park the right hand
        self.move("r", "park", 30, self.cmd["r"][0] + torch.tensor([[0.0, -a.park[0], a.park[1]]], device=dev), self.cmd["r"][1])
        # 1 left holds the base: approach along azimuth l_az (horizontal direction the hand moves in), l_tilt below horizontal;
        #   the original pick is l_az -90 (from the bottle's left pointing -y); a bottle in front of the hand needs l_az ~0 (+x)
        d, z = math.radians(self.l_tilt), math.radians(self.l_az)
        lav = torch.tensor([[math.cos(d) * math.cos(z), math.cos(d) * math.sin(z), -math.sin(d)]], device=dev)
        lc = torch.linalg.cross(lav, Zv); lc = lc / lc.norm(dim=-1, keepdim=True)
        now = mu.quat_apply(ik["l"].tcp_pose_w()[1], X1)
        lc = torch.where((lc * now).sum(-1, keepdim=True) < 0, -lc, lc)
        lq = mu.quat_from_matrix(torch.stack([lc, torch.linalg.cross(lav, lc), lav], -1))
        lp = self.bottle()[0] + Zv * a.grip_h - lav * PAD_C
        self.ramp_grip("l", "open", 0.0, ticks=6, hold=2)
        self.move("l", "reach", 35, self.bottle()[0] - lav * 0.20 + Zv * 0.30, lq)
        self.move("l", "pre_grasp", 25, lp - lav * 0.10, lq)
        self.move("l", "approach", 22, lp, lq)
        self.ramp_grip("l", "close", CLOSE_L, ticks=8, hold=10)
        self.move("l", "lift", 20, self.cmd["l"][0] + Zv * a.lift, lq)
        bp = self.bottle()[0]
        held = self.fingers("l") < 0.70 and float(bp[0, 2] - org[0, 2]) - TABLE > 0.01
        self.say(f"left picked (approach az {self.l_az:.0f} tilt {self.l_tilt:.0f}): fingers {self.fingers('l'):.3f}, bottle tilt {self.tilt():.1f} deg, "
                 f"up {(float(bp[0, 2] - org[0, 2]) - TABLE) * 1000:.0f} mm -> {'HELD' if held else 'NOT HELD'}")
        if not held:
            return "PICK_FAILED"
        # 1b carry to the station, tilt into the cone
        goal_bottom = org + torch.tensor([[sx, sy, TABLE + sh]], device=dev)
        self.move("l", "carry", 45, self.cmd["l"][0] + (goal_bottom - self.bottle()[0]), self.cmd["l"][1], settle=10)
        for it in range(3):
            err = goal_bottom - self.bottle()[0]
            if float(err.norm()) * 1000 <= 3.0:
                break
            self.move("l", "carry", 10, self.cmd["l"][0] + err, self.cmd["l"][1], settle=6)
        if self.spin_to is not None:
            # 1c spin the grasp about the bottle's vertical axis until the hand approaches along --l_spin_to (the original pick's
            #    -90 = hand on the bottle's +y side): a forward-pointing hand (front pick) puts the left wrist under the right
            #    fingers at the station (gaps 0.3-4.5 cm); the proven station geometry has the hand on the left side
            av_now = mu.quat_apply(self.cmd["l"][1], Zv)
            delta = math.radians(self.spin_to) - math.atan2(float(av_now[0, 1]), float(av_now[0, 0]))
            delta = (delta + math.pi) % (2 * math.pi) - math.pi
            n = max(1, round(abs(math.degrees(delta)) / 10.0))
            for k in range(n):
                rot = mu.quat_from_angle_axis(torch.tensor([delta / n], device=dev), Zv)
                piv = self.bottle()[0] + Zv * a.grip_h
                self.move("l", "spin", 10, piv + mu.quat_apply(rot, self.cmd["l"][0] - piv), mu.quat_mul(rot, self.cmd["l"][1]), settle=4)
            for it in range(3):                                      # re-centre the bottle on the station after the spin
                err = goal_bottom - self.bottle()[0]
                if float(err.norm()) * 1000 <= 3.0:
                    break
                self.move("l", "carry", 10, self.cmd["l"][0] + err, self.cmd["l"][1], settle=6)
            av_now = mu.quat_apply(self.cmd["l"][1], Zv)
            dpl, _ = self.pose_miss("l")
            self.say(f"spun the grasp {math.degrees(delta):+.0f} deg about the bottle axis: hand approach azimuth now "
                     f"{math.degrees(math.atan2(float(av_now[0, 1]), float(av_now[0, 0]))):.0f}, left IK miss {dpl:.1f} mm, bottle tilt {self.tilt():.1f}")
        th, ph = math.radians(self.tilt_deg), math.radians(self.tilt_az)
        ax_t = torch.tensor([[math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]], device=dev)
        shift = torch.tensor([a.shift], device=dev)
        for attempt in range(4):
            for it in range(5):                                  # closed loop: rotate the hand about the grasp point
                ax = self.axis()
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float((ax * ax_t).sum())))))
                if ang <= 1.5:
                    break
                rax = torch.linalg.cross(ax, ax_t); rs = rax.norm(dim=-1, keepdim=True)
                corr = mu.quat_from_angle_axis(torch.atan2(rs[:, 0], (ax * ax_t).sum(-1)), rax / rs.clamp(min=1e-9))
                piv = self.bottle()[0] + ax * a.grip_h
                self.move("l", "tilt", 15, piv + mu.quat_apply(corr, self.cmd["l"][0] - piv), mu.quat_mul(corr, self.cmd["l"][1]), settle=8)
            dpl, _ = self.pose_miss("l")
            if dpl <= a.slack_mm or attempt == 3:
                break
            goal_bottom = goal_bottom + shift                    # the left is stretched: bring the station toward its side
            self.say(f"left stretched after the tilt (IK miss {dpl:.1f} mm): station shifted to {[round(float(v), 3) for v in goal_bottom[0] - org[0]]}")
            for it in range(3):
                err = goal_bottom - self.bottle()[0]
                if float(err.norm()) * 1000 <= 3.0:
                    break
                self.move("l", "carry", 12, self.cmd["l"][0] + err, self.cmd["l"][1], settle=6)
        self.station_used = [round(float(v), 4) for v in goal_bottom[0] - org[0]]
        bp = self.bottle()[0]
        self.tilt_achieved = self.tilt()
        dpl, dal = self.pose_miss("l")
        held = self.fingers("l") < 0.70 and float(bp[0, 2] - org[0, 2]) - TABLE > 0.01
        self.say(f"left holds the base at the station: fingers {self.fingers('l'):.3f}, bottle tilt {self.tilt():.1f} deg (target {self.tilt_deg:.1f} toward "
                 f"{self.tilt_az:.0f}), bottom {[round(float(v), 3) for v in bp[0] - org[0]]}, left IK miss {dpl:.1f} mm / {dal:.1f} deg -> {'HELD' if held else 'NOT HELD'}")
        self.tag["l"] = TAGS["l"].index("hold")
        if not held:
            return "BOTTLE_DROPPED"
        # 2-4 right: down the axis, pinch, strokes
        self.ramp_grip("r", "open", a.r_open, ticks=6, hold=2)
        av, rq = hand_top(self.psi0, self.axis())
        self.move("r", "over", 40, self.rim() + self.axis() * (0.08 + a.pre + a.over), rq, settle=8)
        self.move("r", "above", 25, self.grasp_tcp(extra=a.pre), rq, settle=10)
        dp, da = self.pose_miss("r")
        self.say(f"right above the cap: IK miss {dp:.1f} mm / {da:.1f} deg, pad tips {self.tip_ext() * 1000:.1f} mm past the TCP")
        self.q_up = r.data.joint_pos[:, ik["r"].joint_ids].clone()
        for stroke in range(a.max_strokes):
            self.ramp_grip("r", "open", a.r_open, ticks=6, hold=2)
            if stroke > 0:
                self.move("r", "back_up", 15, self.cmd["r"][0] + self.axis() * a.pre, self.cmd["r"][1], settle=4)
                self.tag["r"] = TAGS["r"].index("return")
                q_a = r.data.joint_pos[:, ik["r"].joint_ids].clone()
                for i in range(40):
                    s_ = (i + 1) / 40; s_ = s_ * s_ * (3 - 2 * s_)
                    self.r_joint = q_a + s_ * (self.q_up - q_a)
                    self.tick()
                for _ in range(8):
                    self.tick()
                self.r_joint = None
                self.cmd["r"] = [t_.clone() for t_ in ik["r"].tcp_pose_w()]
                av, rq = hand_top(self.psi0, self.axis())
            self.move("r", "down", 25, self.grasp_tcp(), rq, settle=10)
            holding = False
            for tr in range(a.pinch_tries):
                for it in range(5):                                      # centre the TCP on the axis at the planned height
                    err = self.grasp_tcp() - ik["r"].tcp_pose_w()[0]
                    if float(err.norm()) * 1000 <= a.align_mm:
                        break
                    self.move("r", "centre", 8, self.cmd["r"][0] + err, rq, settle=6)
                self.ramp_grip("r", "pinch", a.close_mid, ticks=6, hold=2)
                for it in range(3):                                      # pad tips --pad_clear above the rim
                    low = self.pad_low()
                    if math.isnan(low) or abs(low - a.pad_clear) <= 0.6:
                        break
                    self.move("r", "pad_height", 6, self.cmd["r"][0] + self.axis() * ((a.pad_clear - low) / 1000), self.cmd["r"][1], settle=6)
                for sq in range(3):                                      # squeeze; if the tips sank onto the band, lift + redo
                    self.ramp_grip("r", "squeeze", a.r_close, ticks=a.r_close_ticks // 2, hold=0)
                    self.ramp_grip("r", "squeeze", a.r_close, ticks=a.r_close_ticks // 2, hold=10)
                    low = self.pad_low()
                    holding = self.fingers("r") < 0.785
                    if not holding or math.isnan(low) or low >= a.pad_min or sq == 2:
                        break
                    self.say(f"stroke {stroke + 1} pinch {tr + 1}: pad tips {low:+.1f} mm = on the band, raising {a.pad_clear - low:.1f} mm and squeezing again")
                    self.ramp_grip("r", "pad_height", a.close_mid, ticks=6, hold=4)
                    self.move("r", "pad_height", 6, self.cmd["r"][0] + self.axis() * ((a.pad_clear - low) / 1000), self.cmd["r"][1], settle=6)
                dp, da = self.pose_miss("r")
                self.say(f"stroke {stroke + 1} pinch {tr + 1}: fingers {self.fingers('r'):.3f} -> {'holding' if holding else 'EMPTY'}, pad tips {low:+.1f} mm above the rim, "
                         f"IK miss {dp:.1f} mm, bottle tilt {self.tilt():.1f}")
                if holding:
                    break
                self.ramp_grip("r", "open", a.r_open, ticks=8, hold=10)
                self.move("r", "centre", 15, self.grasp_tcp(), rq, settle=10)
            if not holding:
                self.say("no grip on the cap: stop")
                return "NO_GRIP"
            # 3 twist: the actual grasp pose rotated rigidly about the bottle axis
            self.tag["r"] = TAGS["r"].index("twist")
            t0 = float(model.state()[0][0])
            tp0, tq0 = [t_.clone() for t_ in ik["r"].tcp_pose_w()]
            ax0 = self.axis()
            c0 = self.rim()
            n = max(1, round(a.stroke / a.speed * fps))
            lag = 0.0
            th0 = math.radians(t0)
            for i in range(n):
                dpsi = math.radians(a.stroke * (i + 1) / n)
                rot = mu.quat_from_angle_axis(torch.tensor([dpsi], device=dev), ax0)
                self.cmd["r"] = [c0 + ax0 * (LEAD * dpsi / (2 * math.pi)) + mu.quat_apply(rot, tp0 - c0), mu.quat_mul(rot, tq0)]
                if not a.no_couple and not bool(model.released[0]):
                    model.force_turn(torch.tensor([th0 + dpsi], device=dev))      # the cap turns with the hand (no sim pad slip)
                self.tick()
                lag = max(lag, float((ik["r"].tcp_pose_w()[0] - self.cmd["r"][0]).norm()) * 1000)
                if bool(model.released[0]):                     # don't overdo it (user 2026-11-07): end the stroke the moment
                    self.last_dpsi = dpsi                       # the cap reaches the release angle
                    break
            model.force_turn(None)
            for _ in range(6):
                self.tick()
            t1 = self.turn_at_fall if self.fallen else float(model.state()[0][0])
            self.strokes.append(round(t1 - t0, 1))
            self.hand_turns.append(round(math.degrees(dpsi), 1))
            self.say(f"stroke {stroke + 1}: hand turned {math.degrees(dpsi):.0f}, cap turned {t1 - t0:+.0f} deg (total {t1:.0f}), IK lag {lag:.1f} mm, bottle tilt {self.tilt():.1f}, released {bool(model.released[0])}")
            if bool(model.released[0]):
                break
        if not bool(model.released[0]):
            return "NOT_RELEASED"
        # 4 outcome: hold = lift the cap off in the hand; up = let go, go up to the return pose, the loose cap pops off;
        #            stroke = it already slipped out during the stroke. After a fall: settle, left clears, right picks it up.
        if self.fall_mode == "hold":
            self.move("r", "lift_cap", 45, self.cmd["r"][0] + self.axis() * 0.07, self.cmd["r"][1], settle=12)
            return "OK"
        # the loose cap is in the pinch. Real physics from here: the hand lifts it clear of the thread (still pinched), the pinch
        # lets go and the cap falls onto the leaning bottle's mouth / shoulder and tumbles off (or stays on the mouth: picked from there)
        self.tag["r"] = TAGS["r"].index("lift_cap")
        ax = self.axis()
        if self.fall_mode == "stroke":                           # finish the interrupted stroke's rotation while lifting a little
            rem = max(0.0, math.radians(a.stroke) - getattr(self, "last_dpsi", math.radians(a.stroke)))
            n = max(1, round(math.degrees(rem) / a.speed * fps))
            tp0, tq0 = [t_.clone() for t_ in ik["r"].tcp_pose_w()]
            c = self.rim()
            for i in range(n):
                f_ = (i + 1) / n
                rot = mu.quat_from_angle_axis(torch.tensor([rem * f_], device=dev), ax)
                self.cmd["r"] = [c + ax * (self.drop_h * f_) + mu.quat_apply(rot, tp0 - c), mu.quat_mul(rot, tq0)]
                self.tick()
            if self.hand_turns:
                self.hand_turns[-1] = round(self.hand_turns[-1] + math.degrees(rem), 1)
        else:                                                    # up: straight lift, no more rotation
            self.move("r", "lift_cap", max(6, round(self.drop_h / 0.004)), self.cmd["r"][0] + ax * self.drop_h, self.cmd["r"][1], settle=3)
        if self.fall_mode == "up" and a.letgo_swing:
            # the hand keeps the loose cap pinched while it backs up and swings toward its return pose; the pinch lets go part-way
            # through that lateral move (random point), so the cap drifts off the axis, misses the mouth and lands beside the
            # bottle. A cap let go on the axis just drops back onto the neck and re-seats (run 6: 25 of 30 drops).
            self.move("r", "back_up", 15, self.cmd["r"][0] + ax * a.pre, self.cmd["r"][1], settle=2)
            self.tag["r"] = TAGS["r"].index("return")
            q_a = r.data.joint_pos[:, ik["r"].joint_ids].clone()
            k_rel = 6 + int(float(torch.rand(1, generator=gen, device=dev)) * 16)      # let go at tick 6-21 of the 40-tick swing
            g0 = self.grip["r"].clone()
            for i in range(40):
                s_ = (i + 1) / 40; s_ = s_ * s_ * (3 - 2 * s_)
                self.r_joint = q_a + s_ * (self.q_up - q_a)
                if i == k_rel:
                    self.swap_cap(f"lifted {self.drop_h * 1000:.0f} mm off the thread, the pinch lets go during the swing away")
                if i >= k_rel:
                    self.grip["r"] = g0 + min(1.0, (i - k_rel + 1) / 15) * (torch.full((N,), float(a.r_open), device=dev) - g0)
                self.tick()
            self.r_joint = None
            self.cmd["r"] = list(ik["r"].tcp_pose_w())
        else:                                                    # let go on the axis (the cap mostly re-seats, loose)
            self.swap_cap(f"lifted {self.drop_h * 1000:.0f} mm off the thread, the pinch lets go")
            self.ramp_grip("r", "open", a.r_open, ticks=15, hold=2)
            if self.fall_mode == "up":                           # the hand carries on up to its return pose while the cap falls
                self.move("r", "back_up", 15, self.cmd["r"][0] + ax * a.pre, self.cmd["r"][1], settle=2)
                self.tag["r"] = TAGS["r"].index("return")
                q_a = r.data.joint_pos[:, ik["r"].joint_ids].clone()
                for i in range(40):
                    s_ = (i + 1) / 40; s_ = s_ * s_ * (3 - 2 * s_)
                    self.r_joint = q_a + s_ * (self.q_up - q_a)
                    self.tick()
                self.r_joint = None
                self.cmd["r"] = list(ik["r"].tcp_pose_w())
            else:
                self.move("r", "back_up", 12, self.cmd["r"][0] + ax * 0.04, self.cmd["r"][1], settle=2)
        self.tag["r"] = TAGS["r"].index("clear_wait")
        st = self.settle_cap()
        if st == "ON_MOUTH":
            if a.shed_deg > 0:
                st = self.shed_cap()
            if st == "ON_MOUTH":
                if self.pick_from_mouth():
                    return "OK"
                st = self.settle_cap()                           # the failed pick usually knocks it onto the table: pick it there
                if st != "OK":
                    return "CAP_PICK_FAILED"
        if st != "OK":
            return st
        return "OK" if self.pick_cap() else "CAP_PICK_FAILED"


# ---------------------------------------------------------------------- episodes
index = {"config": dataclasses.asdict(cfg), "args": {k: v for k, v in vars(a).items() if not k.startswith("_")},
         "tags": TAGS, "recipe": "collect_open_v4.py (top-down v4: 3 x 50 deg, lean cone, cap falls + pick-up, 2026-11-08)", "episodes": []}
n_ok = n_ok_front = ep_id = 0
status_counts = {}
t_start = time.time()
for attempt in range(a.max_attempts):
    if n_ok >= a.episodes:
        break
    u = torch.rand(9, generator=gen, device=dev).tolist()
    front = a.front_area is not None and n_ok_front < a.front_n           # the first front_n successes: bottle in front of the hand
    area = a.front_area if front else a.area
    l_az, l_tilt = (a.front_l_az, a.front_l_tilt) if front else (a.l_az, a.l_tilt)
    xy = (area[0] + u[0] * (area[1] - area[0]), area[2] + u[1] * (area[3] - area[2]))
    yaw = a.yaw[0] + u[2] * (a.yaw[1] - a.yaw[0])
    torque = a.torque[0] + u[3] * (a.torque[1] - a.torque[0])
    release = a.release_range[0] + u[4] * (a.release_range[1] - a.release_range[0])
    tilt = a.tilt_range[0] + u[5] * (a.tilt_range[1] - a.tilt_range[0])
    tilt_az = (a.tilt_az_range[0] + u[6] * (a.tilt_az_range[1] - a.tilt_az_range[0])) % 360.0   # v4: the cone minus the 30-120 sector (right arm reach)
    tail = a.tail_range[0] + u[7] * (a.tail_range[1] - a.tail_range[0])
    pr = [x / sum(a.fall_probs) for x in a.fall_probs]
    fm = a.fall_mode or ("hold" if u[8] < pr[0] else "up" if u[8] < pr[0] + pr[1] else "stroke")
    with torch.no_grad():
        ids = torch.arange(N, device=dev)
        pose = torch.zeros(N, 7, device=dev)
        pose[0, :2] = torch.tensor(xy, device=dev) + org[0, :2]
        pose[0, 2] = TABLE + 0.001 + org[0, 2]
        yw = torch.tensor([math.radians(yaw)], device=dev)
        pose[:, 3:] = mu.quat_from_euler_xyz(torch.zeros_like(yw), torch.zeros_like(yw), yw)
        art.write_root_pose_to_sim(pose, env_ids=ids)
        art.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)
        model.release = math.radians(release)
        model.reset(ids, torque=torch.tensor([torque], device=dev))
        cap_link_active(True)
        capf.write_root_pose_to_sim(torch.cat([org + torch.tensor([a.cap_park], device=dev), torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)], -1))
        capf.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
        scene.reset(torch.tensor([[1.15, 0.9, 0.0]], device=dev), generator=gen)   # yaml start, block out of the way, new visuals if --dr_visual
        for _ in range(30):
            scene.step()
        rec.clear()
        spin_to = a.front_spin_to if (front and not math.isnan(a.front_spin_to)) else None
        ep = Episode(ep_id, xy, yaw, torque, release, tilt, tilt_az, tail, l_az, l_tilt, spin_to, fm)
        try:
            st = ep.run()
        except Exception as e:                                           # noqa: BLE001
            import traceback; traceback.print_exc()
            st = f"ERROR {type(e).__name__}"
        tw, rise, rel = model.state()
        bp = ep.bottle()[0]
        cap_in_hand = ep.fingers("r") < 0.785
        held = ep.fingers("l") < 0.70 and float(bp[0, 2] - org[0, 2]) - TABLE > 0.01
        off = (float(capf.data.root_pos_w[0, 2] - org[0, 2]) - TABLE > 0.05) if ep.fallen else (bool(rel[0]) and float(rise[0]) >= a.off_m)
        arms_ok = ep.clr_min >= a.min_arm_clearance
        if st == "OK":
            st = "OK" if (off and cap_in_hand and held and arms_ok) else ("ARMS_TOO_CLOSE" if not arms_ok else "CAP_NOT_OFF" if not off
                                                                          else "CAP_DROPPED" if not cap_in_hand else "BOTTLE_DROPPED")
    ok = st == "OK"
    n_ok += ok
    n_ok_front += ok and front
    status_counts[st] = status_counts.get(st, 0) + 1
    print(f"[EP] attempt {attempt + 1}: {st}, cap {fm}{' (fell tick ' + str(ep.fall_tick) + ')' if ep.fallen else ''}, {'FRONT' if front else 'side'} pick (az {l_az:.0f} tilt {l_tilt:.0f}), bottle ({xy[0]:.3f}, {xy[1]:.3f}) yaw {yaw:+.0f}, torque {torque:.2f}, release {release:.0f}, tail {tail:.0f}, tilt {tilt:.1f} "
          f"toward {tilt_az:.0f} (got {ep.tilt_achieved:.1f}), cap {float(tw[0]):.0f} deg / {float(rise[0]) * 1000:.0f} mm, strokes {ep.strokes}, "
          f"arms >= {ep.clr_min * 100:.1f} cm ({ep.clr_at[0]} <-> {ep.clr_at[1]} at tick {ep.clr_at[2]}), {ep.ticks} ticks = {ep.ticks / fps:.0f} s, "
          f"{time.time() - t_start:.0f} s elapsed", flush=True)
    if not ok and not a.keep_failed:
        continue
    meta = {"episode": ep_id, "success": ok, "status": st, "fps": fps, "bottle_init_xy_yaw": [xy[0], xy[1], yaw], "cap_torque": torque,
            "release_deg": release, "tail_deg": tail, "tilt_deg": tilt, "tilt_az_deg": tilt_az, "tilt_deg_achieved": ep.tilt_achieved, "station_xyh": a.station, "station_used_xyz": ep.station_used,
            "psi0_deg": ep.psi0, "cap_turn_deg": ep.turn_at_fall if ep.fallen else float(tw[0]), "cap_rise_m": float(rise[0]), "cap_released": bool(rel[0]), "strokes_deg": ep.strokes, "hand_strokes_deg": ep.hand_turns, "hand_turn_deg": round(sum(ep.hand_turns) + (tail if bool(rel[0]) else 0.0), 1),
            "gripper_l_end": ep.fingers("l"), "gripper_r_end": ep.fingers("r"), "table_top_z": TABLE, "ticks": ep.ticks, "log": ep.log,
            "pick": {"spot": "front" if front else "side", "l_az_deg": l_az, "l_tilt_deg": l_tilt, "area": list(area), "spin_to_deg": spin_to},
            "fall": {"mode": fm, "fell": ep.fallen, "tick": ep.fall_tick, "drop_h_m": ep.drop_h, "cap_land_xyz_axz": ep.cap_land,
                     "cap_from": ep.cap_from, "pick_tries": ep.pick_tries},
            "params": {k: getattr(a, k) for k in ("l_tilt", "l_az", "grip_h", "lift", "station", "psi0", "stroke", "speed", "pad_clear", "r_open", "close_mid", "r_close")},
            "dr": copy.deepcopy(scene.dr_info[0]),
            "arm_clearance": {"min_m": round(ep.clr_min, 4), "body_l": ep.clr_at[0], "body_r": ep.clr_at[1], "tick": ep.clr_at[2]}}
    rec.save(0, os.path.join(out_dir, f"episode_{ep_id:04d}"), meta)
    index["episodes"].append({**meta, "length": rec.length(0)})
    index["status_counts"] = status_counts
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1, default=str)
    ep_id += 1
print(f"[COLLECT] done: {ep_id} episodes saved in {out_dir} ({n_ok} successes), statuses {status_counts}, {time.time() - t_start:.0f} s", flush=True)
os._exit(0)
