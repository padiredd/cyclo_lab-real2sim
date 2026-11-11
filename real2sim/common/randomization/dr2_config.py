"""All the numbers for the dr2 randomizations (user plan, 2026-10-31), in one place. See dr2/README.md.

  1  StartPoseRandConfig   small per-episode offset of the start pose (both arms) + the open gripper value
  2b GripperCmdRandConfig  per-episode gripper open / close commands
  2c MotionNoiseConfig     the arm is pushed off course during reach/approach; the recorded action stays the planner's clean
                           correction (the noisy command is only executed), so the demos show recoveries
  3  table height          per collection part: collect.py --table_dz (one value per process, see run_dr2.sh)
  4  SpotLightConfig       0-3 spotlights per episode making light pools on the table, + DR2_LIGHTS (wider ceiling/dome)
  5  DR2_CAMERAS           camera mount / FOV jitter (the existing CameraRandomizer, wrist rotation +-1.5 deg)
Joint/gripper READING noise is a training-time augmentation, not part of collection (user plan item 2).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from dataclasses import dataclass

from real2sim.common.collect_config import CameraRandConfig, LightRandConfig


@dataclass
class StartPoseRandConfig:
    """Per-episode start pose = yaml start + uniform +- arm_joint_deg on arm joints 1, 2, 4, 5, 6, 7 of both arms (joint3
    never moves on the real robot, so it stays at -/+2.3). The real first frames spread +-0.2-0.5 rad around the yaml
    (REAL_DATA_FINDINGS.md "Start pose"); the user asked for a very slight change, so this is far inside that spread."""
    p_nominal: float = 0.1            # share of episodes at the exact yaml start
    arm_joint_deg: float = 2.0        # uniform +- per joint
    joints: tuple = (1, 2, 4, 5, 6, 7)


@dataclass
class GripperCmdRandConfig:
    """Per-episode gripper commands for the picking arm (uniform). Open: the real demos hold 0.157 (median), the yaml
    start is 0.258; 0 = fully open on the RH-P12-RN, so 0.157 is wider. Close: real close command median 0.79. The episode
    also STARTS at its open value (the start pose's gripper joint), as a real episode would."""
    open: tuple = (0.157, 0.258)
    close: tuple = (0.75, 0.83)


@dataclass
class MotionNoiseConfig:
    """Pushes on the executed arm command during REACH and APPROACH only (never while closing / holding / lifting).
    The IK re-solves from the measured joints every tick, so the recorded action (the clean IK target) is the correction
    back toward the plan; only the executed command carries the push. Joint3 (locked) is never pushed.
      jitter: i.i.d. Gaussian per tick and joint. OFF (0) since 2026-10-31: 0.5 deg made the arm and wrist cameras
              shake ~30x more than the clean set (4.7 vs 0.15 mm fingertip wobble), unlike the real robot.
      nudges: smooth bumps (raised cosine, up then back down) along a random joint-space direction whose largest joint
              moves nudge_deg; start times uniform over the planned reach + approach, ending end_margin_s before it ends."""
    jitter_deg: float = 0.0
    nudges: tuple = (1, 2)            # per episode, uniform integer (inclusive)
    nudge_deg: tuple = (2.0, 3.0)     # peak offset of the most-moved joint
    nudge_s: tuple = (1.0, 2.0)       # bump length (was 0.4-1.0: too fast, the arm overshot and rang ~0.5 s)
    end_margin_s: float = 0.3


@dataclass
class SpotLightConfig:
    """Light pools on the table: per env, count spotlights (UsdLux SphereLight + ShapingAPI cone) above the table, each
    aimed at a random table point around the work area, tilted, with random cone, edge softness, brightness and colour.
    brightness is relative: 1.0 = the same irradiance at the aim point as the brighter ceiling light gives the table
    (intensity = brightness * SPOT_UNIT * distance^2, SPOT_UNIT calibrated in dr2/README.md)."""
    count: tuple = (0, 3)             # uniform integer (inclusive)
    aim_x: tuple = (0.15, 0.75)       # m, env frame; the block area is x 0.28-0.48, y 0.065-0.315
    aim_y: tuple = (-0.15, 0.55)
    distance: tuple = (0.6, 1.6)      # m from the aim point to the light
    tilt_deg: tuple = (0.0, 35.0)     # beam angle from vertical
    cone_deg: tuple = (8.0, 25.0)     # half angle
    softness: tuple = (0.05, 0.6)     # UsdLux shaping:cone:softness (0 = hard edge)
    radius: tuple = (0.01, 0.06)      # m, bulb size: larger = softer shadows
    brightness: tuple = (0.2, 2.0)     # 2026-11-01: was (0.3, 1.5), widened with the ceiling/dome range
    color_temperature: tuple = (3000.0, 6500.0)


# Item 4: wider ceiling/dome changes than the --dr defaults (p_nominal 0.2, intensity 0.4-1.6, dome 0.6-1.4, shift 0.6 m)
# 2026-11-01 (user): wider intensity range, ceiling 0.3-2.0 -> 0.15-3.0x, dome 0.5-1.6 -> 0.3-2.0x
# Each ceiling light was drawn on its own, so a 0.25x light next to a 1.1x one left the scene bright (head-camera mean only
# 123-170). Now one log-uniform level per episode (0.15-3x) scales both lights, x0.7-1.4 per light.
DR2_LIGHTS = LightRandConfig(p_nominal=0.1, ceiling_shift_xy=0.8, ceiling_z=(2.2, 3.4), ceiling_intensity_scale=(0.15, 3.0),
                             dome_intensity_scale=(0.3, 2.0), shared_level=(0.15, 3.0), per_light_jitter=(0.7, 1.4),
                             dome_level=(0.2, 2.5))   # the dome sets most of the brightness (per batch)
# Item 5: the existing camera jitter, wrist rotation 1.0 -> 1.5 deg (the wrist calibration is the likelier real error)
DR2_CAMERAS = CameraRandConfig(wrist_rot_deg=1.5)
# Item 3: table offsets (m) for the collection parts, on top of --table_in 29.25
TABLE_DZ_PARTS = (-0.02, -0.01, 0.0, 0.01, 0.02)
