"""Block pick = programs/block_pick_v0.py (the cap2k program) with ONE change: close_gripper(compensate=False), so the hand
holds still while the fingers close (the planner's behaviour) instead of backing off 16 mm along the approach axis.
Collected 2026-11-04 as the `2k_withoutpush` set together with --noise_scale 0 (no executed pushes) to test the two data
differences found between cap2k and the planner yaw45 set (close-time hand lift, TagNoise pushes)."""

TILT_DEG = 0.0            # approach straight down (GraspConfig.tilt_deg, user 2026-10-30)
AZIMUTH_DEG = 0.0
PREGRASP = 0.08           # m back along the approach axis
LIFT = 0.12               # m
REACH_S = 5.0             # phase durations (GraspConfig.durations_s)
APPROACH_S = 2.0
HOLD_S = 0.5
LIFT_S = 1.5
FINAL_S = 0.5
CLOSE_DELAY_S = 0.0       # pause at the grasp point before the fingers close
VIA_XY = 0.0              # m, mid-reach bend of the path
VIA_Z = 0.0
RATE = 1.0                # phase-duration multiplier

PARAMS = {"PREGRASP": {"dist": "uniform", "lo": 0.05, "hi": 0.11},
          "LIFT": {"dist": "uniform", "lo": 0.08, "hi": 0.15},
          "CLOSE_DELAY_S": {"dist": "uniform", "lo": 0.0, "hi": 0.5},
          "RATE": {"dist": "uniform", "lo": 0.75, "hi": 1.35},
          "VIA_XY": {"dist": "uniform", "lo": -0.04, "hi": 0.04},
          "VIA_Z": {"dist": "uniform", "lo": 0.0, "hi": 0.06},
          "TILT_DEG": None, "AZIMUTH_DEG": None}


def play_once(api, rng):
    g = api.grasp_pose(api.cube(), tilt_deg=TILT_DEG, azimuth_deg=AZIMUTH_DEG, pregrasp_dist=PREGRASP, lift_height=LIFT)
    via = [VIA_XY * rng.choice([-1.0, 1.0]), VIA_XY * rng.choice([-1.0, 1.0]), VIA_Z]
    r = yield from api.move_to(g.pregrasp, dur_s=REACH_S * RATE, via=via, tag="reach")
    yield from api.move_to(g.grasp, dur_s=APPROACH_S * RATE, tag="approach")
    yield from api.close_gripper(pause_s=CLOSE_DELAY_S, compensate=False)
    yield from api.hold(HOLD_S * RATE)
    yield from api.move_to(g.lift, dur_s=LIFT_S * RATE, tag="lift")
    yield from api.hold(FINAL_S * RATE, tag="final")
    return {"success": api.is_grasped(), "status": "OK" if api.is_grasped() else "GRASP_LOST"}
