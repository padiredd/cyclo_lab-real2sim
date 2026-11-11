"""Block pick with recovery: re-read the cube after every skill, check the grasp, regrasp once on a miss.
Same geometry as block_pick_v0; adds the retry branch (the recovery data) and a short settle after closing."""

TILT_DEG = 0.0
AZIMUTH_DEG = 0.0
PREGRASP = 0.08
LIFT = 0.12
REACH_S = 5.0
APPROACH_S = 2.0
HOLD_S = 0.5
LIFT_S = 1.5
FINAL_S = 0.5
CLOSE_DELAY_S = 0.0
VIA_XY = 0.0
VIA_Z = 0.0
RATE = 1.0
RETREAT = 0.06            # m up before a regrasp
CHECK_LIFT = 0.04         # m: lift this much first, check the grasp, then finish the lift
MAX_ATTEMPTS = 2
RETRY_S = 1.2             # s per move on a regrasp (pre-grasp and approach)

PARAMS = {"PREGRASP": {"dist": "uniform", "lo": 0.05, "hi": 0.11},
          "LIFT": {"dist": "uniform", "lo": 0.08, "hi": 0.15},
          "CLOSE_DELAY_S": {"dist": "uniform", "lo": 0.0, "hi": 0.5},
          "RATE": {"dist": "uniform", "lo": 0.75, "hi": 1.35},
          "VIA_XY": {"dist": "uniform", "lo": -0.04, "hi": 0.04},
          "VIA_Z": {"dist": "uniform", "lo": 0.0, "hi": 0.06},
          "RETREAT": {"dist": "uniform", "lo": 0.04, "hi": 0.08},
          "TILT_DEG": None, "AZIMUTH_DEG": None}


def play_once(api, rng):
    via = [VIA_XY * rng.choice([-1.0, 1.0]), VIA_XY * rng.choice([-1.0, 1.0]), VIA_Z]
    for attempt in range(MAX_ATTEMPTS):
        g = api.grasp_pose(api.cube(), tilt_deg=TILT_DEG, azimuth_deg=AZIMUTH_DEG, pregrasp_dist=PREGRASP, lift_height=LIFT)
        first = attempt == 0                     # a regrasp starts just above the block: shorter moves
        r = yield from api.move_to(g.pregrasp, dur_s=(REACH_S if first else RETRY_S) * RATE,
                                   via=via if first else None, tag="reach")
        yield from api.move_to(g.grasp, dur_s=(APPROACH_S if first else RETRY_S) * RATE, tag="approach")
        c = yield from api.close_gripper(pause_s=CLOSE_DELAY_S)
        yield from api.hold(HOLD_S * RATE)
        if c["success"]:
            yield from api.move_by(dz=CHECK_LIFT, dur_s=0.6 * RATE, tag="lift")
            if api.is_grasped():
                yield from api.move_to(g.lift, dur_s=LIFT_S * RATE, tag="lift")
                yield from api.hold(FINAL_S * RATE, tag="final")
                return {"success": api.is_grasped(), "status": "OK" if api.is_grasped() else "GRASP_LOST",
                        "attempts": attempt + 1}
        # missed or lost: open, back off, re-read the cube and try again
        yield from api.open_gripper(pause_s=0.1)
        yield from api.move_by(dz=RETREAT, dur_s=0.8 * RATE, tag="retreat")
    return {"success": False, "status": "GRASP_NOT_ESTABLISHED", "attempts": MAX_ATTEMPTS}
