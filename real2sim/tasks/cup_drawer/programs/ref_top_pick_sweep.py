# Reference (HIDDEN from agents), v2 layout (user photo 2026-11-12): the drawer unit stands sideways at the left table
# edge close to the robot and the bead-filled cup starts ON TOP of the unit. The left arm reaches up, side-grasps the cup
# from the robot's side (the palm stays outside the unit's footprint, only the fingers reach over the top), lifts it,
# pulls it back clear of the unit, comes down, turns the hand to the sweep yaw and closes the open MIDDLE drawer by
# sweeping the wrist / lower forearm (arm link 7) against its front, holding the cup upright the whole time
# (ref_side_sweep.py's sweep).
GRASP_PSI = 0.0      # approach yaw at the grasp (0 = from the robot side, +x)
GRASP_H = 0.036      # m up the cup: cup_basket's right-hand BODY_H, the solid grip band (0.025-0.050)
DOWN_DEG = 25.0      # approach tilted down toward the cup (fingertips stay above the unit's top)
PREGRASP = 0.08
HOVER = 0.10         # reach a point this far above the pregrasp first
LIFT = 0.05          # lift the cup off the unit's top
SIDE_Y = 0.15        # carry the cup sideways to this y (toward the robot's centre, clear of the open drawer) before coming down
TURN_S = 2.5         # s, turn the hand about the vertical in place
DOWN_S = 3.0         # s, then lower the cup
CARRY_DZ = 0.20      # TCP height above the table while coming down / turning
PSI = -45.0          # sweep approach yaw
CZ = 0.28            # contact (wrist) height above the table during the sweep (middle front panel 0.222-0.347)
CX_OFF = 0.01        # contact x relative to the unit centre (0.46 at unit x 0.45 worked)
ARM_R = 0.055
STANDOFF = 0.04
OVERPUSH = 0.008
PUSH_SPEED = 0.06
SHUT = 0.006         # m: stop re-pushing below this opening (the success rule allows 1 cm)


def turn(api, q, from_deg, to_deg):
    """Rotate a hand orientation about the vertical (an upright held cup stays upright)."""
    a = [math.cos(math.radians(from_deg)), math.sin(math.radians(from_deg)), 0.0]
    b = [math.cos(math.radians(to_deg)), math.sin(math.radians(to_deg)), 0.0]
    return api.compose(api.rotation_between(a, b), q)


def play_once(api, rng):
    log = []
    cup = api.cube()
    tz = api.table_top()
    unit = api.part("unit")
    yield from api.open_gripper()
    g = api.side_grasp_pose(cup, GRASP_H, azimuth_deg=GRASP_PSI + 180.0, down_deg=DOWN_DEG, pregrasp_dist=PREGRASP)
    # up first (above the open drawer), then over to above the pregrasp, then down to it
    t = api.tcp()
    up = np.array([t.pos[0], t.pos[1], max(t.pos[2], g.pregrasp.pos[2] + HOVER)])
    yield from api.move_to(api.pose(up, t.quat), dur_s=1.5, tag="reach")
    yield from api.move_to(api.pose(g.pregrasp.pos + np.array([0.0, 0.0, HOVER]), g.pregrasp.quat), dur_s=2.0, tag="reach")
    yield from api.move_to(g.pregrasp, dur_s=1.0, tag="reach")
    r = yield from api.move_to(g.grasp, dur_s=1.2, tag="approach")
    log.append(("approach", r["status"], r["err_mm"]))
    c = yield from api.close_gripper(pause_s=0.15, ramp_s=0.6)          # cup_basket right hand: pause 0.15, ramp 0.6
    log.append(("grasp", c["status"], round(api.finger_q(), 3)))
    t = api.tcp()
    yield from api.move_to(api.pose(t.pos + np.array([0.0, 0.0, LIFT]), t.quat), dur_s=1.0, tag="lift")
    t = api.tcp()
    r = yield from api.move_to(api.pose(np.array([t.pos[0], SIDE_Y, t.pos[2]]), t.quat), dur_s=1.8, tag="move")
    log.append(("side", r["status"], r["err_mm"]))
    # come down clear of the unit and turn to the sweep yaw
    t = api.tcp()
    q_sweep = turn(api, t.quat, GRASP_PSI, PSI)
    # turn in place first, then lower: a combined fast turn + 45 cm drop swung the cup 30-70 deg in the grip
    yield from api.move_to(api.pose(t.pos, q_sweep), dur_s=TURN_S, tag="move")
    r = yield from api.move_to(api.pose(np.array([t.pos[0], SIDE_Y, tz + CARRY_DZ]), q_sweep), dur_s=DOWN_S, tag="move")
    log.append(("down", r["status"], r["err_mm"]))
    # sweep: the contact link relative to the TCP (hand orientation fixed from here on)
    t = api.tcp()
    d = api.part("link7").pos - t.pos
    f = api.part("drawer_front")
    out = api.rotate(f.quat, [1.0, 0.0, 0.0]); out[2] = 0.0; out = out / np.linalg.norm(out)
    cx = unit.pos[0] + CX_OFF
    c0 = np.array([cx, f.pos[1], tz + CZ]) + out * (ARM_R + STANDOFF)
    c0[0] = cx
    r = yield from api.move_to(api.pose(c0 - d, t.quat), dur_s=2.0, tag="move")
    log.append(("to_start", r["status"], r["err_mm"]))
    for k in range(3):
        f = api.part("drawer_front")
        opening = float(api.value("drawer_open")[1])
        if opening < SHUT and k > 0:
            break
        now = api.tcp()
        shut_contact = f.pos - out * opening + out * ARM_R
        goal = np.array([cx, shut_contact[1], tz + CZ]) - out * OVERPUSH - d
        dist = float(np.linalg.norm(goal - now.pos))
        r = yield from api.move_to(api.pose(goal, t.quat), dur_s=max(0.8, dist / PUSH_SPEED), tag="final", extra_s=0.8)
        log.append(("sweep", k, r["status"], r["err_mm"], round(float(api.value("drawer_open")[1]), 4)))
    now = api.tcp()
    yield from api.move_to(api.pose(now.pos + out * 0.04, t.quat), dur_s=0.8, tag="retreat", extra_s=0.3)
    yield from api.hold(0.3)
    return {"status": "OK", "success": float(api.value("drawer_open")[1]) < 0.01, "steps": log,
            "beads_in": int(api.value("beads_in")[0])}
