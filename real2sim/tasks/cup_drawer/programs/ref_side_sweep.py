# Reference (HIDDEN from agents): pick the bead-filled cup with a side grasp, keep it upright, and close the open MIDDLE
# drawer by sweeping the lower forearm / wrist (arm link 7, CONTACT) against its front: the whole arm translates
# outward (+y here: into the unit, -out) with the hand orientation fixed, so the cup stays upright and in front of the
# drawer while the forearm pushes. From the reach search (reach/): side grasp, approach yaw -45 deg, link6-7 on the
# shut front.
PSI = -45.0          # SWEEP approach yaw (deg from +x): fingers point forward and to the robot's right
GRASP_PSI = -20.0    # approach yaw at the GRASP (0 = straight forward, the arm's easy direction at cup height)
GRASP_H = 0.038      # m up the cup: the handover cup's solid grip band (0.025-0.050), squeezed as in cup_basket
DOWN_DEG = 35.0      # approach tilted down toward the cup so the lower finger clears the table
PREGRASP = 0.08
HOVER = 0.12         # m: reach a point this far above the pregrasp first, then drop straight down
CZ = 0.28            # contact point (wrist) height above the table during the sweep (middle front panel: 0.222-0.347)
CX = 0.46            # x where the wrist meets the drawer front (0.38 stalls 1.5 cm short; 0.46 shuts it)
ARM_R = 0.055        # arm radius at the contact
STANDOFF = 0.04      # contact this far in front of the drawer front before the sweep
OVERPUSH = 0.008
PUSH_SPEED = 0.06    # m/s
CONTACT = "link7"


def play_once(api, rng):
    cup = api.cube()
    g = api.side_grasp_pose(cup, GRASP_H, azimuth_deg=GRASP_PSI + 180.0, down_deg=DOWN_DEG, pregrasp_dist=PREGRASP)
    yield from api.open_gripper()                       # to the wide open command (the start is narrower)
    hi = api.pose(g.pregrasp.pos + np.array([0.0, 0.0, HOVER]), g.pregrasp.quat)
    yield from api.move_to(hi, dur_s=2.5, tag="reach")                  # above and behind the cup: no sweep over its rim
    yield from api.move_to(g.pregrasp, dur_s=1.0, tag="reach")
    yield from api.move_to(g.grasp, dur_s=1.2, tag="approach")
    c = yield from api.close_gripper(pause_s=0.1, ramp_s=0.4)
    api_log = [("grasp", c["status"], round(api.finger_q(), 3))]
    t = api.tcp()
    yield from api.move_to(api.pose(t.pos + np.array([0.0, 0.0, 0.10]), t.quat), dur_s=1.2, tag="lift")
    # turn the hand about the vertical (the cup stays upright) to the sweep yaw
    t = api.tcp()
    q_sweep = api.compose(api.rotation_between([math.cos(math.radians(GRASP_PSI)), math.sin(math.radians(GRASP_PSI)), 0.0],
                                               [math.cos(math.radians(PSI)), math.sin(math.radians(PSI)), 0.0]), t.quat)
    yield from api.move_to(api.pose(t.pos, q_sweep), dur_s=1.2, tag="move")
    # where is the contact link relative to the TCP (the hand orientation stays fixed from here on)
    t = api.tcp()
    d = api.part(CONTACT).pos - t.pos
    f = api.part("drawer_front")
    out = api.rotate(f.quat, [1.0, 0.0, 0.0]); out[2] = 0.0; out = out / np.linalg.norm(out)
    opening = float(api.value("drawer_open")[1])
    tz = api.table_top()
    c0 = np.array([CX, f.pos[1], tz + CZ]) + out * (ARM_R + STANDOFF)
    c0[0] = CX
    start = c0 - d
    r = yield from api.move_to(api.pose(start, t.quat), dur_s=2.5, tag="move")
    api_log.append(("to_start", r["status"], r["err_mm"]))
    for k in range(3):
        f = api.part("drawer_front")
        opening = float(api.value("drawer_open")[1])
        if opening < 0.004 and k > 0:
            break
        now = api.tcp()
        # contact point must end ARM_R in front of the shut front
        shut_y_contact = f.pos - out * opening + out * ARM_R
        goal_c = np.array([CX, shut_y_contact[1], tz + CZ]) - out * OVERPUSH
        goal = goal_c - d
        dist = float(np.linalg.norm(goal - now.pos))
        r = yield from api.move_to(api.pose(goal, t.quat), dur_s=max(0.8, dist / PUSH_SPEED), tag="final", extra_s=0.8)
        api_log.append(("sweep", k, r["status"], r["err_mm"], round(float(api.value("drawer_open")[1]), 4)))
    now = api.tcp()
    yield from api.move_to(api.pose(now.pos + out * 0.04, t.quat), dur_s=0.8, tag="retreat", extra_s=0.3)
    yield from api.hold(0.3)
    return {"status": "OK", "success": float(api.value("drawer_open")[1]) < 0.01, "steps": api_log,
            "beads_in": int(api.value("beads_in")[0])}
