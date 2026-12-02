# Reference (HIDDEN from the agents): push the bottom drawer's front strip shut with the closed fingertips, the hand
# tilted PITCH_DEG down from horizontal and swung YAW_DEG toward the robot's right (the left arm comes in from its side).
# PITCH 0 / YAW 0 = close_ref_fwd.py; PITCH 90 = close_ref_down.py's hand direction.
TIP = 0.040          # pads extend this far past the TCP along the approach axis
FRONT = 0.003        # fingertips this far in front of the strip's face at contact
GAP = 0.04           # stand-off before the push
RISE = 0.06          # come in this much higher
OVERSHOOT = 0.004
PUSH_SPEED = 0.10    # m/s
PITCH_DEG = 45.0
YAW_DEG = 0.0


def play_once(api, rng):
    f = api.part("drawer_front")
    out = api.rotate(f.quat, [1.0, 0.0, 0.0])            # out of the drawer, toward the robot
    opening = float(api.value("drawer_open")[2])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, out)                             # the robot's right when facing the unit
    yw, pt = math.radians(YAW_DEG), math.radians(PITCH_DEG)
    horiz = -out * math.cos(yw) + right * math.sin(yw)
    approach = horiz * math.cos(pt) - up * math.sin(pt)
    yield from api.set_gripper(api.grip_close, dur_s=0.5)
    tcp = f.pos + out * FRONT - approach * TIP
    yield from api.move_to(api.pose_from_axes(tcp + out * GAP + up * RISE, approach, right), dur_s=1.5, tag="reach")
    yield from api.move_to(api.pose_from_axes(tcp + out * 0.005, approach, right), dur_s=0.8, tag="approach")
    goal = tcp - out * (opening + OVERSHOOT)
    yield from api.move_to(api.pose_from_axes(goal, approach, right), dur_s=max(0.6, (opening + OVERSHOOT) / PUSH_SPEED),
                           tag="final", extra_s=0.7)
    yield from api.move_to(api.pose_from_axes(goal + out * 0.05 + up * 0.05, approach, right), dur_s=0.8, tag="retreat",
                           extra_s=0.5)
    return {"success": float(api.value("drawer_open")[2]) < 0.01, "status": "OK"}
