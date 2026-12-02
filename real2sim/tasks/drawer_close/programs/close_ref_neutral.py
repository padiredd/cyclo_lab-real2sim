# Reference (HIDDEN from the agents): close_ref_tilt.py (pitch 20, yaw 25) written against the agents' NeutralAPI, to
# test the kit end to end (dry run, --neutral trials).
TIP = 0.040
FRONT = 0.003
GAP = 0.04
RISE = 0.06
OVERSHOOT = 0.004
PUSH_SPEED = 0.10
PITCH_DEG = 20.0
YAW_DEG = 25.0


def play_once(api, rng):
    f = api.drawer_front()
    out = api.rotate(f.quat, [1.0, 0.0, 0.0])
    opening = float(api.drawer_open()[2])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, out)
    yw, pt = math.radians(YAW_DEG), math.radians(PITCH_DEG)
    approach = (-out * math.cos(yw) + right * math.sin(yw)) * math.cos(pt) - up * math.sin(pt)
    yield from api.close_gripper()
    tcp = f.pos + out * FRONT - approach * TIP
    yield from api.move_to(api.pose_from_axes(tcp + out * GAP + up * RISE, approach, right), dur_s=1.5)
    yield from api.move_to(api.pose_from_axes(tcp + out * 0.005, approach, right), dur_s=0.8)
    goal = tcp - out * (opening + OVERSHOOT)
    r = yield from api.move_to(api.pose_from_axes(goal, approach, right), dur_s=max(0.6, (opening + OVERSHOOT) / PUSH_SPEED))
    api.log("push", r["status"], "open now", round(float(api.drawer_open()[2]), 4))
    yield from api.move_to(api.pose_from_axes(goal + out * 0.05 + up * 0.05, approach, right), dur_s=0.8)
    return {"closed": float(api.drawer_open()[2]) < 0.01}
