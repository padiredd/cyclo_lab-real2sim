# Reference (HIDDEN from agents): runner check only. Side grasp around the cup's lowest part, as cup_drawer's
# ref_side_sweep.py does it (hover above the pre-grasp, 35 deg down, pads on the solid band at 3.8 cm), written against
# the NeutralCupAPI.
GRASP_H = 0.038      # m up the cup's axis
YAW = -20.0          # deg, direction the fingers point in the horizontal plane (0 = straight forward, +x)
DOWN = 35.0          # deg, fingers tilted down
PREGRASP = 0.08
HOVER = 0.12
PAD_CENTRE = 0.02    # m, pad mid-span past the TCP
CLOSE_Q = 0.50
LIFT = 0.10


def play_once(api, rng):
    cup = api.cup()
    up = api.rotate(cup.quat, [0.0, 0.0, 1.0])
    y, d = math.radians(YAW), math.radians(DOWN)
    a = np.array([math.cos(y) * math.cos(d), math.sin(y) * math.cos(d), -math.sin(d)])
    closing = np.cross(a, up)
    grasp = api.pose_from_axes(cup.pos + up * GRASP_H - a * PAD_CENTRE, a, closing)
    pre = api.pose(grasp.pos - a * PREGRASP, grasp.quat)
    yield from api.move_to(api.pose(pre.pos + np.array([0.0, 0.0, HOVER]), pre.quat), dur_s=2.5)
    yield from api.move_to(pre, dur_s=1.0)
    r = yield from api.move_to(grasp, dur_s=1.2)
    api.log("at grasp:", r["status"], r["err_mm"])
    c = yield from api.set_gripper(CLOSE_Q, dur_s=0.5)
    api.log("closed to", c["finger_q"])
    yield from api.move_by(dz=LIFT, dur_s=1.2)
    return {"lifted_cm": round((api.cup().z - api.table_top()) * 100, 1)}
