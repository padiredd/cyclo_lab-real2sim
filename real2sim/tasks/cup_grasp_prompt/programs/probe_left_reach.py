# Reach probe (HIDDEN from agents): can the left hand get to a "from the left" side-grasp pose at all?
# The cup is parked elsewhere (run with --cup_x 0.40 0.40 --cup_y -0.30 -0.30); for an imaginary cup at a random spot of
# the task's area the hand visits hover -> pre-grasp -> grasp for every combination below and logs how close it got.
AZS = (-90.0, -60.0)          # deg, direction the fingers point (0 = forward +x, -90 = toward the robot's right = FROM THE LEFT)
DOWNS = (0.0, 25.0, 45.0)     # deg, fingers tilted below horizontal
HEIGHTS = (0.038, 0.08)       # m above the table: the cup's bottom band, the cup's middle
PAD_CENTRE = 0.02


def play_once(api, rng):
    cx, cy = rng.uniform(0.46, 0.54), rng.uniform(0.14, 0.26)
    base = np.array([cx, cy, api.table_top()])
    up = np.array([0.0, 0.0, 1.0])
    api.log("cup", round(cx, 3), round(cy, 3))
    for az in AZS:
        for dn in DOWNS:
            for h in HEIGHTS:
                y, d = math.radians(az), math.radians(dn)
                a = np.array([math.cos(y) * math.cos(d), math.sin(y) * math.cos(d), -math.sin(d)])
                g = base + up * h - a * PAD_CENTRE
                grasp = api.pose_from_axes(g, a, np.cross(a, up))
                pre = api.pose(g - a * 0.10, grasp.quat)
                hover = api.pose(pre.pos + up * 0.12, grasp.quat)
                r0 = yield from api.move_to(hover, dur_s=2.0)
                r1 = yield from api.move_to(pre, dur_s=1.2)
                r2 = yield from api.move_to(grasp, dur_s=1.0)
                api.log(az, dn, h, "hover", r0["err_mm"], r0["err_deg"], "pre", r1["err_mm"], r1["err_deg"],
                        "grasp", r2["err_mm"], r2["err_deg"])
                yield from api.move_to(hover, dur_s=1.2)
    return {"done": True}
