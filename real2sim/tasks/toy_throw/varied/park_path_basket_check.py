"""Right-arm park move (home -> side_near, straight joint interpolation): fingertip height over each basket footprint.

The basket is 8.3 cm tall (rim) and 0.28 m wide; the right fingertips (TCP: link7 + R7 (0, 0, -0.1661), the fingertip
midpoint of common/arm_ik.py) and the gripper links must stay above the rim where they pass over a basket footprint.
Run in the container: /isaac-sim/python.sh real2sim/tasks/toy_throw/varied/park_path_basket_check.py
"""
import os, sys, numpy as np
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import throw_opt as T

PARK = np.array([-1.385, -1.112, 2.714, -1.317, -2.513, 1.073, 0.263])
RIM = 0.083
BASKETS = {"V0": (0.62, -0.20), "V1": (0.52, -0.30), "V2": (0.72, -0.30), "V3": (0.70, 0.00), "V4": (0.52, -0.05)}
a = T.Arm()
m, d = a.m, a.d
iq = np.array([m.joints[m.getJointId(f"arm_r_joint{i + 1}")].idx_q for i in range(7)])
HOME = a.q0[iq].copy()
f7 = m.getFrameId("arm_r_link7")
grip = [m.getFrameId(f"gripper_r_{p}") for p in ("rh_p12_rn_base", "rh_p12_rn_r1", "rh_p12_rn_r2", "rh_p12_rn_l1", "rh_p12_rn_l2")]


def pts(qr):
    q = a.q0.copy(); q[iq] = qr
    a._fk(q)
    M = d.oMf[f7]
    tcp = M.translation + M.rotation @ np.array([0.0, 0.0, -0.1661])
    return np.vstack([tcp[None], [d.oMf[g].translation for g in grip]])


P0 = pts(HOME)
print(f"home: right TCP {P0[0].round(3)} ({100 * (P0[0][2] - T.TABLE):.1f} cm above the table), gripper link z min "
      f"{100 * (P0[1:, 2].min() - T.TABLE):.1f} cm")


def check(path_fn, n=60, label=""):
    worst = {k: 9.0 for k in BASKETS}
    region = 9.0
    for s in np.linspace(0, 1, n):
        P = pts(path_fn(s))
        for k, (bx, by) in BASKETS.items():
            over = (np.abs(P[:, 0] - bx) < 0.14 + 0.03) & (np.abs(P[:, 1] - by) < 0.14 + 0.03)
            if over.any():
                worst[k] = min(worst[k], float(P[over, 2].min() - T.TABLE - RIM))
        over = (P[:, 0] > 0.45 - 0.17) & (P[:, 0] < 0.76 + 0.17) & (P[:, 1] > -0.45 - 0.17) & (P[:, 1] < 0.05 + 0.17)
        if over.any():
            region = min(region, float(P[over, 2].min() - T.TABLE - RIM))
    print(f"{label}: clearance above the basket rim where over a basket (+3 cm): "
          + ", ".join(f"{k} {100 * v:+.1f} cm" if v < 9 else f"{k} never over" for k, v in worst.items())
          + f"; whole basket region {100 * region:+.1f} cm")


check(lambda s: HOME + (PARK - HOME) * (0.5 - 0.5 * np.cos(np.pi * s)), label="straight joint move (current)")


# ---- a via pose: home -> via -> park (two cosine segments) that keeps >= 12 cm above the basket rim over the whole basket
# region, >= 15 cm from the torso / head, joints >= 0.25 rad inside; smallest via move wins
LO = np.array([m.lowerPositionLimit[i] for i in iq]); HI = np.array([m.upperPositionLimit[i] for i in iq])
HEAD = a.head


def seg_ok(q0, q1, n=40):
    worst_rim, worst_body = 9.0, 9.0
    for s in np.linspace(0, 1, n):
        q = q0 + (q1 - q0) * (0.5 - 0.5 * np.cos(np.pi * s))
        P = pts(q)
        over = (P[:, 0] > 0.45 - 0.17) & (P[:, 0] < 0.76 + 0.17) & (P[:, 1] > -0.45 - 0.17) & (P[:, 1] < 0.05 + 0.17)
        if over.any():
            worst_rim = min(worst_rim, float(P[over, 2].min() - T.TABLE - RIM))
        tab = P[:, 0] > 0.10
        if tab.any():
            worst_body = min(worst_body, float(P[tab, 2].min() - T.TABLE))
        hd = float(np.linalg.norm(P[:, None] - HEAD[None], axis=-1).min())
        tz = np.clip(P[:, 2], 0.40, 1.40)
        torso = float(np.sqrt((P[:, 0] + 0.05) ** 2 + P[:, 1] ** 2 + (P[:, 2] - tz) ** 2).min())
        worst_body = min(worst_body, hd, torso)
    return worst_rim, worst_body


rng = np.random.default_rng(1)
best = None
for k in range(30000):
    via = HOME + rng.normal(0, 0.35, 7) * np.array([1, 1, 0.5, 1, 0.5, 0.5, 0.3])
    if ((via - LO) < 0.25).any() or ((HI - via) < 0.25).any():
        continue
    r1, b1 = seg_ok(HOME, via, 20)
    if r1 < 0.12 or b1 < 0.12:
        continue
    r2, b2 = seg_ok(via, PARK, 20)
    if r2 < 0.12 or b2 < 0.12:
        continue
    mv = float(np.abs(via - HOME).max())
    if best is None or mv < best[0]:
        best = (mv, via, min(r1, r2), min(b1, b2))
if best is None:
    print("no via pose found")
else:
    mv, via, rim, body = best
    r1, b1 = seg_ok(HOME, via, 80); r2, b2 = seg_ok(via, PARK, 80)
    print(f"via {np.round(via, 3).tolist()} (move {mv:.2f} rad from home): above the basket rim >= {100 * min(r1, r2):.1f} cm "
          f"over the whole basket region, table/torso/head >= {100 * min(b1, b2):.1f} cm; right TCP at the via "
          f"{pts(via)[0].round(3).tolist()}")
