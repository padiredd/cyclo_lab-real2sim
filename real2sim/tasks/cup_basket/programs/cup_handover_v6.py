"""Cup-to-basket handover v6 (2026-11-04) = v5 with the two residual failure modes of cup_v5_test24 (17/24, median 445 ticks) fixed:
  PINCH  3 GRASP_LOST (cup slid out of the rim pinch during the carry) + 1 tipped + 1 missed: the firm close ramp goes back to v3's
         0.5 s (the 1.0 s ramp dragged the cup 3-57 mm across the table while one pad led), the carry is 2.8 s (was 2.4; the
         handover point is 8 cm further than v3's) after a 0.2 s pause that lets the hanging cup settle before it moves.
  PLACE  2 NOT_ON_TRAY: after the release the lift path bowed 5-7 cm sideways (joint lag near the reach limit) and a pad dragged
         the cup's rim up 11 mm, tipping it. Now the hand must be RETREAT_CLEAR = 0.11 m (was 0.085) behind the cup axis before it
         lifts; a short back-off is continued diagonally toward the robot's centre (-x, +y: reachable where straight back was not),
         then a 0.3 s pause and a 1.6 s lift (v5: 0.2 s / 1.3 s, which brought v3's "bowed path" knock-over back).

v5 text follows.
Cup-to-basket handover v5 (2026-11-04) = v4 made FASTER and with its two failure modes fixed (README change log 2026-11-04,
cup_v4_test10: 6/10, 542-604 ticks; ticks by phase measured from obs.npz):
  SPEED  shorter moves everywhere (reach 3.0 -> 2.2 s, approaches 1.5 -> 1.0, carries 3.0 -> 2.4, lower 1.5 -> 1.2, retreats
         and the homing 1.8/2.0/1.5/1.0 -> 1.3/1.6/1.2/0.8 s), the pinch's first close stage is a plain 0.3 s ramp (no 0.7 s
         finger wait), settle 0.6 -> 0.4 s. Target ~400 ticks (27 s, the real demos' median is 28 s) instead of ~550.
  PINCH  the hand descends fully open to the SAME pose as v3 (not 18.5 mm deeper as v4): the uncompensated first stage then
         advances the pad tips those 18.5 mm down to v3's depth. PINCH_DEPTH band 0.016-0.026 -> 0.015-0.022: both v4 pinch
         failures (CUP_TIPPED, GRASP_LOST) were the two deepest draws (0.024, 0.025).
  PLACE  both NOT_ON_TRAY cases: the place point had been pulled toward the robot (x 0.38) by the "unreachable" rule, the
         12 cm back-off along -x then fell 5-11 cm short (NOT_CONVERGED) and the lift with the 95 mm open pads around the cup
         caught its 89 mm rim. Now: PLACE_DX band -0.045..-0.015 -> -0.02..0.005, the unreachable rule pulls the place point
         toward the robot's CENTRE (+y) instead of toward the robot, and the retreat is closed-loop: back off, measure the
         horizontal TCP-to-cup-axis distance, retry the back-off once if < RETREAT_CLEAR, only then lift.

v4 text follows.
Cup-to-basket handover v4 (2026-11-04) = v3 with the user's three real-rollout fixes (README change log 2026-11-04):
  1. The LEFT hand descends over the rim FULLY OPEN (0.157, 95 mm); the pre-shape (0.80, ~35 mm gap) happens only once the
     pads straddle the wall, as the first stage of a two-stage close (quick 0.157 -> 0.80 with no contact, then the slow firm
     close). v3 pre-closed 8 cm above the rim, which the DP copied as a premature close.
  2. Handover point moved toward the RIGHT shoulder and raised (left TCP y 0.09 -> 0.01, z +0.33 -> +0.36) so the right hand
     makes a short approach instead of reaching across the centre line.
  3. The right close is still EXECUTED at 0.50 (no penetration of the rigid cup) but the collector RECORDS it as 0.70
     (--grip_rec_r 0.70, the real robot's maximum; the real cup flexes). Nothing else changed from v3.

v3 text follows.
Cup-to-basket handover v3 (2026-11-03) = v2 for the MEASURED cup (6.25 in tall, 3.5 in top, 2 3/8 in bottom cone,
cup_handover.usda), a firmer right grasp and arm-to-arm clearance (README change log 2026-11-03). v2 kept unchanged.

v2 (2026-11-02): one coherent procedure, written from the real demos' phases (README section 1,
analysis/real_ep0_*.png) and every sim finding of v0/v1 (README change log), instead of patches on v0.

Phases (real ep 0 timing in brackets):
  1 LEFT PINCH [0-4 s]   reach above the cup's near rim with the fingers PRE-CLOSED (~35 mm gap: both pads reach the
                         12 mm collider wall together; a 95 mm open close shoves the 35 g cup away), descend, close firmly
                         (collector --grip_exec_l executes 1.40, records 1.14 = the real value), lift 4 cm. Check: the cup
                         rose with the hand. One retry (open, back off, re-read the cup) if it did not; the cup tipped
                         over = fail.
  2 CARRY [4-6 s]        left brings the hanging cup to the real handover pose (TCP ~0.50, 0.09, +0.33; the cup hangs
                         tilted toward the right hand), right moves to its pre-pose at the same time. Wait for the
                         swing to die out.
  3 RIGHT GRASP [6-8 s]  right comes in from the right, approach = the real direction made square to the cup axis, pads
                         at BODY_H near the cup's bottom (a straight collider band there; the real right hand closes to
                         0.53 = this width), close to 0.45 (GRIP_CLOSE['r']: the fingers stop ON the
                         cup surface; 0.60 squeezed them 4-8 mm into the rigid cup).
  4 RELEASE [9 s]        left opens and backs up/away while the right holds still. Check: the cup stays with the right.
  5 RIGHT CARRY [10-15 s] right lifts, turns the cup upright, carries it above the basket centre. The hand->cup transform is
                         re-measured after every move (the cup settles in the pads), and the hand is corrected in closed
                         loop until the cup is centred over the basket.
  6 PLACE [15-17 s]      lower the cup to PLACE_H above the basket top, open, retreat up; both arms go home.
Finger joint values are NOT used as grasp checks (a good rim pinch reads ~1.10 like an empty close; a held cup at a deep
close reads like an empty one too): every check is "does the cup move with the hand".
"""

CUP_H = 0.15875           # m, cup height (6.25 in, user 2026-11-03; v2: 0.1397)
RIM_R = 0.0445            # m, rim radius
WALL = 0.012              # m, collider wall (geometry.CUP_HOLLOW_WALL)
# ---- left pinch
PINCH_SIDE_DEG = 180.0    # near side of the rim (-x): the pinch hinge axis is x, so the cup swings in y-z, across the right pads
PINCH_TILT = 15.0         # deg from vertical, toward PINCH_AZ (real ~23)
PINCH_AZ = -90.0
PINCH_DEPTH = 0.020       # m, pad tips below the rim
PRESHAPE = 0.80           # first close stage AT THE RIM (~35 mm pad gap), v4: no longer applied during the descent
PRESHAPE_RAMP_S = 0.3     # s, quick first stage (no contact: the wall is 12 mm, the hand is centred within +-11 mm)
GRIP_OPEN = 0.157         # the collector's open command; the descent happens at this opening
# pad-centre advance along the approach axis vs gripper joint (cap/skills.py PAD_ADVANCE); programs cannot import
PAD_ADVANCE_Q = (0.157, 0.258, 0.600, 0.900, 1.100)
PAD_ADVANCE_M = (0.0085, 0.0125, 0.0235, 0.0285, 0.0300)
PINCH_RAMP_S = 0.5        # v6: back to v3 (a 1.0 s ramp dragged the cup across the table)
PREGRASP = 0.08
LIFT = 0.04
# ---- carry / handover (analysis/real_key_poses.json)
HAND_L = (0.50, 0.01, 0.36)              # v4: left TCP at the handover moved 8 cm toward the right shoulder, 3 cm higher (v3: 0.50, 0.09, 0.33)
HAND_L_APPROACH = (0.07, -0.86, -0.51)
R_PRE = (0.52, -0.22, 0.32)
R_PRE_APPROACH = (0.0, 1.0, -0.3)
R_APPROACH = (0.20, 0.76, -0.62)         # real right approach at the handover (made square to the cup axis)
BODY_H = 0.036            # m up the cup axis where the right pads close (collider band 0.025-0.050)
R_PREGRASP = 0.06
R_RAMP_S = 0.6
SETTLE_S = 0.4            # s, let the hanging cup stop swinging before the right reads its pose
# ---- release / place
L_AWAY = (0.40, 0.30, 0.30)
PLACE_H = 0.012           # m, cup bottom above the basket top when the fingers open
ABOVE = 0.10              # m, approach height above the place point
RETREAT_BACK = 0.12       # m, slide the opened hand back out of the cup before lifting (v3: 0.09 -> 0.12)
RETREAT_CLEAR = 0.11      # m, v5: horizontal TCP-to-cup-axis distance that puts the open pad tips (TCP + 3 cm) clear of the 4.5 cm rim radius before the lift
RIM_CLEAR = 0.06          # m, v3: the right TCP rises to this height above the placed cup's rim before it goes home
PLACE_TOL = 0.010         # m, closed-loop xy tolerance of the cup over the place point
PLACE_DX = -0.01          # m, place point offset from the basket centre (world): toward the robot and the middle, as the real
PLACE_DY = 0.055          #    releases (right TCP x 0.47-0.52, y -0.33..-0.39 = the basket's near-left part)
PLACE_MAX_OFF = 0.065     # m, keeps the cup >= 2.5 cm inside the 24.5 cm basket top
PLACE_YAW = 0.0           # deg, direction of the right hand's approach at the place (0 = +x, forward, the real release)
L_HOME = (0.42, 0.33, 0.22)
R_HOME = (0.42, -0.33, 0.22)
# ---- timing
REACH_S = 2.2
APPROACH_S = 1.0
CARRY_S = 2.8
RIGHT_S = 1.0
LOWER_S = 1.2
RATE = 1.0

PARAMS = {"PINCH_TILT": {"dist": "uniform", "lo": 8.0, "hi": 22.0},
          "PINCH_AZ": {"dist": "uniform", "lo": -98.0, "hi": -82.0},
          "PINCH_DEPTH": {"dist": "uniform", "lo": 0.015, "hi": 0.022},
          "PRESHAPE": {"dist": "uniform", "lo": 0.74, "hi": 0.84},
          "BODY_H": {"dist": "uniform", "lo": 0.031, "hi": 0.041},
          "PLACE_H": {"dist": "uniform", "lo": 0.008, "hi": 0.018},
          "RATE": {"dist": "uniform", "lo": 0.9, "hi": 1.2},
          "PLACE_DX": {"dist": "uniform", "lo": -0.02, "hi": 0.005},
          "PLACE_DY": {"dist": "uniform", "lo": 0.045, "hi": 0.065},
          "PLACE_YAW": {"dist": "uniform", "lo": -15.0, "hi": 15.0},
          "PREGRASP": None, "PINCH_SIDE_DEG": None}



def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def place_quat(R, cup):
    """The cup upright, spun about its (vertical) axis so the right hand's approach points along PLACE_YAW in the horizontal
    plane (needs a fresh R.grab_transform())."""
    q0 = R.upright_quat(cup)
    a = R.axes(R.hand_pose_for_object(cup.pos, q0))[0]
    d = math.radians(PLACE_YAW) - math.atan2(a[1], a[0])
    return qmul(np.array([math.cos(d / 2), 0.0, 0.0, math.sin(d / 2)]), q0)


def pad_adv(q):
    return float(np.interp(q, PAD_ADVANCE_Q, PAD_ADVANCE_M))


def tilt_deg(cup):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(cup.up()[2])))))


def cup_with(api, arm, point_h, max_dist, min_z):
    """The cup is off the table (bottom above min_z) and the point point_h up its axis is within max_dist of arm's TCP."""
    c, t = api.cup(), arm.tcp()
    return bool(c.pos[2] > min_z and np.linalg.norm(c.pos + c.up() * point_h - t.pos) < max_dist)


def left_pinch(api, L, tt, rng):
    """Phase 1 with one retry. -> status string ("OK" or a failure)."""
    for attempt in range(2):
        cup = api.cup()
        if tilt_deg(cup) > 20.0:
            return "CUP_TIPPED"
        g = L.pinch_rim_pose(cup, CUP_H, RIM_R, side_deg=PINCH_SIDE_DEG, tilt_deg=PINCH_TILT, azimuth_deg=PINCH_AZ,
                             depth=PINCH_DEPTH, pregrasp_dist=PREGRASP, wall_thickness=WALL)
        # v5: descend FULLY OPEN to v3's pinch pose (planned for pads at PRESHAPE: open pads sit 18.5 mm higher); stage 1 at the
        # rim ramps 0.157 -> PRESHAPE in 0.3 s uncompensated, which advances the pad tips down to the planned depth without
        # touching the wall (35 mm gap vs 12 mm wall); stage 2 is the slow, compensated firm pinch.
        yield from L.move_to(g.pregrasp, dur_s=(REACH_S if attempt == 0 else 1.0) * RATE, tag="reach")
        yield from L.move_to(g.grasp, dur_s=APPROACH_S * RATE, tag="approach")
        yield from L.hold(rng.uniform(0.1, 0.3), tag="close")
        yield from L.set_gripper(PRESHAPE, dur_s=PRESHAPE_RAMP_S, tag="close")
        yield from L.close_gripper(pause_s=0.0, ramp_s=PINCH_RAMP_S)
        yield from L.hold(0.2)
        yield from L.move_by(dz=LIFT, dur_s=0.6 * RATE, tag="lift")
        if cup_with(api, L, CUP_H, 0.06, tt + 0.02):
            yield from L.hold(0.2)                                    # v6: let the hanging cup settle before the carry
            return "OK"
        yield from L.open_gripper(pause_s=0.1)                        # missed: open, back off, look again
        yield from L.move_by(dz=0.08, dur_s=0.6 * RATE, tag="retreat")
        yield from L.hold(0.3)
    return "PINCH_FAILED"


def play_once(api, rng):
    L, R = api.l, api.r
    tt = L.table_top()
    start_l, start_r = L.tcp(), R.tcp()           # both arms return to their start poses at the end (the real demos)
    up = lambda p: [p[0], p[1], tt + p[2]]
    # 1 left pinch
    st = yield from left_pinch(api, L, tt, rng)
    if st != "OK":
        return {"success": False, "status": st}
    # 2 carry to the handover pose; right to its pre-pose
    hand_l = L.pose_from_axes(up(HAND_L), HAND_L_APPROACH)
    pre_r = R.pose_from_axes(up(R_PRE), R_PRE_APPROACH)
    yield from api.both(L.move_to(hand_l, dur_s=CARRY_S * RATE, tag="move"), R.move_to(pre_r, dur_s=CARRY_S * RATE, tag="reach"))
    yield from L.hold(SETTLE_S)
    if not cup_with(api, L, CUP_H, 0.06, tt + 0.10):
        return {"success": False, "status": "GRASP_LOST", "arm": "l"}
    # 3 right grasp, square to the hanging cup's axis
    cup = api.cup()
    u = cup.up()
    a = np.asarray(R_APPROACH, float); a = a - np.dot(a, u) * u; a = a / np.linalg.norm(a)
    s = R.side_grasp_pose(cup, BODY_H, approach=a, pregrasp_dist=R_PREGRASP)
    yield from R.move_to(s.pregrasp, dur_s=APPROACH_S * RATE, tag="approach")
    yield from R.move_to(s.grasp, dur_s=APPROACH_S * RATE, tag="approach")
    yield from R.close_gripper(pause_s=0.15, ramp_s=R_RAMP_S)
    yield from R.hold(0.2)
    # 4 left releases and backs off; the right holds still
    yield from L.open_gripper(pause_s=0.15)
    yield from L.move_by(dz=0.05, dur_s=0.5 * RATE, tag="retreat")
    away = L.pose_from_axes(up(L_AWAY), [0.0, 0.0, -1.0])
    yield from api.both(L.move_to(away, dur_s=1.0 * RATE, tag="retreat"), R.hold(1.0))
    if not cup_with(api, R, BODY_H, 0.08, tt + 0.10):
        return {"success": False, "status": "HANDOVER_FAILED"}
    # 5 right: lift, carry above the basket with the cup upright and the hand BEHIND it pointing forward (the real release:
    #   TCP ~(0.47, -0.33, +0.16), approach (1, 0, 0)); v2.0 righted the cup by the smallest rotation, which left the hand
    #   beside the cup pointing +y with the wrist out over the basket's far side: out of reach (moves 8-15 cm short, the cup
    #   released ~12 cm above the basket). The cup is round, so spinning it about its own axis costs nothing.
    yield from R.move_by(dz=0.03, dur_s=0.6 * RATE, tag="lift")
    yield from R.hold(0.2)
    top = api.tray().pos.copy()                                   # basket top centre (the flipped tray's origin)
    off = np.array([PLACE_DX, PLACE_DY])
    for k in range(4):                                            # carry, then closed-loop centring; pull toward the robot if unreachable
        above = np.array([top[0] + off[0], top[1] + off[1], top[2] + PLACE_H + ABOVE])
        R.grab_transform()
        r = yield from R.move_to(R.hand_pose_for_object(above, place_quat(R, api.cup())), dur_s=(CARRY_S if k == 0 else 0.8) * RATE, tag="carry")
        yield from R.hold(0.2)
        if np.linalg.norm(api.cup().pos[:2] - above[:2]) < PLACE_TOL:
            break
        if not r["success"]:
            off = off + np.array([-0.005, 0.025])      # v5: toward the robot's centre, not toward the robot
            off = off * min(1.0, PLACE_MAX_OFF / max(np.linalg.norm(off), 1e-6))
    # 6 lower in closed loop until the cup bottom is just above the basket top (never drop it from height), release, home
    for k in range(3):
        R.grab_transform()
        tgt = np.array([above[0], above[1], top[2] + PLACE_H])
        yield from R.move_to(R.hand_pose_for_object(tgt, place_quat(R, api.cup())), dur_s=(LOWER_S if k == 0 else 0.7) * RATE, tag="lower")
        if api.cup().pos[2] - top[2] < PLACE_H + 0.012:
            break
    if api.cup().pos[2] - top[2] > 0.035:
        return {"success": False, "status": "PLACE_UNREACHABLE", "cup_above_basket_m": round(float(api.cup().pos[2] - top[2]), 3)}
    yield from R.hold(0.15)
    yield from R.open_gripper(pause_s=0.1)
    # retreat: slide the open fingers back OUT of the cup along the hand's own axis first, then up, then home (v2.1 lifted
    # straight up with the pads still around the cup and then swept home through it: placed cups were knocked over/off)
    t = R.tcp(); a = R.axes(t)[0]
    yield from R.move_to(R.pose_from_axes(t.pos - RETREAT_BACK * a, a), dur_s=0.8 * RATE, tag="retreat")
    # v5: lift only once the open pads are clear of the rim; a short back-off (reach limit) is retried once along the same axis
    for _ in range(2):
        t = R.tcp(); c = api.cup()
        if np.linalg.norm((t.pos - c.pos)[:2]) >= RETREAT_CLEAR:
            break
        # v6: straight back is often at the reach limit; back + toward the robot's centre is not (the pads are already past the cup)
        yield from R.move_to(R.pose_from_axes(t.pos - 0.05 * a + np.array([0.0, 0.05, 0.0]), a), dur_s=0.6 * RATE, tag="retreat")
    # v3: lift until the TCP is RIM_CLEAR above the placed cup's RIM, cross to above the start pose at that height, then go
    # down. v2's fixed 8 cm lift left the hand ~12 cm above the cup bottom = below the 15.9 cm cup's rim, and the start pose
    # (z ~ basket top + 0.12) is lower than the rim too: the straight line home swept through the cup top and knocked
    # 6/16 placed cups over (cup_v3_grip50, README 2026-11-03).
    t = R.tcp(); clear_z = max(t.pos[2] + 0.03, api.cup().pos[2] + CUP_H + RIM_CLEAR)
    a = R.axes(t)[0]
    yield from R.hold(0.3)                          # let the joints catch up: v3.1 lifted 15 cm in 1 s and the lagging joints
    t = R.tcp()                                     # bowed the hand's real path 6-7 cm back INTO the cup (3/16 knocked over)
    yield from R.move_to(R.pose_from_axes([t.pos[0], t.pos[1], clear_z], a), dur_s=1.6 * RATE, tag="retreat")
    ax_s = R.axes(start_r)
    over = R.pose_from_axes([start_r.pos[0], start_r.pos[1], max(clear_z, start_r.pos[2])], ax_s[0], closing_hint=ax_s[1])
    yield from api.both(L.move_to(start_l, dur_s=1.6 * RATE, tag="final"), R.move_to(over, dur_s=1.2 * RATE, tag="final"))
    yield from R.move_to(start_r, dur_s=0.8 * RATE, tag="final")
    return {"success": True, "status": "OK"}
