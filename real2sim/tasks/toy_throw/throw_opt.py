"""Throw optimizer: the left-arm swing that throws the toy farthest to the right, inside the throw gate's rules.
Offline (Pinocchio + scipy, the real URDF; its arm links match the sim robot to 0.0 mm, kin_probe.py).

The swing, in joint space (every joint takes part; no hand-picked weights):
  q(t) = q_r + qd * (S(t) - T_a / 2)
  speed fraction s(t): half-cosine ramp 0 -> 1 over T_a (acceleration), 1 for T_c (constant top speed), half-cosine
  1 -> 0 over T_d (stop). S = integral of s. q(0) = q_r - qd T_a / 2 is the wind-up pose, q_r the pose where the arm
  reaches top speed, qd the joint speeds at top speed.
The gripper opens during the constant-speed phase, so the toy leaves at full speed even when the release time is off
(sim: 125-258 ms after the open command; the real arm lags the gripper by ~80-160 ms more). The landing is computed
for several release times inside that phase; the objective is their mean distance to the right (-y), and every one must
land on the table.

Rules checked along the whole swing (every 1/60 s), with the gate's margins (throw_safety.py) plus a little extra:
  joint positions >= 0.05 rad inside the URDF limits; joint speeds <= 0.95 x 3.84 rad/s; command acceleration
  <= 40 rad/s^2; torque (RNEA: gravity + inertia + Coriolis, toy at the fingertips) <= 50 % of FFW_SG2.py's effort
  limits; links 3-7 + gripper >= 5 cm above the table, on the robot's left (y >= 10 cm), clear of the torso (y >= 10 cm
  where x <= 0.22 m), >= 25 cm from the head's links (not in the sim gate: the arm can go high here), never closer to the
  right arm (at its start pose) than at the start (-1 cm) and >= 25 cm; in front of the shoulders (x >= 0.05 m, no
  swing behind the robot) and no higher than 0.85 m (fingertips) / 0.95 m (arm) above the table; the
  held toy's bottom >= 3 cm and its centre >= 5 cm above the table; at release the toy moves out of the open side of
  the fingers or past the fingertips (not into the palm).

    docker exec cyclo_lab /isaac-sim/python.sh /workspace/cyclo_lab/real2sim/tasks/toy_throw/throw_opt.py \
        [--T_a 0.4 --T_c 0.3 --T_d 0.25] [--starts 64] [--target_y Y] [--out DIR]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time

from dataclasses import dataclass

import numpy as np
import pinocchio as pin
from scipy.optimize import minimize

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
URDF = os.path.join(ROOT, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
DEMO = os.path.join(ROOT, "data_local", "sim_demos", "toy_throw_sideways", "episode_0000", "obs.npz")
PROBE = os.path.join(ROOT, "data_local", "outputs", "real2sim", "tasks", "toy_throw", "kin_probe.json")
SIM_STATE = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"] + [f"arm_r_joint{i + 1}" for i in range(7)]
             + ["gripper_r_joint1", "head_joint1", "head_joint2", "lift_joint", "linear_x", "linear_y", "angular_z"])
EFFORT = np.array([61.4, 61.4, 31.7, 31.7, 31.7, 31.7, 5.1])   # N m (FFW_SG2.py: DY_80, DY_70, DP-42)
TABLE = 0.7429                    # table top, robot base frame (measured real table)
TABLE_X, TABLE_Y = (0.131, 0.93), (-0.741, 0.821)
G = 9.81
VCAP = 0.95 * 0.8 * 4.8           # rad/s: 0.95 x the gate's commanded-speed cap
ACC_CAP = 40.0                    # rad/s^2, the gate's smoothness limit on the 15 Hz commands
TAU_FRAC = 0.50                   # of the effort limit. The sim gate's limit is 0.70, but its inverse dynamics reads
                                  # ~1.31x this model's shoulder torque (start pose j1: 35.3 vs 27.0 N m; the sim arm
                                  # carries the CAD gripper), so 0.50 here = ~0.66 there
COM_OFF = 0.045                   # m: the toy's centre is this far past the fingertips (held by the head)
BOTTOM_OFF = 0.085                # m: its bottom
TOY_MASS = 0.027
LAND_Z = TABLE + 0.04             # the toy's centre when it touches the table
POS_M = 0.05
MIDLINE = 0.10                    # m: the arm's bodies stay this far on the robot's left. The sim gate wants 0.05 and
                                  # measures up to 2.6 cm less than this model (its gripper has more bodies)
HEAD_CLEAR = 0.25                 # m: the arm's bodies and the fingertips stay this far from the head's link origins
SPREAD_W = 1.0                    # objective weight on the landing spread over the release times
QA_CAP = 8.0                      # rad/s^2: bound on the joint accelerations inside the release window (--swing quad).
                                  # At 25 the optimizer met the timing rule with accelerations the sim's drives could not
                                  # follow (measured 3.0 vs 3.5 rad/s commanded): the landings scattered
FRONT_X = 0.05                    # m: the arm's bodies and the fingertips stay in front of the shoulders (x >= this;
                                  # the shoulder joints sit at x -0.02): no swing behind the robot
TCP_TOP, LIMB_TOP = 0.85, 0.95    # m above the table: fingertips / arm bodies no higher (the head is at ~0.71)


@dataclass
class Natural:
    """--natural: a forehand sidearm toss that looks like a person's, not a contortion. The shoulder and elbow do the
    swing, the fingers keep pointing down as after the top-down grasp (the toy hangs and slides out of the open side of
    the fingers), the upper arm / forearm / wrist do not twist away from the start pose, the hand stays below the
    shoulders."""
    down_deg: float = 35.0        # fingers within this of straight down, the whole swing
    wrist_vcap: float = 1.2       # rad/s, joints 5-7 at top speed
    branch: float = 1.2           # rad: joints 3, 5, 7 within this of the start pose, the whole swing
    tcp_top: float = 0.60         # m above the table (the shoulders are at 0.60)
    twist_joints: tuple = (3, 5, 7)   # the joints the branch rule holds near the start pose
    # --flick (the user, 2026-11-19: "the wrist also has to rotate ... wrist rotation adds a lot of force"): the
    # down / twist rules hold for the wind-up only (until windup_frac of the speed-up); during the swing the wrist joints
    # run up to the general cap, the hand may turn up to swing_down_deg from straight down toward the throw, and
    # joints 5 / 7 stay within flick_branch of the start pose (a human-sized flick, no forearm spin)
    flick: bool = False
    windup_frac: float = 0.3
    swing_down_deg: float = 75.0
    flick_branch: float = 1.8
    # --plane (the user, 2026-11-20: "when humans throw something, they use their wrist to complement the force"): the
    # flick of a human throw, in the throwing plane. During the swing the hand turns only about its closing axis (the
    # toy turns with the pads instead of twisting in them), that axis stays level (so it lies across the throw and the
    # open side of the fingers faces the throw), and at release the wrist's turn adds at least flick_min m/s to the toy
    # along its flight. The free --flick let joints 5 and 6 spin in any direction: identical commands landed 75 cm apart.
    plane: bool = False
    offplane_w: float = 0.8       # rad/s: the hand's angular speed about any axis other than the closing axis
    level_deg: float = 20.0       # the closing axis within this of horizontal, the whole swing
    flick_min: float = 0.3        # m/s: the wrist's share of the toy's speed along its flight, at every release time


class Arm:
    """The left arm's kinematics and dynamics; the rest of the robot fixed at the recorded start pose."""

    def __init__(self, right_park=None):
        """right_park (7,): the right arm's parked pose (varied/README.md); None = the right arm at home."""
        m = pin.buildModelFromUrdf(URDF)
        self.m, self.d = m, m.createData()
        self.q0 = pin.neutral(m)
        for n, v in zip(SIM_STATE, np.load(DEMO)["state"][0]):
            if m.existJointName(n):
                self.q0[m.joints[m.getJointId(n)].idx_q] = v
        self.q_home = self.q0.copy()
        if right_park is not None:
            for i, v in enumerate(right_park):
                self.q0[m.joints[m.getJointId(f"arm_r_joint{i + 1}")].idx_q] = v
        jid = [m.getJointId(f"arm_l_joint{i + 1}") for i in range(7)]
        self.iq = np.array([m.joints[j].idx_q for j in jid])
        self.iv = np.array([m.joints[j].idx_v for j in jid])
        self.lo = np.array([m.lowerPositionLimit[i] for i in self.iq])
        self.hi = np.array([m.upperPositionLimit[i] for i in self.iq])
        f = m.getFrameId
        grip = ("gripper_{}_rh_p12_rn_base", "gripper_{}_rh_p12_rn_r1", "gripper_{}_rh_p12_rn_r2",
                "gripper_{}_rh_p12_rn_l1", "gripper_{}_rh_p12_rn_l2")
        self.limb = [f(f"arm_l_link{k}") for k in (3, 4, 5, 6, 7)] + [f(g.format("l")) for g in grip]
        self.distal = self.limb[1:]
        self.f7 = f("arm_l_link7")
        self.j7 = jid[-1]
        q = self.q0.copy()
        self._fk(q)
        # the head (pan / tilt links + the ZED camera): fixed during the throw
        self.head = np.array([self.d.oMf[f(n)].translation.copy() for n in
                              ("head_link1", "head_link2", "zedm_camera_link", "zedm_camera_center")])
        self.right = np.array([self.d.oMf[i].translation.copy() for i in
                               [f(f"arm_r_link{k}") for k in (3, 4, 5, 6, 7)] + [f(g.format("r")) for g in grip]])
        # The TCP frame in the wrist link's frame, as common/arm_ik.py defines it, from the sim probe's positions:
        # origin = fingertip midpoint, x = closing axis, z = approach axis (wrist -> fingertips).
        P = json.load(open(PROBE))
        tl, cl = [], []
        for e in P["envs"]:
            q = self.q0.copy()
            q[self.iq] = e["q_read"]
            self._fk(q)
            M = self.d.oMf[self.f7]
            tl.append(M.rotation.T @ (np.array(e["tcp"]) - M.translation))
            cl.append(M.rotation.T @ (np.array(e["pos"]["gripper_l_rh_p12_rn_r2"]) - np.array(e["pos"]["gripper_l_rh_p12_rn_l2"])))
        self.tcp_off = np.mean(tl, 0)
        x = np.mean(cl, 0)
        x /= np.linalg.norm(x)
        z = self.tcp_off - (self.tcp_off @ x) * x
        z /= np.linalg.norm(z)
        self.R_off = np.stack([x, np.cross(z, x), z], 1)
        self.tcp_spread = float(np.max([np.linalg.norm(t - self.tcp_off) for t in tl]))
        # the start pose: the arms' gap (the gate's rule: never more than 1 cm closer than this)
        self.qs = self.q0[self.iq].copy()
        self.gap0 = self.state(self.qs)["gap"]
        # the arms' gap at the home pose (right arm at home): with the right arm parked, the gap rule keeps this limit
        q_save, r_save = self.q0, self.right
        self.q0 = self.q_home
        self._fk(self.q0)
        self.right = np.array([self.d.oMf[i].translation.copy() for i in
                               [f(f"arm_r_link{k}") for k in (3, 4, 5, 6, 7)] + [f(g.format("r")) for g in grip]])
        self.gap_home = self.state(self.qs)["gap"]
        self.q0, self.right = q_save, r_save
        # the toy's load at the fingertips (a point mass, as throw_safety.py counts it)
        self.toy_w = TOY_MASS

    def _fk(self, q):
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)

    def full(self, q7):
        q = self.q0.copy()
        q[self.iq] = q7
        return q

    def state(self, q7, qd7=None):
        """Positions (and velocities): TCP, TCP axes, limb bodies, gap to the right arm."""
        q = self.full(q7)
        if qd7 is None:
            self._fk(q)
        else:
            v = np.zeros(self.m.nv)
            v[self.iv] = qd7
            pin.forwardKinematics(self.m, self.d, q, v)
            pin.updateFramePlacements(self.m, self.d)
        M = self.d.oMf[self.f7]
        R = M.rotation @ self.R_off
        tcp = M.translation + M.rotation @ self.tcp_off
        L = np.array([self.d.oMf[i].translation for i in self.limb])
        out = dict(tcp=tcp, R=R, limb=L, p7=M.translation.copy(),
                   gap=float(np.linalg.norm(L[:, None] - self.right[None], axis=-1).min()),
                   distal=L[1:], head=float(np.linalg.norm(np.vstack([L, tcp[None]])[:, None] - self.head[None],
                                                           axis=-1).min()))
        if qd7 is not None:
            vel = pin.getFrameVelocity(self.m, self.d, self.f7, pin.LOCAL_WORLD_ALIGNED)
            w = vel.angular.copy()
            out["w"] = w
            out["v_tcp"] = vel.linear + np.cross(w, tcp - M.translation)
        return out

    def tau(self, q7, qd7, qdd7):
        q = self.full(q7)
        v = np.zeros(self.m.nv)
        a = np.zeros(self.m.nv)
        v[self.iv], a[self.iv] = qd7, qdd7
        t = pin.rnea(self.m, self.d, q, v, a)[self.iv]
        return t


class Profile:
    """Cruise swing (v1): x = (q_r, qd). q(t) = q_r + qd (S(t) - T_a / 2): half-cosine speed-up T_a, constant joint
    speeds for T_c (the release falls in it), half-cosine stop T_d."""
    kind, n = "cruise", 14

    def __init__(self, T_a, T_c, T_d):
        self.T_a, self.T_c, self.T_d = T_a, T_c, T_d
        self.T = T_a + T_c + T_d

    def q(self, x, t):
        q_r, qd = x[:7], x[7:14]
        return q_r + qd * (self.S(t) - self.T_a / 2), qd * self.s(t), qd * self.sd(t)

    def rel_times(self, rel):
        return [self.T_a + r for r in rel]

    def s(self, t):
        if t <= self.T_a:
            return 0.5 * (1 - math.cos(math.pi * t / self.T_a))
        if t <= self.T_a + self.T_c:
            return 1.0
        u = min(t - self.T_a - self.T_c, self.T_d)
        return 0.5 * (1 + math.cos(math.pi * u / self.T_d))

    def sd(self, t):
        if t <= self.T_a:
            return 0.5 * math.pi / self.T_a * math.sin(math.pi * t / self.T_a)
        if t <= self.T_a + self.T_c:
            return 0.0
        u = min(t - self.T_a - self.T_c, self.T_d)
        return -0.5 * math.pi / self.T_d * math.sin(math.pi * u / self.T_d)

    def S(self, t):
        if t <= self.T_a:
            return t / 2 - self.T_a / (2 * math.pi) * math.sin(math.pi * t / self.T_a)
        if t <= self.T_a + self.T_c:
            return self.T_a / 2 + (t - self.T_a)
        u = min(t - self.T_a - self.T_c, self.T_d)
        return self.T_a / 2 + self.T_c + u / 2 + self.T_d / (2 * math.pi) * math.sin(math.pi * u / self.T_d)


class QuadSwing:
    """Timing-invariant swing (v2): x = (q_r, qd, qa). Around the nominal release time t_r the joints move with constant
    acceleration, q = q_r + qd tau + qa tau^2 / 2 for |tau| <= w. The accelerations let the optimizer straighten the
    hand's path and slow it at the right rate, so that a toy leaving a little early or late (the landing is computed at
    several tau) still lands in the same place: later = farther along, but slower. Before the window the joints speed up
    from rest over T_a, after it they stop over T_d, both with a cubic speed profile that starts / ends with zero speed
    and zero acceleration and meets the window's speed and acceleration (smooth commands)."""
    kind, n = "quad", 21

    def __init__(self, T_a, T_d, w):
        self.T_a, self.T_d, self.w = T_a, T_d, w
        self.t_r = T_a + w
        self.T = T_a + 2 * w + T_d

    def q(self, x, t):
        q_r, qd, qa = x[:7], x[7:14], x[14:21]
        w, tau = self.w, t - self.t_r
        if abs(tau) <= w:
            return q_r + qd * tau + 0.5 * qa * tau * tau, qd + qa * tau, qa
        if tau < -w:                       # speed-up: v(s) = c2 s^2 + c3 s^3, v(T) = v1, v'(T) = qa
            T, s_ = self.T_a, max(t, 0.0)
            v1 = qd - qa * w
            c3, c2 = (qa * T - 2 * v1) / T ** 3, (3 * v1 - qa * T) / T ** 2
            q1 = q_r - qd * w + 0.5 * qa * w * w
            q0 = q1 - (v1 * T / 2 - qa * T * T / 12)
            return q0 + c2 * s_ ** 3 / 3 + c3 * s_ ** 4 / 4, c2 * s_ ** 2 + c3 * s_ ** 3, 2 * c2 * s_ + 3 * c3 * s_ ** 2
        T, r = self.T_d, max(self.T - t, 0.0)   # stop: the same cubic in the time left r, v(T) = v2, dv/dr(T) = -qa
        v2 = qd + qa * w
        d3, d2 = (-qa * T - 2 * v2) / T ** 3, (3 * v2 + qa * T) / T ** 2
        q2 = q_r + qd * w + 0.5 * qa * w * w
        q_end = q2 + (v2 * T / 2 + qa * T * T / 12)
        return q_end - (d2 * r ** 3 / 3 + d3 * r ** 4 / 4), d2 * r ** 2 + d3 * r ** 3, -(2 * d2 * r + 3 * d3 * r ** 2)

    def rel_times(self, rel):
        return [self.t_r + r for r in rel]


def flight(p, v):
    """Where the toy's centre comes down to LAND_Z, from p at velocity v (no drag)."""
    z0 = p[2] - LAND_Z
    disc = v[2] ** 2 + 2 * G * z0
    if disc < 0:
        return p[0], p[1], 0.0
    t = (v[2] + math.sqrt(disc)) / G
    return p[0] + v[0] * t, p[1] + v[1] * t, t


class Problem:
    def __init__(self, arm, prof, rel, target_y=None, dt=1 / 60, natural=None, target=None, target_tol=0.10,
                 gap_abs=False, spread_w=SPREAD_W, line=None, min_speed=None, toy_clear=None, low_high=None,
                 min_elev=20.0, toy_bottom_min=0.03, toy_centre_min=0.05, grip_g=None):
        self.toy_clear = toy_clear    # m: the flying toy's path at least this far from the right arm (None = off)
        self.low_high, self.min_elev = low_high, min_elev   # m / deg: underhand swing (None = off)
        self.toy_bottom_min, self.toy_centre_min = toy_bottom_min, toy_centre_min   # m above the table, while held
        self.grip_g = grip_g          # g: max pull on the held toy toward the fingertips before release (None = off)
        self.arm, self.prof, self.rel, self.target_y = arm, prof, rel, target_y
        self.line = line              # m/s^2: bound on the toy's acceleration over the release window (None = off)
        self.min_speed = min_speed    # m/s: the toy's speed at every release time at least this (None = off)
        self.natural, self.target, self.target_tol = natural, (None if target is None else np.array(target)), target_tol
        self.tcp_top = natural.tcp_top if natural else TCP_TOP
        self.spread_w = spread_w
        self.ts = np.arange(0.0, prof.T + 1e-9, dt)
        self.cmd_ts = np.arange(0.0, prof.T + 1e-9, 1 / 15)
        # the arms' gap: never more than 1 cm closer than at the start (+1 cm margin), or with gap_abs only the gate's
        # absolute 25 cm (+1 cm)
        # With the right arm parked (gap0 > the home gap) the limit stays the home pose's: never closer than at home.
        self.need = (0.25 if gap_abs else max(0.25, min(arm.gap0, arm.gap_home) - 0.01)) + 0.01

    def traj(self, x, t):
        return self.prof.q(x, t)

    def release(self, x, t):
        q, qdot, _ = self.traj(x, t)
        st = self.arm.state(q, qdot)
        z = st["R"][:, 2]
        com = st["tcp"] + COM_OFF * z
        v = st["v_tcp"] + np.cross(st["w"], COM_OFF * z)
        lx, ly, tf = flight(com, v)
        vn = v / (np.linalg.norm(v) + 1e-9)
        # the wrist's share of the toy's speed along its flight: the turn of the hand about the wrist link's origin
        flick = float(np.cross(st["w"], com - st["p7"]) @ vn)
        # the toy's flight path (no drag) to the landing: its closest approach to the right arm (start pose, link origins)
        ts = np.linspace(0.0, max(tf, 1e-3), 24)[:, None]
        path = com[None] + v[None] * ts + np.array([0.0, 0.0, -0.5 * G])[None] * ts ** 2
        rarm = float(np.linalg.norm(path[:, None] - self.arm.right[None], axis=-1).min())
        return dict(com=com, v=v, land=(lx, ly), t_flight=tf, along=float(vn @ z), across=float(abs(vn @ st["R"][:, 0])),
                    speed=float(np.linalg.norm(v)), elev=math.degrees(math.asin(max(-1, min(1, vn[2])))), flick=flick,
                    rarm=rarm)

    def evaluate(self, x):
        arm = self.arm
        g = {}
        qm = np.inf
        tq = 0.0
        tab = mid = tor = gap = toyb = toyc = head = front = down = np.inf
        high = twist = -np.inf
        vmax = offp = lvl = pull = 0.0
        plane = bool(self.natural and self.natural.plane)
        grip_g = self.grip_g is not None
        t_hold = self.prof.rel_times(self.rel)[0]          # the toy must stay in the fingers until the release window
        v_prev = None
        for t in self.ts:
            q, qdot, qdd = self.traj(x, t)
            vmax = max(vmax, float(np.abs(qdot).max()))
            qm = min(qm, float(np.min(np.minimum(q - arm.lo, arm.hi - q))))
            tq = max(tq, float(np.max(np.abs(arm.tau(q, qdot, qdd)) / EFFORT)))
            st = arm.state(q, qdot) if (plane or grip_g) else arm.state(q)
            if grip_g:   # --grip_g: how hard the swing pulls the held toy out past the fingertips (in g), before release.
                # In the hand's frame the toy feels gravity minus the hand's acceleration; its part along the fingers
                # (palm -> fingertips) pulls it out. An underhand swing curving up hard at the bottom pulled the panda
                # out of the downward fingers before the gripper opened (under_E1c: it left early, low and slow).
                zf = st["R"][:, 2]
                if v_prev is not None and t <= t_hold:
                    acc = (st["v_tcp"] - v_prev) / (self.ts[1] - self.ts[0])
                    pull = max(pull, float((np.array([0.0, 0.0, -G]) - acc) @ zf) / G)
                v_prev = st["v_tcp"]
            if plane:   # the hand turns only about its closing axis, which stays level (a flick in the throwing plane)
                xa, w = st["R"][:, 0], st["w"]
                offp = max(offp, float(np.linalg.norm(w - (w @ xa) * xa)))
                lvl = max(lvl, abs(float(xa[2])))
            L = st["limb"]
            tab = min(tab, float(L[:, 2].min()) - TABLE)
            mid = min(mid, float(L[:, 1].min()))
            D = st["distal"]
            near = D[:, 0] <= 0.22
            if near.any():
                tor = min(tor, float(D[near, 1].min()))
            gap = min(gap, st["gap"])
            head = min(head, st["head"])
            front = min(front, float(L[:, 0].min()), float(st["tcp"][0]))
            high = max(high, float(st["tcp"][2]) - TABLE - self.tcp_top, float(L[:, 2].max()) - TABLE - LIMB_TOP)
            z = st["R"][:, 2]
            if self.natural:
                nat = self.natural
                tj = [j - 1 for j in nat.twist_joints]
                windup = (not nat.flick) or t <= nat.windup_frac * self.prof.T_a
                if windup:
                    down = min(down, float(-z[2]))
                    twist = max(twist, float(np.abs(q[tj] - arm.qs[tj]).max()) if tj else 0.0)
                else:   # the swing with a wrist flick: the hand may turn toward the throw, a bounded forearm / wrist roll
                    lim = math.cos(math.radians(nat.swing_down_deg)) / math.cos(math.radians(nat.down_deg))
                    down = min(down, float(-z[2]) / lim)
                    over = max(abs(q[2] - arm.qs[2]) - nat.branch,
                               float(np.abs(q[[4, 6]] - arm.qs[[4, 6]]).max()) - nat.flick_branch)
                    twist = max(twist, nat.branch + over)
            toyb = min(toyb, float((st["tcp"] + BOTTOM_OFF * z)[2]) - TABLE)
            toyc = min(toyc, float((st["tcp"] + COM_OFF * z)[2]) - TABLE)
        cq = [self.traj(x, t)[0] for t in self.cmd_ts]
        acc = max(float(np.max(np.abs(cq[k + 1] - 2 * cq[k] + cq[k - 1]))) * 225 for k in range(1, len(cq) - 1))
        rel = [self.release(x, t) for t in self.prof.rel_times(self.rel)]
        g["pos"] = qm - POS_M
        g["speed"] = (VCAP - vmax) / VCAP
        g["torque"] = TAU_FRAC - tq
        g["acc"] = (ACC_CAP - acc) / 40
        g["table"] = tab - 0.05
        g["midline"] = mid - MIDLINE
        g["torso"] = tor - 0.10 if tor < np.inf else 1.0
        g["gap"] = gap - self.need
        g["head"] = head - HEAD_CLEAR
        g["front"] = front - FRONT_X
        g["height"] = -high
        if self.natural:
            g["fingers_down"] = down - math.cos(math.radians(self.natural.down_deg))
            g["no_twist"] = self.natural.branch - twist
        if plane:
            g["flick_plane"] = self.natural.offplane_w - offp
            g["closing_level"] = math.sin(math.radians(self.natural.level_deg)) - lvl
            g["flick_adds"] = min(r["flick"] for r in rel) - self.natural.flick_min
        # the held toy above the table. --toy_bottom / --toy_centre raise these for low (underhand) wind-ups: in the sim the
        # toy hangs ~3-4 cm lower than this model and swings back / down as the arm speeds up (under_E1: its centre came
        # within 4.5 cm of the table, it brushed the table and left the hand early)
        g["toy_bottom"] = toyb - self.toy_bottom_min
        g["toy_centre"] = toyc - self.toy_centre_min
        if self.line is not None:   # --line: the toy's velocity nearly constant through the release window (the hand
            # moves on a straight line at constant speed, so an early / late release only shifts the landing along the
            # throw, and the hand never slows while the toy slides out of the fingers, the failure of the real rollout)
            ts_rel = self.prof.rel_times(self.rel)
            acc_rel = max(float(np.linalg.norm(rel[k + 1]["v"] - rel[k]["v"])) / (ts_rel[k + 1] - ts_rel[k])
                          for k in range(len(rel) - 1))
            g["line"] = (self.line - acc_rel) / max(self.line, 1e-6)
        if self.min_speed is not None:   # --min_speed: a hard throw (the real arm loses speed; a gentle lob falls short)
            g["min_speed"] = (min(r["speed"] for r in rel) - self.min_speed) / self.min_speed
        if self.grip_g is not None:      # --grip_g: the swing never pulls the toy out of the fingers harder than this
            g["grip_pull"] = (self.grip_g - pull) / self.grip_g
        if self.toy_clear is not None:   # --toy_clear: the flying toy stays this far from the right arm's links
            g["toy_rarm"] = min(r["rarm"] for r in rel) - self.toy_clear
        if self.low_high is not None:    # --low_high: an underhand swing, from low to high (the user, 2026-11-20): the
            # hand at the wind-up is this much lower than the toy at release, and the toy leaves rising at >= min_elev
            z_wind = float(self.arm.state(self.traj(x, 0.0)[0])["tcp"][2])
            g["low_high"] = (min(float(r["com"][2]) for r in rel) - z_wind - self.low_high) / max(self.low_high, 1e-6)
            g["min_elev"] = (min(r["elev"] for r in rel) - self.min_elev) / 90.0
        g["release_along"] = min(r["along"] for r in rel) + 0.2
        g["release_across"] = 0.5 - max(r["across"] for r in rel)
        g["land_x_lo"] = min(r["land"][0] for r in rel) - 0.20
        g["land_x_hi"] = 0.88 - max(r["land"][0] for r in rel)
        g["land_y"] = min(r["land"][1] for r in rel) - (TABLE_Y[0] + 0.05)
        ys = np.array([r["land"][1] for r in rel])
        xs = np.array([r["land"][0] for r in rel])
        spread = float(np.ptp(xs) + np.ptp(ys))                     # how far the landing moves with the release time
        if self.target is not None:                                 # land in the basket at every release time
            d = np.linalg.norm(np.stack([xs, ys], 1) - self.target, axis=1)
            obj = float(np.mean(d ** 2)) + 0.1 * spread ** 2
            g["target"] = self.target_tol - float(d.max())
        elif self.target_y is None:
            obj = float(ys.mean()) + self.spread_w * spread         # minimise: farther right = more negative y
        else:
            obj = float(np.mean((ys - self.target_y) ** 2)) + 0.05 * SPREAD_W * spread ** 2
        return obj, g, dict(rel=rel, peak_tau=tq, acc=acc, qmargin=qm, table=tab, midline=mid, torso=tor, gap=gap,
                            toy_bottom=toyb, toy_centre=toyc, head=head, spread=spread, front=front, high=high,
                            down=down, twist=twist, vmax=vmax, offplane=offp, level=lvl, pull=pull)


ARM = PROB = None
INIT = None          # --init: a plan's x, used as the first start (seed 0)


def _init(args):
    global ARM, PROB, INIT
    ARM = Arm(args.right_park)
    prof = QuadSwing(args.T_a, args.T_d, args.w) if args.swing == "quad" else Profile(args.T_a, args.T_c, args.T_d)
    if args.init:
        pl = json.load(open(args.init))
        if pl.get("swing", "cruise") == prof.kind:
            INIT = np.array(pl["x"] if "x" in pl else pl["q_r"] + pl["qd"])
        else:                                  # a cruise plan as the start of a quad swing: its state at mid-release
            old = Profile(pl["T_a"], pl["T_c"], pl["T_d"])
            q, qd, _ = old.q(np.array(pl["q_r"] + pl["qd"]), pl["T_a"] + pl["rel"][len(pl["rel"]) // 2])
            INIT = np.concatenate([q, qd, np.zeros(7)])
    PROB = Problem(ARM, prof, args.rel, args.target_y,
                   natural=natural_from(args), target=args.target, target_tol=args.target_tol, gap_abs=args.gap_abs,
                   spread_w=args.spread_w, line=args.line, min_speed=args.min_speed, toy_clear=args.toy_clear,
                   low_high=args.low_high, min_elev=args.min_elev, toy_bottom_min=args.toy_bottom,
                   toy_centre_min=args.toy_centre, grip_g=args.grip_g)


def natural_from(args):
    if not args.natural:
        return None
    n = Natural()
    for k in ("down_deg", "wrist_vcap", "branch", "tcp_top"):
        if getattr(args, k) is not None:
            setattr(n, k, getattr(args, k))
    if args.twist_joints is not None:
        n.twist_joints = tuple(args.twist_joints)
    n.flick = args.flick or args.plane
    n.plane = args.plane
    for k in ("offplane_w", "level_deg", "flick_min"):
        if getattr(args, k) is not None:
            setattr(n, k, getattr(args, k))
    return n


def _solve(seed):
    rng = np.random.default_rng(seed)
    arm, prob = ARM, PROB
    lo, hi = arm.lo + POS_M, arm.hi - POS_M
    best = None
    # coarse random search for a start: feasible-ish and far
    nat = prob.natural
    vcap = np.array([VCAP] * 4 + [nat.wrist_vcap if (nat and not nat.flick) else VCAP] * 3)
    for _ in range(400):
        if nat:     # near the start pose's arm branch (the natural family)
            spread = np.array([1.5, 1.2, 1.5, 1.2, 1.5, 1.2, 1.5])
            for j in nat.twist_joints:
                spread[j - 1] = nat.branch
            q = np.clip(arm.qs + (2 * rng.random(7) - 1) * spread, lo, hi)
        else:
            q = lo + (hi - lo) * rng.random(7)
        x = np.concatenate([q, vcap * (2 * rng.random(7) - 1) * rng.random()])
        if prob.prof.kind == "quad":
            x = np.concatenate([x, QA_CAP * 0.4 * (2 * rng.random(7) - 1)])
        obj, g, _ = prob.evaluate(x)
        viol = sum(min(0.0, v) for v in g.values())
        score = obj - 20 * viol
        if best is None or score < best[0]:
            best = (score, x)
    x0 = INIT.copy() if (seed == 0 and INIT is not None) else best[1]
    keys = list(prob.evaluate(x0)[1].keys())
    cache = {}

    def ev(x):
        k = x.tobytes()
        if k not in cache:
            cache.clear()
            cache[k] = prob.evaluate(x)
        return cache[k]

    cons = [dict(type="ineq", fun=(lambda x, kk=kk: ev(x)[1][kk])) for kk in keys]
    bounds = [(l, h) for l, h in zip(lo, hi)] + [(-v, v) for v in vcap]
    if prob.prof.kind == "quad":
        bounds += [(-QA_CAP, QA_CAP)] * 7
    try:
        r = minimize(lambda x: ev(x)[0], x0, method="SLSQP", bounds=bounds, constraints=cons,
                     options=dict(maxiter=200, ftol=1e-5, eps=1e-4))
        x = r.x
    except Exception:
        x = x0
    obj, g, info = prob.evaluate(x)
    feas = all(v >= -1e-4 for v in g.values())
    return dict(seed=seed, x=x.tolist(), obj=obj, feasible=feas, g=g, info=info)


def describe(arm, prob, x):
    obj, g, info = prob.evaluate(x)
    q_r, qd = np.array(x[:7]), np.array(x[7:14])
    quad = prob.prof.kind == "quad"
    lines = [f"  joint speeds at {'the nominal release' if quad else 'top speed'} [rad/s]: "
             + " ".join(f"j{i + 1} {v:+.2f}" for i, v in enumerate(qd)) + f" (peak in the swing {info['vmax']:.2f})",
             f"  wind-up pose: " + " ".join(f"{v:+.2f}" for v in prob.traj(x, 0)[0]),
             f"  pose at {'the nominal release' if quad else 'top speed'}: " + " ".join(f"{v:+.2f}" for v in q_r),
             f"  end pose: " + " ".join(f"{v:+.2f}" for v in prob.traj(x, prob.prof.T)[0])]
    if quad:
        lines.insert(1, "  joint accelerations in the release window [rad/s^2]: " + " ".join(f"{v:+.1f}" for v in x[14:21]))
    for r, rr in zip(prob.rel, info["rel"]):
        lines.append(f"  release {1000 * r:+4.0f} ms {'from nominal' if quad else 'into the top-speed phase'}: toy at ({rr['com'][0]:.2f}, {rr['com'][1]:.2f}, "
                     f"{rr['com'][2] - TABLE:.2f} up), {rr['speed']:.2f} m/s, {rr['elev']:+.0f} deg, lands ({rr['land'][0]:.2f}, "
                     f"{rr['land'][1]:.2f}) after {rr['t_flight']:.2f} s; leaves along the fingers {rr['along']:+.2f}, "
                     f"across the gap {rr['across']:.2f}; the wrist adds {rr['flick']:+.2f} m/s; flight >= "
                     f"{100 * rr['rarm']:.0f} cm from the right arm")
    lines.append(f"  margins: joints {info['qmargin']:.3f} rad, torque {100 * info['peak_tau']:.0f} %, command acceleration "
                 f"{info['acc']:.1f} rad/s^2, table {100 * info['table']:.1f} cm, own side {100 * info['midline']:.1f} cm, "
                 f"torso {info['torso']:.2f}, arms {100 * info['gap']:.1f} cm (start {100 * arm.gap0:.1f}), head "
                 f"{100 * info['head']:.1f} cm, front x {info['front']:.2f}, height over the cap {100 * info['high']:+.0f} cm, toy bottom "
                 f"{100 * info['toy_bottom']:.1f} cm, fingers {math.degrees(math.acos(max(-1, min(1, info['down'])))):.0f} deg "
                 f"from straight down at worst, joints 3/5/7 up to {info['twist']:.2f} rad from the start pose; landing spread "
                 f"{100 * info['spread']:.0f} cm; hand turn off the throwing plane <= {info['offplane']:.2f} rad/s, closing "
                 f"axis <= {math.degrees(math.asin(min(1.0, info['level']))):.0f} deg from level")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T_a", type=float, default=0.40)
    p.add_argument("--T_c", type=float, default=0.30)
    p.add_argument("--T_d", type=float, default=0.25)
    p.add_argument("--rel", type=float, nargs="+", default=None,
                   help="release times the landing is computed for (s): into the top-speed phase (cruise, default 0.08 "
                        "0.16 0.24) or around the nominal release (quad, default -w, -w/2, 0, w/2, w)")
    p.add_argument("--swing", choices=("cruise", "quad"), default="cruise",
                   help="cruise = constant joint speeds at the release (v1); quad = timing-invariant swing (QuadSwing)")
    p.add_argument("--w", type=float, default=0.06, help="quad: half-width of the release window (s)")
    p.add_argument("--starts", type=int, default=64)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--target_y", type=float, default=None, help="aim at this landing y instead of the farthest")
    p.add_argument("--target", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="basket centre: land within --target_tol of it at every release time")
    p.add_argument("--target_tol", type=float, default=0.10, help="m (the sim basket's inside half-width is 0.12)")
    p.add_argument("--natural", action="store_true", help="a natural forehand sidearm toss (class Natural)")
    p.add_argument("--flick", action="store_true", help="--natural + a wrist flick in the swing (Natural.flick)")
    p.add_argument("--plane", action="store_true",
                   help="--flick in the throwing plane, as a person's wrist complements the throw (Natural.plane)")
    p.add_argument("--line", type=float, default=None,
                   help="m/s^2: the toy's velocity may change at most this fast over the release window (straight line, "
                        "constant speed; use with --swing quad, whose window accelerations can straighten the hand's path)")
    p.add_argument("--min_speed", type=float, default=None,
                   help="m/s: the toy leaves at least this fast at every release time (a hard throw; the user, 2026-11-20: "
                        "'make it swing harder')")
    p.add_argument("--low_high", type=float, default=None,
                   help="m: an underhand swing from low to high: the hand at the wind-up this much below the toy at release")
    p.add_argument("--min_elev", type=float, default=20.0, help="deg: --low_high: the toy leaves rising at least this steeply")
    p.add_argument("--grip_g", type=float, default=None,
                   help="g: before the release window the swing pulls the held toy out past the fingertips at most this hard")
    p.add_argument("--toy_bottom", type=float, default=0.03, help="m: the held toy's bottom at least this far above the table")
    p.add_argument("--toy_centre", type=float, default=0.05, help="m: the held toy's centre at least this far above the table")
    p.add_argument("--toy_clear", type=float, default=None,
                   help="m: the flying toy's path stays at least this far from the right arm's links (start pose)")
    p.add_argument("--offplane_w", type=float, default=None, help="--plane: override Natural.offplane_w (rad/s)")
    p.add_argument("--level_deg", type=float, default=None, help="--plane: override Natural.level_deg")
    p.add_argument("--flick_min", type=float, default=None, help="--plane: override Natural.flick_min (m/s)")
    p.add_argument("--init", default=None, help="a plan JSON: its swing is the first start (seed 0)")
    p.add_argument("--down_deg", type=float, default=None, help="--natural: override Natural.down_deg")
    p.add_argument("--wrist_vcap", type=float, default=None, help="--natural: override Natural.wrist_vcap")
    p.add_argument("--branch", type=float, default=None, help="--natural: override Natural.branch")
    p.add_argument("--tcp_top", type=float, default=None, help="--natural: override Natural.tcp_top")
    p.add_argument("--twist_joints", type=int, nargs="*", default=None, help="--natural: override Natural.twist_joints")
    p.add_argument("--spread_w", type=float, default=SPREAD_W,
                   help="objective weight on the landing spread over the release times (farthest mode)")
    p.add_argument("--right_park", type=float, nargs=7, default=None,
                   help="the right arm's parked pose (joints 1-7) for the arm-gap and toy-clearance rules (varied/README.md)")
    p.add_argument("--gap_abs", action="store_true",
                   help="arms' gap: only the gate's absolute 25 cm, not 'never closer than at the start'")
    p.add_argument("--out", default=os.path.join(ROOT, "data_local", "outputs", "real2sim", "tasks", "toy_throw", "throw_opt"))
    p.add_argument("--from_all", default=None, help="write the plan of --seed from this all_*.json (no optimization)")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.rel is None:
        args.rel = [-args.w, -args.w / 2, 0.0, args.w / 2, args.w] if args.swing == "quad" else [0.08, 0.16, 0.24]
    _init(args)
    arm, prob = ARM, PROB
    if args.from_all:
        r = next(r for r in json.load(open(args.from_all)) if r["seed"] == args.seed)
        res = [dict(r, info=prob.evaluate(np.array(r["x"]))[2])]
        print(describe(arm, prob, np.array(r["x"])), flush=True)
        write_plan(args, prob, res[0], os.path.join(args.out, f"plan_seed{args.seed}.json"))
        return
    print(f"[OPT] TCP offset in the wrist frame {np.round(arm.tcp_off, 4)} (spread over the probe poses "
          f"{1000 * arm.tcp_spread:.1f} mm); arms at the start {100 * arm.gap0:.1f} cm apart (home pose "
          f"{100 * arm.gap_home:.1f}, limit {100 * prob.need:.1f}); profile "
          f"{args.T_a}/{args.T_c}/{args.T_d} s; releases {args.rel}", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        res = pool.map(_solve, range(args.starts))
    feas = sorted([r for r in res if r["feasible"]], key=lambda r: r["obj"])
    print(f"[OPT] {len(feas)} of {len(res)} starts feasible ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    # which rules block: per rule, how many starts end violating it and the median violation
    for k in sorted(res[0]["g"]):
        v = np.array([r["g"][k] for r in res])
        bad = v < -1e-4
        if bad.any():
            print(f"[OPT] rule {k:15s} violated by {int(bad.sum()):3d} of {len(res)} starts (median {np.median(v[bad]):+.3f}, "
                  f"best {v.max():+.3f})", flush=True)
    near = min(res, key=lambda r: -sum(min(0.0, float(v)) for v in r["g"].values()))
    print(f"[OPT] closest to feasible: seed {near['seed']}, total violation "
          f"{-sum(min(0.0, float(v)) for v in near['g'].values()):.3f}", flush=True)
    print(describe(arm, prob, np.array(near["x"])), flush=True)
    json.dump([dict(seed=r["seed"], x=r["x"], obj=r["obj"], feasible=r["feasible"],
                    g={k: float(v) for k, v in r["g"].items()}) for r in res],
              open(os.path.join(args.out, "all_results.json"), "w"))
    for k, r in enumerate(feas[:5]):
        ys = [rr["land"][1] for rr in r["info"]["rel"]]
        print(f"[OPT] #{k} seed {r['seed']}: lands y {min(ys):.2f}..{max(ys):.2f} (mean {np.mean(ys):.2f})", flush=True)
        print(describe(arm, prob, np.array(r["x"])), flush=True)
    if feas:
        name = ("plan.json" if args.target_y is None else f"plan_y{args.target_y:+.2f}.json") if args.target is None \
            else f"plan_target_{args.target[0]:.2f}_{args.target[1]:+.2f}.json"
        write_plan(args, prob, feas[0], os.path.join(args.out, name))
        json.dump([dict(seed=r["seed"], x=r["x"], obj=r["obj"], feasible=r["feasible"],
                        g={k: float(v) for k, v in r["g"].items()}) for r in res],
                  open(os.path.join(args.out, "all_" + name), "w"))


def write_plan(args, prob, b, path):
    """Write the plan of result b (x = pose at top speed + joint speeds) with its predicted landings and margins."""
    x, prof = np.array(b["x"]), prob.prof
    t_rel = prof.rel_times(args.rel)[len(args.rel) // 2]            # nominal release, s from the swing's start
    n_cmd = int(math.ceil(prof.T * 15 - 1e-6))
    plan = dict(swing=prof.kind, x=b["x"], w=getattr(prof, "w", None), t_release=t_rel,
                cmd_15hz=[prof.q(x, k / 15)[0].tolist() for k in range(n_cmd + 1)],   # the 15 Hz commands of the swing
                T_a=args.T_a, T_c=args.T_c, T_d=args.T_d, rel=args.rel, q_r=b["x"][:7], qd=b["x"][7:14],
                q_windup=prob.traj(np.array(b["x"]), 0)[0].tolist(),
                q_end=prob.traj(np.array(b["x"]), prob.prof.T)[0].tolist(),
                landings=[list(rr["land"]) for rr in b["info"]["rel"]],
                release_speed=[rr["speed"] for rr in b["info"]["rel"]],
                release_elev_deg=[rr["elev"] for rr in b["info"]["rel"]],
                margins={k: float(v) for k, v in b["g"].items()}, peak_torque_frac=b["info"]["peak_tau"],
                cmd_acc=b["info"]["acc"], target_y=args.target_y, target=args.target,
                natural=vars(natural_from(args)) if args.natural else None, gap_abs=args.gap_abs,
                right_park=args.right_park)
    plan["seed"] = b["seed"]
    json.dump(plan, open(path, "w"), indent=1)
    print(f"[OPT] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
