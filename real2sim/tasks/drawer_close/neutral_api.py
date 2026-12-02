"""The API an agent's drawer-close program receives (kit/API.md documents exactly this, nothing more).

HIDDEN from the agents. It wraps one env's CapAPI (common/cap/skills.py) and exposes only generic robot functions:
perception of the drawer unit and the hand, motion skills, the gripper, pose helpers and a log. Everything task-tuned in
CapAPI (grasp_pose, cup helpers, close-time pad compensation, PARAMS) is left out. Motions are speed-capped so a short
dur_s cannot make an episode artificially fast: move_to/move_by take at least distance / MAX_SPEED and rotation /
MAX_TURN.
"""
import math

import numpy as np

from real2sim.common.cap.skills import Pose, quat_angle

MAX_SPEED = 0.25          # m/s, TCP
MAX_TURN = math.radians(90.0)   # rad/s, TCP orientation
LOG_LINES = 40


class NeutralAPI:
    def __init__(self, cap):
        self._c = cap
        self._log = []

    # ------------------------------------------------------------------ perception (env frame, m, wxyz)
    def drawer_front(self):
        """Pose of the bottom drawer's front strip: position = centre of its outer face; orientation = the unit's frame
        (its x axis points out of the drawer, toward the robot; z up)."""
        return self._c.part("drawer_front")

    def drawer_open(self):
        """(3,) how far the top, middle and bottom drawers are pulled out (m; 0 = shut)."""
        return self._c.value("drawer_open")

    def unit(self):
        """Pose of the drawer unit: origin on the table top under the unit's centre, x out of the front, z up."""
        return self._c.part("unit")

    def tcp(self):
        return self._c.tcp()

    def finger_q(self):
        return self._c.finger_q()

    def table_top(self):
        return self._c.table_top()

    def t(self):
        return self._c.t()

    def log(self, *items):
        """Write a line into this episode's entry in result.json (first LOG_LINES lines kept)."""
        if len(self._log) < LOG_LINES:
            self._log.append(" ".join(str(x) for x in items)[:300])

    # ------------------------------------------------------------------ motion (generators: use `yield from`)
    def _dur(self, pose, dur_s):
        d = float(np.linalg.norm(np.asarray(pose.pos, float) - self._c.snap.tcp_pos))
        a = quat_angle(self._c.snap.tcp_quat, np.asarray(pose.quat, float))
        return max(float(dur_s), d / MAX_SPEED, a / MAX_TURN, 1.0 / self._c.fps)

    def move_to(self, pose, dur_s=1.0):
        return (yield from self._c.move_to(pose, self._dur(pose, dur_s)))

    def move_by(self, dx=0.0, dy=0.0, dz=0.0, dur_s=1.0):
        p = self._c.tcp()
        goal = Pose(p.pos + np.array([dx, dy, dz], float), p.quat)
        return (yield from self._c.move_to(goal, self._dur(goal, dur_s)))

    def hold(self, dur_s):
        return (yield from self._c.hold(dur_s))

    def open_gripper(self):
        return (yield from self._c.open_gripper())

    def close_gripper(self):
        return (yield from self._c.close_gripper(compensate=False))

    # ------------------------------------------------------------------ pose helpers (pure)
    @staticmethod
    def pose(pos, quat):
        return Pose(np.asarray(pos, float).copy(), np.asarray(quat, float).copy())

    def pose_from_axes(self, pos, approach, closing_hint=None):
        return self._c.pose_from_axes(pos, approach, closing_hint)

    def axes(self, pose):
        return self._c.axes(pose)

    rotate = staticmethod(lambda q, v: _C.rotate(q, v))
    compose = staticmethod(lambda q1, q2: _C.compose(q1, q2))
    inverse = staticmethod(lambda q: _C.inverse(q))
    slerp = staticmethod(lambda q0, q1, s: _C.slerp(q0, q1, s))
    rotation_between = staticmethod(lambda u, v: _C.rotation_between(u, v))
    angle_deg = staticmethod(lambda u, v: _C.angle_deg(u, v))


from real2sim.common.cap.skills import CapAPI as _C  # noqa: E402  (the pure helpers are CapAPI staticmethods)
