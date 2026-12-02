"""The API an agent's cup-grasp program receives (kit/API.md documents exactly this, nothing more).

HIDDEN from the agents. It wraps one env's CapAPI (common/cap/skills.py) and exposes only generic robot functions:
where the cup and the hand are, motion skills, the finger command, pose helpers and a log. Everything task-tuned in
CapAPI is left out: grasp_pose / pinch_rim_pose / side_grasp_pose, the close-time pad compensation, PARAMS, the cup
programs' timings. Motions are speed-capped (a short dur_s is stretched).
No torch, no Isaac imports: dryrun.py uses it on the CPU.
"""
import math

import numpy as np

from real2sim.common.cap.skills import CapAPI as _C
from real2sim.common.cap.skills import Pose, quat_angle

MAX_SPEED = 0.25                # m/s, TCP
MAX_TURN = math.radians(90.0)   # rad/s, TCP orientation
GRIP_OPEN = 0.157               # finger value at the start (the real demos' open command)
GRIP_FULL = 1.14                # close_gripper(): the real demos' full-close command
GRIP_RANGE = (0.0, 1.40)        # set_gripper() clamps to this (1.40 = cup_basket's executed left close)
LOG_LINES = 40


class NeutralCupAPI:
    def __init__(self, cap):
        self._c = cap
        self._log = []

    # ------------------------------------------------------------------ perception (env frame, m, wxyz)
    def cup(self):
        """Pose of the cup: position = the centre of its bottom; its z axis runs from the bottom to the rim."""
        return self._c.obj()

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

    def set_gripper(self, q, dur_s=0.5):
        """Ramp the finger command to q over dur_s, then wait 0.2 s. Returns the measured finger value."""
        q = min(max(float(q), GRIP_RANGE[0]), GRIP_RANGE[1])
        yield from self._c.set_gripper(q, max(float(dur_s), 1.0 / self._c.fps))
        yield from self._c.hold(0.2)
        return {"success": True, "status": "OK", "finger_q": round(self._c.finger_q(), 4)}

    def close_gripper(self):
        return (yield from self.set_gripper(GRIP_FULL, 0.5))

    def open_gripper(self):
        return (yield from self.set_gripper(GRIP_OPEN, 0.4))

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
