"""Code-as-policy skill API for the pick-cube collector: what a program can see and do, for ONE env.

A program is `play_once(api, rng)`, a Python generator. It reads the world through `api` (env frame, metres, wxyz
quaternions, plain floats and numpy arrays) and moves the arm by `yield from` one of the motion skills. Every skill is
itself a generator that yields one TCP target per control tick (15 Hz) and returns a result dict
{"success": bool, "status": str, ...}. The scheduler (scheduler.py) runs one program per env, stacks the yielded targets
and solves the IK for all envs in one batch; the program never touches the simulator, the IK or the success check.

The grasp geometry is a straight port of grasp_planner.GraspPlanner.plan(): approach axis from tilt/azimuth, closing axis
= the cube face axis closest to the robot's left-right direction, pad tips pad_tip_below_centre below the cube centre,
the fingertip frame PAD_REACH back along the approach axis, lower pad kept table_clearance above the table.

Statuses: OK, NOT_CONVERGED (motion ended outside the tolerance after dur_s + extra_s), GRASP_NOT_ESTABLISHED (fingers
closed fully: nothing between them), GRASP_LOST (held after closing, not held now), UNREACHABLE / any string a program
returns itself, PROGRAM_ERROR (the program raised; set by the scheduler).
No torch, no Isaac imports: this file runs on the CPU side and is unit-testable.
"""
import math
from dataclasses import dataclass

import numpy as np

PAD_REACH = 0.040   # m, finger pad extent past the fingertip-link origins along the approach axis (arm_ik.PAD_REACH)
# The RH-P12-RN fingers are a 4-bar linkage: as they close, the pads also travel ALONG the approach axis. Pad-centre offset
# from the TCP vs gripper joint1 (cup_basket/analysis/probe_pads.py, SG2 + CAD gripper): a close drags a free object by
# up to 2 cm unless the hand backs off by the same amount (close_gripper compensate=True).
PAD_ADVANCE = ((0.157, 0.0085), (0.258, 0.0125), (0.600, 0.0235), (0.900, 0.0285), (1.100, 0.0300))


def pad_advance(q):
    """Pad-centre offset along the approach axis (m) at gripper joint value q (piecewise linear in PAD_ADVANCE)."""
    qs = [a for a, _ in PAD_ADVANCE]; vs = [b for _, b in PAD_ADVANCE]
    return float(np.interp(q, qs, vs))
UP = np.array([0.0, 0.0, 1.0])

TAGS = ("idle", "reach", "approach", "close", "hold", "lift", "final", "retreat", "open", "move", "done",
        # bottle cap (2026-11-06), appended so the older programs' tag indices do not change
        "tilt", "present", "align", "twist", "regrasp", "pull_off")


# ---------------------------------------------------------------------------------------------------- quaternions (wxyz)
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    """Rotation matrix -> unit quaternion wxyz (Shepperd)."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_slerp(q0, q1, s):
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        q = (1 - s) * q0 + s * q1
    else:
        th = math.acos(dot)
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def quat_mul(q, r):
    w0, x0, y0, z0 = q; w1, x1, y1, z1 = r
    return np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])


def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_rotate(q, v):
    return quat_to_mat(q) @ np.asarray(v, float)


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, float); n = np.linalg.norm(axis)
    if n < 1e-9 or abs(angle) < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    return np.array([math.cos(angle / 2), *(axis * math.sin(angle / 2))])


def quat_angle(q0, q1):
    """Rotation angle (rad) between two orientations."""
    return 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------------------------------------------- data
@dataclass
class Pose:
    pos: np.ndarray      # (3,) env frame, m
    quat: np.ndarray     # (4,) wxyz

    @property
    def x(self): return float(self.pos[0])
    @property
    def y(self): return float(self.pos[1])
    @property
    def z(self): return float(self.pos[2])

    def up(self):
        """The object's own +z axis in the env frame (a cup's axis: bottom -> rim)."""
        return quat_to_mat(self.quat)[:, 2]


@dataclass
class Grasp:
    pregrasp: Pose
    grasp: Pose
    lift: Pose
    approach_axis: np.ndarray
    closing_axis: np.ndarray
    tilt_deg: float
    azimuth_deg: float


@dataclass
class GraspRules:
    """The fixed grasp geometry (GraspConfig values the program does not choose)."""
    closing_axis_world: tuple = (0.0, 1.0, 0.0)
    pad_tip_below_centre: float = -0.005
    table_clearance: float = 0.005
    tip_gap: float = 0.08          # m, fingertip-link gap at the start pose (ArmIK.tip_gap)
    pos_tol: float = 0.01          # m, motion convergence
    ang_tol_deg: float = 5.0
    extra_s: float = 2.0           # a motion may run this much longer than dur_s to converge
    close_s: float = 0.7           # s the fingers take to close (GraspConfig.durations_s[CLOSE])
    open_s: float = 0.5
    closed_margin: float = 0.05    # finger joint stops this far short of the close command = something in the grip


class Snapshot:
    """One env's measured state at the current tick (filled by the scheduler from one batched GPU->CPU copy)."""
    __slots__ = ("tcp_pos", "tcp_quat", "cube_pos", "cube_quat", "grip_q", "cube_z0", "table_top", "tick",
                 "tray_pos", "tray_quat", "arm_q", "extra")

    def __init__(self):
        self.tcp_pos = np.zeros(3); self.tcp_quat = np.array([1.0, 0, 0, 0])
        self.cube_pos = np.zeros(3); self.cube_quat = np.array([1.0, 0, 0, 0])
        self.tray_pos = np.zeros(3); self.tray_quat = np.array([1.0, 0, 0, 0])
        self.grip_q = 0.0; self.cube_z0 = 0.0; self.table_top = 0.0; self.tick = 0
        self.arm_q = np.zeros(7)            # the arm's 7 joints (rad)
        self.extra = {}                     # task-specific state from the scheduler's extra_state (name -> (k,) array)


# ---------------------------------------------------------------------------------------------------- the API
class CapAPI:
    """Per-env handle a program drives. The scheduler owns `snap` (refreshed every tick before the program runs) and
    reads `cmd_pos`, `cmd_quat`, `cmd_grip`, `tag` after each program step."""

    def __init__(self, fps, rules: GraspRules, grip_open, grip_close, params):
        self.fps, self.rules = fps, rules
        self.grip_open, self.grip_close = float(grip_open), float(grip_close)
        self.P = params                         # drawn tuning constants (also written into the program's globals)
        self.snap = Snapshot()
        self.cmd_pos = None; self.cmd_quat = None; self.cmd_grip = self.grip_open
        self.cmd_q = None                       # (7,) joint targets while a JOINT-space skill drives the arm; None = TCP (IK)
        self.tag = "idle"
        self.subtask = ""                       # what the program says it is doing now (step(); recorded by --dense collectors)
        self.log = []                           # skill results, for meta.json
        self._closed_once = False
        self._follow = []                       # cube_z - tcp_z history (is_grasped)

    def step(self, text):
        """Label what the program does from now on (until the next step()), in the program's own words. Not a skill: it
        takes no tick and moves nothing. A --dense collector records the active label on every frame."""
        self.subtask = str(text)

    # ---------------------------------------------------------------- perception (env frame)
    def cube(self):
        """Cube pose (env frame). Re-read it after every skill: it moves when touched."""
        return Pose(self.snap.cube_pos.copy(), self.snap.cube_quat.copy())

    def tcp(self):
        """Fingertip-midpoint (TCP) pose."""
        return Pose(self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy())

    def joint_q(self):
        """(7,) the arm's measured joints (rad), joint1..joint7."""
        return self.snap.arm_q.copy()

    def part(self, name):
        """Pose (env frame) of a named task part from the scheduler's extra_state, e.g. "cap" (7 values: pos + wxyz)."""
        v = self.snap.extra[name]
        return Pose(np.asarray(v[:3], float).copy(), np.asarray(v[3:7], float).copy())

    def value(self, name):
        """A named task value from the scheduler's extra_state as a numpy array, e.g. "screw" = (turn deg, rise m, released)."""
        return np.asarray(self.snap.extra[name], float).copy()

    def finger_q(self):
        """Gripper joint1 position (0 = open, larger = more closed; the close command is grip_close)."""
        return self.snap.grip_q

    def table_top(self):
        """Table surface height (env frame, m)."""
        return self.snap.table_top

    def t(self):
        """Episode time (s)."""
        return self.snap.tick / self.fps

    def lift_height(self):
        """How far the cube has risen above its settled height (m)."""
        return float(self.snap.cube_pos[2] - self.snap.cube_z0)

    def cube_moved(self):
        """Horizontal distance the cube has moved from where it settled (m, read as 0 before the first tick)."""
        return float(getattr(self, "_cube_xy0_dist", 0.0))

    def held(self):
        """Fingers stopped short of the close command: something is between them."""
        return self.snap.grip_q < self.grip_close - self.rules.closed_margin

    def is_grasped(self):
        """held() and the cube has followed the hand (cube-to-TCP height steady over the last 3 ticks)."""
        if not self.held() or len(self._follow) < 3:
            return False
        return max(self._follow[-3:]) - min(self._follow[-3:]) < 0.01

    # ---------------------------------------------------------------- grasp geometry (pure)
    def grasp_pose(self, cube: Pose, tilt_deg=0.0, azimuth_deg=0.0, pregrasp_dist=0.08, lift_height=0.12,
                   pad_tip_below_centre=None):
        """Where to grab `cube`: approach axis tilted tilt_deg from vertical, its horizontal part pointing along
        azimuth_deg (0 = +x, forward; 90 = +y, the robot's left); closing axis = the cube face axis closest to the
        robot's left-right direction. Returns pre-grasp (pregrasp_dist back along the approach axis), grasp and lift
        (lift_height straight up) poses for the TCP."""
        r = self.rules
        tilt, az = math.radians(tilt_deg), math.radians(azimuth_deg)
        a = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)])
        m = quat_to_mat(cube.quat)
        cands = [m[:, 0], -m[:, 0], m[:, 1], -m[:, 1]]
        cands = [c - np.dot(c, a) * a for c in cands]
        cands = [c / max(np.linalg.norm(c), 1e-6) for c in cands]
        ref = np.array(r.closing_axis_world)
        c = cands[int(np.argmax([np.dot(c, ref) for c in cands]))]
        b = np.cross(a, c)
        quat = mat_to_quat(np.stack([c, b, a], axis=1))
        below = r.pad_tip_below_centre if pad_tip_below_centre is None else pad_tip_below_centre
        tip = cube.pos - UP * below
        pad_drop = 0.5 * r.tip_gap * abs(c[2])
        tip[2] = max(tip[2], self.snap.table_top + r.table_clearance + pad_drop)
        grasp = tip - PAD_REACH * a
        return Grasp(Pose(grasp - pregrasp_dist * a, quat), Pose(grasp, quat), Pose(grasp + UP * lift_height, quat),
                     a, c, tilt_deg, azimuth_deg)

    def obj(self):
        """The task object's pose (bottom centre for the cup, centre for the cube); same as cube()."""
        return self.cube()

    def tray(self):
        """The tray's pose (origin = its floor centre; flipped over in the cup-basket task, so up() points DOWN)."""
        return Pose(self.snap.tray_pos.copy(), self.snap.tray_quat.copy())

    # ---------------------------------------------------------------- pose helpers (pure)
    @staticmethod
    def pose(pos, quat):
        """A Pose from a position (3,) and a wxyz quaternion (4,)."""
        return Pose(np.asarray(pos, float).copy(), np.asarray(quat, float).copy())

    @staticmethod
    def rotation_between(u, v):
        """wxyz quaternion of the smallest rotation taking direction u onto direction v."""
        u = np.asarray(u, float) / np.linalg.norm(u); v = np.asarray(v, float) / np.linalg.norm(v)
        ax = np.cross(u, v); s = np.linalg.norm(ax); c = float(np.dot(u, v))
        if s < 1e-9:
            if c > 0:
                return np.array([1.0, 0.0, 0.0, 0.0])
            ax = np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 1.0, 0.0]); s = np.linalg.norm(ax)
        return quat_from_axis_angle(ax / s, math.atan2(s, c))

    @staticmethod
    def compose(q1, q2):
        """q1 * q2 (apply q2, then q1)."""
        return quat_mul(np.asarray(q1, float), np.asarray(q2, float))

    @staticmethod
    def rotate(q, v):
        """Vector v rotated by quaternion q."""
        return quat_rotate(np.asarray(q, float), np.asarray(v, float))

    @staticmethod
    def inverse(q):
        return quat_inv(np.asarray(q, float))

    @staticmethod
    def slerp(q0, q1, s):
        return quat_slerp(np.asarray(q0, float), np.asarray(q1, float), float(s))

    @staticmethod
    def angle_deg(u, v):
        """Angle between two directions (deg)."""
        u = np.asarray(u, float); v = np.asarray(v, float)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))))))

    def pose_from_axes(self, pos, approach, closing_hint=None):
        """TCP pose at pos whose approach axis (wrist -> fingertips) is `approach` and whose closing axis is
        `closing_hint` (default: the hand's current closing axis) made orthogonal to it. The closing axis's SIGN is
        chosen to agree with the current one (the pads are symmetric), so the wrist never has to roll by ~180 deg
        into a joint limit."""
        a = np.asarray(approach, float); a = a / np.linalg.norm(a)
        now = quat_to_mat(self.snap.tcp_quat)[:, 0]
        c = np.asarray(now if closing_hint is None else closing_hint, float); c = c - np.dot(c, a) * a
        if np.linalg.norm(c) < 1e-6:
            c = now - np.dot(now, a) * a
        if np.linalg.norm(c) < 1e-6:
            c = np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0])
        c = c / np.linalg.norm(c)
        if np.dot(c, now) < 0:
            c = -c
        return Pose(np.asarray(pos, float).copy(), mat_to_quat(np.stack([c, np.cross(a, c), a], axis=1)))

    def axes(self, pose: Pose):
        """(approach, closing) axes of a TCP pose."""
        m = quat_to_mat(pose.quat)
        return m[:, 2], m[:, 0]

    @staticmethod
    def _approach_from_angles(tilt_deg, azimuth_deg):
        t, az = math.radians(tilt_deg), math.radians(azimuth_deg)
        return np.array([math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)])

    def pinch_rim_pose(self, cup: Pose, height, rim_radius, side_deg=90.0, tilt_deg=0.0, azimuth_deg=0.0, depth=0.015,
                       pregrasp_dist=0.08, wall_thickness=0.0):
        """Pinch a cup's rim from above (the real left-hand grasp): the pads close ACROSS the wall (one inside, one
        outside) at the rim point `side_deg` around the cup axis (0 = +x, 90 = +y, the robot's left), the pad tips
        `depth` below the rim; approach axis tilted tilt_deg from the cup axis toward azimuth_deg. The TCP sits on the
        wall's MID-plane (rim_radius - wall_thickness / 2 from the axis) so both pads reach the wall together; a pad
        arriving first pushes the light cup over. Returns a Grasp (pregrasp = pregrasp_dist back along the approach
        axis, lift = grasp)."""
        u = cup.up()
        rim_c = cup.pos + u * height
        sd = math.radians(side_deg)
        radial = np.array([math.cos(sd), math.sin(sd), 0.0]); radial = radial - np.dot(radial, u) * u
        radial = radial / max(np.linalg.norm(radial), 1e-6)
        wall = rim_c + radial * (rim_radius - wall_thickness / 2)
        a = self._approach_from_angles(tilt_deg, azimuth_deg)          # in the env frame, ~ down
        tip = wall - u * depth
        grasp = tip - PAD_REACH * a
        pose = self.pose_from_axes(grasp, a, radial)                  # closing axis = radial: across the wall
        pre = Pose(grasp - pregrasp_dist * a, pose.quat.copy())
        return Grasp(pre, pose, Pose(pose.pos.copy(), pose.quat.copy()), a, self.axes(pose)[1], tilt_deg, azimuth_deg)

    def side_grasp_pose(self, cup: Pose, height, azimuth_deg=0.0, down_deg=0.0, pregrasp_dist=0.08, pad_centre=0.02,
                        approach=None):
        """Grasp a cup's body from the side, pads centred `height` up the cup axis (the pads' mid-span sits
        `pad_centre` past the TCP along the approach; probe_pads.py: pads span +0.00..+0.057 when closed). Approach
        axis: `approach` (env frame, as the real demos' fixed hand direction) or, when None, from direction azimuth_deg
        (0 = from +x, -90 = from -y, the robot's right) perpendicular to the cup axis and tilted down_deg toward it.
        Closing axis = perpendicular to both the approach and the cup axis, so the pads close across the body."""
        u = cup.up()
        if approach is not None:
            a = np.asarray(approach, float); a = a / np.linalg.norm(a)
        else:
            az = math.radians(azimuth_deg)
            from_dir = np.array([math.cos(az), math.sin(az), 0.0])         # where the hand comes from
            a = -from_dir - np.dot(-from_dir, u) * u                       # approach: toward the axis, perpendicular to it
            a = a / max(np.linalg.norm(a), 1e-6)
            if down_deg:
                d = math.radians(down_deg); a = a * math.cos(d) - u * math.sin(d); a = a / np.linalg.norm(a)
        c = np.cross(a, u); c = c / max(np.linalg.norm(c), 1e-6)       # perpendicular to the approach and the axis
        on_axis = cup.pos + u * height
        grasp = on_axis - a * pad_centre
        pose = self.pose_from_axes(grasp, a, c)
        pre = Pose(grasp - pregrasp_dist * a, pose.quat.copy())
        return Grasp(pre, pose, Pose(pose.pos.copy(), pose.quat.copy()), a, c, down_deg, azimuth_deg)

    def place_pose(self, bottom_xyz, height, azimuth_deg, down_deg=0.0, above=0.08):
        """TCP pose that holds an UPRIGHT cup (grasped at `height` up its axis, hand from azimuth_deg) with its bottom at
        bottom_xyz; pregrasp = `above` higher (the lowering starts there)."""
        g = self.side_grasp_pose(Pose(np.asarray(bottom_xyz, float), np.array([1.0, 0, 0, 0])), height, azimuth_deg, down_deg)
        g.pregrasp = Pose(g.grasp.pos + np.array([0.0, 0.0, above]), g.grasp.quat.copy())
        return g

    # ---------------------------------------------------------------- held objects (rigid grasp)
    def grab_transform(self):
        """Remember the object's pose relative to the hand (call once the fingers hold it). A rigid grasp keeps this
        transform, so hand_pose_for_object() can place the object anywhere."""
        tp, tq = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        op, oq = self.snap.cube_pos.copy(), self.snap.cube_quat.copy()
        rel_q = quat_mul(quat_inv(oq), tq)                          # hand orientation in the object frame
        rel_p = quat_rotate(quat_inv(oq), tp - op)                  # hand position in the object frame
        self._hold = (rel_p, rel_q)
        return self._hold

    def hand_pose_for_object(self, obj_pos, obj_quat):
        """The TCP pose that puts the held object at (obj_pos, obj_quat), using the transform from grab_transform()."""
        rel_p, rel_q = self._hold
        q = np.asarray(obj_quat, float)
        return Pose(np.asarray(obj_pos, float) + quat_rotate(q, rel_p), quat_mul(q, rel_q))

    @staticmethod
    def upright_quat(obj: Pose):
        """The object's orientation rotated by the smallest rotation that makes its axis vertical (+z)."""
        u = obj.up(); z = np.array([0.0, 0.0, 1.0])
        axis = np.cross(u, z); angle = math.acos(max(-1.0, min(1.0, float(np.dot(u, z)))))
        return quat_mul(quat_from_axis_angle(axis, angle), obj.quat)

    # ---------------------------------------------------------------- motion skills (generators)
    def move_to(self, pose: Pose, dur_s=1.0, via=None, tag="move", extra_s=None):
        """Move the TCP to `pose` over dur_s with an ease-in/ease-out profile, orientation blending in; `via` (3,) bends
        the path through an offset that is largest halfway. Waits up to extra_s more for the hand to converge.
        extra_s overrides rules.extra_s for this move (e.g. short closed-loop nudges that need no long wait).
        Returns {"success", "status": OK|NOT_CONVERGED, "err_mm", "err_deg", "ticks"}."""
        r = self.rules
        dur = max(1, round(dur_s * self.fps)); extra = round((r.extra_s if extra_s is None else extra_s) * self.fps)
        p0, q0 = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        self.cmd_q = None                                   # back to TCP (IK) control
        goal_p, goal_q = np.asarray(pose.pos, dtype=float), np.asarray(pose.quat, dtype=float)
        via = None if via is None else np.asarray(via, dtype=float)
        t = 0
        while True:
            s = smoothstep(t / dur)
            p = p0 + s * (goal_p - p0)
            if via is not None:
                p = p + math.sin(math.pi * s) * via
            self.cmd_pos, self.cmd_quat, self.tag = p, quat_slerp(q0, goal_q, s), tag
            yield
            t += 1
            err_p = float(np.linalg.norm(self.snap.tcp_pos - goal_p))
            err_q = quat_angle(self.snap.tcp_quat, goal_q)
            conv = err_p < r.pos_tol and err_q < math.radians(r.ang_tol_deg)
            if t >= dur and (conv or t >= dur + extra):
                res = {"success": conv, "status": "OK" if conv else "NOT_CONVERGED", "tag": tag,
                       "err_mm": round(err_p * 1000, 1), "err_deg": round(math.degrees(err_q), 1), "ticks": t}
                self.log.append(res)
                return res

    def servo(self, pose: Pose, tag="move"):
        """One tick: command the TCP to `pose` directly (for closed-loop following, e.g. backing the bottle off as the cap
        climbs its thread). The IK still limits each joint's step per tick."""
        self.cmd_q = None
        self.cmd_pos, self.cmd_quat, self.tag = np.asarray(pose.pos, float).copy(), np.asarray(pose.quat, float).copy(), tag
        yield
        return {"success": True, "status": "OK", "tag": tag}

    def move_joints(self, q, dur_s=1.0, tag="move", tol_deg=2.0):
        """JOINT-space move of the arm to q (7,) rad over dur_s, ease-in/ease-out (no IK: for poses the IK cannot hold, such
        as the straight-wrist roll pose). Starts from the current joint command (or the measured joints) and waits up to
        extra_s more for every joint to come within tol_deg. Returns {"success", "status": OK|NOT_CONVERGED, "err_deg"}."""
        dur = max(1, round(dur_s * self.fps)); extra = round(self.rules.extra_s * self.fps)
        q0 = self.snap.arm_q.copy() if self.cmd_q is None else self.cmd_q.copy()
        goal = np.asarray(q, float)
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        t = 0
        while True:
            s = smoothstep(t / dur)
            self.cmd_q, self.tag = q0 + s * (goal - q0), tag
            yield
            t += 1
            err = float(np.degrees(np.abs(self.snap.arm_q - goal).max()))
            if t >= dur and (err < tol_deg or t >= dur + extra):
                res = {"success": err < tol_deg, "status": "OK" if err < tol_deg else "NOT_CONVERGED", "tag": tag,
                       "err_deg": round(err, 2), "ticks": t}
                self.log.append(res)
                return res

    def roll(self, deg, speed_dps=30.0, joint=5, until=None, tag="twist"):
        """Turn ONE arm joint (default joint5, the forearm roll) by up to `deg` at speed_dps in joint space, the others held
        at their current command; stops early once until() is true (checked every tick, e.g. "the cap is free").
        Returns {"success": True, "status": OK|STOPPED, "turned_deg"}."""
        q0 = self.snap.arm_q.copy() if self.cmd_q is None else self.cmd_q.copy()
        n = max(1, round(abs(deg) / speed_dps * self.fps))
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        for k in range(n):
            q = q0.copy(); q[joint - 1] += math.radians(deg) * (k + 1) / n
            self.cmd_q, self.tag = q, tag
            yield
            if until is not None and until():
                res = {"success": True, "status": "STOPPED", "tag": tag, "turned_deg": round(deg * (k + 1) / n, 1)}
                self.log.append(res)
                return res
        res = {"success": True, "status": "OK", "tag": tag, "turned_deg": round(float(deg), 1)}
        self.log.append(res)
        return res

    def move_by(self, dx=0.0, dy=0.0, dz=0.0, dur_s=1.0, tag="move"):
        """Move the TCP by (dx, dy, dz) in the env frame, keeping its orientation."""
        goal = Pose(self.snap.tcp_pos + np.array([dx, dy, dz]), self.snap.tcp_quat.copy())
        return (yield from self.move_to(goal, dur_s, tag=tag))

    def hold(self, dur_s, tag="hold"):
        """Keep the current TCP target for dur_s."""
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        for _ in range(max(1, round(dur_s * self.fps))):
            self.tag = tag
            yield
        return {"success": True, "status": "OK", "tag": tag}

    def close_gripper(self, pause_s=0.0, tag="close", ramp_s=0.0, compensate=True):
        """Wait pause_s with the fingers open, then command the close value (linearly over ramp_s, so both pads reach a
        free-hanging object gently) and wait close_s for the fingers to stop. compensate: back the TCP off along the
        approach axis by the pads' own advance (PAD_ADVANCE) as they close, so the pad centre stays on the object
        instead of dragging it along. Returns {"success": held(), "status": OK|GRASP_NOT_ESTABLISHED, "finger_q"}."""
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        for _ in range(round(pause_s * self.fps)):
            self.tag = tag
            yield
        start = self.cmd_grip
        p0 = self.cmd_pos.copy(); a = quat_to_mat(self.cmd_quat)[:, 2]; adv0 = pad_advance(start)
        n_ramp = round(ramp_s * self.fps)
        for k in range(n_ramp):
            self.cmd_grip = start + (self.grip_close - start) * (k + 1) / n_ramp
            if compensate:
                self.cmd_pos = p0 - a * (pad_advance(self.cmd_grip) - adv0)
            self.tag = tag
            yield
        self.cmd_grip = self.grip_close
        if compensate:
            self.cmd_pos = p0 - a * (pad_advance(self.grip_close) - adv0)
        for _ in range(max(1, round(self.rules.close_s * self.fps))):
            self.tag = tag
            yield
        ok = self.held()
        self._closed_once = ok
        res = {"success": ok, "status": "OK" if ok else "GRASP_NOT_ESTABLISHED", "tag": tag,
               "finger_q": round(self.snap.grip_q, 4)}
        self.log.append(res)
        return res

    def set_gripper(self, value, dur_s=0.5, tag="move"):
        """Ramp the gripper command linearly to `value` over dur_s (e.g. pre-shape the fingers to a narrow opening before
        a pinch, so the pads only travel a few mm and reach a thin wall together). Does not change grip_open/grip_close."""
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        start, n = self.cmd_grip, max(1, round(dur_s * self.fps))
        for k in range(n):
            self.cmd_grip = start + (float(value) - start) * (k + 1) / n
            self.tag = tag
            yield
        return {"success": True, "status": "OK", "tag": tag}

    def open_gripper(self, pause_s=0.0, tag="open"):
        """Command the open value and wait open_s (+ pause_s before)."""
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()
        for _ in range(round(pause_s * self.fps)):
            self.tag = tag
            yield
        self.cmd_grip = self.grip_open
        self._closed_once = False
        for _ in range(max(1, round(self.rules.open_s * self.fps))):
            self.tag = tag
            yield
        return {"success": True, "status": "OK", "tag": tag}

    # ---------------------------------------------------------------- scheduler side
    def _refresh(self):
        """Called by the scheduler after the snapshot is filled, before the program's next step."""
        self._follow.append(float(self.snap.cube_pos[2] - self.snap.tcp_pos[2]))
        if len(self._follow) > 8:
            self._follow.pop(0)
        if not hasattr(self, "_cube_xy0"):
            self._cube_xy0 = self.snap.cube_pos[:2].copy()
        self._cube_xy0_dist = float(np.linalg.norm(self.snap.cube_pos[:2] - self._cube_xy0))
        if self.cmd_pos is None:
            self.cmd_pos, self.cmd_quat = self.snap.tcp_pos.copy(), self.snap.tcp_quat.copy()


class BiAPI:
    """Two arms, one program: `api.l` / `api.r` are CapAPIs (own TCP, gripper, tag, skills); the object and tray are
    shared (api.cup() == api.l.obj()). `yield from api.both(gen_l, gen_r)` runs a skill on each arm at the same time."""

    def __init__(self, l: CapAPI, r: CapAPI):
        self.l, self.r = l, r
        self.arms = {"l": l, "r": r}
        self.subtask = ""

    def step(self, text):
        """Label what the two-arm program does from now on (see CapAPI.step)."""
        self.subtask = str(text)

    def cup(self):
        return self.l.obj()

    obj = cup

    def tray(self):
        return self.l.tray()

    def part(self, name):
        return self.l.part(name)

    def value(self, name):
        return self.l.value(name)

    def t(self):
        return self.l.t()

    @staticmethod
    def both(gen_l, gen_r):
        """Advance both skill generators every tick until both have returned; -> (result_l, result_r)."""
        gens = [gen_l, gen_r]; res = [None, None]
        while any(g is not None for g in gens):
            for i, g in enumerate(gens):
                if g is None:
                    continue
                try:
                    next(g)
                except StopIteration as e:
                    res[i] = e.value; gens[i] = None
            if any(g is not None for g in gens):
                yield
        return tuple(res)


class RNG:
    """The only randomness a program may use (one numpy Generator per env, seeded by the scheduler)."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def uniform(self, lo, hi):
        return float(self.g.uniform(lo, hi))

    def choice(self, seq):
        return seq[int(self.g.integers(len(seq)))]

    def normal(self, mean=0.0, std=1.0):
        return float(self.g.normal(mean, std))
