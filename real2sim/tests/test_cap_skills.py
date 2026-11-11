"""CPU tests for cap: quaternion helpers, grasp geometry against hand-computed values, program loading/checks, and a
dry run of a program with a fake world (no Isaac). Run: python3 -I real2sim/tests/test_cap_skills.py"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, so `import real2sim...` works
import math
import os
import sys

import numpy as np

from real2sim.common.cap import program as P  # noqa: E402
from real2sim.common.cap.skills import PAD_REACH, CapAPI, GraspRules, Pose, RNG, mat_to_quat, quat_angle, quat_slerp, quat_to_mat  # noqa: E402


def test_quats():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        q2 = mat_to_quat(quat_to_mat(q))
        assert quat_angle(q, q2) < 1e-6
    q0 = np.array([1.0, 0, 0, 0]); q1 = mat_to_quat(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]))  # 90 deg about z
    assert abs(quat_angle(q0, q1) - math.pi / 2) < 1e-6
    assert abs(quat_angle(q0, quat_slerp(q0, q1, 0.5)) - math.pi / 4) < 1e-6


def test_grasp_geometry():
    api = CapAPI(15, GraspRules(tip_gap=0.08), 0.2577, 0.79, {})
    api.snap.table_top = 0.7256
    cube = Pose(np.array([0.45, 0.19, 0.7456]), np.array([1.0, 0, 0, 0]))  # 4 cm cube resting: centre 2 cm up
    g = api.grasp_pose(cube, tilt_deg=0, azimuth_deg=0, pregrasp_dist=0.08, lift_height=0.12)
    np.testing.assert_allclose(g.approach_axis, [0, 0, -1], atol=1e-9)
    np.testing.assert_allclose(g.closing_axis, [0, 1, 0], atol=1e-9)          # cube y axis = robot left-right
    # tip 0.5 cm above the centre, TCP PAD_REACH above the tip
    assert abs(g.grasp.z - (0.7456 + 0.005 + PAD_REACH)) < 1e-9
    assert abs(g.pregrasp.z - (g.grasp.z + 0.08)) < 1e-9 and abs(g.lift.z - (g.grasp.z + 0.12)) < 1e-9
    m = quat_to_mat(g.grasp.quat)
    np.testing.assert_allclose(m[:, 2], g.approach_axis, atol=1e-9)           # TCP z = approach axis
    np.testing.assert_allclose(m[:, 0], g.closing_axis, atol=1e-9)            # TCP x = closing axis
    # yawed cube: closing axis follows the face closest to +y
    yaw = math.radians(30); cq = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    g2 = api.grasp_pose(Pose(cube.pos, cq), 0, 0)
    assert abs(math.degrees(math.atan2(g2.closing_axis[0], g2.closing_axis[1])) + 30) < 1e-6
    # tilted approach: the lower pad is kept table_clearance above the table
    g3 = api.grasp_pose(cube, tilt_deg=25, azimuth_deg=-45)
    c = g3.closing_axis; tip = g3.grasp.pos + PAD_REACH * g3.approach_axis
    assert tip[2] - 0.5 * 0.08 * abs(c[2]) >= 0.7256 + 0.005 - 1e-9


class FakeWorld:
    """Perfect tracking: the TCP reaches the command next tick; the fingers close on a cube when the TCP is at it."""

    def __init__(self, api, cube_pos):
        self.api, self.cube = api, cube_pos.copy()
        api.snap.tcp_pos = cube_pos + np.array([0, 0, 0.3]); api.snap.tcp_quat = np.array([1.0, 0, 0, 0])
        api.snap.cube_pos = cube_pos.copy(); api.snap.cube_quat = np.array([1.0, 0, 0, 0]); api.snap.cube_z0 = cube_pos[2]
        api.snap.grip_q = 0.2577; self.holding = False
        api._refresh()

    def tick(self):
        a = self.api; s = a.snap
        s.tcp_pos = a.cmd_pos.copy(); s.tcp_quat = a.cmd_quat.copy()
        if a.cmd_grip > 0.5:
            near = np.linalg.norm(s.tcp_pos - (self.cube + [0, 0, 0.005 + PAD_REACH])) < 0.02
            self.holding = self.holding or near
            s.grip_q = 0.5 if self.holding else 0.79
        else:
            s.grip_q = 0.2577; self.holding = False
        if self.holding:
            self.cube = s.tcp_pos - [0, 0, 0.005 + PAD_REACH]
        s.cube_pos = self.cube.copy(); s.tick += 1
        a._refresh()


def run(program_path, cube_pos):
    src, sha, consts, params = P.load_program(program_path)
    play = P.instantiate(src, {k: [consts[k]] for k in params}, 0)
    api = CapAPI(15, GraspRules(tip_gap=0.08), 0.2577, 0.79, {})
    api.snap.table_top = 0.7256
    world = FakeWorld(api, cube_pos)
    g = play(api, RNG(0))
    n = 0
    while True:
        try:
            next(g)
        except StopIteration as e:
            return e.value, n, api
        world.tick(); n += 1
        assert n < 2000


def test_programs():
    here = os.path.dirname(os.path.realpath(__file__))
    for name in ("block_pick_v0.py", "block_pick_retry.py"):
        res, n, api = run(os.path.join(here, "..", "tasks", "block_pick", "programs", name), np.array([0.45, 0.19, 0.7456]))
        assert res["success"], (name, res, api.log)
        assert api.lift_height() > 0.05, name
        print(f"  {name}: {res} in {n} ticks, skills {[s['status'] for s in api.log]}")


def test_checks():
    for bad in ("import os\ndef play_once(api, rng):\n    yield\n", "def play_once(api, rng):\n    api.__class__\n    yield\n",
                "def play_once(api, rng):\n    eval('1')\n    yield\n", "X = 1\n"):
        try:
            P.check_source(bad)
        except P.ProgramError:
            continue
        raise AssertionError(f"accepted: {bad!r}")


if __name__ == "__main__":
    test_quats(); test_grasp_geometry(); test_checks(); test_programs()
    print("cap tests OK")
