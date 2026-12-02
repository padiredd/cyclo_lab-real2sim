# API

A program is a Python file that defines `play_once(api, rng)`. It is a **generator**: every motion function below is
itself a generator and must be called with `yield from`, which returns that motion's result when it has finished.
Perception functions are plain calls that return the current state.

```python
def play_once(api, rng):
    p = api.tcp()
    r = yield from api.move_to(api.pose(p.pos + np.array([0.0, 0.0, 0.05]), p.quat), dur_s=1.0)
    api.log("moved up:", r["status"], "error mm:", r["err_mm"])
    return {"done": True}
```

All positions are in the env frame (metres; x forward from the robot, y to the robot's left, z up). Orientations are
quaternions `[w, x, y, z]`. A `Pose` has `.pos` (numpy (3,)), `.quat` (numpy (4,)) and `.x`, `.y`, `.z`.

## Perception

| Call | Returns |
|---|---|
| `api.cup()` | `Pose` of the cup: position = the centre of its bottom; its z axis runs from the bottom to the rim (so `api.rotate(cup.quat, [0, 0, 1])` is the cup's axis) |
| `api.tcp()` | `Pose` of the hand's tool centre point (see FACTS.md) |
| `api.finger_q()` | the gripper's finger value now (see the table in FACTS.md: about 0.157 at the start, larger = more closed) |
| `api.table_top()` | table surface height (m) |
| `api.t()` | time since the episode started (s) |

Values are measured each control tick (15 Hz); read them again after a motion, they change (the cup moves when it is
touched).

## Motion (use `yield from`)

| Call | Does | Returns |
|---|---|---|
| `api.move_to(pose, dur_s=1.0)` | moves the TCP to `pose` along a straight line, smoothly over `dur_s` (orientation blended along the way), then waits up to 2 s more for the hand to arrive | `{"success", "status": "OK" or "NOT_CONVERGED", "err_mm", "err_deg", "ticks"}` |
| `api.move_by(dx=0, dy=0, dz=0, dur_s=1.0)` | `move_to` the current TCP position plus the offset, same orientation | same |
| `api.hold(dur_s)` | keeps the current command for `dur_s` | `{"success": True, "status": "OK"}` |
| `api.set_gripper(q, dur_s=0.5)` | ramps the finger command to the value `q` over `dur_s`, then waits 0.2 s | `{"success": True, "status": "OK", "finger_q"}` (`finger_q` = the measured value afterwards) |
| `api.close_gripper()` | `set_gripper(1.14)`: the full-close command | same |
| `api.open_gripper()` | `set_gripper(0.157, 0.4)`: the start opening | same |

`OK` = the hand ended within 1 cm and 5 deg of the target. `NOT_CONVERGED` = it did not (blocked, out of reach, or not
fast enough); the motion still ends and your program continues. The TCP speed is capped at 0.25 m/s and 90 deg/s:
a `dur_s` shorter than that allows is stretched. The arm is moved by inverse kinematics; it may not reach every pose.

The fingers are position-controlled: they move toward the commanded value and stop where they meet something, pressing
harder the further the command is past that point. No function tells you whether the cup is held: compare
`api.finger_q()` with what you commanded, or check that `api.cup()` moves with the hand.

## Pose helpers (plain calls)

| Call | Returns |
|---|---|
| `api.pose(pos, quat)` | a `Pose` |
| `api.pose_from_axes(pos, approach, closing_hint=None)` | a TCP `Pose` at `pos` whose approach axis (wrist to fingertips) is `approach` and whose closing axis is `closing_hint` made perpendicular to it (default: the hand's current closing axis) |
| `api.axes(pose)` | `(approach, closing)` unit vectors of a TCP pose |
| `api.rotate(q, v)` | vector `v` rotated by quaternion `q` |
| `api.compose(q1, q2)` | `q1 * q2` (apply `q2`, then `q1`) |
| `api.inverse(q)` | the inverse rotation |
| `api.slerp(q0, q1, s)` | interpolated rotation, `s` in [0, 1] |
| `api.rotation_between(u, v)` | quaternion of the smallest rotation taking direction `u` onto `v` |
| `api.angle_deg(u, v)` | angle between two directions (deg) |

## Log

`api.log(*items)`: writes a line into this episode's `log` in the trial's `result.json` (the first 40 lines are kept).
`print` is not available.

## Randomness

`rng` is the only randomness available: `rng.uniform(lo, hi)`, `rng.normal(mean=0, std=1)`, `rng.choice(seq)`.
It is seeded per episode.

## Program rules

- No `import`. `math` and `np` (numpy) are already available.
- Not allowed: names or attributes starting with `_`, `exec`, `eval`, `open`, `getattr`, `setattr`, `globals`,
  `compile`, `global` / `nonlocal` statements.
- Built-ins available: `range len min max abs float int bool round dict list tuple enumerate zip sum any all sorted
  reversed isinstance str ValueError Exception True False None`.
- Module-level constants and helper functions are fine.
- If `play_once` raises, the episode ends there and fails (the error appears in `result.json`).
- The episode ends when `play_once` returns, or at the 20 s cap (then it fails).
