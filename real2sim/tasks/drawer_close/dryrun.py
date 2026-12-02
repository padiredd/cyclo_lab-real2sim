"""CPU dry run behind /kit/check (HIDDEN from the agents): rule check + run the program in a fake world.

The fake world has no physics: the hand reaches every commanded pose on the next tick, the fingers follow the command,
and the drawers never move (bottom drawer 12 cm open). It catches what costs a sim trial for nothing: rule violations,
typos, wrong API names/arguments, numpy shape errors, programs that never finish. Prints a short report; exit code 0
if the program ran to its return within the episode cap.
Usage: python dryrun.py program.py        (any python with numpy; repo root on sys.path)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
import ast
import traceback

import numpy as np

from real2sim.common.cap.program import ProgramError, _exec, check_source
from real2sim.common.cap.skills import RNG, CapAPI, GraspRules
from real2sim.tasks.drawer_close.neutral_api import NeutralAPI

FPS, MAX_TICKS = 15, 300
TABLE = 0.7429
UNIT_Q = np.array([0.0, 0.0, 0.0, 1.0])            # yaw 180: the unit's +x points at the robot
OPEN = np.array([0.0, 0.0, 0.12])
FRONT = np.array([0.80 - 0.1715 - OPEN[2], 0.0, TABLE + 0.071 + 0.114])
START_TCP = (np.array([0.30, 0.25, TABLE + 0.25]), np.array([0.0, 1.0, 0.0, 0.0]))


def program_tb(tb_text):
    """Keep only the agent's own frames ('<program>') and the exception line: no host paths."""
    lines, keep = tb_text.rstrip().split("\n"), []
    for k, ln in enumerate(lines):
        if ln.strip().startswith('File "<program>"'):
            keep.append(ln)
    keep.append(lines[-1])
    return "\n".join(["Traceback (your program's frames):"] + keep)


def main(path):
    src = open(path).read()
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            nm = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if nm is not None and nm.startswith("_"):
                raise ProgramError(f"names starting with '_' are not allowed: {nm}")
        check_source(src)
        play_once = _exec(src)["play_once"]
    except (SyntaxError, ProgramError) as e:
        print(f"CHECK FAILED (rules/syntax): {e}")
        return 1
    except Exception:
        print("CHECK FAILED (module top level raised):\n" + program_tb(traceback.format_exc()))
        return 1
    cap = CapAPI(FPS, GraspRules(), 0.2577, 0.79, {})
    snap = cap.snap
    snap.table_top = TABLE
    snap.tcp_pos, snap.tcp_quat = START_TCP[0].copy(), START_TCP[1].copy()
    snap.extra = {"drawer_front": np.concatenate([FRONT, UNIT_Q]), "unit": np.array([0.80, 0.0, TABLE, *UNIT_Q]),
                  "drawer_open": OPEN.copy()}
    api = NeutralAPI(cap)
    gen = play_once(api, RNG(0))
    status, ret, tick = "TIMEOUT", None, 0
    try:
        while tick < MAX_TICKS:
            next(gen)
            tick += 1
            if cap.cmd_pos is not None:                     # perfect tracking
                snap.tcp_pos, snap.tcp_quat = np.asarray(cap.cmd_pos, float).copy(), np.asarray(cap.cmd_quat, float).copy()
            snap.grip_q = float(cap.cmd_grip)
            snap.tick = tick
            cap._refresh()
    except StopIteration as e:
        status, ret = "RETURNED", e.value
    except Exception:
        print(f"CHECK FAILED (raised at fake-world tick {tick}, {tick / FPS:.1f} s):\n" + program_tb(traceback.format_exc()))
        return 1
    if status == "TIMEOUT":
        print(f"CHECK FAILED: play_once did not return within the {MAX_TICKS}-tick ({MAX_TICKS / FPS:.0f} s) episode cap "
              f"even with perfect tracking.")
        return 1
    print(f"CHECK OK: rules pass; in the fake world (no physics, perfect tracking, drawers frozen) play_once returned "
          f"after {tick} ticks ({tick / FPS:.1f} s) with {ret!r}.")
    if api._log:
        print("log (fake world, numbers are not the real scene):\n  " + "\n  ".join(api._log))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
