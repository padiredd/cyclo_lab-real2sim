"""CPU dry run behind /kit/check (HIDDEN from the agents): rule check + run the program in a fake world.

The fake world has no physics: the hand reaches every commanded pose on the next tick, the fingers follow the command,
and the cup never moves (it stands at FAKE_CUP). It catches what would cost a sim trial for nothing: rule violations,
typos, wrong API names/arguments, numpy shape errors, programs that never finish. Prints a short report; exit code 0 if
the program ran to its return within the episode cap.
Usage: python dryrun.py program.py        (any python with numpy; repo root on sys.path)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
import ast
import traceback

import numpy as np

from real2sim.common.cap.program import ProgramError, _exec, check_source
from real2sim.common.cap.skills import RNG, CapAPI, GraspRules
from real2sim.tasks.cup_grasp_prompt.neutral_api import GRIP_FULL, GRIP_OPEN, NeutralCupAPI

FPS, MAX_TICKS = 15, 300
TABLE = 0.7429
FAKE_CUP = np.array([0.50, 0.20, TABLE + 0.001, 1.0, 0.0, 0.0, 0.0])
START_TCP = (np.array([0.5288, 0.2169, 0.9484]), np.array([0.0836, 0.8550, 0.5037, 0.0912]))   # measured (--snapshot, real setup)


def program_tb(tb_text):
    """Keep only the agent's own frames ('<program>') and the exception line: no host paths."""
    lines = tb_text.rstrip().split("\n")
    keep = [ln for ln in lines if ln.strip().startswith('File "<program>"')]
    keep.append(lines[-1])
    return "\n".join(["Traceback (your program's frames):"] + keep)


def main(path):
    src = open(path).read()
    try:
        for node in ast.walk(ast.parse(src)):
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
    cap = CapAPI(FPS, GraspRules(), GRIP_OPEN, GRIP_FULL, {})
    snap = cap.snap
    snap.table_top = TABLE
    snap.tcp_pos, snap.tcp_quat = START_TCP[0].copy(), START_TCP[1].copy()
    snap.cube_pos, snap.cube_quat, snap.cube_z0 = FAKE_CUP[:3].copy(), FAKE_CUP[3:].copy(), float(FAKE_CUP[2])
    snap.grip_q = GRIP_OPEN
    api = NeutralCupAPI(cap)
    gen = play_once(api, RNG(0))
    status, ret, tick = "TIMEOUT", None, 0
    try:
        while tick < MAX_TICKS:
            next(gen)
            tick += 1
            if cap.cmd_pos is not None:                     # perfect tracking
                snap.tcp_pos, snap.tcp_quat = np.asarray(cap.cmd_pos, float).copy(), np.asarray(cap.cmd_quat, float).copy()
            snap.grip_q = min(float(cap.cmd_grip), 1.10)    # the fingers meet at about 1.10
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
    print(f"CHECK OK: rules pass; in the fake world (no physics, perfect tracking, the cup never moves) play_once returned "
          f"after {tick} ticks ({tick / FPS:.1f} s) with {ret!r}.")
    if api._log:
        print("log (fake world, numbers are not the real scene):\n  " + "\n  ".join(api._log))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
