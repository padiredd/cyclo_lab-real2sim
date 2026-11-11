"""Command-line presets shared by the collectors and evaluations.

--real_setup stands for the flags that make the simulated scene match the real lab setup:
    --robot sg2 --cad_gripper --wrist_calib real2sim/assets/real_gripper/wrist_calib --table_in 29.25 --board
(FFW SG2 with the ROBOTIS CAD gripper, wrist cameras calibrated from real recordings, 29.25 in table, far-edge foam board).
It is expanded in argv before parsing, so it is exactly equivalent to typing those flags; flags given after it win.
"""
import sys

REAL_SETUP = ["--robot", "sg2", "--cad_gripper", "--wrist_calib", "real2sim/assets/real_gripper/wrist_calib",
              "--table_in", "29.25", "--board"]
PRESETS = {"--real_setup": REAL_SETUP}


def add_preset_args(parser):
    """Show the presets in --help (they never reach the parsed args: expand_presets removes them)."""
    parser.add_argument("--real_setup", action="store_true",
                        help="Real lab setup: " + " ".join(REAL_SETUP) + " (later flags override).")


def expand_presets(argv=None):
    """argv (default sys.argv[1:]) with every preset flag replaced by the flags it stands for."""
    out = []
    for a in sys.argv[1:] if argv is None else argv:
        out += PRESETS.get(a, [a])
    return out
