"""Command-line presets shared by the collectors and evaluations.

--real_setup stands for the flags that make the simulated scene match the real lab setup:
    --robot sg2 --cad_gripper --wrist_calib real2sim/assets/real_gripper/wrist_calib --table_in 29.25 --board
(FFW SG2 with the ROBOTIS CAD gripper, wrist cameras calibrated from real recordings, 29.25 in table, far-edge foam board).
--real_sim is --real_setup plus what replaying real episodes in the sim measured (real2sim/replay_test/README.md):
    --head_calib real2sim/assets/real_gripper/head_calib/head.json --real_dynamics --foam_block --thin_cup --real_look
(the real ZED head lens on the fitted mount; real arm/gripper command delays, gripper closing speed, 120 Hz physics;
the lime block as soft as the real foam, block scripts only; the cup with a thin collider wall, cup scripts only; the
look fitted to the real frames camera by camera: lights, materials, lens, mounts, lab background, colour response).
Presets are expanded in argv before parsing, so they are exactly equivalent to typing those flags; flags given after
them win.
"""
import json
import os
import sys

REAL_SETUP = ["--robot", "sg2", "--cad_gripper", "--wrist_calib", "real2sim/assets/real_gripper/wrist_calib",
              "--table_in", "29.25", "--board"]
REAL_LOOK = "real2sim/assets/real_look/look.json"
REAL_SIM = REAL_SETUP + ["--head_calib", "real2sim/assets/real_gripper/head_calib/head.json", "--real_dynamics",
                         "--foam_block", "--thin_cup", "--real_look", REAL_LOOK]
# The handover cup with a thin collider wall and a soft contact (build: real2sim/assets/objects/build_usd.py
# cup_handover_real 1.0 0.003 soft=3000): replaying the real cup episodes, the default cup's 12 mm wall (thick so scripted
# pinches are robust) placed 1/19 cups, the 3 mm wall 7-10/19; the soft contact makes the right hand stop on the cup where
# the real one does (replay_test/README.md).
REAL_CUP_USD = "cup_handover_real_x1.00_w3mm_soft3000.usda"
PRESETS = {"--real_setup": REAL_SETUP, "--real_sim": REAL_SIM}


def add_preset_args(parser):
    """Show the presets in --help (they never reach the parsed args: expand_presets removes them), and add the flags
    --real_sim adds to --real_setup."""
    parser.add_argument("--real_setup", action="store_true",
                        help="Real lab setup: " + " ".join(REAL_SETUP) + " (later flags override).")
    parser.add_argument("--real_sim", action="store_true",
                        help="--real_setup plus the replay-test measurements: " + " ".join(REAL_SIM[len(REAL_SETUP):]))
    add_real_sim_args(parser)


def add_real_sim_args(parser):
    parser.add_argument("--head_calib", default=None,
                        help="Head camera = real ZED lens on this fitted mount (assets/real_gripper/head_calib/head.json).")
    parser.add_argument("--real_dynamics", action="store_true",
                        help="Real command delays (arm 110 ms, gripper 30 ms extra), gripper speed 1.35 rad/s, "
                             "120 Hz physics (common/env.py RealDynamics).")
    parser.add_argument("--foam_block", action="store_true",
                        help="The block is as soft as the real foam (collect_config.FOAM_BLOCK; block scripts).")
    parser.add_argument("--light_scale", type=float, default=None,
                        help="All light intensities x this (0.7 matches the real images' brightness).")
    parser.add_argument("--real_look", nargs="?", const=REAL_LOOK, default=None,
                        help="The look fitted to the real frames, camera by camera (replay_test/look/README.md): real "
                             "ceiling panels, table / object / robot materials, real lens + mounts, the lab around the "
                             f"table, each camera's distortion and colour response. Default file: {REAL_LOOK}.")
    parser.add_argument("--thin_cup", action="store_true",
                        help=f"Cup scripts: the handover cup with a 3 mm collider wall and soft contact ({REAL_CUP_USD}).")


def apply_real_sim_args(args, scene_cfg, cube_cfg=None):
    """Copy --head_calib / --real_dynamics into a SceneConfig and --foam_block into a CubeConfig (when given)."""
    if getattr(args, "head_calib", None):
        scene_cfg.head_calib = os.path.abspath(args.head_calib)
        json.load(open(scene_cfg.head_calib))  # fail early on a bad path
    if getattr(args, "real_dynamics", False):
        from real2sim.common.env import RealDynamics
        scene_cfg.real_dynamics = RealDynamics()
    if getattr(args, "light_scale", None) is not None:
        scene_cfg.light_scale = args.light_scale
    if getattr(args, "real_look", None):
        scene_cfg.real_look = os.path.abspath(args.real_look)
        json.load(open(scene_cfg.real_look))  # fail early on a bad path
    if getattr(args, "thin_cup", False):
        scene_cfg.cup_usd = REAL_CUP_USD
    if getattr(args, "foam_block", False) and cube_cfg is not None:
        from real2sim.common.collect_config import FOAM_BLOCK
        cube_cfg.compliance = FOAM_BLOCK
    return scene_cfg


def expand_presets(argv=None):
    """argv (default sys.argv[1:]) with every preset flag replaced by the flags it stands for."""
    out = []
    for a in sys.argv[1:] if argv is None else argv:
        out += PRESETS.get(a, [a])
    return out
