"""The real table as measured in the real recordings (replay_test/look/README.md, "Table geometry", 2026-11-17).

One description, the "table" entry of a look file (real2sim/assets/real_look/look.json, look_rod.json), is used for
both the physics (this module: the collision table top and the far-edge board) and the picture (look_apply.add_table:
the visible table top). Scenes switch it on with the look (--real_look, part of --real_sim).

    "table": {"top_z": 0.743,               # m, the user's 29.25 in
              "x": [0.131, 0.93],           # near and far edge (m, env frame)
              "y": [-0.741, 0.821],         # right and left edge; the robot does not stand on the table's centre line
              "thickness": 0.03,
              "board": {"foot_x": 0.92,     # the board's robot-facing face meets the table here
                        "thickness": 0.01, "lean_deg": 20.0, "height": 0.343, "y": [-0.724, 0.82],
                        "tape": 0.035},     # tape border along the bottom of the face (part of the baked face picture)
              "strip": {"x": [0.87, 0.92]}, # the white tape lying on the table in front of the board
              "physics": true, "draw": true}  # optional switches (ablations): collision + board / the drawn top

The env's own table (a 2.28 m wide draped cloth reaching x 1.34) keeps its prim and material (the look hides it and
reuses the material), but loses its collision; an invisible static box of the real size takes over.
"""
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]


def load_spec(look_path):
    """The look file's "table" entry, or None (no look, or a look without one: the env's table stays)."""
    if not look_path:
        return None
    path = pathlib.Path(look_path)
    spec = json.loads((path if path.is_absolute() else REPO / path).read_text()).get("table")
    return spec if spec and spec.get("physics", True) else None     # "physics": false = picture only (ablations)


def board_config(spec):
    """The real board as a BoardConfig for scene.board_cfgs (board only: the look paints the tape)."""
    from real2sim.common.collect_config import BoardConfig
    b = spec["board"]
    y0, y1 = b["y"]
    return BoardConfig(height=b["height"], thickness=b["thickness"], length=y1 - y0, center_y=(y0 + y1) / 2,
                       edge_x=b["foot_x"] + b["thickness"], base_z=spec["top_z"], lean_deg=b["lean_deg"],
                       tape_width=b.get("tape", 0.035), tapes=False)


def apply_real_table(env_cfg, spec):
    """Env config -> the real table's physics: the env table without collision, a static box of the real size whose
    top is at top_z, and the real board (replacing any board_* entries already in the scene config)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from real2sim.common.scene import board_cfgs

    table = env_cfg.scene.table
    env_cfg.scene.table = table.replace(spawn=table.spawn.replace(
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)))
    (x0, x1), (y0, y1), t = spec["x"], spec["y"], spec["thickness"]
    env_cfg.scene.real_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RealTable",
        spawn=sim_utils.CuboidCfg(size=(x1 - x0, y1 - y0, t), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  visible=False),
        init_state=AssetBaseCfg.InitialStateCfg(pos=((x0 + x1) / 2, (y0 + y1) / 2, spec["top_z"] - t / 2)))
    if spec.get("keep_board"):                # ablation: the table's collision only, the scene's own board stays
        return
    for name in [n for n in vars(env_cfg.scene) if n == "board" or n.startswith("board_tape")]:
        delattr(env_cfg.scene, name)          # added by board_cfgs, not fields of the scene config
    for name, c in board_cfgs(board_config(spec)).items():
        setattr(env_cfg.scene, name, c)
