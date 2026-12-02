"""Make real2sim/tasks/toy_throw/collect_throw_yb.py (yellow block into the blue bowl) from collect_throw.py, and let
common/scene.py skip wrist cameras that are not in the scene.

A copy, not an edit: the panda 2k collection is running from collect_throw.py on Sol (each chunk starts a new Python
process, so an edit would reach it mid-run). Merge back into collect_throw.py once that run is done.

    python3 make_collect_throw_yb.py <repo root>
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])
src = (ROOT / "real2sim/tasks/toy_throw/collect_throw.py").read_text()
s = src


def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:90], s.count(old), n)
    s = s.replace(old, new)


# ---- command line
sub('p.add_argument("--object", choices=("toy", "block"), default="toy",',
    'p.add_argument("--object", choices=("toy", "block", "yellow"), default="toy",')
sub('p.add_argument("--ikea", action="store_true",',
    '''p.add_argument("--container", choices=("basket", "bowl"), default="basket",
               help="what the object is thrown into: the woven basket, or the blue slanted bowl (data_local/throw_objects)")
p.add_argument("--block_yaw", type=float, default=0.0,
               help="--object block/yellow with --collect: the block's yaw uniform in +-this (deg); the grasp closes across "
                    "the block's short side, so keep it < 45")
p.add_argument("--bowl_yaw", type=float, nargs=2, default=[0.0, 0.0], metavar=("LO", "HI"),
               help="--container bowl with --collect: the bowl's yaw uniform in [LO, HI] deg (0 = the rim's high side along +x)")
p.add_argument("--aim_json", default=None,
               help="--collect: {plan path: [x, y]} where each grid swing lands THIS object (from a --grid_check run); the "
                    "container is centred there (+- --basket_jitter) instead of at the plan's basket")
p.add_argument("--left_only_record", action="store_true",
               help="--record: no right-arm data and no right-wrist camera (state = left arm + left gripper + head + lift + "
                    "base, 14; action = left arm + left gripper, 8; cameras head + left wrist [+ side unless --no_side_cam])")
p.add_argument("--no_right_cam", action="store_true", help="do not render the right wrist camera at all")
p.add_argument("--no_side_cam", action="store_true", help="no side (viewing) camera: no videos, less rendering")
p.add_argument("--ikea", action="store_true",''')

# ---- objects
sub('BLOCK = a.object == "block"          # --object block: the green block is thrown (grasped at its centre)',
    '''BLOCK = a.object in ("block", "yellow")   # --object block / yellow: a block is thrown (grasped at its centre)
YELLOW = a.object == "yellow"            # the yellow foam block (data_local/throw_objects/yellow_block.usda)
BOWL = a.container == "bowl"             # the blue slanted bowl (data_local/throw_objects/blue_bowl.usda)
THROW_OBJ = REPO / "data_local" / "throw_objects"   # built by real2sim/tasks/toy_throw/sol62/throw_objects/build_throw_objects.py
YELLOW_SIZE, YELLOW_MASS = (0.1238, 0.0476, 0.0381), 0.030   # 4 7/8 x 1 7/8 x 1 1/2 in (user); mass estimated
BOWL_R0, BOWL_TAN, BOWL_RIM_LO = 0.0508, 0.3122, 0.127       # base radius, wall taper, low side of the slanted rim (m)
BLOCK_YAW = None                         # (N,) deg per env, set per batch (--block_yaw)
BOWL_YAW_T = None                        # (N,) deg per env, set per batch (--bowl_yaw)
AIM = None if not a.aim_json else json.load(open(a.aim_json))''')
sub('BASKET_H = BASKET["height"]              # 0.0826 m',
    'BASKET_H = 0.152 if BOWL else BASKET["height"]   # basket 0.0826 m; bowl: mid height of its slanted rim (0.127-0.178)')
sub('BASKET_USD = "basket_round_opaque.usda" if a.real_sim else "basket.usda"   # the real look\'s basket (round, opaque weave)',
    '''BASKET_USD = "basket_round_opaque.usda" if a.real_sim else "basket.usda"   # the real look's basket (round, opaque weave)
if BOWL:
    BASKET_USD = str(THROW_OBJ / "blue_bowl.usda")''')
sub('''    cfg.cube = dataclasses.replace(cfg.cube, compliance=FOAM_BLOCK)
''', '''    cfg.cube = dataclasses.replace(cfg.cube, compliance=FOAM_BLOCK)
    if YELLOW:
        cfg.cube = dataclasses.replace(cfg.cube, size=YELLOW_SIZE, mass=YELLOW_MASS)
''')
sub('''    env_cfg.scene.cube.spawn.visible = BLOCK
''', '''    env_cfg.scene.cube.spawn.visible = BLOCK
    if YELLOW:   # its own rigid body, mass, foam contact and box collider (build_throw_objects.py)
        env_cfg.scene.cube.spawn = sim_utils.UsdFileCfg(usd_path=str(THROW_OBJ / "yellow_block.usda"), visible=True)
    if a.no_right_cam:
        env_cfg.scene.right_wrist_cam = None
''')
sub('''    env_cfg.scene.basket = tray_cfg(xy=PARK_BASKET, z=z, usd=str(ASSETS / BASKET_USD))
''', '''    env_cfg.scene.basket = tray_cfg(xy=PARK_BASKET, z=z, usd=str(ASSETS / BASKET_USD))
    if BLOCK:   # the panda stays parked in the far-left corner (place_toy): hide it, it is not part of a block throw
        env_cfg.scene.toy.spawn.visible = False
''')
sub('''    env_cfg.scene.cam_side = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_side",''', '''    if not a.no_side_cam:
      env_cfg.scene.cam_side = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_side",''')

# ---- recording
sub('''    wrist = scene.wrist_images()
    arrays = {"state": scene.state22().cpu().numpy(), "action": scene.action16().cpu().numpy()}
    images = {"cam_left_wrist": wrist["observation.images.rgb.cam_left_wrist"].cpu().numpy(),
              "cam_right_wrist": wrist["observation.images.rgb.cam_right_wrist"].cpu().numpy(),
              "cam_left_head": scene.head_image().cpu().numpy(),
              "cam_side": isc["cam_side"].data.output["rgb"].torch[..., :3].cpu().numpy()}
    EPREC.add(list(range(N)), arrays, images)''',
    '''    wrist = scene.wrist_images()
    st, ac = scene.state22(), scene.action16()
    if a.left_only_record:      # no right-arm data: state 14 = left arm 7, left gripper, head 2, lift, base 3; action 8
        st, ac = torch.cat([st[:, :8], st[:, 16:]], -1), ac[:, :8]
    arrays = {"state": st.cpu().numpy(), "action": ac.cpu().numpy()}
    images = {"cam_left_wrist": wrist["observation.images.rgb.cam_left_wrist"].cpu().numpy(),
              "cam_left_head": scene.head_image().cpu().numpy()}
    if "cam_right_wrist" in EPREC.camera_files:
        images["cam_right_wrist"] = wrist["observation.images.rgb.cam_right_wrist"].cpu().numpy()
    if "cam_side" in EPREC.camera_files:
        images["cam_side"] = isc["cam_side"].data.output["rgb"].torch[..., :3].cpu().numpy()
    EPREC.add(list(range(N)), arrays, images)''')
sub('''                 EpisodeRecorder(N, {c: f"{c}.mp4" for c in ("cam_left_head", "cam_left_wrist", "cam_right_wrist", "cam_side")},
                                 FPS, arrays=("state", "action")))''',
    '''                 EpisodeRecorder(N, {c: f"{c}.mp4" for c in ("cam_left_head", "cam_left_wrist")
                                     + (() if (a.left_only_record or a.no_right_cam) else ("cam_right_wrist",))
                                     + (() if a.no_side_cam else ("cam_side",))},
                                 FPS, arrays=("state", "action")))''')
sub('    if a.cam_eye:                                   # the recorded side camera (for viewing only), once',
    '    if a.cam_eye and not a.no_side_cam:             # the recorded side camera (for viewing only), once')

# ---- placement: per-env yaw for the block and the bowl
sub('''def place(obj, xy, z, quat):''', '''def yaw_quats(deg):
    """(N,) yaw in deg -> (N, 4) quaternions (x, y, z, w) about world z."""
    h = torch.deg2rad(deg.to(dev).float()) / 2
    return torch.stack([torch.zeros_like(h), torch.zeros_like(h), torch.sin(h), torch.cos(h)], -1)


def place_q(obj, xy, z, q_xyzw):
    """place() with a quaternion (x, y, z, w) per env."""
    pose = torch.zeros(N, 7, device=dev)
    pose[:, 0:2] = xy + org[:, 0:2]
    pose[:, 2] = z + org[:, 2]
    pose[:, 3:] = q_xyzw
    ids = torch.arange(N, device=dev)
    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)


def place(obj, xy, z, quat):''')
sub('''        place(cube, xy, z + cfg.cube.size[2] / 2, (1.0, 0.0, 0.0, 0.0))''',
    '''        if BLOCK_YAW is not None:
            place_q(cube, xy, z + cfg.cube.size[2] / 2, yaw_quats(BLOCK_YAW))
        else:
            place(cube, xy, z + cfg.cube.size[2] / 2, (1.0, 0.0, 0.0, 0.0))''')
sub('''    place(basket, basket_xy, T + 0.001, (math.cos(az2), 0.0, 0.0, math.sin(az2)))''',
    '''    if BOWL_YAW_T is not None:
        place_q(basket, basket_xy, T + 0.001, yaw_quats(BOWL_YAW_T))
    else:
        place(basket, basket_xy, T + 0.001, (math.cos(az2), 0.0, 0.0, math.sin(az2)))''')

# ---- "in the container"
sub('''    in_basket = (d.abs() < BASKET_IN).all(-1) & (c[:, 2] < T + BASKET_H + 0.02)''',
    '''    in_basket = in_container(c, d, T)''')
sub('''        in_b = (d.abs() < BASKET_IN).all(-1) & (c[:, 2] < T + BASKET_H + 0.02)''',
    '''        in_b = in_container(c, d, T)''')
sub('''def place_toy(xy, z):''', '''def in_container(c, d, T):
    """c (N, 3) the object's centre, d (N, 2) its offset from the container's centre (env frame), T the table top."""
    if BOWL:   # below the slanted rim's low side and inside the wall at that height
        zr = (c[:, 2] - T).clamp(0.0, BOWL_RIM_LO)
        return (d.norm(dim=-1) < BOWL_R0 + zr * BOWL_TAN - 0.004) & (c[:, 2] - T < BOWL_RIM_LO + 0.01)
    return (d.abs() < BASKET_IN).all(-1) & (c[:, 2] < T + BASKET_H + 0.02)


def place_toy(xy, z):''')

# ---- collect: per-batch yaw draws, container at the measured landing of each swing
sub('''            bxy = (torch.tensor([GRID[int(i)][1]["basket"] for i in gi], dtype=torch.float32)
                   + (torch.rand(N, 2, generator=gen_) * 2 - 1) * a.basket_jitter)''',
    '''            centre = (torch.tensor([AIM[os.path.relpath(GRID[int(i)][0], str(REPO))] for i in gi], dtype=torch.float32)
                      if AIM is not None else torch.tensor([GRID[int(i)][1]["basket"] for i in gi], dtype=torch.float32))
            bxy = centre + (torch.rand(N, 2, generator=gen_) * 2 - 1) * a.basket_jitter
        BLOCK_YAW = (torch.rand(N, generator=gen_) * 2 - 1) * a.block_yaw if (BLOCK and not a.grid_check) else None
        BOWL_YAW_T = ((a.bowl_yaw[0] + torch.rand(N, generator=gen_) * (a.bowl_yaw[1] - a.bowl_yaw[0]))
                      if (BOWL and not a.grid_check) else None)''')
sub('''                        grip_open_cmd=cfg.grasp.gripper_open, object="panda",''',
    '''                        grip_open_cmd=cfg.grasp.gripper_open,
                        object={"toy": "panda", "block": "green block",
                                "yellow": "yellow foam block 123.8 x 47.6 x 38.1 mm, 0.03 kg"}[a.object],
                        container=("blue slanted bowl (base 4 in, rim 5 / 7 in high)" if BOWL else "woven basket"),
                        block_yaw_deg=(round(float(BLOCK_YAW[i]), 2) if BLOCK_YAW is not None else None),
                        container_yaw_deg=(round(float(BOWL_YAW_T[i]), 2) if BOWL_YAW_T is not None else None),
                        record_layout=("left arm only: state 14 = arm_l_joint1-7, gripper_l_joint1, head_joint1-2, "
                                       "lift_joint, linear_x, linear_y, angular_z; action 8 = arm_l_joint1-7, "
                                       "gripper_l_joint1" if a.left_only_record else "both arms: state 22, action 16"),''')
# ---- --eval_policy for the yellow-block policies (2026-11-27): layouts carry the block's and the bowl's yaw; a
#      left-arm-only policy (8-dim action) drives the left arm only and the right arm holds where it started
sub('''        T = start(txy, bxy)                        # both arms at home (the demos' start), toy + basket placed
        tick()                                     # one held tick: the cameras' first images''',
    '''        if "block_yaw_deg" in chunk[0]:            # yellow-block layouts (eval/make_points_yb.py): the yaws too
            BLOCK_YAW = torch.tensor([q_["block_yaw_deg"] for q_ in chunk], dtype=torch.float32)
            BOWL_YAW_T = torch.tensor([q_["bowl_yaw_deg"] for q_ in chunk], dtype=torch.float32)
        T = start(txy, bxy)                        # both arms at home (the demos' start), toy + basket placed
        tick()                                     # one held tick: the cameras' first images
        RHOLD = scene.targets[:, RARM].clone()     # left-arm-only policy: the right arm stays here (--right_park)''')
sub('''                scene.targets[:, LARM] = v[:, 0:7]
                scene.targets[:, RARM] = v[:, 8:15]
                scene.set_gripper_targets("l", v[:, 7])          # no clamp, as on the robot
                scene.set_gripper_targets("r", v[:, 15])''',
    '''                scene.targets[:, LARM] = v[:, 0:7]
                scene.set_gripper_targets("l", v[:, 7])          # no clamp, as on the robot
                if ADIM >= 16:
                    scene.targets[:, RARM] = v[:, 8:15]
                    scene.set_gripper_targets("r", v[:, 15])
                else:                                            # 8-dim action: left arm + gripper only
                    scene.targets[:, RARM] = RHOLD''')
s = s.replace('"""Toy-throw demo (sim only, scripted, no policy):',
              '"""collect_throw_yb.py = collect_throw.py + --object yellow, --container bowl, --block_yaw, --bowl_yaw, --aim_json,\n'
              '--left_only_record, --no_right_cam, --no_side_cam (made by make_collect_throw_yb.py on 2026-11-27).\n\n'
              'Toy-throw demo (sim only, scripted, no policy):', 1)
(ROOT / "real2sim/tasks/toy_throw/collect_throw_yb.py").write_text(s)

# ---- scene.py: skip wrist cameras that are not in the scene (--no_right_cam)
sp = ROOT / "real2sim/common/scene.py"
t = sp.read_text()
old = '''                                k=self.scene_cfg.wrist_rot90, dims=(1, 2)) for key, cam in WRIST_CAMERAS.items()}'''
new = '''                                k=self.scene_cfg.wrist_rot90, dims=(1, 2)) for key, cam in WRIST_CAMERAS.items()
               if cam["name"] in self.unwrapped.scene.sensors}       # a scene may leave a wrist camera out'''
if new not in t:
    assert t.count(old) == 1
    sp.write_text(t.replace(old, new))
print("ok")
