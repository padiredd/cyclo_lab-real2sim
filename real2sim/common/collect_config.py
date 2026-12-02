"""All the numbers for the sim pick-cube data collection, in one place.

Every value here was chosen to match the real put-blocks-in-bowl recordings (see REAL_DATA_FINDINGS.md); the comment on
each field says where it comes from. Change a value here, not in the code that uses it.
"""
from dataclasses import dataclass, field


@dataclass
class CubeConfig:
    """The block: 5 x 5 cm footprint, 4 cm tall, vertical through-hole of 1 cm radius (user spec, 2026-10-28)."""
    size: tuple = (0.05, 0.05, 0.04)  # m: length (x), width (y), height (z)
    hole_radius: float = 0.01         # m, vertical hole through the centre
    mass: float = 0.05                # kg; light, like foam.
    friction: float = 1.5             # high and "max"-combined so the gripper's material does not average it down.
    color: tuple = (0.352, 0.578, 0.0)  # lime foam green, sRGB #A0C800 (user, 2026-10-28) converted to linear RGB
    spawn_z: float = 0.755            # m; dropped from just above the table and settles during the reset.
    compliance: tuple | None = None   # (stiffness N/m, damping N s/m): PhysX compliant contact, so the gripper sinks into
                                      # the block like into the real foam (FOAM_BLOCK, --foam_block); None = rigid


# The real lime foam block: with the sim gripper's 30 N m a 10000 N/m contact makes the sim gripper stop where the real
# one does in the replayed real grasps (0.78-0.83; a rigid block stops it at 0.68) and every grasp still lifts the block
# (replay_test/README.md, block30_k* sweeps).
FOAM_BLOCK = (10000.0, 50.0)


@dataclass
class SamplingConfig:
    """Where the block is placed each episode (env frame): a fixed centre just below the left wrist camera at the
    yaml start pose, plus a uniform jitter of +- jitter m in x and y and +- yaw_jitter_deg in yaw; or, when area is
    set, uniform over that rectangle. Either way, positions out of the arm's reach are resampled."""
    area: tuple | None = None         # (x0, x1, y0, y1) m; replaces centre +- jitter when set (--area). The reach limit
                                      # cuts it at x ~0.50-0.53 (a 0.53 m disc around the shoulder at (0.006, 0.228))
    centre: tuple = (0.50, 0.19)      # m. The table point straight below the left wrist camera at the yaml start is
                                      # (0.615, 0.175) (analysis/probe_start_camera.py) but that is 0.86 m from the
                                      # shoulder, beyond the arm's 0.81 m reach at table height; this is the nearest
                                      # reachable point on the same line, still in the wrist camera's view
    jitter: float = 0.03              # m, uniform +- in x and y
    yaw_jitter_deg: float = 10.0      # deg, uniform +-
    yaw_abs_range: tuple = None       # (lo, hi) deg: |yaw| uniform in [lo, hi] with a random sign instead (overrides yaw_jitter_deg)
    max_shoulder_dist: float = 0.80   # m from the shoulder (arm_<side>_link2) to the block centre; the arm spans 0.81 m
                                      # fully stretched, so positions beyond this are resampled
    ring: tuple | None = None         # (rmin, rmax, bearing_min_deg, bearing_max_deg): also require the block's horizontal
                                      # distance from the shoulder in [rmin, rmax] and its bearing (0 = +x, + toward +y)
                                      # in range; for reach tests (--ring). None = off
    reach_profile: tuple | None = None  # ((bearing_deg, max_r_m), ...) ascending bearings: keep only blocks whose horizontal
                                      # distance from the shoulder is <= the profile radius at their bearing (linear in
                                      # between, constant past the last) and whose bearing is >= the first one; with area as
                                      # the bounding box this samples uniformly inside the measured pickable region
                                      # (--reach_profile, reports/head_cam_region/README.md)
    reach_centre: tuple | None = None   # (x, y) the reach_profile is measured from; None = live shoulder (arm_<side>_link2,
                                      # read before the reset). The profile was measured around (0.006, 0.228); the live
                                      # shoulder is ~(-0.020, 0.2275), so None places the limit 2.6 cm short (region10k)
    exclude_live_profile: bool = False  # also drop blocks inside the profile around the live shoulder (region10k top-up strip)


@dataclass
class GraspConfig:
    """How the hand approaches the cube. Angles from the real demos (10th-90th percentile): approach tilted 12-31 deg
    from vertical, pointing forward and toward the robot's centre (azimuth -83..-8 deg), fingers closing along the
    robot's left-right axis."""
    # 2026-10-30 (user): approach straight down and grasp the block at half height. Before: tilt 12-31 deg and azimuth
    # -70..-10 deg from the real demos, pad tips 1 cm below the block centre.
    tilt_deg: tuple = (0.0, 0.0)          # angle of the approach axis from vertical, sampled uniformly (0 = top-down)
    azimuth_deg: tuple = (0.0, 0.0)       # direction of the approach axis' horizontal part (0 = +x, forward); unused at tilt 0
    closing_axis_world: tuple = (0.0, 1.0, 0.0)  # the cube face axis closest to this becomes the closing axis
    pad_tip_below_centre: float = -0.005  # m; the finger-pad tips end this far below the cube centre at the grasp
                                          # (-0.005 = fingertips 0.5 cm above the block's half height, user 2026-10-30;
                                          # 0 = at half height; the old 0.01 put them 1 cm off the table)
    table_clearance: float = 0.005        # m; the grasp is raised if needed so the LOWER pad tip (a tilted approach
                                          # puts one pad lower than the other) stays this far above the table
    pregrasp_dist: float = 0.08           # m back from the grasp point along the approach axis
    lift_height: float = 0.12             # m straight up after the grasp
    # phase durations in seconds (reach, approach, close, hold, lift, final hold). Real: close 0.67 s, hold 0.5 s.
    durations_s: tuple = (5.0, 2.0, 0.7, 0.5, 1.5, 0.5)
    extra_s: float = 2.0                  # a motion phase may take this much longer to converge before moving on
    pos_tol: float = 0.01                 # m, convergence tolerance for a motion phase
    ang_tol_deg: float = 5.0              # deg
    gripper_open: float = 0.2577          # the yaml start value (real demos: 0.157)
    gripper_close: float = 0.79           # real close command (median 0.79); the fingers stop on the cube


@dataclass
class IKConfig:
    max_joint_step: float = 0.05   # rad per tick = 0.75 rad/s at 15 Hz (real peak during a reach: ~0.5 rad/s)
    damping: float = 0.05
    posture_gain: float = 0.1
    locked_joints: tuple = ("joint3",)  # arm joint3 never moves in the real demos (stays at -2.3 / +2.3)


@dataclass
class BoardConfig:
    """Foam board standing on the table's far edge to hide the lab behind it, as on the real table (photo, 2026-10-28):
    light-grey foam face toward the robot framed by white tape, bottom taped to the table top, top leaning away."""
    height: float = 0.343              # m, 13.5 in (user measurement)
    thickness: float = 0.01            # m, foam board
    length: float = 2.00               # m, the table top's width, centred on y = 0. The table mesh is a draped cloth:
                                       # its top is flat to |y| 0.98 and rolls over by |y| 1.02 (analysis/preview_board.py);
                                       # the 2.28 m bounding box is the drape below the top
    edge_x: float = 1.245              # m, the visible far edge of the table top (flat to x 1.24, drops at 1.25; the
                                       # 1.336 bounding box is the drape/legs); the board's back face is flush with it
    base_z: float = 0.724              # m, the table top surface near the far edge (mesh 0.720-0.726 there)
    lean_deg: float = 20.0             # top tilted away from the robot about the bottom edge, estimated from the photo
                                       # (the head camera cannot resolve it: the top row moves < 2 px for 10-30 deg)
    face_color: tuple = (0.18, 0.18, 0.18)  # linear RGB, light-grey foam, lighter than the table (user; 0.35, 0.25 too white)
    tape_width: float = 0.035          # m, the tape border along the bottom of the robot-facing face
    bottom_tape_color: tuple = (0.35, 0.35, 0.35)  # linear RGB, that border: a bit brighter than the face (user; 0.5 too bright)
    # White tape on the table, as in the real head camera (omkarpatil/pick-blue-cylinder-right-armx2, first frames):
    table_tape_color: tuple = (0.40, 0.40, 0.40)   # linear RGB, white tape, toned down from 0.83 (user; 0.6 barely
                                                   # changed it: the lit table-top tape saturates near 240/255)
    table_tape_width: float = 0.05     # m, the long strip on the table along the board's bottom edge (2 in tape)
    patch_width: float = 0.05          # m along x, the two small patches taped over the table's left and right edges
    patch_gap: float = 0.315           # m from the board's bottom edge to the patch centres: 0.36 matched the real
                                       # patches' head-camera rows (180-192); moved 4.5 cm away from the robot (user)
    # Each patch lies flat on the table top and folds down over the side edge. (|y|, z) points of the table surface
    # under it, measured from the cloth mesh at x 0.875 on both sides (analysis/preview_board.py, patch-edge profile):
    # flat to |y| 0.965, rounded edge down to z ~0.66 at |y| 1.005, where the skirt hangs straight down.
    patch_profile: tuple = ((0.915, 0.7255), (0.965, 0.7235), (0.975, 0.7160), (0.982, 0.7030), (0.988, 0.6850),
                            (0.995, 0.6680), (1.005, 0.6570))
    center_y: float = 0.0              # m, the board's centre along y (the real board spans the real table's width,
                                       # which is not centred on the robot: common/real_table.py)
    tapes: bool = True                 # the visual-only tape cuboids; off when the real look paints the tape instead


@dataclass
class SurroundingsConfig:
    """Backdrop around the table for the head camera (surroundings/README.md): a floor patch over the grid ground plane
    and three walls, per env. Each episode it shows a real lab background projected from the head camera
    (surroundings/bake_backdrops.py; p_real), library textures tiled over floor and walls (p_texture), or nothing (the
    rest: the original grid floor). Invisible to secondary rays, so the table's lighting, shadows and reflections are
    unchanged. Within +-3 m of the env origin, well inside the 10 m env spacing."""
    baked_dir: str = "data_local/backgrounds/baked"
    variants: tuple = ()              # real variant names under baked_dir; empty = every real variant there
    p_real: float = 0.4               # share of episodes with a real lab background
    p_texture: float = 0.5            # share with random library textures (floor and walls drawn separately)
    textures_dir: str = "data_local/textures/ambientcg"   # surroundings/fetch_textures.py
    texture_split: str = "train"      # "train", "heldout" (textures kept out of training, for evaluation) or "all"
    texture_gain: float = 1.0         # multiplies the library textures' colour (lit by the scene's lights)
    tile_m: tuple = (0.5, 2.0)        # m, the texture repeats every tile_m (uniform per episode)
    emissive_scale: float = 1.0       # real backgrounds: texture -> emitted colour (the tone table does the matching)
    x_range: tuple = (-1.0, 3.0)      # m, env frame: the floor patch and side walls run from behind the robot to the back wall
    y_half: float = 2.5               # m, side walls at y = +-y_half
    wall_height: float = 2.5          # m; the head camera's highest ray hits the back wall at ~0.7 m
    floor_z: float = 0.003            # m, just above the ground plane (z = 0) so its grid is hidden
    texture_px: int = 1024            # texels along each surface's longer side (real backgrounds)


@dataclass
class TableRandConfig:
    """The table's look per episode (scene_rand.TableRandomizer): the nominal grey glossy table (p_nominal), a random
    flat colour (p_color), or a library texture tiled over it (the rest). Geometry and physics are unchanged."""
    p_nominal: float = 0.25
    p_color: float = 0.25
    color_value: tuple = (0.02, 0.25) # linear diffuse brightness (HSV value) of the flat colours; nominal is 0.05
                                      # (it renders at grey ~140 mostly through reflections); 0.5 washed out to ~230
    color_saturation: tuple = (0.0, 0.6)
    color_roughness: tuple = (0.1, 0.6)   # nominal 0.15 (glossy: the ceiling lights' glare spots)
    textures_dir: str = "data_local/textures/ambientcg"
    texture_split: str = "train"
    texture_gain: float = 0.2         # multiplies the textures' colour; 0.5 rendered most tables at grey 200-240
    texture_roughness: tuple = (0.15, 0.7)  # fixed per texture (seeded), so some textured tables still show glare
    tile_m: tuple = (0.3, 1.2)        # m, texture repeat size on the table


@dataclass
class LightRandConfig:
    """The lights per episode (scene_rand.LightRandomizer): per env, the two ceiling lights (their reflections are the
    glare spots on the table) move, dim/brighten and change colour temperature; the shared dome light changes once per
    reset. p_nominal keeps the original lights."""
    p_nominal: float = 0.2
    ceiling_shift_xy: float = 0.6     # m, uniform +- around the nominal positions (2.8, -1.1) and (0.95, 1.0)
    ceiling_z: tuple = (2.4, 3.2)     # m; nominal 2.8
    ceiling_intensity_scale: tuple = (0.4, 1.6)
    dome_intensity_scale: tuple = (0.6, 1.4)
    shared_level: tuple | None = None # (lo, hi): one brightness level per episode, log-uniform, that scales BOTH ceiling
                                      # lights (each also gets per_light_jitter), so whole scenes get dark or bright;
                                      # None = the old independent per-light ceiling_intensity_scale draws
    per_light_jitter: tuple = (0.7, 1.4)
    dome_level: tuple | None = None   # (lo, hi): log-uniform dome scale per reset instead of dome_intensity_scale; the dome is
                                      # one shared light, so this varies brightness between batches (the ceiling level varies it
                                      # within a batch)
    color_temperature: tuple = (3500.0, 7000.0)  # K; warm-white to daylight (3000 K tinted the whole scene beige)


@dataclass
class CameraRandConfig:
    """Camera mount and lens per episode (scene_rand.CameraRandomizer): every camera's pose relative to its link is moved
    by a uniform +- pos_m per axis and turned by a uniform +- rot_deg about each of its own axes, and its field of view is
    scaled by 1 +- fov_scale. Our mounts are the ROBOTIS URDF ones (wrist yaw 0 since 2026-10-30), so the real ones are off by about this
    much; the training-time 2D affine cannot change what a camera sees past an edge. p_nominal keeps the calibrated pose."""
    p_nominal: float = 0.2
    wrist_pos_m: float = 0.005
    wrist_rot_deg: float = 1.0
    head_pos_m: float = 0.015
    head_rot_deg: float = 2.0
    fov_scale: float = 0.03


@dataclass
class CubeRandConfig:
    """The block's look per episode (scene_rand.CubeLookRandomizer): the lime colour jittered in sRGB HSV (real foam looks
    different under other lights and auto-exposure; the training hue jitter shifts the whole image, not the block alone)
    and a random roughness (PreviewSurface default 0.5). Size and physics unchanged. p_nominal keeps the nominal look."""
    p_nominal: float = 0.2
    hue: float = 0.05                 # +- in hue units (1 = full circle); lime is at 0.21
    saturation: float = 0.1           # +-, clipped to [0, 1] (lime is fully saturated, so this only lowers it)
    value: float = 0.1                # +-
    roughness: tuple = (0.3, 0.8)


@dataclass
class TrajectoryRandConfig:
    """Per-episode variation of the scripted grasp (grasp_planner.GraspPlanner), so the demos are not one path at one
    pace (every nominal demo is 153 ticks): each phase duration is scaled independently, the gripper waits a random
    time at the grasp point before closing, the pre-grasp distance and lift height vary, and the reach bends through a
    random offset (largest mid-reach, zero at both ends). Start pose and grasp angles are as before."""
    duration_scale: tuple = (0.75, 1.35)   # per phase, uniform
    close_delay_s: tuple = (0.0, 0.5)      # s at the grasp point, fingers still open
    pregrasp_dist: tuple = (0.05, 0.11)    # m; nominal 0.08
    lift_height: tuple = (0.08, 0.15)      # m; nominal 0.12
    via_xy: float = 0.04                   # m, uniform +- in x and y, mid-reach
    via_z: tuple = (0.0, 0.06)             # m, mid-reach


@dataclass
class SceneConfig:
    fps: int = 15                  # control and recording rate, as in the real data
    wrist_rot90: int = 1           # wrist images rotated to portrait 424x240 like the real recordings
    wrist_yaw_deg: float = 0.0     # 0 = exactly the ROBOTIS URDF mount (2026-10-30, user); -4.5 was the old tweak
    wrist_calib: str | None = None  # dir with left.json/right.json from real_gripper/analysis/calibrate_wrist_cam.py
    gripper_armature: float = 0.01
    head_camera: bool = True       # also record the 672x376 head camera
    env_spacing: float = 10.0      # m between parallel envs (no neighbour visible in any camera)
    settle_ticks: int = 60         # ticks after a reset before recording: the block settles in a few, but the renderer
                                   # keeps a translucent ghost of the block at its previous position for ~2-3 s
    board: BoardConfig | None = None  # the far-edge foam board (--board); None = the original scene without it
    surroundings: SurroundingsConfig | None = None  # randomized backdrop (--surroundings); None = the grid floor
    table_rand: TableRandConfig | None = None       # randomized table look (--rand_table); None = nominal
    light_rand: LightRandConfig | None = None       # randomized lights (--rand_lights); None = nominal
    camera_rand: CameraRandConfig | None = None     # jittered camera mounts and FOV (--rand_cameras); None = calibrated
    cube_rand: CubeRandConfig | None = None         # jittered block colour (--rand_cube); None = nominal lime
    robot: str = "bg2"             # "bg2" = the env's FFW_BG2; "sg2" = FFW_SG2, the real robot's model (--robot sg2)
    rev1_pads: bool = False        # RH-P12-RN(A) Rev 1 fingertip pads on the fingers (--rev1_pads, real_gripper/)
    cad_gripper: bool = False      # SG2 only: ROBOTIS's RH-P12-RN CAD as the gripper visuals (real_gripper/cad/)
    table_raise: float = 0.0       # m the table, board and block go up (--table_29in: TABLE_29IN_RAISE)
    head_calib: str | None = None  # json {offset_pos, offset_rot}: real ZED lens + mount fitted to the real head frames
                                   # (assets/real_gripper/head_calib/head.json, --head_calib); None = the USD's camera
    real_dynamics: object = None   # common.env.RealDynamics(): real command delays, gripper speed, physics rate
                                   # (--real_dynamics, replay_test/README.md); None = the env as before
    light_scale: float = 1.0       # all light intensities x this (--light_scale; 0.7 matched the real images' brightness
                                   # in all cameras and tasks, replay_test/README.md)
    real_look: str | None = None   # look json fitted to the real frames (--real_look; common/real_look.py,
                                   # replay_test/look/README.md): ceiling panels, table / object / robot materials,
                                   # real lens and camera mounts, the lab around the table, and each camera's lens
                                   # distortion + colour response on the images. Replaces light_scale. None = off
    cup_usd: str | None = None     # cup_basket scenes: this cup file (data_local/can_tray_assets) instead of the scene's
                                   # default; --thin_cup = REAL_CUP_USD (1.5 -> 3 mm collider wall instead of 12 mm)


# The sim table top (where objects rest) is at 0.7256 m; the real table is 29 in = 0.7366 m (user, 2026-10-29).
TABLE_29IN_RAISE = 0.011
SCANNED_TABLE_TOP = 0.7256      # m, the env's scanned table top (BG2 scene); raises are relative to it


def table_raise_for_inches(height_in):
    """Table-top raise (m) that puts the top at height_in inches (29.25 in = 0.7430 m, user 2026-10-30)."""
    return round(height_in * 0.0254 - SCANNED_TABLE_TOP, 4)


@dataclass
class SuccessConfig:
    lift_thresh: float = 0.05      # m the cube must rise above its settled height
    closed_margin: float = 0.05    # the finger joint must stop this far short of the close command (cube in the grip)


@dataclass
class CollectConfig:
    cube: CubeConfig = field(default_factory=CubeConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    ik: IKConfig = field(default_factory=IKConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    success: SuccessConfig = field(default_factory=SuccessConfig)
    traj_rand: TrajectoryRandConfig | None = None   # varied grasp timing and path (--rand_traj); None = nominal
    arm: str = "l"                 # which arm picks ("l" like the real pink-cube pick, or "r")
