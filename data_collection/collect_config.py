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


@dataclass
class SamplingConfig:
    """Where the block is placed each episode (env frame): a fixed centre just below the left wrist camera at the
    yaml start pose, plus a uniform jitter of +- jitter m in x and y and +- yaw_jitter_deg in yaw."""
    centre: tuple = (0.50, 0.19)      # m. The table point straight below the left wrist camera at the yaml start is
                                      # (0.615, 0.175) (analysis/probe_start_camera.py) but that is 0.86 m from the
                                      # shoulder, beyond the arm's 0.81 m reach at table height; this is the nearest
                                      # reachable point on the same line, still in the wrist camera's view
    jitter: float = 0.03              # m, uniform +- in x and y
    yaw_jitter_deg: float = 10.0      # deg, uniform +-
    max_shoulder_dist: float = 0.80   # m from the shoulder (arm_<side>_link2) to the block centre; the arm spans 0.81 m
                                      # fully stretched, so positions beyond this are resampled


@dataclass
class GraspConfig:
    """How the hand approaches the cube. Angles from the real demos (10th-90th percentile): approach tilted 12-31 deg
    from vertical, pointing forward and toward the robot's centre (azimuth -83..-8 deg), fingers closing along the
    robot's left-right axis."""
    tilt_deg: tuple = (12.0, 31.0)        # angle of the approach axis from vertical, sampled uniformly
    azimuth_deg: tuple = (-70.0, -10.0)   # direction of the approach axis' horizontal part (0 = +x, forward)
    closing_axis_world: tuple = (0.0, 1.0, 0.0)  # the cube face axis closest to this becomes the closing axis
    pad_tip_below_centre: float = 0.01    # m; the finger-pad tips end this far below the cube centre at the grasp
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
    face_color: tuple = (0.35, 0.35, 0.35)  # linear RGB, near-white foam, clearly lighter than the table (user)
    tape_color: tuple = (0.83, 0.83, 0.83)  # linear RGB, white tape on the side borders (sRGB ~235)
    bottom_tape_color: tuple = (0.50, 0.50, 0.50)  # linear RGB, bottom border + strip on the table: a bit brighter
                                                   # than the face, dimmer than the side tape (user)
    tape_width: float = 0.035          # m, tape border on the face and the strip holding the bottom to the table


@dataclass
class SceneConfig:
    fps: int = 15                  # control and recording rate, as in the real data
    wrist_rot90: int = 1           # wrist images rotated to portrait 424x240 like the real recordings
    wrist_yaw_deg: float = -4.5    # wrist camera mount calibration (see scripts/scripts/lib/sim_cameras.py)
    gripper_armature: float = 0.01
    head_camera: bool = True       # also record the 672x376 head camera
    env_spacing: float = 10.0      # m between parallel envs (no neighbour visible in any camera)
    settle_ticks: int = 60         # ticks after a reset before recording: the block settles in a few, but the renderer
                                   # keeps a translucent ghost of the block at its previous position for ~2-3 s
    board: BoardConfig | None = None  # the far-edge foam board (--board); None = the original scene without it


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
    arm: str = "l"                 # which arm picks ("l" like the real pink-cube pick, or "r")
