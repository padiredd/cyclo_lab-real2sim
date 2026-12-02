"""Wrist and head cameras of the real FFW SG2, added to a Cyclo Lab FFW_BG2 env config.

Shared by rollout_diffusion_policy.py and align_rod_to_real.py so both render exactly what the policy sees.
Import only after the Isaac Sim app is launched.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

ROBOT_PRIM = "{ENV_REGEX_NS}/Robot/ffw_bg2_follower"

# Camera mounts and lenses are copied from the cameras authored in FFW_SG2.usd (cam_wrist_left/right, zed/cam_head),
# which BG2's USD lacks. BG2's camera_l_link/camera_r_link/head_link2 frames match SG2's, so the poses carry over.
# The USD camera prims are oriented in the USD/OpenGL camera convention (-Z forward, +Y up).

# Policy camera key -> sim wrist camera (RealSense D405: 87 x 58 deg FOV).
WRIST_CAMERAS = {
    "observation.images.rgb.cam_left_wrist": dict(
        name="left_wrist_cam",
        prim_path=f"{ROBOT_PRIM}/left_arm/arm_l_link7/camera_l_bottom_screw_frame/camera_l_link/left_wrist_cam",
    ),
    "observation.images.rgb.cam_right_wrist": dict(
        name="right_wrist_cam",
        prim_path=f"{ROBOT_PRIM}/right_arm/arm_r_link7/camera_r_bottom_screw_frame/camera_r_link/right_wrist_cam",
    ),
}


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def wrist_cam_offset(wrist_yaw_deg, calib=None):
    """Mount pose = camera_l/r_link, identical in FFW_SG2.usd and ai_worker's ffw_sg2_follower.urdf, turned by
    wrist_yaw_deg about camera_link's z axis (positive = away from the gripper). calib (optional) = the per-camera
    correction fitted from the real recordings (real2sim/assets/real_gripper/calibration/calibrate_wrist_cam.py):
    {"offset_pos": translation in the camera_link frame, "offset_rot": correction * opengl base rotation}."""
    yaw = math.radians(-wrist_yaw_deg) / 2
    base = tuple(calib["offset_rot"]) if calib else (0.5, 0.5, -0.5, -0.5)
    return CameraCfg.OffsetCfg(
        pos=tuple(calib["offset_pos"]) if calib else (0.0, 0.0, 0.0),
        rot=_quat_mul((math.cos(yaw), 0.0, 0.0, math.sin(yaw)), base),
        convention="opengl",
    )


# The USD/URDF mount puts the gripper ~31 deg off-axis along the image's horizontal axis. A landscape render (87 deg
# across) rotated to portrait 424x240 (--wrist_rot90 1) puts it along the bottom edge as in the real wrist videos;
# those show a bit more gripper (fingertips ~110 px up, the gripper body as a band along the bottom), which a 4.5 deg
# turn toward the gripper reproduced (the old --wrist_yaw_deg -4.5; since 2026-10-30 the default is 0 = exactly the ROBOTIS mount). Aperture is picked per render orientation so the
# horizontal FOV is 87 deg for landscape and 58 deg for portrait (focal length 10.4 as in FFW_SG2.usd).
# Apertures give the real D405 colour calibration's focal length (camera_info: fx 217.07 px over 424 px, fy 216.79 over
# 240 px; 2026-10-30, was 87/58 deg = 223 px, a 3 % zoom that hid part of the gripper housing in the wrist view).
WRIST_CAM_APERTURE_LANDSCAPE = 20.311881  # 424 px * 10.4 / 217.07 -> 88.8 deg
WRIST_CAM_APERTURE_PORTRAIT = 11.513355  # 240 px * 10.4 / 216.79 -> 58.0 deg
# Head camera (ZED Mini, left lens), recorded for viewing only; the policy does not use it.
HEAD_CAMERA = dict(
    name="head_cam",
    prim_path=f"{ROBOT_PRIM}/head/head_link2/head_cam",
    offset=CameraCfg.OffsetCfg(pos=(0.058158, 0.03, -0.02164), rot=(0.5, 0.5, -0.5, -0.5), convention="opengl"),
    lens=sim_utils.PinholeCameraCfg(
        focal_length=10.4, horizontal_aperture=20.955, focus_distance=400.0, clipping_range=(0.01, 100.0)
    ),
    height=376,  # real ZED head camera resolution
    width=672,
)
# The real head camera's lens (ZED left, rectified 672 x 376) from the recordings' camera_info. With the mount fitted to
# the real head frames (assets/real_gripper/head_calib/head.json, replay_test/fit_head_cam.py) it replaces the USD's
# generic lens and mount (which were ~14 mm / ~1 deg off and put objects ~5 cm too high in the head image).
REAL_HEAD_K = [335.83050537109375, 0.0, 328.08294677734375, 0.0, 335.83050537109375, 182.04238891601562, 0.0, 0.0, 1.0]


def add_wrist_cameras(scene_cfg, render_h, render_w, wrist_yaw_deg, data_types=("rgb",), calib=None):
    """calib: optional {camera name: correction dict} (see wrist_cam_offset)."""
    for cam in WRIST_CAMERAS.values():
        setattr(scene_cfg, cam["name"], CameraCfg(
            prim_path=cam["prim_path"],
            update_period=0.0,
            height=render_h,
            width=render_w,
            data_types=list(data_types),
            colorize_semantic_segmentation=False,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=10.4,
                horizontal_aperture=(
                    WRIST_CAM_APERTURE_LANDSCAPE if render_w > render_h else WRIST_CAM_APERTURE_PORTRAIT
                ),
                focus_distance=400.0,
                clipping_range=(0.01, 100.0),
            ),
            offset=wrist_cam_offset(wrist_yaw_deg, (calib or {}).get(cam["name"])),
        ))


def add_head_camera(scene_cfg, calib=None):
    """calib: None = the USD's head camera; {offset_pos, offset_rot} (assets/real_gripper/head_calib/head.json) = the
    real ZED lens (REAL_HEAD_K) on the mount fitted to the real head frames."""
    spawn, offset = HEAD_CAMERA["lens"], HEAD_CAMERA["offset"]
    if calib:
        spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            REAL_HEAD_K, width=HEAD_CAMERA["width"], height=HEAD_CAMERA["height"], focal_length=10.4,
            clipping_range=(0.01, 100.0))
        offset = offset.replace(pos=tuple(calib["offset_pos"]), rot=tuple(calib["offset_rot"]))
    setattr(scene_cfg, HEAD_CAMERA["name"], CameraCfg(
        prim_path=HEAD_CAMERA["prim_path"],
        update_period=0.0,
        height=HEAD_CAMERA["height"],
        width=HEAD_CAMERA["width"],
        data_types=["rgb"],
        spawn=spawn,
        offset=offset,
    ))


def rod_rot_with_yaw(rot, yaw_deg):
    """Rod orientation (w, x, y, z) turned by yaw_deg about world z."""
    h = math.radians(yaw_deg) / 2
    return _quat_mul((math.cos(h), 0.0, 0.0, math.sin(h)), tuple(rot))
