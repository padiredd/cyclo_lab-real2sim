"""Export sim pick-cube episodes in the ROBOTIS Cyclo Intelligence MCAP layout (format_version robotis_v2), as in the real
HF datasets (e.g. omkarpatil/pick-blue-cylinder-right-armx2), so the demos can be replayed on the real robot:

    <out>/<i>/<i>_0.mcap                     ROS 2 jazzy bag, CDR: /joint_states, /leader/joint_trajectory_command_broadcaster_{left,right}
                                             /joint_trajectory, /odom, /tf (+ empty /cmd_vel, /leader/joystick_controller_*)
    <out>/<i>/metadata.yaml                  rosbag2 info
    <out>/<i>/episode_info.json              task, robot type, segments (+ "sim_source": which sim episode it came from)
    <out>/<i>/robot.urdf, camera_info/*      copied from the reference real episode
    <out>/<i>/videos/<i>_0/<cam>.mp4         sim videos resampled to 30 fps (+ _timestamps.parquet, _recorder_stats.json)

Leader commands = the sim actions (16 joint targets), /joint_states = the sim joint state; both resampled from the
recording fps to 100 Hz by linear interpolation. The sim has no right head camera: cam_right_head.mp4 is a copy of the
left head video. /odom and /tf carry only a fixed identity odom -> base_link.

Usage (any python with numpy, mcap, mcap-ros2-support, pyarrow, pyyaml; ffmpeg on PATH):
    python real2sim/tools/export_robotis_mcap.py data_local/sim_demos/<set> <out_dir> --ref <real episode dir> \
        --episodes 160 242 245 178 221 [--task "Pick the lime block"]
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from mcap.reader import make_reader
from mcap.writer import CompressionType, Writer
from mcap_ros2._dynamic import serialize_dynamic

HZ = 100          # joint / leader command rate of the real recordings
VIDEO_FPS = 30
SIM_STATE = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"] + [f"arm_r_joint{i + 1}" for i in range(7)]
             + ["gripper_r_joint1", "head_joint1", "head_joint2", "lift_joint", "linear_x", "linear_y", "angular_z"])
# /joint_states name order of the real robot (ffw_sg2_rev1)
REAL_JOINTS = ([f"arm_l_joint{i + 1}" for i in range(7)] + [f"arm_r_joint{i + 1}" for i in range(7)]
               + ["gripper_l_joint1", "gripper_r_joint1", "head_joint1", "head_joint2", "left_wheel_drive",
                  "left_wheel_steer", "lift_joint", "rear_wheel_drive", "rear_wheel_steer", "right_wheel_drive",
                  "right_wheel_steer"])
LEADER = {"left": SIM_STATE[:8], "right": SIM_STATE[8:16]}
# topic -> type, in the reference bag's channel order
TOPICS = {"/joint_states": "sensor_msgs/msg/JointState",
          "/odom": "nav_msgs/msg/Odometry",
          "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory": "trajectory_msgs/msg/JointTrajectory",
          "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory": "trajectory_msgs/msg/JointTrajectory",
          "/leader/joystick_controller_left/joint_trajectory": "trajectory_msgs/msg/JointTrajectory",
          "/leader/joystick_controller_right/joint_trajectory": "trajectory_msgs/msg/JointTrajectory",
          "/cmd_vel": "geometry_msgs/msg/Twist",
          "/tf": "tf2_msgs/msg/TFMessage"}
CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_head", "cam_right_wrist")
COV = [0.001 if i % 7 == 0 else 0.0 for i in range(36)]


def ref_schemas(ref_mcap):
    """{type name: schema text} from the reference real bag."""
    with open(ref_mcap, "rb") as f:
        s = make_reader(f).get_summary()
    return {sc.name: sc.data.decode() for sc in s.schemas.values()}


def stamp(ns):
    return {"sec": int(ns // 1_000_000_000), "nanosec": int(ns % 1_000_000_000)}


def resample(t_src, x, t_dst):
    return np.stack([np.interp(t_dst, t_src, x[:, j]) for j in range(x.shape[1])], 1)


def bag_info(rel, t0, dur, counts, empty=False):
    """rosbag2 metadata (the dict behind metadata.yaml and the bag's 'rosbag2' metadata record)."""
    topics = [{"topic_metadata": {"name": n, "type": TOPICS[n], "serialization_format": "cdr", "offered_qos_profiles": [],
                                  "type_description_hash": ""}, "message_count": 0 if empty else counts[n]}
              for n in TOPICS]
    total = 0 if empty else sum(counts.values())
    start = 9223372036854775807 if empty else t0
    return {"rosbag2_bagfile_information": {
        "version": 9, "storage_identifier": "mcap", "duration": {"nanoseconds": 0 if empty else dur},
        "starting_time": {"nanoseconds_since_epoch": start}, "message_count": total,
        "topics_with_message_count": [] if empty else topics, "compression_format": "", "compression_mode": "",
        "relative_file_paths": [rel], "files": [{"path": rel, "starting_time": {"nanoseconds_since_epoch": start},
                                                 "duration": {"nanoseconds": 0 if empty else dur}, "message_count": total}],
        "custom_data": None, "ros_distro": "jazzy"}}


def write_bag(path, schemas, t_ns, act, st):
    """act (T, 16) leader targets, st (T, 22) sim state, both already at HZ; t_ns (T,) absolute log times."""
    enc = {n: serialize_dynamic(n, txt)[n] for n, txt in schemas.items()}
    vel = np.gradient(st, 1.0 / HZ, axis=0)
    idx = {n: i for i, n in enumerate(SIM_STATE)}
    f = open(path, "wb")
    w = Writer(f, compression=CompressionType.NONE)   # the real bags are uncompressed
    w.start(profile="ros2", library="libmcap 1.3.0")
    sid = {n: w.register_schema(name=n, encoding="ros2msg", data=txt.encode()) for n, txt in schemas.items()
           if n in TOPICS.values()}
    cid = {tp: w.register_channel(topic=tp, message_encoding="cdr", schema_id=sid[ty],
                                  metadata={"offered_qos_profiles": "[]", "topic_type_hash": ""})
           for tp, ty in TOPICS.items()}
    counts = {tp: 0 for tp in TOPICS}

    def put(tp, msg, t):
        w.add_message(channel_id=cid[tp], log_time=int(t), publish_time=int(t), sequence=0, data=enc[TOPICS[tp]](msg))
        counts[tp] += 1

    ident = {"translation": {"x": 0.0, "y": 0.0, "z": 0.0}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}
    for k, t in enumerate(t_ns):
        for side, names in LEADER.items():
            put(f"/leader/joint_trajectory_command_broadcaster_{side}/joint_trajectory",
                {"header": {"stamp": stamp(0), "frame_id": ""}, "joint_names": names,
                 "points": [{"positions": [float(act[k, idx[n]]) for n in names], "velocities": [], "accelerations": [],
                             "effort": [], "time_from_start": {"sec": 0, "nanosec": 0}}]}, t + side.startswith("r") * 50_000)
        ts = t + 5_000_000
        put("/odom", {"header": {"stamp": stamp(ts), "frame_id": "odom"}, "child_frame_id": "base_link",
                      "pose": {"pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0},
                                        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}, "covariance": COV},
                      "twist": {"twist": {"linear": {"x": 0.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}},
                                "covariance": COV}}, ts)
        pos = [float(st[k, idx[n]]) if n in idx else 0.0 for n in REAL_JOINTS]
        v = [float(vel[k, idx[n]]) if n in idx and n != "lift_joint" and not n.startswith("head") else 0.0
             for n in REAL_JOINTS]
        put("/joint_states", {"header": {"stamp": stamp(ts), "frame_id": "base_link"}, "name": REAL_JOINTS,
                              "position": pos, "velocity": v, "effort": [0.0] * len(REAL_JOINTS)}, ts + 30_000)
        put("/tf", {"transforms": [{"header": {"stamp": stamp(ts), "frame_id": "odom"}, "child_frame_id": "base_link",
                                    "transform": ident}]}, ts + 60_000)
    return w, f, counts


def write_video(src, dst, n_frames):
    """Resample a sim video to VIDEO_FPS (frame repeat) and cut it to n_frames, H.264 yuv420p like the real ones."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vf", f"fps={VIDEO_FPS}", "-frames:v", str(n_frames),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", dst], check=True)


def sim_layout(meta):
    """Object placement for episode_info.json: pick-cube (cube) or cup_basket (cup + basket, cup_basket/collect_cup_basket.py)."""
    if meta.get("task") == "cup_drawer":                 # cup_drawer/run_cupdrawer.py --record (env frame = robot base)
        return {"cup_xy": meta["cup_xy"], "drawer_unit_xy": meta["unit_xy"], "drawer_unit_yaw_deg": meta["unit_yaw_deg"],
                "middle_drawer_start_open_m": meta["middle_drawer_start_open_m"], "table_top_z": meta["table_top_z"],
                "beads_in_cup_end": meta.get("beads_in"), "cup_lift_end_m": meta.get("cup_lift")}
    if meta.get("task") == "toy_throw":                  # toy_throw/collect_throw.py --record (env frame = robot base)
        return {k: meta[k] for k in ("group", "toy_xy", "toy_yaw_deg", "basket_xy", "basket_yaw_deg", "basket_dist_m",
                                     "swing_speed_mps", "azimuth_deg", "throw_angle_deg", "hand_pitch_deg",
                                     "release_point", "open_ticks", "table_top_z", "toy_cross_xy", "toy_rest_xyz",
                                     "grip_close_cmd", "grip_open_cmd", "object", "plan", "in_basket", "right_park",
                                     "right_park_q", "park_move", "right_park_via_q") if k in meta}
    if "cube_settled_pos" in meta:
        return {"cube_xy": meta["cube_settled_pos"][:2], "cube_yaw_deg": meta["cube_init_xy_yaw"][2]}
    if "bottle_init_xy_yaw" in meta:                     # bottle_cap/collect_side_open.py, collect_top_open.py
        out = {"bottle_init_xy_yaw": meta["bottle_init_xy_yaw"], "cap_torque_Nm": meta["cap_torque"], "cap_turn_deg": meta["cap_turn_deg"],
               "strokes_deg": meta.get("strokes_deg"), "program_params": meta.get("params")}
        for k in ("release_deg", "tail_deg", "tilt_deg", "tilt_az_deg", "tilt_deg_achieved", "station_xyh", "psi0_deg", "hand_turn_deg", "hand_strokes_deg", "pick"):
            if k in meta:
                out[k] = meta[k]
        return out
    return {"cup_init_xy_yaw": meta["cup_init_xy_yaw"], "basket_init_xy_yaw": meta["tray_init_xy_yaw"],
            "cup_end_in_basket_frame": meta.get("cup_end_in_tray_frame"), "program_params": meta.get("params")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--ref", required=True, help="A real episode folder (holds <i>_0.mcap, robot.urdf, camera_info/).")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--task", default="Pick the lime block")
    ap.add_argument("--task_name", default="pick-cube-lime-sim-250-board")
    ap.add_argument("--r_grip_remap", type=float, nargs=3, default=None, metavar=("FROM", "SIM_CLOSE", "REAL_CLOSE"),
                    help="leader command only: right gripper values above FROM are stretched so SIM_CLOSE becomes REAL_CLOSE "
                         "(e.g. 0.70 0.79 1.0: the real gripper squeezes harder than the sim; /joint_states stays the sim's)")
    args = ap.parse_args()
    ref_idx = os.path.basename(os.path.normpath(args.ref))
    schemas = ref_schemas(os.path.join(args.ref, f"{ref_idx}_0.mcap"))
    ref_info = json.load(open(os.path.join(args.ref, "episode_info.json")))
    t_base = time.time_ns()
    for i, ep in enumerate(args.episodes):
        ep_dir = os.path.join(args.src, f"episode_{ep:04d}")
        d, meta = np.load(os.path.join(ep_dir, "obs.npz")), json.load(open(os.path.join(ep_dir, "meta.json")))
        t_src = d["timestamp"].astype(np.float64) - float(d["timestamp"][0])
        t = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / HZ)
        act, st = resample(t_src, d["action"].astype(np.float64), t), resample(t_src, d["state"].astype(np.float64), t)
        if args.r_grip_remap is not None:
            lo, sim_c, real_c = args.r_grip_remap
            g = act[:, SIM_STATE.index("gripper_r_joint1")]
            act[:, SIM_STATE.index("gripper_r_joint1")] = np.where(g > lo, np.minimum(lo + (g - lo) * (real_c - lo) / (sim_c - lo), real_c), g)
        t0 = t_base + i * 60_000_000_000
        out = os.path.join(args.out, str(i))
        os.makedirs(os.path.join(out, "videos", f"{i}_0"), exist_ok=True)
        rel = f"{i}_0.mcap"
        w, f, counts = write_bag(os.path.join(out, rel), schemas, t0 + (t * 1e9).astype(np.int64), act, st)
        dur = int(t[-1] * 1e9) + 60_000 + 5_000_000
        for info in (bag_info(rel, t0, dur, counts, empty=True), bag_info(rel, t0, dur, counts)):
            w.add_metadata("rosbag2", {"serialized_metadata": yaml.safe_dump(info["rosbag2_bagfile_information"],
                                                                             sort_keys=False)})
        w.finish()
        f.close()
        with open(os.path.join(out, "metadata.yaml"), "w") as fm:
            yaml.safe_dump(bag_info(rel, t0, dur, counts), fm, sort_keys=False)
        # videos: 30 fps, same length as the bag
        n_frames = int(t[-1] * VIDEO_FPS) + 1
        vdir = os.path.join(out, "videos", f"{i}_0")
        sim_cam = {"cam_left_head": "cam_left_head", "cam_left_wrist": "cam_left_wrist",
                   "cam_right_head": "cam_left_head", "cam_right_wrist": "cam_right_wrist"}
        for cam in CAMERAS:
            write_video(os.path.join(ep_dir, sim_cam[cam] + ".mp4"), os.path.join(vdir, cam + ".mp4"), n_frames)
            hs = t0 + (np.arange(n_frames) * 1e9 / VIDEO_FPS).astype(np.int64)
            pq.write_table(pa.table({"frame_index": pa.array(np.arange(n_frames), pa.int32()),
                                     "header_stamp_ns": pa.array(hs, pa.int64()), "recv_ns": pa.array(hs, pa.int64())}),
                           os.path.join(vdir, f"{cam}_timestamps.parquet"))
            json.dump({"name": cam, "frames_received": n_frames, "frames_written": n_frames, "frames_remuxed": n_frames,
                       "frames_metadata_written": n_frames, "frames_dropped_invalid": 0, "frames_dropped_queue": 0,
                       "first_recv_ns": int(hs[0]), "last_recv_ns": int(hs[-1]), "remux_status": "done",
                       "remux_error": None, "metadata_error": None, "raw_write_error": None,
                       "source": f"isaac_lab_sim {sim_cam[cam]}.mp4 at {meta['fps']} fps, frame-repeated to {VIDEO_FPS} fps"},
                      open(os.path.join(vdir, f"{cam}_recorder_stats.json"), "w"), indent=2)
        shutil.copytree(os.path.join(args.ref, "camera_info"), os.path.join(out, "camera_info"), dirs_exist_ok=True)
        shutil.copy(os.path.join(args.ref, "robot.urdf"), out)
        json.dump({"task_instruction": args.task, "task_num": "sim", "task_name": args.task_name,
                   "robot_type": ref_info["robot_type"], "device_serial": "isaac_lab_sim", "episode_index": i,
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0 / 1e9)),
                   "format_version": ref_info["format_version"],
                   "segments": [{"sub_task_instruction": args.task, "frame_duration": [0.0, round(float(t[-1]), 9)]}],
                   "transcoding_status": "done", "video_remux_status": "done", "transcoding_cameras_failed": {},
                   "sim_source": {"set": os.path.basename(os.path.normpath(args.src)), "episode": ep, **sim_layout(meta),
                                  "success": meta["success"], "sim_fps": meta["fps"],
                                  "r_grip_remap": args.r_grip_remap}},
                  open(os.path.join(out, "episode_info.json"), "w"), indent=2)
        print(f"{i}: sim episode {ep} -> {len(t)} ticks @ {HZ} Hz, {n_frames} video frames, {sum(counts.values())} msgs")


if __name__ == "__main__":
    main()
