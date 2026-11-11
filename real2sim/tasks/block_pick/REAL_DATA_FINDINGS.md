# What the real put-blocks-in-bowl data looks like (omkarpatil/put-blocks-in-bowl)

Measured 2026-10-27 from the hub's cached 15 fps tables (all episodes) and by replaying the recorded joint states in
the simulator (`analysis/probe_real_grasp.py`, logs in `analysis/logs/`). Raw numbers: `analysis/real_grasp_poses.txt`.

## Recording format and settings
- Robot: FFW SG2 rev1 (`robot_type ffw_sg2_rev1`). The SG2 and sim BG2 arm chains are identical: the URDF joint
  origins match the sim link positions at the yaml start (arm base at z 1.3464 with lift -0.0852).
- Layout: ROBOTIS Cyclo Intelligence MCAP recordings, one folder per episode (0-76, 83-85; 16 and 77-82 are missing on
  the hub -> 78 usable), each with `<i>_0.mcap` (ROS 2 topics: /joint_states 100 Hz, leader joint_trajectory commands
  100 Hz, /cmd_vel, /odom, /tf), `videos/<i>_0/cam_{left,right}_{head,wrist}.mp4`, camera_info, robot.urdf.
  Each `<i>_converted/.cyclo_cache/` holds the 15 fps table LeRobot training uses.
- 15 fps table: `observation.state` (22) = arm_l 1-7, gripper_l_joint1, arm_r 1-7, gripper_r_joint1, head 1-2,
  lift, then 3 zeros (base velocity). `action` (19) = the leader (teleop) joint positions in the same order for the
  16 arm/gripper joints + 3 base velocity zeros. Our earlier LeRobot sets used action (16): the same without the zeros.
- Cameras: wrist 424x240, recorded rotated 270 deg (stored portrait 240x424, 30 fps); head ZED left/right 672x376.
  Head and lift never move (<= 0.003 rad / 0.002 m); arm joint3 never moves either (peak-to-peak <= 0.019 rad, left at
  -2.30, right at +2.30).

## The task in the recordings
- Scene: grey glossy table, a green bowl in the middle, a pink foam cube with a through-hole on the robot's left and an
  orange cube on the right. Episodes are 15.5-45.5 s (median 31 s).
- Order: in 77 of 78 episodes the RIGHT arm picks the orange cube first and drops it in the bowl, then the LEFT arm
  picks the pink cube and drops it in the bowl. The left arm starts its reach while/after the right arm finishes
  (left gripper closes at 12.7-25 s).
- Left-arm pick, timing (median over episodes): the close command takes 0.67 s until the fingers stop, 0.5 s hold,
  then lift and an 8.7 s carry to the bowl. Reaching is slow and deliberate: median joint speed 0.05 rad/s, per-episode
  peak 0.53 rad/s; the fingertips descend only ~1 cm/s in the last second before closing.
- Gripper: open command 0.157 (left) / 0.241 (right); close command median 0.79 (0.68-1.13); fingers stop on the block
  at joint1 = 0.75 (10-90 %: 0.50-0.80). In sim the inner pad gap at 0.75 is 3.96 cm -> the pink cube is ~4 cm.

## Left-arm grasp pose (fingertip-link midpoint, sim/env frame, replayed joint states)
- Position at the close command, 78 episodes (10th-90th percentile, median): x 0.39-0.55 (0.49), y 0.23-0.47 (0.29),
  z 0.808-0.832 (0.817). Full range x 0.30-0.58, y 0.16-0.60.
- Orientation: approach axis tilted 12-31 deg from vertical (median 20), pointing forward and toward the robot's
  centre (azimuth -83..-8 deg, median -35); fingers close along roughly the robot's left-right axis (closing yaw
  43-102 deg, median 85). So it is a tilted, slightly side-on grasp, not a vertical top-down one.
- Height check: the sim finger pads extend 4.0 cm past the fingertip-link origins along the approach axis, so at the
  real grasp the pads span z ~0.77-0.82 (sim frame). A 4 cm cube on the sim table (collision top 0.7256) only reaches
  0.766. The real table is therefore ~2-4 cm higher relative to the robot than the sim table, or the real cube is
  taller than 4 cm. DECISION NEEDED: raise the sim table / block, or grasp 2-3 cm lower than the real demos.

## Start pose (first frame, left arm), 78 episodes vs the yaml
| joint | real median | real range | yaml |
|---|---|---|---|
| arm_l_joint1 | -1.527 | -1.687..-1.299 | -1.599 |
| arm_l_joint2 | 0.477 | 0.284..0.780 | 0.411 |
| arm_l_joint3 | -2.300 | fixed | -2.300 |
| arm_l_joint4 | -0.993 | -1.563..-0.700 | -1.098 |
| arm_l_joint5 | 1.971 | 1.505..2.486 | 2.019 |
| arm_l_joint6 | 0.550 | 0.398..0.754 | 0.723 |
| arm_l_joint7 | -0.215 | -0.758..0.343 | 0.111 |
| gripper_l_joint1 | 0.156 | 0.124..0.489 | 0.258 |
The yaml start is inside the real spread on every joint except joint7 (yaml 0.11 vs real median -0.22) and the open
gripper value (yaml 0.258 vs real 0.157).
