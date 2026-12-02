---
library_name: lerobot
tags: [LeRobot, dpflow, robotics, ffw-sg2, throwing]
datasets: [padiredd/Yellow_block_throw_left_arm_only_715]
---
# fm-yellowthrow-715

Left arm of the ROBOTIS FFW SG2 picks up a yellow foam block (4 7/8 x 1 7/8 x 1 1/2 in) and throws it into a blue
slanted bowl on the table; the right arm hangs unpowered. Trained only on simulated demonstrations.

Rectified-flow matching with the diffusion policy's network unchanged (`dpflow`): x_t = (1 - t) a + t eps, the U-Net predicts eps - a. Inference: Euler from t = 1 to 0 with `num_flow_steps` steps (default 10).

Repo root = step 100000 (`from_pretrained("padiredd/fm-yellowthrow-715")`); intermediate checkpoints: `step-20000/`, `step-40000/`, `step-60000/`, `step-80000/`. Model weights and
pre/post-processors only (no optimizer state). Trained on an RTX 4090 (lab225).

## Training

| | |
|---|---|
| dataset | [`padiredd/Yellow_block_throw_left_arm_only_715`](https://huggingface.co/datasets/padiredd/Yellow_block_throw_left_arm_only_715): 715 sim episodes, 202,426 frames at 15 fps |
| observation | `observation.state` 14: left arm joints 1-7, left gripper, head 2, lift, base odometry 3 (the last 6 do not move in the data); head + left wrist cameras stretched to 240 x 240 |
| action | 8: left arm joints 1-7 + gripper, absolute joint positions at 15 Hz |
| network | ResNet-18 per camera + conditional 1-D U-Net (the LeRobot diffusion policy's), n_obs_steps 1, horizon 64, n_action_steps 32 |
| recipe | 100000 steps, batch 32, Adam lr 0.0001 (betas (0.95, 0.999), weight decay 1e-06), cosine schedule with 500 warm-up steps, image augmentation on, seed 1000 |
| code | ROBOTIS lerobot-cyclo fork + the `lerobot_policy_fastdp` plugin |

## Simulation evaluation (2026-11-28)

25 fixed block / bowl layouts (seed 2027). Isaac Sim 5.1 with the real-lab look (camera colour, lens and table
measured from the real robot), synchronous loop (each chunk computed while the robot waits), 480 control steps (32 s)
per episode. Safe = passed the safety gate on every physics step: joint limits, 4.8 rad/s, torque <= 70 % of the
SG2 effort limits, clearance to the table, torso and right arm. Near / far = bowl centre closer / further than
x 0.64 m from the robot base. ms = one action chunk at batch 1 on an RTX A5000.

| sampler | in bowl | picked up | safe | in bowl, near bowls | in bowl, far bowls | ms / chunk |
|---|---|---|---|---|---|---|
| flow matching, 10 Euler steps | 7/25 | 25/25 | 21/25 | 1/15 | 6/10 | 77 |
| flow matching, 4 Euler steps | 8/25 | 25/25 | 22/25 | 1/15 | 7/10 | 33 |

Caveats: the demonstrations were collected in Isaac Sim 6.2, this eval ran in 5.1 with the bowl rendered opaque
(a translucent material renders black in 5.1). Most misses land 8-27 cm past the bowl, so the bowl distance decides the result more than the policy's aim. Not tested on the real robot.

## Where to put the block and the bowl

Distances go to the **centre** of each object: from the table's near edge (the robot's side) and from the table's left
edge (the robot's left). Table: 156 x 80 cm from the near edge to the foam board,
as measured on the real table (the sim uses the same table). (x, y) = robot base frame in m, x forward, y to the
robot's left.

**Range covered by the 715 training demos** (the policy has not seen anything outside it):

| object | from the near edge (cm) | from the left edge (cm) | robot frame (m) | rotation |
|---|---|---|---|---|
| yellow block | 17-32 | 26-56 | x 0.30 to 0.45, y +0.26 to +0.56 | long side pointing forward (toward the board), turned up to 30 deg either way |
| bowl | 33-65 | 76-116 | x 0.46 to 0.78, y -0.34 to +0.06 | any (all angles were used) |

Two more rules of the demo generator: the block is at most 45 cm from the left shoulder (the shoulder sits
12 cm behind the near edge and 59 cm from the left edge), and the block is at least 26 cm further
left than the bowl centre. The bowl centres were spread over the rectangle above (20 aim points 8 cm apart,
each +-4 cm).

In the sim eval this policy scored mostly on far bowls (centre 51 cm or more from the near edge); on nearer bowls the block usually flew past. For a first real test, put the bowl in the far part of its range.

**The 25 eval layouts** (all inside the range above). Block angle: 0 = long side pointing forward, + = turned
counter-clockwise seen from above. Bowl angle: 0 = the high side of the rim toward the board, + = counter-clockwise.

| layout | block: near edge (cm) | block: left edge (cm) | block angle (deg) | bowl: near edge (cm) | bowl: left edge (cm) | bowl angle (deg) | flow matching, 10 Euler steps | flow matching, 4 Euler steps |
|---|---|---|---|---|---|---|---|---|
| 00 | 22.5 | 50.4 | -13 | 39.2 | 79.1 | 219 | missed | missed |
| 01 | 21.0 | 39.9 | -21 | 38.0 | 89.4 | 316 | missed | missed |
| 02 | 23.3 | 43.9 | +22 | 39.6 | 92.6 | 169 | missed | missed |
| 03 | 26.7 | 52.1 | +21 | 40.2 | 101.8 | 69 | missed | missed |
| 04 | 21.0 | 53.0 | +29 | 39.1 | 113.5 | 274 | missed | missed |
| 05 | 19.7 | 37.3 | -25 | 44.0 | 83.4 | 233 | missed | missed |
| 06 | 23.6 | 40.4 | -17 | 45.4 | 86.0 | 42 | missed | missed |
| 07 | 27.5 | 38.9 | +5 | 45.6 | 94.0 | 44 | missed, unsafe | missed, unsafe |
| 08 | 19.0 | 55.9 | -10 | 41.9 | 104.5 | 134 | missed | missed |
| 09 | 24.6 | 49.5 | +19 | 43.2 | 113.0 | 166 | missed | missed |
| 10 | 26.6 | 40.7 | +17 | 56.1 | 82.0 | 349 | in bowl, unsafe | in bowl, unsafe |
| 11 | 20.3 | 32.2 | +10 | 54.2 | 87.6 | 35 | missed | in bowl |
| 12 | 19.1 | 47.9 | +14 | 49.6 | 96.1 | 49 | missed | missed |
| 13 | 21.2 | 44.7 | +26 | 50.9 | 103.2 | 190 | missed | missed |
| 14 | 17.3 | 49.8 | -22 | 55.6 | 111.9 | 294 | missed | in bowl |
| 15 | 23.2 | 46.4 | -15 | 59.2 | 82.7 | 310 | in bowl | in bowl |
| 16 | 20.0 | 52.8 | -16 | 58.5 | 89.0 | 148 | in bowl | in bowl |
| 17 | 28.8 | 55.7 | +10 | 57.0 | 99.8 | 77 | in bowl, unsafe | missed, unsafe |
| 18 | 23.3 | 35.1 | +3 | 61.5 | 105.9 | 150 | in bowl | in bowl |
| 19 | 21.9 | 49.9 | -25 | 63.9 | 109.5 | 61 | missed | missed |
| 20 | 23.6 | 33.4 | -22 | 40.9 | 105.4 | 17 | missed | missed |
| 21 | 28.3 | 45.5 | -20 | 49.0 | 112.6 | 103 | missed, unsafe | missed |
| 22 | 20.7 | 45.4 | -24 | 34.6 | 98.6 | 171 | missed | missed |
| 23 | 20.8 | 30.1 | +8 | 34.1 | 78.4 | 340 | in bowl | in bowl |
| 24 | 19.2 | 41.5 | -19 | 55.8 | 80.5 | 349 | in bowl | in bowl |
