---
library_name: lerobot
tags: [LeRobot, dpcm, robotics, ffw-sg2, throwing]
datasets: [padiredd/Yellow_block_throw_left_arm_only_5974]
---
# cm-yellowthrow-5974

Left arm of the ROBOTIS FFW SG2 picks up a yellow foam block (4 7/8 x 1 7/8 x 1 1/2 in) and throws it into a blue
slanted bowl on the table; the right arm hangs unpowered. Trained only on simulated demonstrations. Same recipe as
`padiredd/cm-yellowthrow-715`, on 8.4x the demos (5,974 instead of 715).

Consistency distillation (`dpcm`, LCM-style) from the diffusion policy `padiredd/dp-yellowthrow-5974` at step 100000: the student starts from the teacher's weights and learns to jump along the teacher's DDIM path. Inference: `cm_inference_steps` network calls per chunk (default 1).

Repo root = step 50000 (`from_pretrained("padiredd/cm-yellowthrow-5974")`); intermediate checkpoints: `step-10000/`, `step-20000/`, `step-30000/`, `step-40000/`. Model weights and
pre/post-processors only (no optimizer state).  **Not safe to run on the robot as is**: at most 0/25 episodes passed the safety gate in the sim eval below.

## Training

| | |
|---|---|
| dataset | [`padiredd/Yellow_block_throw_left_arm_only_5974`](https://huggingface.co/datasets/padiredd/Yellow_block_throw_left_arm_only_5974): 5,974 sim episodes, 1,693,519 frames at 15 fps. Episodes 0-797 from Isaac Sim 5.1 (lab server), the rest Isaac Sim 6.2 (ASU Sol) |
| observation | `observation.state` 14: left arm joints 1-7, left gripper, head 2, lift, base odometry 3 (the last 6 do not move in the data); head + left wrist cameras stretched to 240 x 240 |
| action | 8: left arm joints 1-7 + gripper, absolute joint positions at 15 Hz |
| network | ResNet-18 per camera + conditional 1-D U-Net (the LeRobot diffusion policy's), n_obs_steps 1, horizon 64, n_action_steps 32 |
| recipe | 50000 steps, batch 32, Adam lr 0.0001 (betas (0.95, 0.999), weight decay 1e-06), cosine schedule with 500 warm-up steps, image augmentation on, seed 1000 |
| hardware | one RTX A5000 (lab server), 2026-12-01 |
| code | ROBOTIS lerobot-cyclo fork + the `lerobot_policy_fastdp` plugin |

## Simulation evaluation (2026-12-01)

Same 25 fixed block / bowl layouts (seed 2027) and setup as the 715 models: Isaac Sim 5.1 with the real-lab look
(camera colour, lens and table measured from the real robot; bowl rendered opaque), 480 control steps (32 s) per episode.
Sync loop = each chunk computed while the robot waits. Robot loop = as on the real robot: the arm keeps moving while the
next chunk is computed, 0.6 s latency, new chunk requested 0.2 s before the queue runs out and spliced in with a 0.2 s
blend. Safe = passed the safety gate on every physics step: joint limits, 4.8 rad/s, torque <= 70 % of the SG2 effort
limits, clearance to the table, torso and right arm. Near / far = bowl centre closer / further than x 0.64 m from the
robot base. ms = one action chunk at batch 1 on an RTX A5000. Last column = `padiredd/cm-yellowthrow-715`, same eval.

| sampler | in bowl | picked up | safe | in bowl, near bowls | in bowl, far bowls | ms / chunk | 715 model, in bowl |
|---|---|---|---|---|---|---|---|
| consistency, 1 step | 0/25 | 12/25 | 0/25 | 0/15 | 0/10 | 10 | 3/25 |
| consistency, 2 steps | 3/25 | 19/25 | 0/25 | 0/15 | 3/10 | 18 | 4/25 |
| consistency, 1 step, robot loop | 1/25 | 16/25 | 0/25 | 0/15 | 1/10 | 10 | 1/25 |

Not tested on the real robot.

## Where to put the block and the bowl

Distances go to the **centre** of each object: from the table's near edge (the robot's side) and from the table's left
edge (the robot's left). Table: 156 x 80 cm from the near edge to the foam board,
as measured on the real table (the sim uses the same table). (x, y) = robot base frame in m, x forward, y to the
robot's left.

**Range covered by the 5,974 training demos** (the policy has not seen anything outside it):

| object | from the near edge (cm) | from the left edge (cm) | robot frame (m) | rotation |
|---|---|---|---|---|
| yellow block | 17-32 | 26-56 | x 0.30 to 0.45, y +0.26 to +0.56 | long side pointing forward (toward the board), turned up to 30 deg either way |
| bowl | 33-65 | 76-116 | x 0.46 to 0.78, y -0.34 to +0.06 | any (all angles were used) |

Two more rules of the demo generator: the block is at most 45 cm from the left shoulder (the shoulder sits
12 cm behind the near edge and 59 cm from the left edge), and the block is at least 26 cm further
left than the bowl centre. The bowl centres were spread over the rectangle above (20 aim points 8 cm apart, each +-4 cm).

**The 25 eval layouts** (all inside the range above). Block angle: 0 = long side pointing forward, + = turned
counter-clockwise seen from above. Bowl angle: 0 = the high side of the rim toward the board, + = counter-clockwise.

| layout | block: near edge (cm) | block: left edge (cm) | block angle (deg) | bowl: near edge (cm) | bowl: left edge (cm) | bowl angle (deg) | consistency, 1 step | consistency, 2 steps | consistency, 1 step, robot loop |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 22.5 | 50.4 | -13 | 39.2 | 79.1 | 219 | missed, unsafe | missed, unsafe | missed, unsafe |
| 01 | 21.0 | 39.9 | -21 | 38.0 | 89.4 | 316 | not picked, unsafe | missed, unsafe | not picked, unsafe |
| 02 | 23.3 | 43.9 | +22 | 39.6 | 92.6 | 169 | missed, unsafe | missed, unsafe | missed, unsafe |
| 03 | 26.7 | 52.1 | +21 | 40.2 | 101.8 | 69 | missed, unsafe | missed, unsafe | missed, unsafe |
| 04 | 21.0 | 53.0 | +29 | 39.1 | 113.5 | 274 | missed, unsafe | not picked, unsafe | missed, unsafe |
| 05 | 19.7 | 37.3 | -25 | 44.0 | 83.4 | 233 | missed, unsafe | not picked, unsafe | not picked, unsafe |
| 06 | 23.6 | 40.4 | -17 | 45.4 | 86.0 | 42 | not picked, unsafe | missed, unsafe | not picked, unsafe |
| 07 | 27.5 | 38.9 | +5 | 45.6 | 94.0 | 44 | missed, unsafe | not picked, unsafe | missed, unsafe |
| 08 | 19.0 | 55.9 | -10 | 41.9 | 104.5 | 134 | missed, unsafe | not picked, unsafe | missed, unsafe |
| 09 | 24.6 | 49.5 | +19 | 43.2 | 113.0 | 166 | not picked, unsafe | missed, unsafe | missed, unsafe |
| 10 | 26.6 | 40.7 | +17 | 56.1 | 82.0 | 349 | missed, unsafe | missed, unsafe | not picked, unsafe |
| 11 | 20.3 | 32.2 | +10 | 54.2 | 87.6 | 35 | missed, unsafe | missed, unsafe | missed, unsafe |
| 12 | 19.1 | 47.9 | +14 | 49.6 | 96.1 | 49 | not picked, unsafe | missed, unsafe | missed, unsafe |
| 13 | 21.2 | 44.7 | +26 | 50.9 | 103.2 | 190 | missed, unsafe | missed, unsafe | in bowl, unsafe |
| 14 | 17.3 | 49.8 | -22 | 55.6 | 111.9 | 294 | not picked, unsafe | not picked, unsafe | missed, unsafe |
| 15 | 23.2 | 46.4 | -15 | 59.2 | 82.7 | 310 | not picked, unsafe | missed, unsafe | not picked, unsafe |
| 16 | 20.0 | 52.8 | -16 | 58.5 | 89.0 | 148 | not picked, unsafe | in bowl, unsafe | not picked, unsafe |
| 17 | 28.8 | 55.7 | +10 | 57.0 | 99.8 | 77 | missed, unsafe | missed, unsafe | missed, unsafe |
| 18 | 23.3 | 35.1 | +3 | 61.5 | 105.9 | 150 | not picked, unsafe | missed, unsafe | missed, unsafe |
| 19 | 21.9 | 49.9 | -25 | 63.9 | 109.5 | 61 | not picked, unsafe | in bowl, unsafe | not picked, unsafe |
| 20 | 23.6 | 33.4 | -22 | 40.9 | 105.4 | 17 | not picked, unsafe | missed, unsafe | missed, unsafe |
| 21 | 28.3 | 45.5 | -20 | 49.0 | 112.6 | 103 | missed, unsafe | missed, unsafe | missed, unsafe |
| 22 | 20.7 | 45.4 | -24 | 34.6 | 98.6 | 171 | not picked, unsafe | not picked, unsafe | not picked, unsafe |
| 23 | 20.8 | 30.1 | +8 | 34.1 | 78.4 | 340 | not picked, unsafe | missed, unsafe | not picked, unsafe |
| 24 | 19.2 | 41.5 | -19 | 55.8 | 80.5 | 349 | not picked, unsafe | in bowl, unsafe | missed, unsafe |
