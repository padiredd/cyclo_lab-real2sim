# cyclo_lab-real2sim

This repo is [ROBOTIS-GIT/cyclo_lab](https://github.com/ROBOTIS-GIT/cyclo_lab) (up to upstream commit `3fa9dba`) plus
our real2sim2real work: a FFW BG2 tabletop scene matched to the real robot, tools to replay real demos and evaluate
LeRobot diffusion policies in it, noise-space policy steering (DSRL, golden-ticket search), and a scripted sim
data collector, with domain randomization for it. The upstream README follows below; for this repo use the
setup steps in the next section.

Only code is in this repo. Checkpoints, datasets, rollouts and videos (`checkpoints/`, `data_local/`, `rollouts/`)
stay local; the scripts expect them at those repo-relative paths.

## Setup from scratch (people and coding agents: follow in order)

This reproduces the working setup: Isaac Sim 5.1.0 + Isaac Lab 2.3.0 in Docker for simulation, a host Python for
data tools, and (optionally, on a training machine) LeRobot 0.6.1 for training. Run every command from the repo root
unless it says otherwise.

### 1. Host prerequisites

- Ubuntu 22.04, an NVIDIA RTX GPU with a recent driver (`nvidia-smi` works)
- Docker with the Compose v2 plugin, and the NVIDIA Container Toolkit (`docker run --rm --gpus all ubuntu nvidia-smi` works)
- `git`, `git-lfs`, `ffmpeg`, `python3` with `venv`
- ~60 GB free disk (the image is ~25 GB, plus Isaac caches and data)

```bash
sudo apt update && sudo apt install -y git git-lfs ffmpeg python3-venv
git lfs install
```

### 2. Clone (with LFS files and submodules)

The repo is private; you need read access (your GitHub account added to it, or a token).

```bash
git clone --recurse-submodules https://github.com/padiredd/cyclo_lab-real2sim.git cyclo_lab
cd cyclo_lab
git lfs pull                                   # USD scenes and robots are LFS files
git submodule update --init --recursive        # only if you cloned without --recurse-submodules
```

Submodules (all public): `third_party/IsaacLab`, `third_party/cyclonedds`, `third_party/robotis_dds_python`,
`third_party/ai_sapiens`. If `git lfs pull` reports missing objects, fetch them from upstream ROBOTIS:

```bash
git remote add upstream https://github.com/ROBOTIS-GIT/cyclo_lab.git
git lfs fetch upstream --all && git lfs checkout
```

Check: `head -c 8 source/cyclo_lab/data/robots/FFW/FFW_BG2.usd` prints `PXR-USDC` (not `version https://git-lfs...`).

### 3. Docker image and container

```bash
touch docker/.cyclo-lab-docker-history   # bind-mounted as the container's bash history; compose fails if it is missing
./docker/container.sh build              # builds robotis/cyclo-lab:latest FROM nvcr.io/nvidia/isaac-sim:5.1.0 (30-60 min)
./docker/container.sh start              # container "cyclo_lab", repo bind-mounted at /workspace/cyclo_lab
```

- Settings come from `docker/.env.base` (tracked; it accepts the Omniverse EULA with `ACCEPT_EULA=Y`).
- If the base image pull is refused, log in to NGC: `docker login nvcr.io` (user `$oauthtoken`, password = your NGC API key).
- The image already has Isaac Lab, CycloneDDS, `robotis_dds_python`, this package (`pip install -e source/cyclo_lab`)
  and LeRobot 0.3.3 in `/root/lerobot_env` (upstream's; our scripts do not use it).

One package was added by hand inside the container (the diffusion-policy loaders need it). Re-run this whenever the
container is recreated (`container.sh clean`, `docker compose down`):

```bash
docker exec cyclo_lab /isaac-sim/python.sh -m pip install diffusers==0.35.2
```

Run simulation scripts with the container's Isaac Sim Python from the repo root:
`docker exec cyclo_lab bash -c 'cd /workspace/cyclo_lab && /isaac-sim/python.sh <script> ...'`, or open a shell with
`./docker/container.sh enter`. The first launch compiles shaders and can take several minutes.

### 4. Host Python for the data tools

Used for the real-recording extractors (`scripts/scripts/real_demos/extract_*.py`), the domain-randomization
assets (`data_collection/surroundings/`), plots and Hugging Face downloads:

```bash
python3 -m venv ~/venvs/cyclo-host
~/venvs/cyclo-host/bin/pip install numpy pillow pyarrow mcap mcap-ros2-support "huggingface_hub[cli]"
```

### 5. Data and checkpoints (all public on Hugging Face; no login needed)

```bash
HF=~/venvs/cyclo-host/bin/hf
# real recordings (ROBOTIS MCAP layout: <ep>/<ep>_0.mcap, <ep>/videos/<ep>_0/cam_*.mp4, <ep>/camera_info/)
for d in pick-blue-cylinder-left-arm pick-blue-cylinder-left-armx2 pick-blue-cylinder-right-arm \
         pick-blue-cylinder-right-armx2 blue-cylinder-handover put-blocks-in-bowl; do
  $HF download omkarpatil/$d --repo-type dataset --local-dir data_local/$d
done
# real-data diffusion policies (rod pick) and the sim-trained pick-cube policy
for m in pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion pick-blue-cylinder-right-arm-aug-dp-wrist-diffusion \
         blue-cylinder-handover-aug-dp-wrist-diffusion; do
  $HF download omkarpatil/$m --local-dir checkpoints/$m
done
$HF download padiredd/pick-cube-lime-sim-100-leftcam-heavyaug-dp \
  --local-dir checkpoints/pick-cube-lime-sim-100-leftcam-heavyaug-dp/pretrained_model
```

Joint states from the recordings (host venv), e.g. for the left-arm rod demos:

```bash
PY=~/venvs/cyclo-host/bin/python
$PY scripts/scripts/real_demos/extract_joint_states.py data_local/pick-blue-cylinder-left-arm
$PY data_collection/analysis/convert_joint_states_npz.py \
  data_local/pick-blue-cylinder-left-arm data_local/real_demos/pick_blue_cylinder_left_arm_15fps.npz
```

Assets for domain randomization (`collect.py --dr`, see `data_collection/surroundings/README.md`):

```bash
$PY data_collection/surroundings/fetch_textures.py           # 82 CC0 textures from ambientCG -> data_local/textures/ambientcg
$PY data_collection/surroundings/extract_backgrounds.py \
  --session right_armx2=data_local/pick-blue-cylinder-right-armx2 --session left_arm=data_local/pick-blue-cylinder-left-arm \
  --session right_arm=data_local/pick-blue-cylinder-right-arm --session handover=data_local/blue-cylinder-handover
$PY data_collection/surroundings/bake_backdrops.py --lut data_collection/surroundings/tone_lut.json
```

(`head_camera.json` and `tone_lut.json` in `data_collection/surroundings/` are tracked; re-make them with
`probe_head_pose.py` / `preview_backdrop.py` + `fit_tone_lut.py` only if the camera or the renderer changes.)

### 6. Smoke tests (inside the container; first argument = GPU index)

Isaac Sim hangs on exit, so use the wrappers: they run the script in the background, log it, and kill Isaac Sim when
the script prints its done line.

```bash
# scene probe: prints the left wrist camera pose and "[PROBE] done"
docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 0 data_collection/analysis/probe_start_camera.py smoke_probe'
# scripted pick-cube demos with the far-edge board -> data_local/sim_demos/smoke/
docker exec cyclo_lab bash -c 'data_collection/run_collect.sh 0 smoke --episodes 4 --num_envs 4 --max_batches 1 --board'
# the same with domain randomization and the wider block area (needs the step-5 assets)
docker exec cyclo_lab bash -c 'data_collection/run_collect.sh 0 smoke_dr --episodes 4 --num_envs 4 --max_batches 1 --board --dr --area 0.36 0.56 0.06 0.42'
# rollout of the sim-trained pick-cube policy -> rollouts/pick_cube/smoke_rollout/summary.json
docker exec cyclo_lab bash -c 'data_collection/run_rollout.sh 0 smoke_rollout --checkpoint checkpoints/pick-cube-lime-sim-100-leftcam-heavyaug-dp/pretrained_model --episodes 4 --num_envs 4'
```

Files the container writes are owned by root; give them back with
`docker exec cyclo_lab chown -R $(id -u):$(id -g) /workspace/cyclo_lab/data_local /workspace/cyclo_lab/rollouts`.
Videos (host, ffmpeg): `data_collection/make_preview.sh data_local/sim_demos/smoke smoke 0 1 2 3`, or a labelled grid
with `$PY data_collection/analysis/make_dr_video.py data_local/sim_demos/smoke_dr`.

### 7. Training (optional, on a machine with a GPU and conda)

We train with ROBOTIS's LeRobot fork (LeRobot 0.6.1, Python 3.12), outside Docker:

```bash
conda create -n lerobot python=3.12 -y && conda activate lerobot
conda install -c conda-forge ffmpeg -y
git clone https://github.com/ROBOTIS-GIT/lerobot-cyclo.git ~/src/lerobot-cyclo
git -C ~/src/lerobot-cyclo checkout 240b4a0
pip install -e "$HOME/src/lerobot-cyclo[dataset,diffusion,training]"
# sim demos -> LeRobot v3 dataset (add --with_head to keep the head camera, --resize 240 240 for the 3-camera recipe)
python data_collection/to_lerobot.py --src data_local/sim_demos/<set> --out data_local/lerobot/<name> \
  --task "pick up the lime green block with the left arm"
# train, from the repo root (dataset.root and output_dir in the JSON are repo-relative; set dataset.root to your dataset)
lerobot-train --config_path data_collection/train_config_pick_cube_leftcam_heavyaug.json
```

- The state-noise / state-dropout runs (`data_collection/state_noise/`) need the fork patched:
  `git -C ~/src/lerobot-cyclo apply $PWD/data_collection/state_noise/fork.patch` (see that folder's README).
- Real ROBOTIS recordings -> LeRobot: the converter is in
  [ROBOTIS-GIT/cyclo_intelligence](https://github.com/ROBOTIS-GIT/cyclo_intelligence)
  (`convert_rosbag_to_lerobot.py --version v3.0 --fps 15 --robot-config <yaml>`).

### Conventions the scripts assume

- Repo-relative paths: `checkpoints/`, `data_local/`, `rollouts/` (not in git; created as needed).
- Simulation scripts run inside the container with `/isaac-sim/python.sh`; data and plot scripts run on the host.
- Every script's docstring has its usage line; `data_collection/README.md`, `data_collection/surroundings/README.md`
  and `scripts/scripts/README.md` explain the pipelines.
- No machine-specific paths: training configs use repo-relative `dataset.root` / `output_dir` (run `lerobot-train`
  from the repo root), and the wrapper scripts find the repo from their own location.
- Host-side training wrappers (`data_collection/dr_train/run_pipeline.sh`, `data_collection/state_noise/run_train.sh`)
  need `export LEROBOT_ENV=<prefix of the LeRobot env>` (the folder holding `bin/lerobot-train`, e.g.
  `~/miniconda3/envs/lerobot`). `dr_train/run_evals_rest.sh` copies checkpoints from a training box over ssh:
  `REMOTE_HOST` (default `lab225`) and `REMOTE_REPO` (default `cyclo_lab`, relative to its home).
- The robot always starts at the yaml start pose in `FFW_BG2.py` unless a script says otherwise.

## Changes to the upstream package (`source/cyclo_lab/`)

All changes are in the FFW BG2 reach task (`Cyclo-Reach-FFW-BG2-v0`) and its assets.

| File | Change |
| --- | --- |
| `assets/robots/FFW_BG2.py` | Home pose matches the real robot bringup (`ffw_bg2_follower_initial_positions.yaml`): lift -0.10, arm joint1 0.75 / joint4 -2.3, head tilt 0.69 |
| `.../reach/config/ffw_bg2/ffw_bg2_env_cfg.py` | Uses the mimic robot with `FFW_BG2_rigid_mimic.usda`; only finger joint1 is driven and joints 2-4 follow it, like the real RH-P12-RN linkage, so both fingers close evenly. Start pose = the real tabletop pose (`tabletop_manip_position.yaml`). Head tilt 0.7563, set past the USD limit by a startup event. Resets go to this pose instead of all zeros |
| `.../reach/config/ffw_bg2/reach_env_cfg.py` | Scene: AI Worker table scaled to the real one (top at 29 in, grey and glossy), a 95 cm x 9 cm rod lying on it at the median position from the real demos, and two ceiling lights that make the same glare spots the real wrist camera sees. A reset event holds the joints that have no action (head, grippers) at their default pose |
| `.../reach/config/ffw_bg2/mdp/actions.py` (new) | `SymmetricGripperAction`: one gripper command goes to all four finger joints and each target is pulled toward their mean, keeping the fingers in step when contact pushes them apart |
| `.../reach/config/ffw_bg2/mdp/events.py` (new) | `set_joint_default_beyond_usd_limit` (raise a joint limit and set its default at startup) and `reset_joint_targets_to_default` |
| `assets/object/cylinder_rod.py` (new) | `CYLINDER_ROD_CFG`: a 32-sided rod (a smooth cylinder rolls on its own in PhysX), friction 2.0 like the taped real rod |
| `data/robots/FFW/FFW_BG2_rigid_mimic*.usda` (new) | Small layers over `FFW_BG2.usd` that make the gripper mimic joints rigid; the `_no_finger_collision` variant also stops the finger links from colliding with each other (they still collide with objects). Generated by `scripts/scripts/usd/make_rigid_mimic_usd.py` |
| `.../reach/config/omy/reach_env_cfg.py` | Swaps the Seattle lab table for the AI Worker table. **Known issue:** it imports `ROBOTIS_aiworker_table` (the file is `robotis_aiworker_table.py`) and uses `RigidObjectCfg` without importing it, so the OMY reach env fails to load. The BG2 envs are not affected |

## New scripts

**`scripts/scripts/`**: replaces upstream `scripts/tools/` (`list_envs.py` and `motion/` moved here as-is). Run
from the repo root inside the container, e.g. `/isaac-sim/python.sh scripts/scripts/rollout/eval_batched.py ...`;
each script's docstring has its usage line. See [`scripts/scripts/README.md`](scripts/scripts/README.md).

| Folder | What it does |
| --- | --- |
| `lib/` | Shared code: diffusion policy loader/sampler, the real SG2 wrist/head cameras in the BG2 scene, the DSRL sampler and SAC noise actor, the batched rod-pick env |
| `real_demos/` | Real ROBOTIS recordings to sim: extract episodes and joint states from MCAP, replay a demo in sim, fit the sim rod pose to a demo's first wrist frames |
| `rollout/` | Evaluate a frozen diffusion policy: single and batched rollouts, in-distribution / out-of-distribution rod placements, seed sweeps, summaries, policy-vs-teleop on a recorded episode |
| `dsrl/` | Steering the frozen policy through its initial noise: DSRL (SAC over the noise) and golden-ticket random search ([arXiv 2603.15757](https://arxiv.org/abs/2603.15757)), plus sampler studies |
| `video/` | ffmpeg side-by-sides of real vs sim |
| `usd/` | Writes the rigid-mimic USD layers |

**`data_collection/`**: scripted pick-cube demos in the BG2 scene, matched to the real `put-blocks-in-bowl`
recordings: an IK arm solver checked against real demos, a grasp planner that samples from the real grasp
distribution, an episode recorder, a LeRobot v3 converter, a policy rollout script, and the training config for
the left-wrist-camera diffusion policy, and domain randomization of the scene (`--dr`: real-lab or textured
surroundings, table look, lights; `--area`: wider block placement; see `data_collection/surroundings/README.md`).
Push-cube and far-edge foam board design probes are in `analysis/`. See
[`data_collection/README.md`](data_collection/README.md) and
[`data_collection/REAL_DATA_FINDINGS.md`](data_collection/REAL_DATA_FINDINGS.md).

## Real data used (not in this repo)

- Rod pick: Hugging Face `omkarpatil/pick-blue-cylinder-left-armx2` (plus the handover set for the right arm)
- Pick cube: Hugging Face `omkarpatil/put-blocks-in-bowl` (FFW SG2, 15 fps, 78 usable episodes)

---

# cyclo_lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab/main/index.html)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

https://github.com/user-attachments/assets/28347b4b-f90c-4a4f-8916-621f917d86cb

## Overview

**cyclo_lab** is a research-oriented repository based on [Isaac Lab](https://isaac-sim.github.io/IsaacLab), designed to enable reinforcement learning (RL) and imitation learning (IL) experiments using Robotis robots in simulation.
This project provides simulation environments, configuration tools, and task definitions tailored for Robotis hardware, leveraging NVIDIA Isaac Sim’s powerful GPU-accelerated physics engine and Isaac Lab’s modular RL pipeline.

> [!IMPORTANT]
> This repository currently depends on **IsaacLab v2.2.0** or higher.
>

## Installation (Docker)

Docker installation provides a consistent environment with all dependencies pre-installed.

**Prerequisites:**
- Docker and Docker Compose installed
- NVIDIA Container Toolkit installed
- NVIDIA GPU with appropriate drivers

**Steps:**

1. Clone cyclo_lab repository with submodules:

   ```bash
   git clone --recurse-submodules https://github.com/ROBOTIS-GIT/cyclo_lab.git
   cd cyclo_lab
   ```

   If you already cloned without submodules, initialize them:
   ```bash
   git submodule update --init --recursive
   ```

2. Build and start the Docker container:

   ```bash
   ./docker/container.sh start
   ```

3. Enter the container:

   ```bash
   ./docker/container.sh enter
   ```

**Docker Commands:**
- `./docker/container.sh start` - Build and start the container
- `./docker/container.sh enter` - Enter the running container
- `./docker/container.sh stop` - Stop the container
- `./docker/container.sh logs` - View container logs
- `./docker/container.sh clean` - Remove container and image

**What's included in the Docker image:**
- Isaac Sim 5.1.0
- Isaac Lab v2.3.0 (from third_party submodule)
- CycloneDDS 0.10.2 (from third_party submodule)
- robotis_dds_python (from third_party submodule)
- LeRobot 0.3.3 (in separate virtual environment at `~/lerobot_env`)
- All required dependencies and configurations

## Try examples

### Sim2Sim
<details>
<summary>Reinforcement learning</summary>

**OMY Reach Task**

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Reach-OMY-v0 --num_envs=512 --headless

# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Reach-OMY-v0 --num_envs=16
```

**OMY Lift Task**

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Lift-Cube-OMY-v0 --num_envs=512 --headless

# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Lift-Cube-OMY-v0 --num_envs=16
```

**OMY Open drawer Task**

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Open-Drawer-OMY-v0 --num_envs=512 --headless

# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Open-Drawer-OMY-v0 --num_envs=16
```

**FFW-BG2 reach Task**

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Reach-FFW-BG2-v0 --num_envs=512 --headless

# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Reach-FFW-BG2-v0 --num_envs=16
```

</details>

<details>
<summary>Imitation learning</summary>

>
> If you want to control a **SINGLE ROBOT** with the keyboard during playback, add `--keyboard` at the end of the play script.
>
> ```
> Key bindings:
> =========================== =========================
> Command                     Key
> =========================== =========================
> Toggle gripper (open/close) K      
> Move arm along x-axis       W / S   
> Move arm along y-axis       A / D
> Move arm along z-axis       Q / E
> Rotate arm along x-axis     Z / X
> Rotate arm along y-axis     T / G
> Rotate arm along z-axis     C / V
> =========================== =========================
> ```

**OMY Stack Task** (Stack the blocks in the following order: blue → red → green.)

```bash
# Teleop and record
python scripts/imitation_learning/isaaclab_recorder/record_demos.py --task Cyclo-Stack-Cube-OMY-IK-Rel-v0 --teleop_device keyboard --dataset_file ./datasets/dataset.hdf5 --num_demos 10

# Annotate
python scripts/imitation_learning/isaaclab_mimic/annotate_demos.py --device cuda --task Cyclo-Stack-Cube-OMY-IK-Rel-Mimic-v0 --auto --input_file ./datasets/dataset.hdf5 --output_file ./datasets/annotated_dataset.hdf5 --headless

# Mimic data
python scripts/imitation_learning/isaaclab_mimic/generate_dataset.py \
--device cuda --num_envs 100 --generation_num_trials 1000 \
--input_file ./datasets/annotated_dataset.hdf5 --output_file ./datasets/generated_dataset.hdf5 --headless

# Train
python scripts/imitation_learning/robomimic/train.py \
--task Cyclo-Stack-Cube-OMY-IK-Rel-v0 --algo bc \
--dataset ./datasets/generated_dataset.hdf5

# Play
python scripts/imitation_learning/robomimic/play.py \
--device cuda --task Cyclo-Stack-Cube-OMY-IK-Rel-v0 --num_rollouts 50 \
--checkpoint /PATH/TO/desired_model_checkpoint.pth
```

**FFW-BG2 Pick and Place Task** (Move the red stick into the basket.)

```bash
# Teleop and record
python scripts/imitation_learning/isaaclab_recorder/record_demos.py --task Cyclo-PickPlace-FFW-BG2-IK-Rel-v0 --teleop_device keyboard --dataset_file ./datasets/dataset.hdf5 --num_demos 10 --enable_cameras

# Annotate
python scripts/imitation_learning/isaaclab_mimic/annotate_demos.py --device cuda --task Cyclo-PickPlace-FFW-BG2-Mimic-v0 --input_file ./datasets/dataset.hdf5 --output_file ./datasets/annotated_dataset.hdf5 --enable_cameras

# Mimic data
python scripts/imitation_learning/isaaclab_mimic/generate_dataset.py \
--device cuda --num_envs 20 --generation_num_trials 300 \
--input_file ./datasets/annotated_dataset.hdf5 --output_file ./datasets/generated_dataset.hdf5 --enable_cameras --headless

# Train
python scripts/imitation_learning/robomimic/train.py \
--task Cyclo-PickPlace-FFW-BG2-IK-Rel-v0 --algo bc \
--dataset ./datasets/generated_dataset.hdf5

# Play
python scripts/imitation_learning/robomimic/play.py \
--device cuda --task Cyclo-PickPlace-FFW-BG2-IK-Rel-v0  --num_rollouts 50 \
--checkpoint /PATH/TO/desired_model_checkpoint.pth --enable_cameras
```
</details>

### Sim2Real
>
> **Important**
>
> OMY Hardware Setup:
> To run Sim2Real with the real OMY robot, you need to bring up the robot.
>
> This can be done using ROBOTIS’s [open_manipulator repository](https://github.com/ROBOTIS-GIT/open_manipulator.git).
> 
> AI WORKER Hardware Setup:
> To run Sim2Real with the real AI WORKER robot, you need to bring up the robot.
>
> This can be done using ROBOTIS’s [ai_worker repository](https://github.com/ROBOTIS-GIT/ai_worker.git).
>
> The training and inference of the collected dataset should be carried out using physical_ai_tools.
> This can be done using ROBOTIS’s [physical_ai_tools](https://github.com/ROBOTIS-GIT/physical_ai_tools)
>

<details>
<summary>Bringup</summary>

**ROBOTIS HAND VR Teleoperation in Isaac Sim**
[Introduction YouTube](https://www.youtube.com/watch?v=4D8if2lZY7o)

https://github.com/user-attachments/assets/67267195-db02-4dd9-83cf-00830b4bc13f

Launch the AI Worker SH5 model and DDS bridge

```bash
# Grid with SH5 AI Worker
python scripts/sim2real/bringup/sh5_dds_bringup.py --domain_id 30 --enable_gravity --enable_camera_views

# NVIDIA Simple Warehouse environment
python scripts/sim2real/bringup/sh5_dds_bringup.py --domain_id 30 --enable_gravity --enable_camera_views --enable_environment
```

</details>

<details>
<summary>Reinforcement learning</summary>

**OMY Reach Task**
[Introduction YouTube](https://www.youtube.com/watch?v=pSY0Gb5b5kI)

https://github.com/user-attachments/assets/6c27bdb1-3a6b-4686-a546-8f14f01e4abe

Run Sim2Real Reach Policy on OMY

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Reach-OMY-v0 --num_envs=512 --headless

# Play (You must run rsl_rl play in order to generate the policy file.)
python scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Reach-OMY-v0 --num_envs=16

# Sim2Real
python scripts/sim2real/reinforcement_learning/inference/OMY/reach/run_omy_reach.py --model_dir=<2025-07-10_08-47-09>
```

Replace <2025-07-10_08-47-09> with the actual timestamp folder name under:
```bash
logs/rsl_rl/reach_omy/
```
</details>

<details>
<summary>Imitation learning</summary>

**OMY Pick and Place Task**

**Sim2Sim**

https://github.com/user-attachments/assets/a6e75e80-203f-47d1-974b-d4c5435c15bc

**Sim2Real**

https://github.com/user-attachments/assets/8ec9d245-f8e0-4bcc-b683-0ea2864de495


* Teleop and record demos
```bash
python scripts/sim2real/imitation_learning/recorder/record_demos.py --task=Cyclo-Real-Pick-Place-Bottle-OMY-v0 --robot_type OMY --dataset_file ./datasets/omy_pick_place_task.hdf5 --num_demos 10 --enable_cameras

```

* Mimic generate dataset

```bash
# Data convert ee_pose action from joint action
python scripts/sim2real/imitation_learning/mimic/action_data_converter.py --robot_type OMY --input_file ./datasets/omy_pick_place_task.hdf5 --output_file ./datasets/processed_omy_pick_place_task.hdf5 --action_type ik

# Annotate dataset
python scripts/sim2real/imitation_learning/mimic/annotate_demos.py --task Cyclo-Real-Mimic-Pick-Place-Bottle-OMY-v0 --auto --input_file ./datasets/processed_omy_pick_place_task.hdf5 --output_file ./datasets/annotated_dataset.hdf5 --enable_cameras --headless

# Generate dataset
python scripts/sim2real/imitation_learning/mimic/generate_dataset.py --device cuda --num_envs 10 --task Cyclo-Real-Mimic-Pick-Place-Bottle-OMY-v0 --generation_num_trials 500 --input_file ./datasets/annotated_dataset.hdf5 --output_file ./datasets/generated_dataset.hdf5 --enable_cameras --headless

# Data convert joint action from ee_pose action
python scripts/sim2real/imitation_learning/mimic/action_data_converter.py --robot_type OMY --input_file ./datasets/generated_dataset.hdf5 --output_file ./datasets/processed_generated_dataset.hdf5 --action_type joint

```

* Data convert lerobot dataset from IsaacLab hdf dataset
```bash
lerobot-python scripts/sim2real/imitation_learning/data_converter/isaaclab2lerobot.py \
    --task=Cyclo-Real-Pick-Place-Bottle-OMY-v0 \
    --robot_type OMY \
    --dataset_file ./datasets/processed_generated_dataset.hdf5

```

* Inference in simulation
```bash
python scripts/sim2real/imitation_learning/inference/inference_demos.py --task Cyclo-Real-Pick-Place-Bottle-OMY-v0 --robot_type OMY --enable_cameras

```

**FFW SG2 Pick and Place Task**

https://github.com/user-attachments/assets/cdb3afca-f0db-4fb6-bf17-e361f3aa254b

* Teleop and record demos
```bash
python scripts/sim2real/imitation_learning/recorder/record_demos.py --task=Cyclo-Real-Pick-Place-FFW-SG2-v0 --robot_type FFW_SG2 --dataset_file ./datasets/ffw_sg2_raw.hdf5 --num_demos 4 --enable_cameras

```

* Mimic generate dataset
```bash

# Data convert ee_pose action from joint action
python scripts/sim2real/imitation_learning/mimic/action_data_converter.py --robot_type FFW_SG2 --input_file ./datasets/ffw_sg2_raw.hdf5 --output_file ./datasets/ffw_sg2_ik.hdf5 --action_type ik

# Annotate dataset
python scripts/sim2real/imitation_learning/mimic/annotate_demos.py --task Cyclo-Real-Mimic-Pick-Place-FFW-SG2-v0 --auto --input_file ./datasets/ffw_sg2_ik.hdf5 --output_file ./datasets/ffw_sg2_annotate.hdf5 --enable_cameras --headless

# Generate dataset
python scripts/sim2real/imitation_learning/mimic/generate_dataset.py --device cuda --num_envs 10 --task Cyclo-Real-Mimic-Pick-Place-FFW-SG2-v0 --generation_num_trials 500 --input_file ./datasets/ffw_sg2_annotate.hdf5 --output_file ./datasets/ffw_sg2_generate.hdf5 --enable_cameras --headless

# Data convert joint action from ee_pose action
python scripts/sim2real/imitation_learning/mimic/action_data_converter.py --robot_type FFW_SG2 --input_file ./datasets/ffw_sg2_generate.hdf5 --output_file ./datasets/ffw_sg2_final.hdf5 --action_type joint

```

* Data convert lerobot dataset from IsaacLab hdf dataset
```bash
lerobot-python scripts/sim2real/imitation_learning/data_converter/isaaclab2lerobot.py \
    --task=Cyclo-Real-Pick-Place-FFW-SG2-v0 \
    --robot_type FFW_SG2 \
    --dataset_file ./datasets/ffw_sg2_final.hdf5

```

* Inference in simulation
```bash
python scripts/sim2real/imitation_learning/inference/inference_demos.py --task Cyclo-Real-Pick-Place-FFW-SG2-v0  --robot_type FFW_SG2 --enable_cameras

```

## License

This repository is licensed under the **Apache 2.0 License**. See [LICENSE](LICENSE) for details.

### Third-party components

- **Isaac Lab**: BSD-3-Clause License, see [LICENSE-IsaacLab](LICENSE-IsaacLab)
