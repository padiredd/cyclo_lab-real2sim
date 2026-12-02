---
license: other
tags: [LeRobot, diffusion-policy, isaac-lab, simulation, ffw-sg2, robotics]
---
# dp-cupbasket-abl-physical-dz05

LeRobot diffusion policy (ROBOTIS lerobot-cyclo fork, 288 M parameters) for the bimanual cup handover onto a basket with the
ROBOTIS FFW SG2 (SG2 + CAD grippers, calibrated wrist cameras). Cup domain-randomization ablation: **physical randomization
with the table height narrowed to +-0.5 cm** (the companion of `padiredd/dp-cupbasket-abl-physical`, whose table height
varied by +-2 cm).

Files at the repo root = step 100k (`DiffusionPolicy.from_pretrained("padiredd/dp-cupbasket-abl-physical-dz05")`);
`step-10000/` ... `step-90000/` = intermediate checkpoints (every 10k steps).

| | |
|---|---|
| data | `pick-cup-basket-abl-physical-dz05-2k-3cam`: 2,000 successful sim demos, collected 2026-11-16 with exactly the recipe of `padiredd/Ablation_Cup_physical` (v6 program cup_handover_v6.py, right close recorded 0.70 / executed 0.50, seeds 60001+, --split_rng, cup-safe gripper randomization: open 0.10-0.157 both arms, left executed close 1.3-1.5; cut at exactly 2,000 successes in part order). **Physical randomization only**: start pose +-2 deg (both arms), camera mount/FOV jitter, and table height -0.5 / -0.25 / 0 / +0.25 / +0.5 cm cycled per collection part (was -2 / -1 / 0 / +1 / +2 cm). Layouts, program parameters and gripper values are the same per (seed, env) as in the Ablation_Cup sets |
| sampling | uniform over all frames (LeRobot default EpisodeAwareSampler) |
| inputs / outputs | head + left wrist + right wrist cameras, each 240x240, + 22-dim joint state; action = 16 joint targets, 15 Hz |
| image augmentation | heavy, random order, up to 5 of: brightness 0.6-1.4, contrast 0.6-1.4, saturation 0.3-1.7, hue +-0.1, sharpness 0.3-2.0, affine +-10 deg / 10 % / 0.9-1.1, perspective 0.2, blur, random erasing, grayscale |
| state noise | none |
| recipe | 100k steps, batch 32, ResNet18 per camera, Adam 1e-4, cosine, DDPM 100 steps, horizon 64 / 32 executed, n_obs_steps 1, seed 1000 (the frozen ablation recipe, identical to the other dp-cupbasket-abl-* and dp-blockpick-cap2k-*-dr runs) |
| hardware | one RTX 4090 24 GB (lab225) |

Task string: "pick up the blue cup with the left hand, hand it to the right hand, and place it on the basket". Not evaluated yet.
