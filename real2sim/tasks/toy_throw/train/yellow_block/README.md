# Yellow block -> blue bowl: DP, flow matching and consistency policy

User 2026-11-27: "train a DP on the yellow block set on GPU 4, and use lab225 for the other two" (the other two = the
fast-inference options discussed: flow matching and a consistency policy); then "launch the consistency on GPU4 itself".

Dataset: data_local/lerobot/yellow-block-throw-bowl-left-arm-715 = HF padiredd/Yellow_block_throw_left_arm_only_715:
715 successful episodes, 202,426 frames, 15 fps, left-arm-only layout (state 14, action 8), cameras head + left wrist
stretched to 240x240.

All three use the frozen toy-throw DP recipe (../dp-toythrow-visual-2k.json via real2sim/tools/make_train_config.py):
ResNet-18 per camera + the DP's conditional 1-D U-Net (274M parameters with two cameras), n_obs_steps 1, horizon 64,
n_action_steps 32, batch 32, AdamW 1e-4 cosine, image augmentation on; state_noise_std emptied (the recipe's 22 zeros
did not match the 14-dim state; all zeros = off anyway). Only the objective and sampler differ:

| run | policy type | where | steps | inference |
|---|---|---|---|---|
| dp-yellowthrow-715 | diffusion (DDPM 100 training steps) | local GPU 4 | 100k, save 10k | DDPM 100, or DDIM 10 by config |
| fm-yellowthrow-715 | dpflow (rectified flow, uniform t) | lab225 4090 | 100k, save 20k | Euler, 10 steps by default (any number at eval) |
| cm-yellowthrow-715 | dpcm (consistency distillation from dp-yellowthrow-715 100k) | local GPU 4 after the DP | 50k, save 10k | 1 step by default (2-4 at eval) |

dpflow / dpcm: plugin real2sim/infra/lerobot_policy_fastdp (README there), installed with pip --no-deps -e in the local
lerobot-cyclo env and lab225's lerobot env. Smoke test (smoke_test.py there) passed on CPU: loss, backward, update,
1-10 step sampling, select_action, save/load round trip identical.

lab225's disk was 99 % full (9.4 GB): user chose to free space, so our two HF-verified dataset copies there were deleted
(toy-throw-visual-2k-3cam 4.4 GB, pick-cup-basket-abl-physical-dz05-2k-3cam 6.2 GB; every file checked on HF with equal
size first) -> 20 GB free. prune_lab225.sh keeps the optimizer state only in the newest fm checkpoint.

## Change log
- 2026-11-27 14:36 MST: DP launched on GPU 4, 6.93 step/s (~4 h).
- 14:49 MST: fm-yellowthrow-715 launched on lab225 (CUDA 0, shared with Omkar's pi0 job), ~10 step/s; prune watcher on.
- 14:51 MST: queue_cm_gpu4.sh waits for the DP's 100k checkpoint, then starts cm-yellowthrow-715 on GPU 4
  (log checkpoints_train/cm-yellowthrow-715.queue.log).
- 17:06 MST: fm-yellowthrow-715 DONE (100k, loss 0.048 @2k -> 0.003 @100k, 12.3 step/s, 2 h 16 min). Copied to
  checkpoints_train/fm-yellowthrow-715 here (7.2 GB: 20k-80k pretrained_model only, 100k with optimizer state), VERIFIED
  17:44 (file list + sizes + model sha256); lab225 copy kept. pull_fm_from_lab225.sh first stalled 40 min: its remote
  pgrep matched its own ssh command line (fixed with a [l]erobot-train pattern).
- 2026-11-30: user "can you upload": all three runs to PUBLIC padiredd/{dp,fm,cm}-yellowthrow-715 (root = last checkpoint,
  step-<N>/ = the others, no optimizer state) with cards from make_cards.py (cards/, eval numbers read from the
  2026-11-28 eval summaries). upload_hf.sh = cards -> real2sim/tools/upload_policy.py per run -> verify_hf.py (every
  file by sha256 / git blob id). Log data_local/logs/upload_yellowthrow_hf.log. Collection notes in infra/hf/hf_collections.py.
