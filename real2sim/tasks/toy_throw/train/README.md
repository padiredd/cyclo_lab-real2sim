# Toy throw policies on padiredd/Toy_throw_visual_2k

User 2026-11-21: "train a diffusion policy and the 1 step flow policy. The flow policy has to match Omkar's Lerobot branch
of code. https://github.com/omkarpatil18/lerobot-ffw-tutorial." / "i think you already know about the diffusion policy".

Dataset: data_local/lerobot/toy-throw-visual-2k-3cam (= HF padiredd/Toy_throw_visual_2k): 2,000 successful visual-DR
episodes, 661,218 frames at 15 fps, state 22, action 16, 3 cameras (left wrist, right wrist, head) stretched to 240x240.

## 1. Diffusion policy: dp-toythrow-visual-2k

The frozen ablation recipe, unchanged (`dp-toythrow-visual-2k.json`, made by real2sim/tools/make_train_config.py from
block_pick/experiments/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json; only the dataset, job name and
output dir differ from dp-cupbasket-abl-physical-dz05): ResNet18 per camera, U-Net, n_obs_steps 1, horizon 64,
n_action_steps 32, DDPM 100, batch 32, 100k steps, image augmentation on, save every 10k, 288M parameters.
Trained locally on GPU 4 (lab225's 4090 is in use by Omkar's lottery-ticket jobs and its disk has 24 GB free).
Output checkpoints_train/dp-toythrow-visual-2k (+ .log); then HF padiredd/dp-toythrow-visual-2k (sha256-checked).

## 2. One-step flow policy

Where the code was looked for (2026-11-21):
- github.com/omkarpatil18/lerobot-ffw-tutorial (master, only branch): MuJoCo FFW tutorial, LeRobot pinned at upstream
  10b7b35 (2025-06-11) with act, diffusion, pi0, pi0fast, smolvla, tdmpc, vqbet; configs smolvla_ffw.yaml / pi0_ffw.yaml
  (default multi-step flow sampling). No dedicated flow policy, no one-step setting.
- github.com/omkarpatil18/lerobot-cyclo (main, tabletop-manip, feature-lerobot-061-integration, feature-lerobot-update):
  the only flow-matching policy that is not a VLA is multi_task_dit (objective="flow_matching", num_integration_steps,
  euler / rk4). Omkar's own change on tabletop-manip: SmolVLA noise_idx for lottery-ticket inference noise.
- github.com/omkarpatil18/lottery_tickets: a state-based flow-matching policy (franka sim), not LeRobot.
- lab225 ~/src/lerobot-cyclo: plain main. Omkar's HF models: diffusion policies + one GR00T, no flow policy.
Waiting for the user to say which policy is meant.

## Change log

- 2026-11-21 ~21:30 UTC: DP launched on GPU 4, 5.7 step/s (~4.9 h).
- 2026-11-22 01:50 UTC: DP at 87k / 100k, loss 0.001 since ~64k, 5.7 step/s, ends ~02:25 UTC. Watcher
  data_local/logs/upload_dp_toythrow.sh uploads it to public padiredd/dp-toythrow-visual-2k after training (sha256 /
  blob check, log upload_dp_toythrow.log). The flow-policy question was asked but the session ended before an answer.
- 2026-11-22 02:25 UTC: DP done (100k) and on HF padiredd/dp-toythrow-visual-2k (10 ckpts, VERIFIED).
- SmolVLA moved to lab225 (user: "put this on lab225"; the local GPU-1 copy was stopped): transformers 5.5.4 /
  tokenizers / num2words installed in both LeRobot envs (new packages only); dataset rsynced (33 files, bytes equal);
  launched ~03:20 UTC with the tutorial settings + --rename_map; ~4 step/s, 20k steps ~1.5 h.
- One-step flow policy: user pointed to arXiv 2603.12480 (One-Step Flow Policy, OFP; no public code) "train it
  according to the omkar github page so that I can deploy it on real robot". Implemented as a LeRobot plugin
  real2sim/infra/lerobot_policy_ofp (policy type "ofp", pip install --no-deps -e; lerobot-train discovers it): DiT
  12x768x8 + ResNet-18 per camera, flow + self-consistency (EMA teacher, time-contracting m) + self-guidance (CFG term,
  null-condition dropout 0.1), AdamW 1e-4, batch 64, one-step inference (10 ms / chunk on the A40); chunk 64 / 32 and
  n_obs_steps 1 as our DP (paper: 8 / 4 and 2 frames). Smoke test OK (loss 2.03 -> 1.50 in 40 steps; from_pretrained +
  pre/post processors + select_action OK). Config make_ofp_config.py -> ofp-toythrow-visual-2k.json; training on local
  GPU 1 (lab225 has ~7 GB free) from ~02:35 UTC, 2.27 step/s, 100k steps ~12 h.
- DP sim eval (eval/: --eval_policy in collect_throw.py = the block eval's robot-exact loop, DDIM-10, latency 0.6 s,
  real look, no DR, 25 layouts points_throw25.json): first 13 = 1 in, 8 not picked, 4 missed; most flagged by the gate
  (commanded accel 45-88 rad/s^2, 4.8 rad/s, j1 torque est. up to 103 %). Second batch running.
- 2026-11-22 23:38 UTC: user "smolVLA has to be trained for 40k steps". Fresh run on lab225 (the 20k run's optimizer state
  was deleted with its run folder, so no resume): same command as the 20k run with --steps=40000, output
  checkpoints_train/smolvla-toythrow-visual-2k-40k, job smolvla_toythrow_visual_2k_40k, 4.8 step/s (~2.3 h), saves every
  10k. LR schedule = the policy preset, now unscaled (warm-up 1,000, cosine decay to 2.5e-6 at 30k, flat to 40k; the 20k
  run had it auto-scaled to 666 / 20k). Watcher data_local/logs/upload_smolvla40k_lab225.sh -> NEW public repo
  padiredd/smolvla-toythrow-visual-2k-40k (sha256 check, then the lab225 run folder is deleted); the 20k repo is untouched.
