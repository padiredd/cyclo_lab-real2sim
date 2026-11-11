# GR00T N1.7 policies for the sim block pick (2026-10-29)

User's request: train GR00T policies on the 250-demo board block-pick data for the same five variants as the
diffusion-policy runs (wrist-only, 3-cam baseline, A = 1 deg state noise, B = A + 10 % state dropout, DR 3-cam), using
the training method of **https://github.com/omkarpatil18/Isaac-GR00T-n1.7** (ROBOTIS fork of NVIDIA Isaac-GR00T with
the FFW SG2 modality example), not LeRobot's built-in GR00T policy.

Everything runs on **lab225** (RTX 4090 24 GB; the repo recommends 40 GB+ for fine-tuning, hence the smoke test).

| what | where (lab225) |
|---|---|
| repo, pinned at `e81d02b` | `~/groot/Isaac-GR00T-n1.7` (env `.venv`, `uv sync --python 3.10`) |
| FFmpeg 7 libs + CLI (conda-forge, no sudo) | `~/groot/ffmpeg` (needs `LD_LIBRARY_PATH=~/groot/ffmpeg/lib`) |
| converter env (repo's pinned lerobot 0.4.1) | `~/groot/Isaac-GR00T-n1.7/scripts/lerobot_conversion/.venv` |
| v2 datasets | `~/groot/data/<name>` (v3 copy kept as `<name>_v3.0`) |
| our modality/config files | `~/groot/cyclo/` (copies of this folder) |
| runs | `~/groot/runs/` |

## Files
- `modality.json` - goes into `<dataset>/meta/`. Same layout as `examples/CYCLO/ffw_sg2_rev1/modality.json`, except
  the action has only `arm_left` [0, 8) and `arm_right` [8, 16) (our action vector is 16-dim).
- `ffw_bg2_pick_cube_3cam_config.py` - the repo's SG2 config with state and action = both arms (head, lift and
  odometry are constant in the sim data; GR00T min/max-normalises with a 1e-8 range floor, so a constant dim would
  blow up on any mismatch at rollout). All three cameras, ABSOLUTE joint actions, 16-step chunk, as in the example.
- `run_smoke.sh` - runs the repo's `examples/finetune.sh` unchanged (its default recipe: global batch 32, lr 1e-4,
  wd 1e-5, warmup 5 %, colour jitter 0.3/0.4/0.5/0.08, tune projector + action head, state dropout 0.2 default) for a
  few steps, recording peak GPU memory.

## Change log
- 15:40 lab225 time: repo cloned at `e81d02b`. The two aarch64 wheels under `scripts/deployment/dgpu/wheels/` are
  git-lfs pointers (no git-lfs on lab225) and `uv sync` reads them for the lock, so they were fetched from
  media.githubusercontent.com and checked against the pointer sha256. `uv sync --python 3.10` OK.
- torchcodec needs full FFmpeg shared libs (lab225 lacks libavdevice); installed conda-forge `ffmpeg=7` into
  `~/groot/ffmpeg`. Import check: gr00t, torch 2.7.1+cu128 on the 4090, flash-attn 2.7.4.post1, torchcodec 0.4.0.
- 15:51: `pick-cube-lime-sim-250-board-3cam` copied to `~/groot/data` and converted with the repo's
  `convert_v3_to_v2.py` (ffmpeg stream-copy split). Check: all 750 per-episode videos (250 x 3 cams) have exactly
  the episode's frame count.
- Smoke test launched: `run_smoke.sh 32 1 30` (repo default batch 32, 30 steps).
- 15:55: smoke test stopped before training: GR00T N1.7 loads its VLM backbone config/processor from
  `nvidia/Cosmos-Reason2-2B`, a gated HF repo (gate = auto-approve on licence acceptance); padiredd has no access yet
  and lab225 is not logged in. Base model `nvidia/GR00T-N1.7-3B` (public) downloaded fine (6.5 GB). Plan once the
  user accepts the licence: download Cosmos-Reason2-2B locally with the padiredd login, rsync the HF cache entry to
  lab225, run with `HF_HUB_OFFLINE=1` (no token on lab225).
- 16:40: padiredd accepted the Cosmos-Reason2-2B licence. Downloaded locally (4.6 GB) and rsynced into lab225's HF
  cache (model.safetensors sha256 matches). Pure `HF_HUB_OFFLINE=1` still fails: transformers 4.57.3
  `_patch_mistral_regex` calls `model_info()` for any non-local tokenizer path, even offline. Online without a token
  fails too: transformers probes `processor_config.json` (not in the repo) and the gated repo answers 401, not 404.
  Fix without a token or repo code change: symlink `~/groot/Isaac-GR00T-n1.7/nvidia/Cosmos-Reason2-2B` -> the cached
  snapshot (git-excluded); training runs from the repo root, so transformers sees a local dir. Offline load of the
  Qwen3-VL processor + config verified. **Launch everything from the repo root** or the symlink is not found.
- Smoke test relaunched (batch 32, 30 steps).
- Smoke retry: AutoProcessor failed offline because the first (online) run had cached only the GR00T base weights;
  full `nvidia/GR00T-N1.7-3B` snapshot (processor_config, statistics, experiment_cfg) downloaded on lab225 (public).
- Next stop: DeepSpeed import needs CUDA_HOME (repo README note). conda-forge `cuda-nvcc=12.8` + cudart-dev into
  `~/groot/cuda` (1.3 GB); `run_smoke.sh` exports CUDA_HOME/PATH. deepspeed 0.17.6 imports.
- **Result: the repo's recipe does not fit the 4090.** Model 3.14 B params, 1.62 B trainable (projector + action
  head, backbone frozen), weights loaded fp32 (`load_bf16 = False` in launch_finetune.py), AdamW torch. Dataset
  loading + stats OK (34 shards). First optimizer step OOMs at 24.0 GB both at global batch 32 and at batch 1
  (`runs/smoke_3cam_gb{32,1}_acc1.log`). Estimate: fp32 weights 12.6 GB + grads 6.5 GB + Adam states 13 GB ~ 32 GB
  before activations, i.e. the repo's 40 GB+ requirement is real. Waiting on the user: bigger GPU vs memory tricks.

## Moving to ASU Sol (user's account padiredd), 2026-10-29
The 4090 cannot hold the repo's recipe, so training moves to Sol (`public` partition, A100 80 GB, 7-day limit).
Access: `Host sol` in ~/.ssh/config with ControlMaster; the user runs `ssh -fN sol` (password + Duo) and Claude reuses
the socket for 12 h. Layout under `/scratch/padiredd/groot/`: repo `Isaac-GR00T-n1.7` (e81d02b, same LFS wheel fix,
Cosmos symlink), `hf_home` (own HF cache: GR00T base + Cosmos, sha256-checked vs lab225/local), `data/` (v2 3cam
dataset copied from lab225), `cyclo/` (modality + config), `runs/`; slurm logs in `/scratch/padiredd/slurm_logs`.
- `uv sync --python 3.10` OK (module uv/0.12.5). Sol modules to use: `ffmpeg-6.0-gcc-12.1.0`, `cuda-12.8.1-gcc-12.1.0`.
- Login nodes kill heavy processes (snapshot_download died with 137): copy big files from local instead.
- Sol is Rocky 8.10, glibc 2.28. The repo's pinned flash-attn wheel (Dao-AILab release, cu12 torch2.7 cp310) needs
  GLIBC_2.32; a scan of every .so in the venv shows it is the ONLY incompatible library. Plan: build the same
  flash-attn 2.7.4.post1 from source on a Sol CPU node (sm_80 + sm_90), waiting on the user's account choice.
- User chose account `grp_ngopala6` and OK'd building flash-attn from source. `sol/build_flash_attn.sbatch`
  (CPU job, 32 cores, 128 GB, gcc/12.5.0 + cuda-12.8.1 modules, FLASH_ATTN_CUDA_ARCHS=80;90, force build, wheel
  kept in `/scratch/padiredd/groot/wheels_sol`). First submission 66945810 cancelled while pending (uv venv has no
  pip; added to build tools); resubmitted as 66945825.
- GR00T base model copied lab225 -> local -> Sol (both shards sha256 match).
- `sol/smoke.sbatch` written: repo's `examples/finetune.sh`, defaults, 30 steps, 1 x A100 80 GB, logs peak memory.
  Runs after the build.
- Build 66945825 COMPLETED in 36 min (34.5 min compile): wheel
  `/scratch/padiredd/groot/wheels_sol/flash_attn-2.7.4.post1-cp310-cp310-linux_x86_64.whl`, installed over the
  Dao-AILab wheel in the venv; needs only GLIBC_2.14; `import flash_attn, flash_attn_2_cuda` OK.
  Do NOT run `uv sync` again on Sol (it would reinstall the glibc-2.32 wheel); use `.venv/bin/python` as is.
- Smoke test submitted: job 66947979 (`sol/smoke.sbatch 32 1 30`).
- Smoke 66947979: model loaded (12.6 GB), dataset initialised, then the DataLoader failed: torchcodec cannot find
  FFmpeg 4-7 libs (Sol's `ffmpeg-6.0-gcc-12.1.0` module does not expose them). Fix: conda-forge `ffmpeg=7` via
  mamba into `/scratch/padiredd/groot/ffmpeg`, `LD_LIBRARY_PATH` in `smoke.sbatch`; decoding one of our AV1
  episodes works (240x240, 153 frames). Resubmitted: job 66953217.

## 2026-10-30 ~23:50 UTC: DR-set GR00T run on Sol
- Sol smoke 66953217 (not recorded before): COMPLETED, 30 steps at global batch 32, 0.205 step/s, peak 41.5 GB, loss 1.25 -> 1.15.
- DR top-down set (`pick-cube-topdown-25cm-dr-500-3cam`, 500 eps, 84,111 frames) converted to v2.1 on lab225 (same
  `--repo-id <set> --root ~/groot/data` + ffmpeg-on-PATH recipe as the clean set), local copy `data_local/lerobot/<set>_v21`,
  rsynced to Sol `/scratch/padiredd/groot/data/<set>`.
- `sol/train_dr.sbatch` submitted as **job 67032178** (A100 80 GB, 16 CPUs, 6 d 20 h limit): launch_finetune.py like the
  local clean-set run (100k steps, ckpt every 20k, batch 32, lr 1e-4) but repo-default colour jitter and NO state-noise
  hook (Sol repo is plain e81d02b). Output `/scratch/padiredd/groot/runs/groot-pick-cube-topdown-25cm-dr-500-3cam`, log
  `/scratch/padiredd/slurm_logs/groot_topdown_dr500_<job>.out`. At the smoke-test rate 100k steps take ~5.6 days.
- Local clean-set GR00T run (GPU 1, heavy aug + state noise) was at 15k/100k steps at this time.
- 00:38 UTC (user: "utilize the A100 to the fullest"): `sol/train_groot.sbatch` (generic: dataset, run, aug heavy|default,
  state-noise deg; 24 CPUs / 12 loader workers, 3-day limit) + the state-noise hook applied to the Sol repo
  (`state_noise_hook.patch`, env-var gated so the running DR job is unaffected). Submitted, one A100 each:
  clean_hvy_sn1 67040704 (replica of the local GPU-1 run, should finish ~11 h earlier), rt_hvy_sn1 67040706 (fix set),
  dr_hvy_sn1 67040707 (DR set + heavy aug + noise). Datasets on Sol: clean, DR, rt (all v2.1, 500 eps).
- GR00T sim eval: `groot_server.py` (host, GR00T env, TCP pickle) + `rollout_policy.py --policy groot`; first eval armed
  on the local run's checkpoint-20000 (`groot_clean_20k_50`).
- 00:50 UTC: local run checkpoint-20000 written. groot_server.py bug fixed (resolve the checkpoint path before chdir to the
  repo). Server loads the checkpoint in 16 s on GPU 4; eval `groot_clean_20k_50` running on GPU 5. Checkpoint uploaded as
  `padiredd/groot-blockpick-clean` (step-20000/, inference files only, 12.6 GB, private) - new short naming scheme
  `<policy>-blockpick-<data>` with `step-<n>/` folders.
- 01:00 UTC: **GR00T clean-set checkpoint-20000 sim eval: 11/50 (22 %)**, same 50 positions as the DP evals (DDPM/DDIM irrelevant,
  exec 16/16, 3-4 s per 25-env query). Trace in rollouts/pick_cube/groot_clean_20k_50 (analysis/trace_close_stats.py).
  For reference the DP 20k checkpoint on the same data scored 20/50. Server killed after the eval (GPU 4 free).
  Caveat: the rollout's torch generator also draws the diffusion noise in the DP path, so only the first batch (25 positions)
  of a GR00T eval is position-identical to the DP evals; the second batch differs (45 vs 41 blocks on the table here).
  Failure mode at 20k: lateral misses (xy error 8 cm mean on failures, 2 cm on picks), close height 5.8 cm vs 4.6 in the demos.
- **Smoke 66953217 PASSED** (sg024, A100-SXM4-80GB): repo defaults, global batch 32, 30 steps, EXIT=0.
  Peak GPU memory **41.5 GB**. Steady speed 1.49 it/s (0.67 s/step at batch 32; 30 steps incl. warm-up 146 s).
  Loss 1.25 -> 1.19 -> 1.15 (flow-matching loss; not comparable with the DP's DDPM loss). Job wall 9.3 min
  (most of it model load). Output: final model 12 GB (3 safetensors shards + processor + experiment_cfg) and
  `checkpoint-30` 24 GB (includes optimizer state) in `/scratch/padiredd/groot/runs/smoke_3cam_gb32_acc1/`.
