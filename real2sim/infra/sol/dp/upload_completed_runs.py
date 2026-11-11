"""Upload a training run to Hugging Face only once the WHOLE run is complete (user, 2026-10-31): all checkpoints of a run
go up together, nothing from a run that is still training. Polls every 10 min until every listed run is uploaded.

Completion test per run:
  Sol DP     : sacct state COMPLETED and "End of training" in the slurm log
  Sol GR00T  : sacct state COMPLETED, "EXIT=0" in the slurm log and checkpoint-100000 present
  local GR00T: no launch_finetune.py process for it and checkpoint-100000 present
Then: copy the checkpoints here (DP: pretrained_model of every step, kept locally for evals; GR00T: inference files only,
no optimizer/scheduler/rng, one step at a time, deleted locally after upload except the last step), upload to
padiredd/<repo> (DP: root = step 100k + step-<n>/ folders; GR00T: step-<n>/ folders + modality_config/), write the card.
State: data_local/scratch_claude/uploaded_runs.json. Log: data_local/scratch_claude/upload_completed_runs.log.
Sol checks need the user's ssh ControlMaster socket (`ssh -fN sol`); failures are retried on the next poll.
    HF_HOME=/mount/scratch3/prabhath/huggingface_cache <lerobot env>/bin/python real2sim/infra/sol/dp/upload_completed_runs.py
"""
import json
import os
import shutil
import subprocess
import time

from huggingface_hub import HfApi

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
os.chdir(REPO_ROOT)
STATE = "data_local/scratch_claude/uploaded_runs.json"
api = HfApi()

DATASETS = {
    "dr": ("the domain-randomized 500-demo set (`pick-cube-topdown-25cm-dr-500-3cam`, 84,111 frames): per-episode random "
           "backdrop / table / lights / camera mounts / block colour AND varied demo timing; block uniform over x 0.23-0.48, "
           "y 0.065-0.315 m (the table edge is at x 0.27, so the demos span x 0.273-0.480)"),
    "vt": ("the varied-timing 500-demo set (`pick-cube-topdown-20x25-rt-500-3cam`, 83,472 frames): clean nominal visuals, "
           "demo timing varied per episode (phase durations x0.75-1.35, 0-0.5 s pause before closing, pre-grasp 5-11 cm, "
           "lift 8-15 cm, bent reach); block uniform over x 0.28-0.48, y 0.065-0.315 m"),
    "clean": ("the clean 500-demo set (`padiredd/pick-cube-topdown-25cm-500-3cam`, 77,220 frames): clean visuals, every demo "
              "with the same timing; block uniform over x 0.23-0.48, y 0.065-0.315 m (demos span x 0.273-0.480)"),
}
HEAVY = ("heavy image augmentation (random order, up to 5 of: brightness 0.6-1.4, contrast 0.6-1.4, saturation 0.3-1.7, "
         "hue +-0.1, sharpness 0.3-2.0, affine +-10 deg / 10 % / 0.9-1.1, perspective 0.2, blur, random erasing, grayscale)")
NOISE = "1 deg Gaussian noise on the 7 left-arm joint positions of the state input during training"

RUNS = [
    # Sol diffusion policies
    dict(kind="dp", job="67039993", run="dr_hvy_sn1", repo="dp-blockpick-dr-statenoise", data="dr", aug=HEAVY, noise=NOISE),
    dict(kind="dp", job="67039996", run="rt_hvy_sn1", repo="dp-blockpick-varied-timing-statenoise", data="vt", aug=HEAVY, noise=NOISE),
    dict(kind="dp", job="67041222", run="dr_noaug_sn1", repo="dp-blockpick-dr-noaug-statenoise", data="dr", aug="none", noise=NOISE),
    # Sol GR00T
    dict(kind="groot_sol", job="67032178", out="groot-pick-cube-topdown-25cm-dr-500-3cam", repo="groot-blockpick-dr-defaultaug",
         data="dr", aug="the repo's default colour jitter (0.3/0.4/0.5/0.08) + random crop", noise="none"),
    dict(kind="groot_sol", job="67040704", out="groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg", repo="groot-blockpick-clean-run2-statenoise",
         data="clean", aug="colour jitter 0.4/0.4/0.5/0.1 + 5 deg rotation + random crop", noise=NOISE),
    dict(kind="groot_sol", job="67040706", out="groot-pick-cube-topdown-20x25-rt-500-3cam-heavyaug-sn1deg", repo="groot-blockpick-varied-timing-statenoise",
         data="vt", aug="colour jitter 0.4/0.4/0.5/0.1 + 5 deg rotation + random crop", noise=NOISE),
    dict(kind="groot_sol", job="67040707", out="groot-pick-cube-topdown-25cm-dr-500-3cam-heavyaug-sn1deg", repo="groot-blockpick-dr-statenoise",
         data="dr", aug="colour jitter 0.4/0.4/0.5/0.1 + 5 deg rotation + random crop", noise=NOISE),
    # local GR00T (GPU 1); step-20000 is already in the repo, the rest goes up when the run completes
    dict(kind="groot_local", out="checkpoints_train/groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg", repo="groot-blockpick-clean",
         data="clean", aug="colour jitter 0.4/0.4/0.5/0.1 + 5 deg rotation + random crop", noise=NOISE),
]


def log(msg):
    line = f"{time.strftime('%F %T', time.gmtime())} UTC {msg}"
    print(line, flush=True)


def sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip()


def sol(cmd, timeout=120):
    return sh(f"ssh -o BatchMode=yes -o ConnectTimeout=15 sol {json.dumps(cmd)}", timeout)


def complete(r):
    if r["kind"] == "dp":
        rc, out = sol(f"sacct -j {r['job']} -X -n -o State | head -1; grep -ac 'End of training' /scratch/padiredd/slurm_logs/dp_{r['run']}_{r['job']}.out")
        return rc == 0 and out.split()[:1] == ["COMPLETED"] and out.split()[-1] != "0"
    if r["kind"] == "groot_sol":
        rc, out = sol(f"sacct -j {r['job']} -X -n -o State | head -1; grep -ac 'EXIT=0' /scratch/padiredd/slurm_logs/groot_*_{r['job']}.out; "
                      f"find /scratch/padiredd/groot/runs/{r['out']} -maxdepth 2 -name checkpoint-100000 | wc -l")
        p = out.split()
        return rc == 0 and len(p) >= 3 and p[0] == "COMPLETED" and p[1] != "0" and p[2] != "0"
    rc, out = sh(f"pgrep -f '[l]aunch_finetune.py.*{os.path.basename(r['out'])}' | wc -l; find {r['out']} -maxdepth 2 -name checkpoint-100000 | wc -l")
    p = out.split()
    return p[0] == "0" and p[1] != "0"


GROOT_DATA = {
    "clean": ("**clean** 500-demo top-down block-pick set (`padiredd/pick-cube-topdown-25cm-500-3cam`: ROBOTIS FFW SG2 in Isaac Lab, "
              "left-arm top-down pick of a lime-green block, 3 cameras at 240x240, 77,220 frames, fixed start pose, block uniform over "
              "x 0.23-0.48 / y 0.065-0.315 m, every demo with the same timing)"),
    "dr": ("**domain-randomized** 500-demo top-down block-pick set (`pick-cube-topdown-25cm-dr-500-3cam`: ROBOTIS FFW SG2 in Isaac Lab, "
           "left-arm top-down pick of a lime-green block, 3 cameras at 240x240, 84,111 frames, fixed start pose, block uniform over "
           "x 0.23-0.48 / y 0.065-0.315 m; per episode random backdrop, table look, lights, camera mounts, block colour, and varied demo timing)"),
    "vt": ("**varied-timing** 500-demo top-down block-pick set (`pick-cube-topdown-20x25-rt-500-3cam`: ROBOTIS FFW SG2 in Isaac Lab, "
           "left-arm top-down pick of a lime-green block, 3 cameras at 240x240, 83,472 frames, fixed start pose, block uniform over "
           "x 0.28-0.48 / y 0.065-0.315 m; clean visuals, demo timing varied per episode)"),
}
GROOT_AUG = {"heavy": "colour jitter brightness 0.4 / contrast 0.4 / saturation 0.5 / hue 0.1 + 5 deg random rotation + the repo's random crop",
             "default": "the repo's default colour jitter brightness 0.3 / contrast 0.4 / saturation 0.5 / hue 0.08 + random crop"}


def groot_card(r, steps, extra=""):
    aug = GROOT_AUG["default" if "default" in r["aug"] else "heavy"]
    state = ("1 deg Gaussian noise on the 7 left-arm joints during training (our hook), state dropout 0.2 (repo default)"
             if r["noise"] != "none" else "no state noise; state dropout 0.2 (repo default)")
    hw = "NVIDIA A40 48 GB, 1.35 s/step, 4 loader workers" if r["kind"] == "groot_local" else "ASU Sol A100 80 GB, ~0.68 s/step"
    workers = "4" if r["kind"] == "groot_local" else ("8" if r.get("job") == "67032178" else "12")
    up = ", ".join(f"`step-{s}`" for s in steps)
    return f"""---
license: other
tags: [gr00t, isaac-gr00t, vla, isaac-lab, simulation, ffw-sg2, robotics]
base_model: nvidia/GR00T-N1.7-3B
---
# {r['repo']}

GR00T N1.7 (3B) fine-tuned on the {GROOT_DATA[r['data']]}.
Checkpoints live in `step-<n>/` folders (this upload: {up}); each folder loads with the ROBOTIS fork of Isaac-GR00T
(`omkarpatil18/Isaac-GR00T-n1.7` at e81d02b) via `Gr00tPolicy(embodiment_tag="new_embodiment", model_path=<folder>)` after
registering the modality config `modality_config/ffw_bg2_pick_cube_3cam_config.py` (state = arm_left 8 + arm_right 8, action = the
same 16 absolute joint targets, chunk 16, language "pick up the lime green block with the left arm").{extra}

## Fine-tune recipe
| | |
|---|---|
| base model | nvidia/GR00T-N1.7-3B (Cosmos-Reason2-2B backbone frozen; projector + diffusion action head tuned, 1.62 B trainable) |
| steps / batch | 100,000 planned, global batch 32, checkpoint every 20k |
| optimizer | lr 1e-4 cosine, warmup 5 %, weight decay 1e-5, AdamW, fp32 weights |
| image aug | {aug} |
| state | {state} |
| data sampling | shard 1024, episode sampling rate 0.1, {workers} loader workers |
| hardware | {hw} |

Files per step folder: model shards (fp32, 12.6 GB), config.json, processor_config.json, statistics.json (normalization),
embodiment_id.json, experiment_cfg/, trainer_state.json. Optimizer, scheduler and RNG states are not uploaded.

## Evaluation
Sim rollouts (50 picks, same protocol as the diffusion policies in `padiredd/dp-blockpick-*`) are run with
`real2sim/tasks/block_pick/eval/rollout_policy.py --policy groot` against `groot_server.py`; results are added here as they come in.
"""


def card(r, steps, extra=""):
    if r["kind"] == "dp":
        body = (f"LeRobot diffusion policy (ROBOTIS lerobot-cyclo fork @240b4a0, 287 M parameters) for a top-down block pick with the "
                f"left arm of the ROBOTIS FFW SG2 in Isaac Lab (SG2 + ROBOTIS CAD gripper, calibrated wrist cameras, 29.25 in table, "
                f"fixed yaml start pose, lime 5x5x4 cm block, grasp straight down with the fingertips 0.5 cm above the block's half height).\n\n"
                f"Files at the repo root = step 100k (`DiffusionPolicy.from_pretrained(\"padiredd/{r['repo']}\")`); "
                + ", ".join(f"`step-{s}/`" for s in steps if s != 100000) + " = intermediate checkpoints.\n\n"
                f"| | |\n|---|---|\n| data | {DATASETS[r['data']]} |\n| cameras | head + both wrists, each stretched to 240x240, + 22-dim joint state; action = 16 joint targets, 15 Hz |\n"
                f"| image augmentation | {r['aug']} |\n| state noise | {r['noise']} |\n"
                f"| recipe | 100k steps, batch 8, Adam 1e-4 (0.95, 0.999), wd 1e-6, cosine, DDPM 100, horizon 64 / 32 executed, n_obs_steps 1 |\n"
                f"| hardware | one ASU Sol A100 20 GB MIG slice, ~6 steps/s, ~4.5 h |\n")
    else:
        return groot_card(r, steps, extra)
    tags = "[LeRobot, diffusion-policy, isaac-lab, simulation, ffw-sg2, robotics]" if r["kind"] == "dp" else \
           "[gr00t, isaac-gr00t, vla, isaac-lab, simulation, ffw-sg2, robotics]\nbase_model: nvidia/GR00T-N1.7-3B"
    return (f"---\nlicense: other\ntags: {tags}\n---\n# {r['repo']}\n\n{body}\n"
            f"Checkpoints uploaded: {', '.join(str(s) for s in steps)}. Sim evaluation results are added once they are run.{extra}\n")


def upload_dp(r):
    remote = f"/scratch/padiredd/cyclo_dp/repo/checkpoints_train/sol-{r['run']}-dp/checkpoints"
    rc, out = sol(f"ls {remote} | grep -E '^[0-9]+$'")
    steps = sorted(int(s) for s in out.split())
    local = f"checkpoints/{r['repo']}"
    api.create_repo(f"padiredd/{r['repo']}", private=False, exist_ok=True)
    for s in steps:
        dst = f"{local}/step-{s}"
        os.makedirs(dst, exist_ok=True)
        rc, _ = sh(f"rsync -a sol:{remote}/{s:06d}/pretrained_model/ {dst}/", timeout=1800)
        assert rc == 0 and os.path.isfile(f"{dst}/model.safetensors"), f"copy failed {dst}"
        api.upload_folder(repo_id=f"padiredd/{r['repo']}", folder_path=dst, path_in_repo="." if s == 100000 else f"step-{s}",
                          commit_message=f"step {s // 1000}k")
        log(f"{r['repo']}: step {s} uploaded")
    return steps


def upload_groot(r):
    if r["kind"] == "groot_sol":
        rc, out = sol(f"find /scratch/padiredd/groot/runs/{r['out']} -maxdepth 2 -type d -name 'checkpoint-*'")
        dirs = sorted(out.split(), key=lambda d: int(d.rsplit("-", 1)[1]))
    else:
        rc, out = sh(f"find {r['out']} -maxdepth 2 -type d -name 'checkpoint-*'")
        dirs = sorted(out.split(), key=lambda d: int(d.rsplit("-", 1)[1]))
    api.create_repo(f"padiredd/{r['repo']}", private=False, exist_ok=True)
    have = {f.split("/")[0] for f in api.list_repo_files(f"padiredd/{r['repo']}") if f.startswith("step-")}
    steps = []
    stage = f"data_local/sol_ckpts/{r['repo']}"
    for d in dirs:
        s = int(d.rsplit("-", 1)[1]); steps.append(s)
        if f"step-{s}" in have:
            continue
        dst = f"{stage}/step-{s}"
        os.makedirs(dst, exist_ok=True)
        excl = "--exclude optimizer.pt --exclude scheduler.pt --exclude rng_state.pth"
        src = f"sol:{d}/" if r["kind"] == "groot_sol" else f"{d}/"
        rc, _ = sh(f"rsync -a {excl} {src} {dst}/", timeout=7200)
        assert rc == 0 and os.path.isfile(f"{dst}/model.safetensors.index.json"), f"copy failed {dst}"
        api.upload_folder(repo_id=f"padiredd/{r['repo']}", folder_path=dst, path_in_repo=f"step-{s}", commit_message=f"step {s // 1000}k",
                          ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state.pth"])
        log(f"{r['repo']}: step {s} uploaded")
        if s != max(int(x.rsplit('-', 1)[1]) for x in dirs):
            shutil.rmtree(dst)            # keep only the final step locally (12.6 GB each)
    for f in ("ffw_bg2_pick_cube_3cam_config.py", "modality.json"):
        api.upload_file(repo_id=f"padiredd/{r['repo']}", path_or_fileobj=f"real2sim/infra/groot/{f}", path_in_repo=f"modality_config/{f}")
    return steps


def main():
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    log(f"watching {len(RUNS)} runs; already uploaded: {sorted(state)}")
    while True:
        for r in RUNS:
            if r["repo"] in state:
                continue
            try:
                if not complete(r):
                    continue
                log(f"{r['repo']}: run complete, uploading")
                steps = upload_dp(r) if r["kind"] == "dp" else upload_groot(r)
                api.upload_file(repo_id=f"padiredd/{r['repo']}", path_or_fileobj=card(r, steps).encode(), path_in_repo="README.md",
                                commit_message="model card")
                info = api.model_info(f"padiredd/{r['repo']}", files_metadata=True)
                state[r["repo"]] = {"steps": steps, "time": time.strftime('%F %T', time.gmtime()),
                                    "gb": round(sum((s.size or 0) for s in info.siblings) / 1e9, 1)}
                json.dump(state, open(STATE, "w"), indent=1)
                log(f"{r['repo']}: DONE ({state[r['repo']]['gb']} GB, steps {steps})")
            except Exception as e:  # ssh socket gone, network, ...: retry next poll
                log(f"{r['repo']}: not uploaded this round: {type(e).__name__}: {str(e)[:200]}")
        if all(r["repo"] in state for r in RUNS):
            log("ALL RUNS UPLOADED")
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
