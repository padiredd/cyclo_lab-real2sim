"""Upload a finished LeRobot training run to the Hugging Face Hub (LeRobot env, or any python with huggingface_hub).

    python real2sim/tools/upload_policy.py checkpoints_train/<run> [--repo padiredd/<run>] [--card card.md] [--private]

Layout (as all padiredd/dp-* repos): repo root = the last checkpoint's pretrained_model, step-<N>/ = every other
checkpoint's pretrained_model (no optimizer, scheduler or RNG state). The model card is --card (markdown, e.g. kept next to
the run's config in tasks/<task>/experiments/<run>/), or a generated one listing the dataset, recipe and checkpoints from
the run's train_config.json. Token: HF_TOKEN / the cached login, or one line on stdin with --stdin_token.
Re-running is safe: files are re-uploaded only if they changed.
"""
import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("run_dir", help="training output dir (contains checkpoints/<step>/pretrained_model)")
ap.add_argument("--repo", default=None, help="repo id (default padiredd/<run dir name>)")
ap.add_argument("--card", default=None, help="model card markdown file")
ap.add_argument("--private", action="store_true")
ap.add_argument("--stdin_token", action="store_true")
a = ap.parse_args()

run_dir = Path(a.run_dir)
repo = a.repo or f"padiredd/{run_dir.name}"
api = HfApi(token=sys.stdin.readline().strip() if a.stdin_token else None)
steps = sorted(int(p.name) for p in (run_dir / "checkpoints").iterdir() if p.name.isdigit())
assert steps, f"no checkpoints in {run_dir}/checkpoints"
last = steps[-1]
for s in steps:
    assert (run_dir / "checkpoints" / f"{s:06d}" / "pretrained_model" / "model.safetensors").is_file(), f"step {s} incomplete"

api.create_repo(repo, private=a.private, exist_ok=True)
for s in steps:
    api.upload_folder(repo_id=repo, folder_path=str(run_dir / "checkpoints" / f"{s:06d}" / "pretrained_model"),
                      path_in_repo="." if s == last else f"step-{s}", commit_message=f"step {s} pretrained_model")
    print("uploaded", repo, s, flush=True)

if a.card:
    card = Path(a.card).read_text()
else:
    tc = json.loads((run_dir / "checkpoints" / f"{last:06d}" / "pretrained_model" / "train_config.json").read_text())
    d, p = tc["dataset"], tc["policy"]
    others = ", ".join(f"`step-{s}/`" for s in steps if s != last) or "none"
    card = f"""---
library_name: lerobot
tags: [LeRobot, {p.get('type', 'policy')}, robotics, ffw-sg2]
---
# {repo.split('/')[-1]}

LeRobot {p.get('type', '')} policy trained with the ROBOTIS lerobot-cyclo fork. Repo root = step {last}
(`from_pretrained("{repo}")`); intermediate checkpoints: {others}.

| | |
|---|---|
| dataset | `{d.get('repo_id')}` ({d.get('root')}) |
| co-training | alpha {d.get('cotrain_alpha')}, split episode {d.get('cotrain_split_episode')} |
| image augmentation | {'on' if d.get('image_transforms', {}).get('enable') else 'off'} |
| recipe | {tc.get('steps')} steps, batch {tc.get('batch_size')}, seed {tc.get('seed')} |
"""
api.upload_file(repo_id=repo, path_or_fileobj=card.encode(), path_in_repo="README.md", commit_message="model card")
print(f"done: https://huggingface.co/{repo} ({len(steps)} checkpoints)", flush=True)
