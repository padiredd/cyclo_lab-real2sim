"""Check that every file of the local checkpoints is on the Hugging Face repo with the same content.

    <lerobot env>/bin/python real2sim/tasks/toy_throw/train/yellow_block/verify_hf.py checkpoints_train/<run> [...]
Repo layout as made by real2sim/tools/upload_policy.py: root = last checkpoint, step-<N>/ = the others. LFS files are
compared by sha256, small files by their git blob id. Exit code 1 if anything is missing or differs.
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
bad = 0
for run_dir in map(Path, sys.argv[1:]):
    repo = f"padiredd/{run_dir.name}"
    remote = {f.path: f for f in api.list_repo_tree(repo, recursive=True, expand=True) if hasattr(f, "lfs")}
    steps = sorted(int(p.name) for p in (run_dir / "checkpoints").iterdir() if p.name.isdigit())
    n = 0
    for s in steps:
        prefix = "" if s == steps[-1] else f"step-{s}/"
        for f in sorted((run_dir / "checkpoints" / f"{s:06d}" / "pretrained_model").iterdir()):
            r = remote.get(prefix + f.name)
            data = f.read_bytes()
            if r is None:
                ok, why = False, "missing"
            elif r.lfs is not None:
                ok, why = r.lfs.sha256 == hashlib.sha256(data).hexdigest() and r.size == len(data), "sha256"
            else:
                ok, why = r.blob_id == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), "git blob"
            n += 1
            if not ok:
                bad += 1
                print(f"DIFFERS ({why}): {repo}/{prefix}{f.name}", flush=True)
    print(f"{repo}: {n} files checked, {len(steps)} checkpoints, readme {'yes' if 'README.md' in remote else 'NO'}", flush=True)
print("verify: all files identical" if not bad else f"verify: {bad} files missing or different", flush=True)
sys.exit(1 if bad else 0)
