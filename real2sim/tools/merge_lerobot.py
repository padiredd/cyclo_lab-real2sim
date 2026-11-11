"""Merge LeRobot datasets (e.g. the per-part datasets of convert_parts.py) into one, and verify the result (LeRobot env).

    $LEROBOT_ENV/bin/python real2sim/tools/merge_lerobot.py --out data_local/lerobot/<name> --repo_id padiredd/<name> \
        data_local/lerobot/<prefix>_parts/p* [more dataset dirs ...]

Checks: episode and frame totals of the merged set equal the sums of the inputs, and 20 random frames decode with
non-blank images of the expected shape (--image_hw, default 240 240).
"""
import argparse
import json
import random
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("datasets", nargs="+", help="LeRobot dataset dirs (each with meta/info.json)")
ap.add_argument("--out", required=True)
ap.add_argument("--repo_id", required=True)
ap.add_argument("--image_hw", type=int, nargs=2, default=(240, 240))
a = ap.parse_args()

parts = [Path(p) for p in sorted(a.datasets) if (Path(p) / "meta/info.json").exists()]
infos = [json.loads((p / "meta/info.json").read_text()) for p in parts]
want_eps, want_frames = sum(i["total_episodes"] for i in infos), sum(i["total_frames"] for i in infos)
print(f"{len(parts)} datasets, {want_eps} episodes, {want_frames} frames", flush=True)
assert parts, "no datasets with meta/info.json"
assert not Path(a.out).exists(), f"{a.out} exists"

aggregate_datasets([f"local/{p.parent.name}_{p.name}" for p in parts], a.repo_id, roots=parts, aggr_root=Path(a.out))

info = json.loads((Path(a.out) / "meta/info.json").read_text())
assert (info["total_episodes"], info["total_frames"]) == (want_eps, want_frames), (info["total_episodes"], info["total_frames"])
ds = LeRobotDataset(a.repo_id, root=a.out)
assert len(ds) == want_frames and ds.num_episodes == want_eps
random.seed(0)
for i in random.sample(range(len(ds)), min(20, len(ds))):
    s = ds[i]
    for k in [k for k in s if k.startswith("observation.images")]:
        assert tuple(s[k].shape) == (3, *a.image_hw) and 0.02 < float(s[k].mean()) < 0.98, (i, k, tuple(s[k].shape))
size = sum(f.stat().st_size for f in Path(a.out).rglob("*") if f.is_file()) / 1e9
print(f"OK: {want_eps} episodes, {want_frames} frames, {size:.1f} GB -> {a.out}", flush=True)
