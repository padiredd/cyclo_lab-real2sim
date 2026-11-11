"""Make a LeRobot training config from a base recipe: swap in the dataset and run name, optionally set the co-training
split, override any field. Replaces the per-experiment make_configs.py scripts (they all did exactly this).

    python3 real2sim/tools/make_train_config.py --base <recipe.json> --dataset data_local/lerobot/<name> --run <run name> \
        [--cotrain_real data_local/<real LeRobot set>] [--set steps=60000 --set dataset.image_transforms.enable=false] \
        [--out <dir>]

Writes <out>/<run>.json (default out = the base recipe's folder) with dataset.repo_id = local/<name>,
dataset.root = the dataset dir, output_dir = checkpoints_train/<run>, job_name = <run> with underscores.
--cotrain_real: the dataset is sim episodes followed by the real ones (merged that way); sets
dataset.cotrain_split_episode = total episodes - real episodes (the base recipe must have dataset.cotrain_alpha, a field
of our lerobot-cyclo patch, infra/lerobot-cyclo-fork.patch). --set values are parsed as JSON when possible.
Recipes: the configs kept in tasks/<task>/experiments/<run>/ (e.g. block_pick/experiments/yaw45_dp/dp-blockpick-yaw45-2k.json).
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--base", required=True, help="recipe config to start from")
ap.add_argument("--dataset", required=True, help="LeRobot dataset dir (repo-relative), e.g. data_local/lerobot/my-set")
ap.add_argument("--run", required=True, help="run name: output dir, job name and config file name")
ap.add_argument("--cotrain_real", default=None, help="real LeRobot dataset merged after the sim episodes")
ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, dotted key (repeatable)")
ap.add_argument("--out", default=None, help="output folder (default: the base recipe's folder)")
a = ap.parse_args()

cfg = json.loads(Path(a.base).read_text())
data = a.dataset.rstrip("/")
cfg["dataset"]["repo_id"], cfg["dataset"]["root"] = f"local/{Path(data).name}", data
cfg["output_dir"], cfg["job_name"] = f"checkpoints_train/{a.run}", a.run.replace("-", "_")
if a.cotrain_real:
    assert cfg["dataset"].get("cotrain_alpha"), "the base recipe has no dataset.cotrain_alpha (not a co-training recipe)"
    n_all = json.loads((Path(data) / "meta/info.json").read_text())["total_episodes"]
    n_real = json.loads((Path(a.cotrain_real) / "meta/info.json").read_text())["total_episodes"]
    cfg["dataset"]["cotrain_split_episode"] = n_all - n_real
for kv in a.set:
    key, _, val = kv.partition("=")
    try:
        val = json.loads(val)
    except json.JSONDecodeError:
        pass
    node, *path = key.split(".")
    tgt = cfg
    for k in [node, *path][:-1]:
        tgt = tgt[k]
    tgt[[node, *path][-1]] = val

out = Path(a.out or Path(a.base).parent) / f"{a.run}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cfg, indent=4) + "\n")
d = cfg["dataset"]
print(f"{out}: data {d['root']}, steps {cfg.get('steps')}, batch {cfg.get('batch_size')}, "
      f"aug {d.get('image_transforms', {}).get('enable')}, cotrain alpha {d.get('cotrain_alpha')} split {d.get('cotrain_split_episode')}")
print(f"train: WANDB_MODE=disabled HF_HUB_OFFLINE=1 nohup $LEROBOT_ENV/bin/lerobot-train --config_path={out} "
      f"> checkpoints_train/{a.run}.log 2>&1 &")
