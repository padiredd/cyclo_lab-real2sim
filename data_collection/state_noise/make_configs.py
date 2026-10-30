"""Write the train configs for the state-noise runs (A, B) from the lab225 3-cam heavy-aug config.

Everything is copied from the base config (the 250-board 3-cam heavy-aug run training on lab225); only the
paths, job name, and the proprioception-augmentation fields added by our fork patch change:
    policy.state_noise_std     per-dim std in normalised units = 2 * sigma_rad / (max - min) on NOISE_DIMS, 0 elsewhere
    policy.state_dropout_*     run B only
STATE uses MIN_MAX normalisation to [-1, 1], hence the 2 / range factor.

    python3 data_collection/state_noise/make_configs.py
"""
import copy
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = REPO / "data_collection/train_config_pick_cube_topdown_500_3cam_heavyaug.json"   # 2026-10-30: the 500-ep top-down set
DATASET = REPO / "data_local/lerobot/pick-cube-topdown-25cm-500-3cam"
OUT_ROOT = REPO / "checkpoints_train"

NOISE_DEG = 1.0
NOISE_DIMS = list(range(7))  # arm_l_joint1..7; gripper_l (7) and everything else untouched
DROPOUT_PROB = 0.1

RUNS = {
    "A": {"name": "pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-dp", "dropout": False},
    "B": {"name": "pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-drop10-dp", "dropout": True},
}


def noise_std(stats: dict) -> list[float]:
    lo, hi = stats["observation.state"]["min"], stats["observation.state"]["max"]
    std = [0.0] * len(lo)
    for i in NOISE_DIMS:
        std[i] = 2.0 * math.radians(NOISE_DEG) / (hi[i] - lo[i])
    return std


def main():
    base = json.loads(BASE.read_text())
    stats = json.loads((DATASET / "meta/stats.json").read_text())
    std = noise_std(stats)
    for tag, run in RUNS.items():
        cfg = copy.deepcopy(base)
        cfg["dataset"]["root"] = str(DATASET.relative_to(REPO))   # repo-relative: train from the repo root
        cfg["output_dir"] = str((OUT_ROOT / run["name"]).relative_to(REPO))
        cfg["job_name"] = run["name"].replace("-", "_")
        cfg["policy"]["state_noise_std"] = std
        cfg["policy"]["state_dropout_prob"] = DROPOUT_PROB if run["dropout"] else 0.0
        cfg["policy"]["state_dropout_dims"] = NOISE_DIMS if run["dropout"] else []
        path = HERE / f"train_config_{tag}.json"
        path.write_text(json.dumps(cfg, indent=4) + "\n")
        print(f"{tag}: {path.name} -> {cfg['output_dir']}")
    print("state_noise_std (normalised) on dims", NOISE_DIMS, [round(s, 4) for s in std[:8]])


if __name__ == "__main__":
    main()
