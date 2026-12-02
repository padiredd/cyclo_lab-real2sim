"""The OFP training config: the diffusion-policy recipe's dataset / augmentation / schedule settings
(dp-toythrow-visual-2k.json) with the policy replaced by OFP (real2sim/infra/lerobot_policy_ofp) and the paper's batch
64; the optimizer comes from the OFP policy preset (AdamW 1e-4, betas 0.95/0.999, wd 1e-6, cosine, 500 warm-up).
    python3 real2sim/tasks/toy_throw/train/make_ofp_config.py [--steps 100000 --batch 64 --run ofp-toythrow-visual-2k]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="real2sim/tasks/toy_throw/train/dp-toythrow-visual-2k.json")
ap.add_argument("--run", default="ofp-toythrow-visual-2k")
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = json.loads(Path(a.base).read_text())
cfg["policy"] = {"type": "ofp", "device": "cuda", "push_to_hub": False, "use_amp": False,
                 "n_obs_steps": 1, "horizon": 64, "n_action_steps": 32, "drop_n_last_frames": 7,
                 "rho_steps": a.steps}
cfg.pop("optimizer", None)
cfg.pop("scheduler", None)
cfg["use_policy_training_preset"] = True
cfg["batch_size"], cfg["steps"] = a.batch, a.steps
cfg["output_dir"], cfg["job_name"] = f"checkpoints_train/{a.run}", a.run.replace("-", "_")
out = Path(a.out or f"real2sim/tasks/toy_throw/train/{a.run}.json")
out.write_text(json.dumps(cfg, indent=2))
print(f"{out}: OFP, dataset {cfg['dataset']['root']}, steps {a.steps}, batch {a.batch}, "
      f"aug {cfg['dataset'].get('image_transforms', {}).get('enable')}, output {cfg['output_dir']}")
