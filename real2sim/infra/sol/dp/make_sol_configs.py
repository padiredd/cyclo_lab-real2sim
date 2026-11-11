"""Write the train configs for the Sol diffusion-policy runs (2026-10-31) from the top-down heavy-aug base config.
Runs (all 100k steps, batch 8, ckpt every 20k, 3 cams 240x240, pyav decoding on Sol):
  dr_hvy_sn1   DR set (timing + visual randomization) + heavy image aug + 1 deg joint-state noise
  dr_noaug_sn1 DR set, no image aug (the recipe that gave 41/41) + 1 deg joint-state noise
  rt_hvy_sn1   randomized-timing clean-visual set (the fix set) + heavy aug + 1 deg state noise
  rt_noaug     fix set, no image aug (does heavy aug matter once the timing is fixed?)
  reg_hvy      region10k full set (11,710 eps, whole left-arm region, dr2) + heavy image aug          (2026-11-01)
  reg_hvy_sn1  region10k full set + heavy image aug + 1 deg joint-state noise                        (2026-11-01)
  reg runs: batch 32, 100k steps (3.2M samples = 1.6 epochs of 1.98M frames), 16 workers, full A100 (train_dp_a100.sbatch)
    python3 real2sim/infra/sol/dp/make_sol_configs.py [dr|rt|all]
"""
import copy, json, math, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
BASE = json.loads((REPO / "real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_topdown_500_3cam_heavyaug.json").read_text())
OUT = REPO / "real2sim/infra/sol/dp/configs"; OUT.mkdir(exist_ok=True)
SETS = {"dr": "pick-cube-topdown-25cm-dr-500-3cam", "rt": "pick-cube-topdown-20x25-rt-500-3cam",
        "reg": "pick-cube-topdown-region10k-full-dr2-3cam"}
SET_OVERRIDES = {"reg": {"batch_size": 32, "steps": 100000, "save_freq": 10000, "num_workers": 16}}
RUNS = {"dr_hvy_sn1": ("dr", True, 1.0), "dr_noaug_sn1": ("dr", False, 1.0), "rt_hvy_sn1": ("rt", True, 1.0), "rt_noaug": ("rt", False, 0.0),
        "reg_hvy": ("reg", True, 0.0), "reg_hvy_sn1": ("reg", True, 1.0)}

def noise_std(dataset, deg):
    st = json.loads((REPO / "data_local/lerobot" / dataset / "meta/stats.json").read_text())["observation.state"]
    return [2.0 * math.radians(deg) / (st["max"][i] - st["min"][i]) if i < 7 else 0.0 for i in range(len(st["min"]))]

which = sys.argv[1] if len(sys.argv) > 1 else "all"
for name, (s, aug, deg) in RUNS.items():
    if which != "all" and s != which: continue
    ds = SETS[s]; c = copy.deepcopy(BASE)
    c["dataset"]["repo_id"] = f"local/{ds}"; c["dataset"]["root"] = f"data_local/lerobot/{ds}"
    c["dataset"]["image_transforms"]["enable"] = aug
    c["dataset"]["video_backend"] = "pyav"
    c.update(SET_OVERRIDES.get(s, {}))
    c["output_dir"] = f"checkpoints_train/sol-{name}-dp"; c["job_name"] = f"sol_{name}_dp"
    c["policy"]["state_noise_std"] = noise_std(ds, deg) if deg > 0 else [0.0] * len(noise_std(ds, 1.0))
    c["policy"]["state_dropout_prob"] = 0.0; c["policy"]["state_dropout_dims"] = []
    (OUT / f"{name}.json").write_text(json.dumps(c, indent=4) + "\n")
    print(f"{name}: set {ds}, image aug {aug}, state noise {deg} deg, batch {c['batch_size']}, steps {c['steps']} -> {c['output_dir']}")
