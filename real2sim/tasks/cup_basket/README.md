# Cup to basket (bimanual hand-over)

The left hand pinches a blue cup by its rim, hands it to the right hand, and the right hand sets it on an upside-down
woven basket, as in the real demos (HF `omkarpatil/pick-cup-and-place-on-basket`, 19 episodes, FFW SG2).
Demos are made by a code-as-policy program (`programs/cup_handover_v6.py`) driving both arms through the shared CaP
skills (`real2sim/common/cap/`). Design notes and the full change log: [HISTORY.md](HISTORY.md).

## Commands (repo root; GPU 4 or 5)

```bash
# collect demos (one batch of 24 envs; ~20/24 succeed with v6)
real2sim/run.sh --gpu 4 real2sim/tasks/cup_basket/collect_cup_basket.py --name my_cups --episodes 24 --num_envs 24 \
    --keep_failed --max_ticks 900 --min_arm_clearance 0.02 --grip_exec_l 1.4 --grip_rec_r 0.70 --real_setup --seed 1
#   visual randomization as in the ablation / visual-10k sets: see experiments/ablation_vp and experiments/visual10k_wide
#   thousands of demos: real2sim/tools/collect_parts.sh (one worker per GPU)

# preview the layout sampling and cameras without recording
real2sim/run.sh --gpu 4 real2sim/tasks/cup_basket/preview_scene.py --name layout_check --real_setup

# evaluate a policy on the 100 fixed layouts (protocol: eval/README.md) -> rollouts/cup_basket/<name>/
real2sim/run.sh --gpu 5 real2sim/tasks/cup_basket/eval/rollout_cup.py --name my_eval \
    --checkpoint <pretrained_model dir> --layouts real2sim/tasks/cup_basket/eval/layouts100.json
```

Recording settings that matter for training (they are in every v6 dataset): the left full close is executed as 1.40 but
recorded as 1.14 (`--grip_exec_l 1.4`), the right close is executed at 0.50 and recorded as 0.70 (`--grip_rec_r 0.70`).

## Code

| file | role |
|---|---|
| `collect_cup_basket.py` | collector: batches of envs, runs the program per env, success rule, arm-clearance and penetration checks, `index.json` |
| `scene_cup_basket.py` | `CupBasketScene`: the shared object-and-tray scene (`real2sim/common/object_scene.py`) with the cup and the basket |
| `cup_basket_config.py` | layout ranges, grip values, success rule (from the real demos, `data/`) |
| `programs/cup_handover_v6.py` | the code-as-policy program (v6 = front-edge pinch; versions v0-v5 and v7-v9 are in the git history) |
| `cup_planner.py` | the same hand-over as a scripted planner (`--planner`), for comparison |
| `preview_scene.py`, `preview_scene_layout.py` | layout sampling preview (shared with the collector) |
| `eval/` | closed-loop evaluation: `rollout_cup.py`, the 100 fixed layouts, `rescore.py` |
| `data/` | measured from the real demos: key hand poses (`real_key_poses.json`, made by `real_key_poses.py`), cup and basket positions |

## Results

Real robot, 25 trials each (DPs trained on 2,000 sim demos per variant; experiments/ablation_vp, real2sim/experiments/ablation_eval):

| randomization | none | visual | physical | both |
|---|---|---|---|---|
| successes / 25 | 12 | 22 | 18 | 13 |

Visual randomization, data scaling on the real robot: 500 demos 16/25, 2k 22/25, 8k 25/25 (experiments/visual_wide_train).
Sim closed loop (eval/README.md): dp-cupbasket-cap1k placed the cup on 33/100 layouts.

## Experiments

| folder | what |
|---|---|
| `experiments/collect2k` | cup2k_v3: first 2,000-success CaP collection (2026-11-03) |
| `experiments/cup1k_dp`, `experiments/cup2k_dp` | DPs on the first 1,011 and on all 2,012 CaP demos |
| `experiments/collect2k_v6` | 2k demos with program v6 + DPs (incl. co-training with the real demos) |
| `experiments/ablation_vp` | visual vs physical randomization ablation (none / visual / physical / both, 2k each) |
| `experiments/physical_dz05` | physical randomization again with the table height narrowed from +-2 cm to +-0.5 cm (2k demos + DP, 2026-11-16) |
| `experiments/visual10k_wide`, `experiments/visual_wide_train` | visual DR with wider placement (~6.6k demos) and the 500 / 8k DPs |
| `experiments/front_view` | slide videos with an extra front camera |
| `real2sim/experiments/real_only_dp` | DP on the real demos only |
