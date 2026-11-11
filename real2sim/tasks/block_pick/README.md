# Block pick (left arm)

The left arm picks up a lime 5 x 5 x 4 cm foam block with a through-hole from anywhere in its reachable table region.
Real counterpart: HF `omkarpatil/pick-lime-block` (15 episodes, FFW SG2). Two ways to make demos: a scripted motion
planner (`collect.py`, `real2sim/common/grasp_planner.py`) and code-as-policy programs (`collect_cap.py`, `programs/`).
Measurements behind the settings: [REAL_DATA_FINDINGS.md](REAL_DATA_FINDINGS.md); notes and change log up to
2026-10-31: [HISTORY.md](HISTORY.md); later work: `experiments/<run>/README.md`.

## Commands (repo root; GPU 4 or 5)

```bash
# planner demos in the current real-matched setup over the full left-arm region, with dr2 randomization
real2sim/run.sh --gpu 4 real2sim/tasks/block_pick/collect.py --name my_set --episodes 100 --num_envs 16 --keep_failed \
    --real_setup --dr2 --area 0.275 0.50 -0.08 0.64 --reach_profile=-45:0.425,-35:0.45,-25:0.48,-15:0.49 --seed 1
#   --dr adds visual randomization (backdrop, table look, lights, cameras, block colour); all flags: collect.py --help

# code-as-policy demos: same scene flags plus a program (pushes and misses come from --noise_scale / --p_miss)
real2sim/run.sh --gpu 4 real2sim/tasks/block_pick/collect_cap.py --name my_cap_set \
    --program real2sim/tasks/block_pick/programs/block_pick_v0.py --noise_scale 1.0 --p_miss 0.3 --episodes 100 \
    --num_envs 16 --keep_failed --real_setup --dr2 --area 0.275 0.50 -0.08 0.64 \
    --reach_profile=-45:0.425,-35:0.45,-25:0.48,-15:0.49 --seed 1

# thousands of demos: parts on several GPUs sharing one queue (real2sim/tools/collect_parts.sh --help)

# evaluate a policy in sim on the 100 fixed block positions -> rollouts/pick_cube/<name>/
real2sim/run.sh --gpu 5 real2sim/tasks/block_pick/eval/rollout_policy.py --name my_eval \
    --checkpoint checkpoints/<run>/pretrained_model --points real2sim/tasks/block_pick/eval/points_region100.json --real_setup
```

Convert, train and upload: see the pipeline in [real2sim/README.md](../../README.md).

## Code

| file | role |
|---|---|
| `collect.py` | planner collector: batches of envs, reach-checked block sampling, success rule (lifted and held), `index.json` |
| `collect_cap.py` | code-as-policy collector: runs a program per env through `real2sim/common/cap` (skills, scheduler, noise) |
| `programs/` | CaP programs: `block_pick_v0.py` (single attempt), `block_pick_retry.py` (regrasp after a miss), `block_pick_v1_nocomp.py` (no close compensation) |
| `eval/rollout_policy.py` | closed-loop diffusion-policy (or GR00T) rollouts in the same scene; `eval/points_*.json` = fixed block positions |
| `preview_dr.py` | static preview of the domain randomization (N envs, one image each) |
| `data/real_grasp_poses.txt` | per-episode grasp poses of the real demos (`tools/inspect_episodes.py` compares against it) |
| shared | `real2sim/common/` (scene, IK, planner, recorder, config, randomization), `real2sim/assets/` (backdrop, gripper, block) |

## Results

Real robot, 25 trials each, DPs trained on 2,000 sim CaP demos per variant (experiments/ablation_vp, real2sim/experiments/ablation_eval):

| randomization | none | visual | physical | both |
|---|---|---|---|---|
| successes / 25 | 1 | 25 | 2 | 21 |

Sim evaluation does not rank CaP data correctly: the CaP-trained DPs pick far less often than planner-trained ones in sim
(experiments/cap_vs_planner) but do well on the real robot.

## Experiments (date order)

| folder | what |
|---|---|
| `experiments/first_dps` | configs of the first DPs (100-500 demos, 1 or 3 cameras), 2026-10-27..30 |
| `experiments/dr_train` | 250 domain-randomized demos + 3-camera DP, evals |
| `experiments/state_noise` | joint-state noise / dropout DPs on the 250-demo set |
| `experiments/topdown_pipelines` | first top-down collection + training pipelines |
| `experiments/region10k`, `experiments/regiondr10k` | 10K planner demos over the full region (clean / with full DR), DPs, full-region evals |
| `experiments/cotrain_real` | sim + real co-training (real weight 0.75) |
| `experiments/cap1k_dp`, `experiments/cap2k_dp` | DPs on 1,000 / 2,000 CaP demos |
| `experiments/yaw45_dp` | DPs on 2,000 planner demos with block yaw +-45 deg |
| `experiments/evals_1103` | sim evals of the 2026-11-02 DPs |
| `experiments/cap_vs_planner` | why CaP DPs fail in sim: open-loop replay, offline prediction, traces; the no-push 2k set |
| `experiments/ablation_vp` | visual vs physical randomization ablation, 4 x 2,000 CaP demos + DPs |
| `experiments/demo_modality` | plan: human video vs language vs teleoperation as the demo source for CaP |
