# cap_vs_planner: why do CaP-trained block-pick DPs fail in sim? (2026-11-03 / 04)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/cap_vs_planner/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/cap_vs_planner/`).

Was the `replay_check/` folder of the `cap-replay-check` worktree (commits b60fb7f, 3ad70a3, 69f6fee on branch
`worktree-cap-replay-check`). Result: in sim the CaP 2k DP picked 6/100 vs the planner DP 62/100; the no-push CaP set
(`train_2k_withoutpush/`, program `programs/block_pick_v1_nocomp.py`) was still ~10 % in sim, but works on the real robot,
so the sim eval is not the gate for CaP data.

| file | what |
|---|---|
| `replay_check.py`, `run_all.sh` | open-loop replay of recorded demos (CaP vs planner) in sim |
| `offline_predict.py`, `run_offline.sh` | policy action chunks on demo frames, saved to `out/*.npz` |
| `trace_*.py`, `dump_*.py`, `check_close_still.py` | analysis of `--trace` / `DUMP_OBS` rollouts |
| `demo_dwell.py`, `demo_reach.py`, `demo_close_height.py` | paired demo statistics |
| `train_2k_withoutpush/`, `launch_2k_withoutpush.sh`, `eval_2k_withoutpush/` | the no-push 2k set: collection, training, eval queue |
