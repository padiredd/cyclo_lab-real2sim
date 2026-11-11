# collect2k_v6: 2k cup-to-basket demos with the v6 program + DPs (2026-11-04)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/collect2k_v6/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/collect2k_v6/`).

Collection with `programs/cup_handover_v6.py` (right gripper recorded close 0.70, exec 0.50), parts via `run_parts.sh`,
rolling LeRobot conversion (`convert_rolling.sh`), then `pipeline.sh`: merge, merge with the 19 real demos, configs
(`make_configs.py`), train on lab225 (`dp-cupbasket-v6-2k`, `dp-cupbasket-v6-2k-cotrain-real075`, `*-rstate070`
variants via `lab225_*.sh`, Sol via `sol/`), upload all checkpoints to HF, delete on lab225.
`pipeline_local.sh` / `pipeline_quick.sh` / `watch_*.sh` are the local-GPU and top-up variants used the same day.
