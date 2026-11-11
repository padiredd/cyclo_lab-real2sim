# v4_1000: open-bottle v4 collection, 1000 successes, visual randomization (2026-11-08)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/bottle_cap/experiments/v4_1000/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/bottle_cap/experiments/v4_1000/`).

`launch.sh` starts single-env `collect_open_v4.py` workers on GPUs 4/5 (parts `openbottle_v4_pNNN`, logs in
`data_local/sim_demos/logs/`), `convert.sh` converts parts to LeRobot as they finish, `status.sh` / `watch.sh` monitor,
`pause.sh` stops the workers, `relaunch*.sh` restarted them after stops. `snap200.py` + `train200.sh` + `pipeline200.sh`
train a DP on the first 200 (`../../train/dp-openbottle-v4-visual-dr-200.json`); `upload_*.{sh,py}` push to HF.
The collection was paused (see the task README change log for where it stopped).
