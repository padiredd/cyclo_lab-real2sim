# Hand-over check: why the arm goes back mid-swing in the async loop

The yellow-block throw policy (dp-yellowthrow-5974, DDIM-10) lands 14/25 in sim with the synchronous loop and 5/25
with the robot's asynchronous loop (0.6 s latency). In the async runs the commanded swing sometimes goes back and
resumes; the user saw the same on the real robot. The literature search
(`reports/Async chunk handover reversal fixes.md`) found no paper that fixes this and ranked "separate the causes in
sim" first. This folder is that step.

## The question

A hand-over inside the swing can go wrong for three separate reasons. Each run below removes one of them.

| Suspect | What it is | Removed by |
|---|---|---|
| Nearest-pose search | The robot lines the new chunk up with the queue by searching ±5 indices for the pose nearest the last queued action (all dims, gripper included). A swing passes the same angle twice. | `time`, `time_noblend`, `seg` |
| Blend from a held anchor | The appended actions are blended over 0.2 s from the last queued action, which stands still while the chunk moves on: a stall, then a catch-up. | `noblend`, `time_noblend` |
| Stale observation | The chunk is planned from an observation 0.6 s + queue-left old. | `lat0` |
| Lagging state | The policy sees the measured joints, which trail the command in a fast move. | `statecmd` |

The fix candidate, `commit` (`--ho_commit`): no hand-over inside a fast move. If an arriving chunk has a fast run (an
arm joint above 1 rad/s) that its 32 kept steps would reach, the chunk is kept through that run plus 14 steps, and
the next request waits until the run has been executed plus 2 ticks. `commit2` adds `--ho_from_start`: a chunk whose
fast run has already begun by the splice index, while the queue has not run it, is taken from the run's start.

## Files

| File | What |
|---|---|
| `handover_queue.py` | `HandoverQueue`: the robot's queue (`common/policy/deploy_queue.py`, untouched) with each part switchable and every hand-over logged |
| `check_equivalence.py` | With its defaults `HandoverQueue` gives the same targets as `RobotChunkQueue`, tick for tick (CPU test, made-up policy) |
| `run_ablation.sh` | The 8 ablation runs, one at a time on GPU 4 |
| `run_sync_ref.sh`, `run_commit.sh`, `run_variants.sh` | The sync reference, the fix runs, and a generic launcher (`commit2`) |
| `analyse.py` | Swing class per episode (clean / stall / rewind), and per in-swing hand-over: search offset, chunk lag, gap |

Changes outside this folder (all off by default):
- `tasks/toy_throw/collect_throw_yb.py`: `--handover_log`, `--ho_match`, `--ho_window`, `--ho_no_blend`,
  `--ho_per_env`, `--ho_commit`, `--ho_from_start`, `--state_cmd`.
- `real2sim/tasks/toy_throw/sol62/eval_yb/policy_server.py`: `--full_horizon` (returns all 64 predicted steps).

## Time convention

Queue entry k is the target at the start of 15 Hz tick k. A chunk predicted from the observation of tick `t_obs` has
its index i at tick `t_obs + i`. The robot's `e = (t - t_obs) + remaining` is the chunk index one past the queue's last
entry, so the last queued action lines up with chunk index `e - 1`. The `time` variants take `j = e - 1`.

## Runs

Same protocol as `train/yellow_block_more/eval_5974_gpu4.sh`: 25 layouts (`points_yellow25.json`), real look, Isaac
Sim 5.1, 480 ticks, 13 envs. Outputs: `data_local/outputs/real2sim/tasks/toy_throw/handover_check/<variant>/`.

All variants except `base_shared` let each env request its own chunks (`--ho_per_env`), which is one robot's timing.
The earlier sim evals shared one request across the 13 envs, so a chunk could arrive with 2 to 7+ ticks of queue left.

    nohup real2sim/tasks/toy_throw/handover_check/run_ablation.sh > /dev/null 2>&1 &
    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/tasks/toy_throw/handover_check/analyse.py --episodes

## Results (2026-12-01, 25 throws per run)

| Run | In bowl | Safe | Jerky | Clean | Spike | Stall | Rewind | Throws with a hand-over in the swing |
|---|---|---|---|---|---|---|---|---|
| `base_env` (robot's hand-over) | 6 | 9 | 6 | 16 | 2 | 4 | 3 | 16 |
| `base_env_s1` (seed 1) | 7 | 9 | 11 | 12 | 2 | 5 | 6 | 17 |
| `base_shared` | 4 | 6 | 14 | 14 | 3 | 5 | 3 | 18 |
| `time_noblend` | 11 | 0 | 25 | 10 | 3 | 1 | 11 | 17 |
| `time` | 9 | 10 | 12 | 10 | 2 | 3 | 10 | 15 |
| `noblend` | 7 | 11 | 13 | 15 | 2 | 0 | 8 | 19 |
| `seg` | 8 | 12 | 7 | 17 | 2 | 3 | 3 | 14 |
| `statecmd` | 10 | 8 | 10 | 12 | 4 | 4 | 5 | 20 |
| `lat0` | 11 | 23 | 1 | 24 | 1 | 0 | 0 | 2 |
| `sync` (reference) | 11 | 21 | 0 | 22 | 0 | 3 | 0 | - |
| `commit` | 13 | 22 | 0 | 24 | 1 | 0 | 0 | 3 |
| `commit_s1` (seed 1) | 10 | 22 | 2 | 24 | 1 | 0 | 0 | 4 |
| `commit2` (commit + from_start) | 15 | 24 | 0 | 25 | 0 | 0 | 0 | 1 |
| `commit2_s1` (seed 1) | 14 | 22 | 0 | 25 | 0 | 0 | 0 | 3 |

Safe / jerky = the eval's safety gate (`summary.json`). Swing classes are defined in `analyse.py`.

What the runs say:

1. **A hand-over inside the swing is what breaks the throw.** In `base_env` + `base_env_s1`, the 33 throws with one:
   1 safe, 5 in the bowl. The 17 without one: 17 safe, 8 in the bowl.
2. **The new chunk plans the swing later than the chunk already running.** Of the 119 in-swing hand-overs in the
   seven robot-latency runs without the fix, 97 were planned from an observation before the swing; their swing is a
   median of 3 ticks behind the running plan and 55 % are 3 or more behind. The 22 planned from an observation
   early in the swing are 12 or more behind (the measure stops at 12). The arm is nearly still in the pause before the swing and the
   policy sees one observation, so the pause has no clock.
3. **The search, the blend and the state are not the cause.** Changing them (`time`, `noblend`, `seg`, `statecmd`)
   leaves 8 to 12 throws safe. Appending by time index without a blend (`time_noblend`) is the worst: the arm is
   sent back by a median of 0.87 rad and all 25 throws are flagged jerky.
4. **Without the stale observation the hand-over is harmless** (`lat0`: 23 safe, 24 clean swings).
5. **Not handing over in the swing fixes it at the robot's latency.** `commit` keeps an arriving chunk through its
   fast run (kept to step 35-56 of the 64; median 48) and sends no request until the run has been executed. Two
   seeds: 23/50 in the bowl and 44/50 safe, against 13/50 and 18/50 for the robot's hand-over. The queue never ran
   empty.
6. **`from_start` removes the last failure seen.** In `commit_s1` two throws failed because the new chunk's swing had
   already begun by the splice index while the queue was still in the pause (a forward jump of 0.6 and 1.2 rad).
   Taking such a chunk from the start of its swing: 50/50 clean swings, 29/50 in the bowl, 46/50 safe over two
   seeds. The rule fired once in 1,161 hand-overs, so the gain over `commit` is within run-to-run noise.
7. The throws still marked unsafe with the fix are clean swings over the torque threshold (70-79 %), as in `sync`.

Limits: sim only (Isaac Sim 5.1, latency fixed at 0.6 s), one policy, 25 layouts, two seeds for the key runs. The
fast-run threshold (1 rad/s) is hand-set from this task's speeds. The robot's chunk code is not changed.

## Change log

- 2026-12-01: folder created; queue, equivalence check (max difference 0), launcher, analysis; 8 runs started on GPU 4.
- 2026-12-01: `commit` option (tested offline with a made-up policy first), sync reference, second seeds.
- 2026-12-01: `from_start` rule after two `commit_s1` failures (replayed on the logs: changes those 2 of 1,151
  hand-overs); `commit2` runs. Results table filled in.
