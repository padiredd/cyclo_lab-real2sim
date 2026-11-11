# cap: code-as-policy demo collection for the block pick

The fixed `GraspPlanner` phase machine is replaced by a **program**, `play_once(api, rng)`, written against a small skill
API. The IK (`ArmIK`), scene, DR, recorder, LeRobot export and the success check are the ones in `real2sim/`.
Design and the research behind it: `reports/code_as_policy_research/PLAN.md`.

```
real2sim/common/cap/
  skills.py        the API one program drives for one env: perception (env frame), grasp_pose() (GraspPlanner's
                   geometry), motion skills as generators returning {success, status, ...}, is_grasped()
  program.py       load a program: AST checks (no imports / dunders / exec), restricted globals, PARAMS bands drawn per env
  scheduler.py     one program generator per env, one state snapshot per tick, one batched IK solve; tags -> `phase`
  noise.py         executed-only perturbations: TagNoise (joint pushes in reach/lift), InducedMiss (first close executed 3 cm too high)
real2sim/tasks/block_pick/
  collect_cap.py   collect.py with the scheduler in place of the planner; same flags + --program --noise_scale --p_miss
  programs/        block_pick_v0.py (straight port), block_pick_retry.py (regrasp on miss), block_pick_v1_nocomp.py
real2sim/tests/test_cap_skills.py   CPU tests: quaternions, grasp geometry, program checks, the programs on a fake world
```

## Writing a program

```python
PREGRASP = 0.08                                    # UPPERCASE constants = the nominal values
PARAMS = {"PREGRASP": {"dist": "uniform", "lo": 0.05, "hi": 0.11}}   # bands the scheduler draws per env (env 0 nominal)

def play_once(api, rng):
    g = api.grasp_pose(api.cube(), tilt_deg=0, azimuth_deg=rng.uniform(-20, 20), pregrasp_dist=PREGRASP)
    r = yield from api.move_to(g.pregrasp, dur_s=1.2, tag="reach")      # every skill returns {success, status, ...}
    yield from api.move_to(g.grasp, dur_s=0.8, tag="approach")
    c = yield from api.close_gripper(pause_s=0.2)                         # OK | GRASP_NOT_ESTABLISHED
    yield from api.move_by(dz=0.10, dur_s=1.0, tag="lift")
    return {"success": api.is_grasped(), "status": "OK"}
```

Rules: act only through `api`; re-read `api.cube()` after a skill (it moves when touched); only `rng` for randomness;
`math`/`np` available, no imports. The success check (`lift >= 0.05 m and held`) runs in `collect_cap.py`, not in the
program; the program's own result is recorded as `program_result` in meta.json. Tags become the recorded `phase`
(index into `TAGS`, listed in index.json).

## Running

```bash
# from the repo root (host or container), GPU 5
real2sim/run.sh --gpu 5 real2sim/tasks/block_pick/collect_cap.py --name cap_v0_test --program real2sim/tasks/block_pick/programs/block_pick_v0.py \
    --episodes 100 --num_envs 16 --keep_failed --robot sg2 --cad_gripper \
    --wrist_calib real2sim/assets/real_gripper/wrist_calib --table_in 29.25 --board --dr2 \
    --area 0.275 0.50 -0.08 0.64 --reach_profile=-45:0.425,-35:0.45,-25:0.48,-15:0.49 --seed 10001
# recovery data: pushes in reach/lift + 30 % induced misses, with the retry program
... --program real2sim/tasks/block_pick/programs/block_pick_retry.py --noise_scale 1.0 --p_miss 0.3
```

`--parity_rng` makes a cap run place the blocks exactly as `collect.py` does for the same seed and flags (it burns the
random numbers `GraspPlanner.plan()` would draw), so episodes can be compared pairwise.

## Change log
- 2026-11-01: M0+M1 code: skills, program loader, scheduler, noise/induced miss, two programs, collector, tests. No runs yet.
- 2026-11-02: smoke run `cap_smoke_v0` (block_pick_v0, 16 envs, region10k flags, seed 10001, GPU 5): 16/16 ok in 202 s,
  env 0 (nominal params) = 153 ticks like the planner's nominal demo; preview analysis/videos/cap_smoke_v0.mp4.
- 2026-11-02: parity vs `collect.py` (`planner_smoke_v0`, same seed/flags, `--parity_rng`): 16/16 placements identical,
  16/16 both ok, mean TCP path distance 22 mm (different per-env draws of via/pregrasp/lift/rate). cap/compare_parity.py.
- 2026-11-02: `cap_smoke_retry` (retry program, --noise_scale 1 --p_miss 0.5): pushes fine (max 2.1 deg, 1-3 bumps, all
  recovered) but the miss offset during `approach` only made the approach end NOT_CONVERGED 3 cm high, then the arm sank
  onto the block while closing -> no miss. Moved the offset to the first `close` (noise.py); rerun below.
- 2026-11-02: `cap_smoke_retry3` (miss during first close, max_ticks 450, regrasp moves 1.2 s): 15/16 ok; 8 induced misses,
  7 recovered on the 2nd attempt (episodes 240-331 ticks), 1 missed twice (ep05, GRASP_NOT_ESTABLISHED). Pushes 1-3 per episode.
- 2026-11-02: `cap_retry_100` (retry program, --noise_scale 1 --p_miss 0.3, region10k flags, seed 10002, GPU 5, 25 min):
  107/112 ok (95.5 %), 100 ok + 5 failed saved (1.1 GB); 34 induced misses, 29 recovered (all 5 failures are misses whose
  regrasp also failed, kept flagged); 29 successes contain a full miss-retreat-regrasp segment; mean length 208 ticks
  (128-341) vs ~165 for the planner; 2.5 pushes per episode. By cube x: 0.27-0.35 56/58, 0.35-0.42 33/36, 0.42-0.50 11/11.
- 2026-11-02 07:45 UTC: `cap1k` = 10 parts x 100 episodes (`run_parts.sh`, queue data_local/sim_demos/cap1k_queue.txt),
  region10k recipe (seeds 20001-20010, table dz cycling), block_pick_retry + noise 1.0 + p_miss 0.3; 10 concurrent workers:
  4 on GPU 0, 4 on GPU 1, 2 on GPU 3 (user asked for 0/1/3). Also `cap_retry_1k_p1`/`_p2` (500 each, dz 0, seeds
  20001/20002) on GPUs 4/5 started 07:40 UTC.
- 2026-11-02 09:20 UTC: two-arm support for the cup-basket handover: `CapScheduler(arms={"l": ik, "r": ik}, obj=, tray=, grip_close=)`
  (single-arm callers pass `{"l": ik}` and index `targets()[side]`), `BiAPI` (`api.l`, `api.r`, `api.cup()`, `api.tray()`,
  `api.both(gen_l, gen_r)`), cup skills `pinch_rim_pose` / `side_grasp_pose` / `place_pose`, `pose_from_axes`. CPU tests unchanged.
- 2026-11-02 08:46 UTC: `cap1k` DONE: 1000 ok / 58 failed (94.5 %), 296 induced misses, 235 recoveries among the successes, mean 197
  ticks (127-368); parts data_local/sim_demos/cap1k_p001..p010 (failures kept, flagged); LeRobot parts in
  data_local/lerobot/cap1k_parts, merged set data_local/lerobot/pick-cube-cap1k-retry-dr2-3cam DONE 09:15 UTC (1000 episodes, 196,577 frames, 0.8 GB, not on HF). ~60 min wall on 3 GPUs.
