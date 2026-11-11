# cup_basket/eval: closed-loop evals of the cup-to-basket handover DPs

User (2026-11-04 ~01:45 UTC): "can you evaluate the dp-cupbasket-cap1k". There was no closed-loop cup rollout, so this
folder adds one.

| file | what |
|---|---|
| make_layouts.py | 100 fixed cup + tray layouts (collector's `sample_layout`, CPU generator seed 2026) -> layouts100.json |
| layouts100.json | cup x 0.440-0.573, y 0.101-0.299; tray x 0.400-0.539, y -0.515..-0.362 (inside LayoutConfig) |
| rollout_cup.py | the eval (docstring = full protocol) |
| (launch) | `real2sim/run.sh --gpu <N> real2sim/tasks/cup_basket/eval/rollout_cup.py --name <name> --checkpoint <dir>`; log data_local/logs/<name>.log |

## Protocol
- Scene = the cup2k_v3 collection exactly (collect2k/run_parts.sh): SG2 + CAD gripper, wrist calib, table 29.25 in, board,
  yaml start, no DR, 6.25 in hollow cup, 3.25 in inverted basket.
- Policy: its own sampler (DDPM 100 by default), chunk of 64, 32 executed, 15 Hz, all 16 action dims (both arms + grippers).
  Head/odometry state dims (16, 17, 19, 20, 21) pinned to their training midpoint; dim 18 (lift) varies 1.5 cm in the data so it is not pinned.
- Left gripper: the collector recorded the close as 1.14 but executed 1.40 (`--grip_exec_l 1.4`). Here a left command >= 1.12
  is executed as 1.40 (training commands: open 0.157, pre-close ramp up to 1.10, close 1.14).
- 900 ticks per episode (collector max_ticks; demos 467-779, median 533), no early stop.
- **success** = the collector's SuccessConfig at the LAST tick: cup on the basket base, tilt < 15 deg, bottom at basket height
  +- 1.5 cm, both grippers < 0.30, speed < 2 cm/s. Also reported: milestones lifted / handed_over / placed (rule held 15 ticks) /
  tipped (> 45 deg), and a failure status = the furthest milestone reached.
- Output: rollouts/cup_basket/<name>/episode_XXX/{video.mp4 (head on top, left | right wrist below), trace.npz, meta.json}, summary.json.

## Results
Headline = **placed** (user 2026-11-04). 100 layouts (layouts100.json), 900 ticks, clean scene.

| run | checkpoint | sampler | **placed** | lifted | handed over | strict (tick 900) | failures | minutes |
|---|---|---|---|---|---|---|---|---|
| cap1k_100k_ddpm | dp-cupbasket-cap1k 100k | DDPM 100 | **33/100** | 74 | 59 | 8 | 26 never lifted, 26 dropped after handover, 15 lifted no handover (6 off the table) | 62 |

## Change log
- 2026-11-04 01:50 UTC: smoke test (2 envs, 70 ticks) ran end to end; the policy reaches the cup rim and pre-closes (0.82) by
  tick ~50. PhysX `setLimitParams` errors also appear in every collector log (not new). Full run cap1k_100k_ddpm launched on GPU 5
  (25 envs x 4 batches).
- 02:20 UTC, batch 1 (25 eps): strict 2/25, but 4 more were placed and are still upright on the basket at tick 900 with a
  gripper re-closed on air afterwards (left at 1.1 = empty close; demos end at ~533 ticks with both open, so the policy never
  saw post-task behaviour). The status label KNOCKED_OFF_AFTER_PLACE was wrong for these -> renamed PLACED_NOT_OK_AT_END (applies
  to runs started after this). The "tipped > 45 deg" milestone is not a failure sign: the training demos tilt the cup 50-75 deg
  in the rim pinch (cup2k_v3_p001, first > 45 deg at ticks 130-168). Added rescore.py: headline "task" = placed (rule held 15
  ticks) AND still upright on the basket at the end; also strict, fallen (on its side on the table), off_table. Run it with
  /isaac-sim/python.sh inside the container (run dirs are root-owned).
- 02:25 UTC: user: "only goal is it places on the basket or not" -> headline metric = **placed** (cup upright on the basket
  base, both grippers open, at rest, for 1 s at any point in the episode). Strict end-of-episode and "still there at the end"
  kept as secondary columns in rescore.py.
- 03:00 UTC: cap1k_100k_ddpm DONE (62 min): placed 33/100 (all 33 still on the basket at the end), strict 8/100 (25 placed
  then a gripper re-closed on air). Placed at tick 381-577 (median 452; demos 467-779). Placed by cup y: 8/29 (0.10-0.17),
  17/36 (0.17-0.23), 8/35 (0.23-0.30); lifts drop to 17/35 at large y. Batches 2-4 ran ~13 min vs 24 min for batch 1.
