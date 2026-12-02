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

### 2026-11-18: --deploy (the robot's exact loop) at the real rollout layouts
- `rollout_cup.py --deploy --real_sim`: the policy runs as the robot runs it (`common/policy/deploy_queue.py`, the same
  loop that made the block DR-ablation sim agree with the robot: r 0.999, MMRV 0.01): DDIM-10, async 32-step chunks
  spliced + blended at 0.6 s latency, 100 Hz interpolation, cv2.resize default interpolation, widened state dims (16 head,
  17, 19-21 odometry: training range < 1e-2) at the robot's HOME instead of the range midpoint, and the gripper commands
  sent as predicted (no left 1.14 -> 1.40 / right 0.70 -> 0.50 remap: that was the collector's execution, the robot sends
  the raw command). `--real_sim` = real head lens, real dynamics, thin cup, real look + measured table (the scene was
  already --real_setup). The old path (no --deploy) is unchanged.
- Layouts: the real rollouts' first frames (front phone videos, Dropbox Cup_Handover/, 25 per DR-ablation policy) ->
  `experiments/real_rollout_positions/locate_cups.py` -> `data_local/real_rollouts_dropbox/cup_positions/layouts_real_<policy>.json`.
  Real cup x 0.41-0.46, y 0.13-0.35; basket centre x 0.31-0.37, y -0.54..-0.26 (sim layouts100: cup x 0.46-0.54, basket
  x 0.40-0.48). The real basket's front edge is 0.33-0.35 m long (sim basket 0.280 m square): the sim basket is placed
  with its front face on the real one, centred on the real edge.
- Runs: `data_local/replay_test/policy_rank/run_cup_exact.sh` (13 envs, 900 ticks) -> policy_rank/cup_exact/cupexact_<policy>;
  500 / 8k visual DPs use the visual session's layouts (no real videos for them).
- RESULT 2026-11-18 ~09:35 UTC (placed /25, robot-exact loop, real layouts; real robot in brackets): none 0 (12),
  visual 9 (22), physical 0 (18), both 13 (13), wide-500 2 (16), 8k 1 (25). Sim vs real over the 6: r -0.13, MMRV 0.35,
  MAE 54 pp (old sim, 4 DR policies: r +0.05, MMRV 0.33). Failures are the HANDOVER: the cup falls between the hands in
  none 22, visual 12, physical 19, wide-500 21, 8k 23 of 25 episodes (both: 2). Traces: the left pinch sits on the sim
  joint stop (1.10; command 1.14, real limit 1.135) and slips, or the right hand closes to its 0.70 command on air (it
  stalls at 0.62-0.65 when it holds the cup). Same weakness as the cup replay test (real trajectories: 10-11/19 placed).
  The deploy loop alone does not fix cup; next = gripper physics (joint limit, BG2 slave gains 2.0/0.5 -> 0/0).
