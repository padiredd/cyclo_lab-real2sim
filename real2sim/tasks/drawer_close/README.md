# Drawer close: Opus vs Sonnet code-as-policy comparison

Question (user, 2026-11-11): when Claude Opus and Claude Sonnet each write a code-as-policy program for the same task,
**with the same inputs and the same evaluation**, how do the programs differ and which closes the drawer better?

Task: the left arm closes the **bottom drawer** of the mesh drawer unit (`real2sim/assets/drawer_unit/`), which stands on
the table at (0.80, 0) facing the robot (the preview sheet's placement, user 2026-11-11).

## Settings (user, 2026-11-11)

| | |
|---|---|
| Models | `claude-opus-5-5` vs `claude-sonnet-5-5`, both at effort **high** |
| Sessions | **3 per model** (6 total), each a fresh isolated container |
| Sim trials | **5 submissions x 8 seeds** per session (the same 8 trial seeds for everyone) |
| Final scoring | every final program on the same **100 held-out seeds**, by `run_drawer.py` |

## What an agent can see

Read-only `/kit/` (byte-identical for all 6 sessions):
- `TASK.md`: "Write `play_once(api, rng)` for the left arm that closes the bottom drawer of the drawer unit on the
  table, for generating training demonstrations. The other two drawers must stay closed. You may run up to 5 sim trials
  of 8 episodes each with `/kit/submit_trial`. Your final answer is `/work/program.py`." No metric is mentioned.
- `API.md`: perception `api.part("drawer_front")` (bottom drawer's front-strip outer-face centre; orientation = the unit
  frame, +x out of the drawer), `api.value("drawer_open")` (3 openings, m), `api.part("unit")`, `api.tcp()`,
  `api.finger_q()`, `api.table_top()`, `api.t()`; motion `move_to`, `move_by`, `hold`, `open_gripper`, `close_gripper`,
  `set_gripper`; pose helpers; program rules (no imports; `math`, `np`, `rng`; skills via `yield from`).
  Not exposed: `grasp_pose`, cup helpers, `PARAMS`, our phase timings.
- `FACTS.md`: 15 Hz, 300-tick episode cap, env frame axes, TCP = fingertip midpoint, pads 4 cm past the TCP, left arm
  only, fixed start pose, unit fixed to the table, drawer travel 0-22.9 cm, the success definition.
- `scene.png`: one head-camera image of an episode start.

Commands: `/kit/check program.py` (free CPU rule check + dry run on a fake world) and `/kit/submit_trial program.py`
(host runs it in Isaac on the 8 trial seeds and writes `/work/trials/N/result.json` + `contact_sheet.png`; a 6th
submission is refused). Final answer = `/work/program.py` when the session ends (frozen, sha recorded).

Not visible: the repo, Claude memory, the internet, other sessions, the reference programs in `programs/`, the eval
seeds, the comparison metric.

## Fairness

Identical: kit bytes, harness, tools, container, trial budget, trial seeds, runner, success check, eval seeds.
Not identical, so reported instead: per-session results (model variance), tokens/cost per session ("high" effort is
calibrated differently per model), run-to-run sim noise (reference run twice on the same seeds), n = 3 per model (only
large gaps are conclusive).

## Files

| File | What |
|---|---|
| `run_drawer.py` | host runner: scene (+ drawer unit), per-seed start opening U(0.05, 0.22) m, CaP scheduler with `drawer_front` / `drawer_open` / `unit` state, success check, `results.json`, head-camera contact sheets; `--const NAME=VALUE` overrides program constants |
| `programs/close_ref_*.py` | HIDDEN reference programs (solvability check only, never shown to agents) |

Run (repo root): `real2sim/run.sh --gpu 5 --name drawer_x real2sim/tasks/drawer_close/run_drawer.py --real_setup
--program <prog> --seeds 1-16 --num_envs 16 --out data_local/outputs/real2sim/tasks/drawer_close/<name> --sheet`

Success = program finished, bottom drawer <= 1 cm from shut, top and middle <= 5 mm.

## Change log

- 2026-11-11: plan (above); `run_drawer.py` + reference programs. Reach check, 16 seeds each, real setup (table 0.7429):

  | reference | unit x 0.80 | 0.75 | 0.70 |
  |---|---|---|---|
  | `close_ref_fwd` (fingertips pointing forward) | 11/16 (successes stop 5-9 mm short) | 7/16 | 5/16 |
  | `close_ref_down` (hand pointing down) | 0/16 | 0/16 | 0/16 |

  Moving the unit closer makes it WORSE: a forward-pointing hand needs its wrist ~15 cm behind the fingertips, which is
  inside the torso when the drawer is far out; pointing down never converges near the strip (10-20 cm errors). So the
  limit is the hand's tilt, not the distance. Next: `close_ref_tilt.py` pitch/yaw sweep at x 0.80.
- 2026-11-12 00:40 UTC: `close_ref_tilt.py` sweep at x 0.80, 16 seeds (one Isaac job per GPU: three per 24 GB GPU hang
  with "Buffer creation failed"):

  | pitch down \ yaw from the left | 0 deg | 25 deg |
  |---|---|---|
  | 20 deg | 12/16 (4 far-open seeds stop 2-3 cm short; middle drawer pulled 3 cm once) | **16/16, all within 0.6 mm of shut** |
  | 40 deg | 8/16 | 15/16 (one stops 11 mm short) |
  | 60 deg | 0/16 (all stop 2-5 cm short) | 0/16 |

  Reference = pitch 20, yaw 25 at x 0.80 (the user's placement stays). Next: the same reference twice on seeds 1-64
  (wider check + sim run-to-run noise), then the agent kit.
- 2026-11-12 00:50 UTC: winning reference (pitch 20, yaw 25) twice on seeds 1-64, 16 envs (32 envs = ~96 cameras hang the
  renderer: "Failed to allocate ParameterBlock"): **64/64 both runs**, worst end 0.6 mm from shut, other drawers never
  moved, 85-108 ticks (5.7-7.2 s). Run A vs B: identical per seed (0 outcome changes, 0.000 mm, 0 ticks): the sim is
  deterministic for a given seed and batch layout, so the agents' trial feedback is reproducible.
  `--video` added (head cam | side cam per seed): data_local/outputs/real2sim/tasks/drawer_close/video_p20_y25/.
  Next: the agent kit.
- 2026-11-12 01:00 UTC: **agent kit built and tested end to end (no Claude session run yet)**:
  - `kit/` = what the agent sees: TASK.md, API.md, FACTS.md, scene.png (head camera, seed 1001 start), `check`,
    `submit_trial` (thin bash clients: request -> `/work/.requests/<id>/`, wait for the broker's reply).
  - Hidden host side: `neutral_api.py` (the only object a program gets: drawer/hand perception, move_to/move_by/hold,
    open/close_gripper without pad compensation, pose helpers, `api.log`; TCP speed cap 0.25 m/s, 90 deg/s),
    `dryrun.py` (check: rules + fake world, tracebacks cut to the program's own frames), `broker.py` (check + trials,
    trial seeds 1001-1008, 5 trials, archives every program), `run_session.sh` (bare ubuntu:22.04 container, claude
    binary ro, /kit ro, /work rw, empty HOME, auth via CLAUDE_CODE_OAUTH_TOKEN / ANTHROPIC_API_KEY or
    ~/.config/drawer_agents/oauth_token; tools Read/Write/Edit/Glob/Grep + Bash(/kit/check|submit_trial) only, no web,
    no subagents, no MCP; --effort high; 90 min; stream-json transcript).
  - `run_drawer.py`: `--neutral` (NeutralAPI + reject `_` names), `--agent_result`, `--snapshot`; success is now judged
    at the tick the program returns (was: end of the batch).
  - Test: in the bare container, check rejected `api._c...` and passed the neutral reference; trial 8/8 closed in 70 s;
    container has no /mount, python, curl or wget. Eval seeds (planned): 2001-2100.
- 2026-11-12 01:35 UTC: **round 1** (opus_1 GPU 4, sonnet_1 GPU 5, started together 01:13 UTC): both used 4/5 trials
  (0, 0, 4, 8 of 8 for both), opus 579 s / $1.02 API-equiv / 19.2k output tokens, sonnet 507 s / $0.37 / 12.1k.
  Eval on seeds 2001-2100: **opus_1 100/100, median 104 steps (IQR 94-116); sonnet_1 100/100, median 128 (110-129)**;
  paired: opus shorter on 100/100 seeds (median 17 steps). User's ranking rule (2026-11-12): success first, then fewer
  steps per successful episode. Runner now also records ticks_to_shut (round-1 evals ran before that was added).
  Round 2 (opus_2 GPU 5, sonnet_2 GPU 4) queued to start when the eval finished.
- 2026-11-12 02:00 UTC: **round 2** (opus_2 GPU 5, sonnet_2 GPU 4): opus 3/5 trials (0, 5, 8 of 8), 495 s, $0.75;
  sonnet 5/5 trials (0, 0, 0, 0, 8 of 8; sign error on the shut direction in trials 1-3), 685 s, $0.43.
  Eval: **opus_2 100/100, median 150 steps (IQR 142-174), shut at 96; sonnet_2 100/100, median 132 (131-146), shut at
  92**; paired: sonnet shorter on 93/100. Pull-out check (16 eval seeds, new max_bottom_open_m): sonnet_1 drags the
  drawer further out in 10/16 (9 to the 22.9 cm stop, every start >= ~12 cm: straight-line approach through the
  drawer), opus_1 0/16. Comparison video seed 2079: video_compare/seed2079_opus_vs_sonnet.mp4.
- 2026-11-12 02:07 UTC: **round 3** (opus_3 GPU 4, sonnet_3 GPU 5, start 01:58): opus 1/5 trials (8 of 8 first try),
  158 s, $0.31; sonnet 4/5 trials (0, 0, 8, 8 of 8; trial 4 = confirmation of the same program), 523 s, $0.26.
  Final evaluation of all 6 programs (final_eval/, seeds 2001-2100, with ticks_to_shut + max_bottom_open_m) started.
- 2026-11-12 02:30 UTC: **FINAL evaluation** (all 6 programs, seeds 2001-2100, final_eval/):

  | session | success | steps median (IQR) | steps to shut | drawer pulled out | other drawers max | trials | session |
  |---|---|---|---|---|---|---|---|
  | opus_1 | 100 | 103.5 (94-116) | 62 | 0 | 0.7 mm | 4 | 9.6 min $1.02 |
  | opus_2 | 100 | 150.5 (142-174) | 96.5 | 0 | 0 | 3 | 8.2 min $0.75 |
  | opus_3 | **77** | 131 (126-163) | 82 | 53 | 55.6 mm | 1 | 2.6 min $0.31 |
  | sonnet_1 | 100 | 128 (110-129) | 86 | 58 | 0 | 4 | 8.4 min $0.37 |
  | sonnet_2 | 100 | 132.5 (131-146) | 92 | 0 | 0 | 5 | 11.4 min $0.43 |
  | sonnet_3 | 100 | **80 (79-81)** | 75 | 0 | 0 | 4 | 8.7 min $0.26 |

  User's rule (success, then steps): round 1 Opus, round 2 Sonnet, round 3 Sonnet. Totals: Opus 277/300, Sonnet
  300/300. opus_3 failures: closes then drags both drawers out on a horizontal retract at the reach limit, or its
  approach drags the drawer out and the pushes pass behind the strip; only for start 13-15 / 17-21 cm; it stopped after
  1 trial (8/8 on the trial seeds by luck).
