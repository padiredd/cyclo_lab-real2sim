# Toy throw, varied: panda anywhere on the left, basket anywhere on the right, right arm parked, visual DR

Goal (user, 2026-11-20): collect sim demos of the SG2 left arm picking the IKEA panda from anywhere on the left side
of the table and throwing it underhand into a basket whose position varies, with the right arm moved out of the way.
Collected with the visual domain randomization (textures, lights, backdrop, small camera / colour jitter).

Starting point: the underhand throw `under_E1c` (HF `padiredd/toy_throw_underhand_panda_timing5`). On the real robot
all 5 gripper timings (-67 .. +200 ms after top speed) landed the panda in the basket at (0.62, -0.20).

## Plan

1. **Right arm parked** (`park_right_search.py`). The right arm sits out of the whole throwing space for the whole
   episode. Candidates A `side_low`, B `raised`, C `out` (see the change log); the user picked A-style but close to the table: `side_near` (folded beside the robot at the table's near-right edge,
   gripper about (0.10, -0.43, 0.90)), which clears the column above every basket position and the head camera's
   view of it. Replays start at home and move the right arm there first (`--park_move`, <= 0.5 rad/s).
2. **Basket region and swings.** `throw_opt.py` with the right arm at the parked pose (its points for the arm-gap and
   toy-clearance rules), the arm-gap rule as an absolute >= 33 cm (the home-pose gap the user accepted) instead of
   "relative to the start pose", and a faster swing (>= 1.6 m/s; plan E1b showed it is feasible). One plan per point
   of a basket grid (first try x 0.50-0.75, y -0.15 .. -0.50). Each plan is checked in Isaac (panda and block, gripper
   timings -1 .. +2 ticks, "delay" arm model, which predicted the real result best) and kept if it lands >= 80 %.
3. **Per-episode sampling.** Panda: uniform in the left arm's pick region on the left half, facing the robot +-30 deg
   (head grasp from above, unchanged). Basket: one of the kept grid plans, jittered +-2 cm. The pick and the slow carry
   to the plan's wind-up pose vary; the swing is the validated plan.
4. **Visual DR** (the block-pick `--dr` randomizers) in collect_throw.py, recording head + both wrist cameras.
5. **Preview** (48 episodes, video) for the user, then the full run, success filter (in the basket, safe), LeRobot
   conversion, Hugging Face upload.
6. **Real check** before the full run (user: "give me 5 replays for this, then we go on to the data collection"):
   `toy_throw_varied_replay5`, 5 setups (panda / basket positions), one planned swing each, `make_varied_replay_upload.py`.

Basket region (user: "randomized in between the table"): centre x 0.45-0.76 (the far side stays off the board at
0.92), y -0.45 .. +0.05. Panda: the measured left-arm pick region (memory left-arm-pick-region), left half.

## Change log

- 2026-11-20 Plan written. `park_right_search.py`: random search over 120k / 400k right-arm poses with the rules above.
  Wide search: all best poses hold the arm straight out sideways (gripper at y -0.93). Compact search (no point further
  right than 0.65 m): folded-down (`side_low`, move 1.24 rad) and raised (`raised`, move 1.25 rad). The three are in
  `collect_throw.py` RIGHT_PARK; `--right_park NAME...` starts every episode with the right arm there,
  `--park_preview` renders them.
- 2026-11-20 User: "go with A and do not move it very away from the table ... just enough so that the basket can be
  randomized in between the table. The swing will depend on the location of the basket." Search mode PARK_MODE=near
  (box = basket footprints + 10 cm, PARK_TOP: how high above the table it is kept clear; no camera-ray blocking of the
  basket region, vectorised + 32 processes). TOP 0.5 m: the cheapest pose just lifts the arm over the baskets (0.27 rad)
  -- rejected (over the flight). TOP 1.0 m: `side_near` [-1.385, -1.112, 2.714, -1.317, -2.513, 1.073, 0.263], move 0.70
  rad, width 0.54 m, path >= 10 cm above the table. Rendered next to A (park_preview2): not in the head camera's view.
- throw_opt.py `--right_park Q7`: the right arm's points for the arm-gap and toy-clearance rules come from the parked
  pose; the gap limit stays the home pose's (min(start gap, home gap) - 1 cm). throw_safety.py Margins.arms_cap and
  collect_throw.py HOME_GAP 0.331: the gate's "never closer than at the start" uses at most the home gap.
- collect_throw.py: RIGHT_PARK["side_near"], `--park_move` / `--park_speed`, episode metadata gains object, basket_xy,
  in_basket, right_park(_q), park_move (exported into episode_info.json).
- Replay set: 5 setups, plans varied_V0..V4 (data_local/logs/throw_varied5.sh): panda (0.40,0.48) -> basket (0.62,-0.20)
  with min speed 1.6 (user: a bit more speed), (0.32,0.30) -> (0.50,-0.40), (0.46,0.30) -> (0.72,-0.40),
  (0.30,0.56) -> (0.70,0.00), (0.44,0.40) -> (0.52,-0.05) (min 1.45; distance sets the speed).
- Optimizer results (right arm parked): (0.62,-0.20) feasible at min 1.6 m/s (release 1.60-1.68 m/s vs E1c 1.45-1.54);
  (0.70,0.00) and (0.52,-0.05) feasible (steeper lobs, 55-63 deg); (0.50,-0.40) and (0.72,-0.40) INFEASIBLE (target
  violated by all 32 starts) -> moved to y -0.30 (V1b, V2b: 23/32 feasible). Reachable basket region ~ y >= -0.30.
- Sim, delay model, 8 runs per setup (gripper -1..+2 ticks): V0 8/8, V1b 7/8, V2b 7/8, V3 7/8, V4 5/8 (3 grasp drops of
  the rigid sim panda at (0.44,0.40); the contact while missing spiked the j1 torque estimate to 76 %, gate flagged).
- V1b's chosen start had joint 3 at 0.05 rad from its limit (the optimizer's floor). Replaced by start 21 of the same
  run (`--from_all ... --seed 21` -> varied_V1c): joint margin 0.65 rad, torque 44 %, 1.62-1.70 m/s; sim 8/8 in.
  Lesson for the grid: pick starts with joint margin >= 0.2 rad, not only the best objective.
- Park move vs the basket (`park_path_basket_check.py`): at home the right gripper hangs over baskets near (0.55,-0.25)
  (TCP 20.6 cm above the table); the straight move to side_near passes only 3.6 cm above the rim of a basket at
  (0.52,-0.30) (2.3 cm worst over the region). Via pose [-1.886, -0.905, 2.571, -1.497, -2.104, 1.163, 0.082] (lift and
  pull back first): >= 12.3 cm above the rim over the whole region, >= 13 cm from table / torso / head. collect_throw.py
  RIGHT_PARK_VIA; `--park_move` goes home -> via -> park. All 5 setups re-recorded (data_local/sim_demos/toy_throw_via_V*).
- Basket grid for the collection (`plan_grid.py`, CPU, 4 x 12 workers): x 0.50-0.74 x y -0.30..+0.02, 8 cm, each from
  the nearest solved plan.
- 2026-11-20 UPLOADED PUBLIC padiredd/toy_throw_varied_replay5 (`make_varied_replay_upload.py`): folders = V0
  (0.40,0.48)->(0.62,-0.20), V1c (0.32,0.30)->(0.52,-0.30), V2b (0.46,0.30)->(0.72,-0.30), V3 (0.30,0.56)->(0.70,0.00),
  V4 (0.38,0.40)->(0.52,-0.05) (panda moved in from (0.44,0.40): there the rigid sim panda's grasp failed 4/4 after the
  via change, 3/8 before), gripper at top speed, park move via the lift pose, sim all in the basket. Card: start at home,
  return home through the lift pose, peak 3.64 rad/s, torque <= 64 %, joints >= 0.33 rad. Page v17.
- collect_throw.py `--collect` (+ `--grid`, `--batches`, `--toy_area`, `--toy_shoulder_max` 0.45, `--basket_gap`,
  `--basket_jitter` 0.03, `--min_joint_margin` 0.20, `--collect_open`): per env a grid swing (stacked per-env 15 Hz
  commands, PLAN_CMDS), its basket jittered, a panda spot in the reliable pick area, everything recorded with metadata
  (plan, basket, panda, dr_info, success = safe and in the basket). Test (8 envs, 3 grid plans): 7/8.
- `--dr_visual` = the cup ablation's visual-only DR (backdrop, table textures, DR2 room lights, spot lights aimed over
  x 0.25-0.80, y -0.45..0.65). With the real look on, the table textures never show (the look hides the env table and
  draws its own top bound to the nominal material) and the look's room covers most backdrops -> default now: look off,
  real head lens kept (`--dr_keep_look` keeps it). Preview with the look off: textures, backdrops and spots vary clearly,
  7/8 in the basket.
- `grid_reselect.py`: grid plans at the 0.05 rad joint floor are replaced by their best start with >= 0.20 rad (2 of the
  first 5 needed it). Then a 48-episode DR preview (data_local/sim_demos/toy_throw_collect_preview48).
- 2026-11-21 Grid: 20 of 20 feasible. grid_reselect swapped 4 plans at the joint floor (b_0.50_-0.30, b_0.58_-0.06,
  b_0.66_+0.02, b_0.66_-0.22 -> 0.36-0.77 rad). 48-episode visual-DR preview (seed 7, 3 x 16, 17 of 20 plans used):
  46/48 in the basket and safe; peak torque <= 64 %, joints >= 0.21 rad, commands <= 3.64 rad/s, arms >= 33.1 cm.
  Failures: ep 25 = grasp failure (panda knocked over at (0.33, 0.27); the gate's "toy 2.3 cm above the table while
  held" is the fallen panda, no robot risk); ep 38 = 19 cm long (plan b_0.66_+0.02). Landing bias: the panda crosses
  the rim plane +3.6 cm (x, long) and -4.0 cm (y, right) from the basket centre on average (sd 3.8 / 3.1 incl. the
  +-3 cm jitter), larger for baskets further right. Videos: reports/videos/toy_throw_collect_preview48_*.mp4.
- `--grid_check` (+ `--check_opens`): every grid plan, basket exactly at its target, no recording; writes
  <out_dir>/grid_check.json. Run: 240 throws (20 plans x opens -1/0/+1 x 4), seed 11 -> grid_check/.
- Grid check (240 throws, seed 11, landing = where the panda comes down to its resting height + 1 cm): open -1 66/80
  (mean +3.6 long, +1.3 left, sd 4.4/6.5, ~20 cm-left outliers), open 0 75/80 (+3.2, -4.5, sd 3.8/2.8), open +1 67/80
  (+1.2, -3.4, sd 5.7/5.4). Keep the gripper at top speed. NOTE: Flight.cross is at resting height + 1 cm, not the
  rim; pandas propped against a wall never get that low (22 of the in-basket throws, mostly the right row), so the
  first numbers understate the bias. Added Flight.rim (the flying panda down through the rim plane), meta toy_rim_xy.
- Rim check (160 throws, open 0, 8 per plan, seed 12, grid_check_rim/): 141/160 in + safe; 14 pick slips (rigid panda
  slips out of the head grasp on the lift; 12 % for y 0.26-0.34 vs 4 % further left; sim only, the real plush squashes),
  5 flight misses 18-23 cm long or right; 141/146 released throws in. Mean rim crossing +4.1 cm long, -4.2 cm right
  (sd 4.6/3.5). Linear fit (grid_check_report.py --fit_json): dx = -2.7 + 9.1 x - 8.5 y cm, dy = -0.8 - 2.8 x + 11.2 y cm.
- Re-aim (data_local/logs/replan_aim.sh): plan_grid.py --aim_json grid_check_rim/aim_fit.json --out_name grid_aim
  --init_grid grid (each swing aims at basket - fitted offset; the plan keeps 'basket'; collect_throw.py uses
  plan['basket'] for the basket), grid_reselect.py --grid grid_aim, then the same 160-throw check -> grid_check_aim/.
- 2026-11-21 ~09:58 UTC FULL RUN started (user: "start data collection for visual domain randomization for 2k demos on
  all the GPUs that are not being used by anyone"): data_local/logs/collect_dr2k.sh GPU on GPUs 0, 1 (A40, free) and 4
  (ours; a small job of another user shares it). GPU 5 left out (the user reserved it for someone else), 2/3 = others.
  Grid = the checked `grid/` (not the re-aimed one, still planning). Chunks of 96 episodes (6 x 16), seed 20000 + 100 GPU
  + chunk, -> data_local/sim_demos/toy_throw_dr2k/g<GPU>_c<NN>/; each GPU stops at the next chunk start once the set has
  >= 2000 successes (overshoot <= 3 chunks). Progress: data_local/logs/collect_dr2k.log. First batches 12/15/15 of 16,
  345 s per batch; all 4 camera videos have one frame per state. Expected ~5 h. replan_aim.sh wrapper stopped (its
  final check would race the collection on GPU 4); plan_grid --out_name grid_aim keeps planning, reselect + check later.
- 2026-11-21 15:40 UTC COLLECTION DONE: 25 chunks x 96 = 2,400 episodes, 2,113 successful (88 %): 149 pick slips (rigid
  panda out of the head grasp on the lift), 138 safe misses, 0 other unsafe. Kept episodes: joints >= 0.207 rad, commands
  <= 3.64 rad/s, arms >= 33.1 cm, torque < 70 %; every grid basket 87-137 successes; mean rim offset (+4.4 long, -3.7
  right) cm, as the grid check. 56 GB raw.
- convert_dr2k.py: chunks in collection order (chunk, GPU), staging links + index.json for to_lerobot.py (3 cameras
  240x240), cut at exactly 2,000 -> data_local/lerobot/toy-throw-visual-2k-3cam; data_local/logs/upload_dr2k.sh uploads
  it as padiredd/Toy_throw_visual_2k + the raw as padiredd/Toy_throw_visual_2k_raw (public, verified), local copies kept.
- 2026-11-21 20:44 UTC ON HUGGING FACE (public, verified): padiredd/Toy_throw_visual_2k (2,000 episodes, 661,218 frames,
  4.4 GB, 3 cameras 240x240; local copy data_local/lerobot/toy-throw-visual-2k-3cam kept) and padiredd/Toy_throw_visual_2k_raw
  (14,400 files, 59.8 GB, failures included; local raw kept). Both in the 2026-11-21 collection. No DP trained yet.
