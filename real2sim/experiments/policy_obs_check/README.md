# Why the CaP-trained block-pick DPs fail in sim but work on the robot

Started 2026-11-18. The visual-DR block-pick DP (padiredd/dp-blockpick-cap2k-visual-dr) picks 25/25 on the real robot but
2-8 % in sim, also in its own training scene, run exactly as the robot runs it (rollout_policy.py --deploy) and from the
real rollouts' own block positions (experiments/real_rollout_positions). In sim its hand follows the block left/right
(correlation 0.99) but always reaches to x ~0.44 m (the real blocks were at 0.25-0.41 m); the planner-trained DP tracks
both directions.

## Ruled out
look / table / board, sampler (DDIM-10 vs DDPM), chunk scheduling, 100 Hz interpolation, gripper clamp, ignored state dims,
start pose (= the demos' first frame), video compression of the inputs (`compress_test.py`: 0.6 mrad change), head camera
pose (training and sim frames overlap), wrist stream order / orientation, block placement.

## Offline checks (`obs_swap.py`)
1. the policy on its training frames vs the demo's next actions;
2. sim frame vs training frame with the block at the same head-image pixel;
3. swaps of images / state / single cameras between the two.

## Change log
- 2026-11-18: compress_test.py (no effect); obs_swap.py written and run on the visual-DR DP.
- 2026-11-18: obs_swap.py (visual-DR DP, DDIM-10): on its own training frames the first chunk is ~96 mrad off the demo
  (t=0), 79 (t=32), 56 (t=64), 25 (t=96): the policy reaches roughly and converges late. Sim vs training first frame
  with the block at the same head pixel: same prediction (88 vs 78 mrad median vs the demo); image / state / per-camera
  swaps change little, the right wrist image changes nothing. Input pipeline is fine.
- Real rollout positions (experiments/real_rollout_positions/locate_blocks.py, front phone videos): 5x5 grid at
  x 0.26-0.41, y 0.0-0.6 m (robot-referenced fit; three calibrations agree). At those positions, aligned sim --deploy:
  all four DR-ablation DPs 0/25. Visual DP still closes at x ~0.42 (corr with block x 0.37); both-DR swings to y 0.82.
- Head cameras: the training data's sim camera (USD default mount) sees the table only from x ~0.325 m at the image
  bottom; the real ZED (fitted, and checked on the 15 real block demos: x 0.352 -> row 338/376) from ~0.29-0.30 m. In
  training, blocks nearer than ~0.33 m were invisible in the head view (51/450 first frames). The training scene also had
  the board at 1.245 m (real 0.92). New sim data should use --real_sim.
- Open: why the aligned sim (real camera, real look, robot settings) still fails where the robot succeeds. Next: record
  2-3 real rollouts with the robot's cameras + joints and compare the policy's predictions on real vs sim frames along
  the same arm path.
- 2026-11-18: arm servo profile test (common/delayed_action.py smooth_s, RealDynamics.arm_smooth_ms; rollout_policy.py
  --arm_smooth_ms 300 --arm_delay_ms 10, aligned sim --deploy, real positions): first 13 episodes 0 picked, close tick
  median 80, hand x 0.426 (sd 0.018), correlation with block x 0.00 / y 0.99 -> arm response speed is not the cause.
  Follow-up questions 1-12 for the robot system on padiredd/real-robot-inference-question (servo profile, command path,
  chunk splice code, _patch_dp2.py, image colour order / sync, camera settings, safety layers, gripper current, recording).
- 2026-11-18 robot reply (4 photos, Drive): chunk = first 32 of 64 steps, join in [e-5, e+5] clipped to [0, 31],
  kept = chunk[best+1:32] appended, last point not emitted, 0.2 s blend a=(i+1)/21; request when buffer <
  (0.2 + latency) s; latency 0.546 s engine (+decode); widened state dims (range < 1e-2) enter at the HOME value
  (initial_state.json); servo profile 500/250 ms time-based (default follower, also used for teleop). rollout_policy.py
  --deploy rewritten to this (ROBOT_HOME; --pin_value / --keep_mode ablations; old file in
  data_local/replay_test/policy_rank/rollout_policy_pre_robotexact.py).
  RESULT (real positions, aligned sim): visual-DR 22/25 (was 0/25; real 25/25), hand-block x error 1.1 cm, corr x 0.99.
  Old sim pinned the idle dims to the range MIDPOINT: head j1 0 vs home -0.83, head j2 0 vs 0.68, odometry 0 vs -1.
  Ablations queued: abl_pinmid (old pin), abl_keepafter (old chunk use) in policy_rank/exact_ablate.
  ALL FOUR (robot-exact --deploy, aligned sim, real positions; policy_rank/exact): no-DR 0/25 (real 1/25), visual 22/25
  (25/25), physical 0/20 (2/25), both 19/25 (21/25). Pearson r 0.999, MMRV 0.01 (was r +0.07 / MMRV 0.63 with the old
  loop, -0.57 / 0.87 with the original sim eval). Failing policies close in every episode but 10-14 cm off in y.
  ISOLATED (visual-DR, real positions, robot loop with one old setting back): idle dims at range MIDPOINT -> 0/25, hand
  x 0.424 (the old failure); old chunk use (32 actions after the join, from the 64-step prediction) -> 21/25. CAUSE = the
  state pin: the sim fed the idle state dims (right arm, head, odometry) at their range midpoint, the robot at home.
