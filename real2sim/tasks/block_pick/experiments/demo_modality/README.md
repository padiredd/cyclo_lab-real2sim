# Demo-modality CaP experiment (block pick)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/demo_modality/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/demo_modality/`).

Question: when an Opus agent writes a code-as-policy block-pick program **without seeing our CaP code**, which kind of
demonstration gives the best data?

| condition | what the agent gets (only difference between the three) |
|---|---|
| A human video | frames sampled from one video of a person picking the block (user records it) |
| B language | one very specific written instruction (user writes it) |
| C teleop demo | one real teleop episode: joint + gripper trace per frame and sampled camera frames |

Everything else is identical: the same skill API, the same robot/scene fact sheet, the same prompt template, the same
model (Opus), the same trial budget, the same time limit, and the same final evaluation seeds.

STATUS 2026-11-09: **plan only, no code yet.** Waiting for the user to review sections 2, 3 and 6.

---

## 1. Isolation: the agents cannot see the existing CaP

Asking an agent not to look is not enough, so the isolation is enforced. Each agent runs as a headless `claude -p --model opus`
session inside its own small container (no Isaac, no GPU) that mounts only:

| mount | contents | access |
|---|---|---|
| `/kit` | the neutral API doc + fact sheet + a CPU syntax/AST checker + `submit_trial` | read-only |
| `/demo` | that condition's demonstration (A, B or C) | read-only |
| `/work` | the agent's program + notes | read-write |

What this leaves out:
- **The repo**: no `real2sim/`, `cap/`, planner, READMEs or datasets in the container.
- **My memory**: a fresh `HOME`, so there are no Claude memory files or project settings (these contain the grasp recipe).
- **The internet**: allowed tools are only Read/Write/Edit/Glob/Grep plus Bash limited to `/kit/*` commands. No WebFetch,
  no WebSearch, no curl, so no Hugging Face (our CaP datasets are there).
- **Each other**: three separate containers, so no agent sees another agent's demo or work.

Sim trials: `submit_trial` drops the program into a queue directory. A runner on the host (my code, which the agents never
see) runs it in Isaac on the trial seeds and writes back the same feedback for every condition: per-episode
success/status/frames/cube lift, motion errors, and one head-camera contact sheet of one episode.

## 2. Neutral skill API (for the user to check: this is where my bias could leak)

A wrapper around `cap/skills.py::CapAPI` that exposes only generic robot functions. Nothing task-tuned.

Kept:
- **Perception**: `cube()` (true pose, as in our CaP), `tcp()`, `table_top()`, `finger_q()`, `held()`, `t()`.
- **Motion**: `move_to(pose, dur_s)`, `move_by(dx, dy, dz, dur_s)`, `hold(s)`, `open_gripper()`, `close_gripper()`.
  The close and open values come from the robot defaults; the hand does not compensate while closing.
- **Pose helpers**: `pose`, `rotate`, `compose`, `inverse`, `slerp`, `rotation_between`, `pose_from_axes`, `axes`.
- **Randomness**: `rng` (uniform/choice/normal) for the agent to use if it wants.

Removed (these are our recipe):
- `grasp_pose` (approach axis, closing-axis choice, pad height, table clearance) and the cup grasp helpers;
- `PARAMS` bands, `via` defaults, phase durations, `pad_advance` / compensation, `is_grasped`'s follow heuristic.

**Speed cap (needed so "fewest frames" doesn't just reward the fastest arm):** `move_to` stretches `dur_s` up to a minimum
set by a fixed TCP speed limit and rotation limit. The existing IK joint cap stays at 0.05 rad/tick (0.75 rad/s). The
gripper close/open time is fixed by the hardware. Proposed limits: **0.25 m/s peak TCP speed, 90 deg/s** (to be confirmed).

## 3. Fact sheet (identical for A, B, C)

Robot and scene facts, not recipe:
- **Rates**: 15 Hz control and recording; episode cap 300 ticks.
- **Frames**: env frame axes (+x forward, +y robot's left, +z up), metres, wxyz quaternions.
- **TCP**: the fingertip midpoint. Approach axis = TCP z column, closing axis = x column. Finger pads extend 4 cm past the
  TCP along the approach axis.
- **Block and table**: block 5 x 5 x 4 cm, yaw 0-45 deg; table-top height; block placement region; left arm only, start
  pose fixed.
- **Success** (the same check the collector uses): the program returned, the block was lifted at least the threshold, and
  the fingers are stopped by the block.

Not stated (this is what each demonstration has to convey): top-down approach, grasp height, pre-grasp distance, lift
height, phase timing.

## 4. Agent prompt (one template, `{DEMO}` is the only slot)

"Write `play_once(api, rng)` for the left arm to pick up the block and lift it, for generating training demonstrations.
Here is the API, the fact sheet, and {DEMO}. You may run up to K sim trials. Finish with `/work/program.py`."

The agents are **not told the comparison metric**. If they knew it was frame count, they would optimise for it, which is
exactly the skew to avoid.

## 5. Evaluation (run by me after all agents finish, the same for all)

- Each final program runs on **100 fixed seeds** (separate from the trial seeds), on the clean ablation-`none` scene (no
  visual/physical DR, no pushes, no induced misses).
- **Reported for each condition:**
  - **success rate**;
  - **frames per *successful* episode**: median, IQR, mean;
  - path length and idle ticks, which show where the frames go.
- **Ranking:** a condition below the success threshold is reported but not ranked on frames. Among the rest, fewer frames
  is better. A program that fails half the time cannot win on short episodes.
- **Optional (later):** train a DP on each set and test it in sim and on the robot. Earlier results showed that sim scores
  and frame counts can mis-rank data on the real robot.

## 6. Decisions still open (user)

1. **Sim trial budget per agent:** proposed K = 5 submissions x 8 seeds (or 0 = write blind).
2. **Runs per condition:** 1 (n = 1, so LLM variance can decide the result) or 3 (9 sessions, recommended).
3. **Teleop demo:** one episode from HF `omkarpatil/pick-lime-block` (real robot) or a new recording. The human video is
   recorded by the user.
4. **Speed cap values** in section 2, and whether to state the 4 cm pad reach in the fact sheet (it is robot geometry, but
   it makes the grasp height easy to compute).
5. **Success threshold** for ranking on frames (proposed 80 %).

## Change log
- 2026-11-09: plan written (no code). True block pose confirmed by the user, as in the original CaP.
