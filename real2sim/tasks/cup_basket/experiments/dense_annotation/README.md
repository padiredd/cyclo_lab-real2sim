# Dense annotation of cup-to-basket demos (trial, 2026-11-16)

Question (user, 2026-11-16): can densely annotated data be generated with code as policy, for the cup-on-basket task,
including the way the cup is grasped (pinch at the front, back, left or right of the rim)?

Answer: yes. Every label comes from the program and the simulator; no vision model is used.

## How it works

```
labelled program ──> collector --dense ──> annotate.py ──> overlay_video.py   (check by eye)
(v6 + api.step)      (step text and            (segments, events,     └─> to_lerobot_dense.py (LeRobot language columns)
                      camera poses per frame)   grasp, boxes, Q&A)
```

1. **The program says what it is doing.** `cup_handover_v6_dense.py` is `programs/cup_handover_v6.py` with an
   `api.step("...")` line before each group of skill calls (16 steps). The motions are the same line for line.
2. **The collector records the text on every frame.** `collect_cup_basket.py --dense` adds to `obs.npz` the active step
   (`subtask`, an index into `meta.json` `subtask_vocab`) and the pose of the three cameras, and each camera's
   intrinsics to `meta.json`. Without `--dense` the collector is unchanged.
3. **`annotate.py` computes the rest** from the recorded poses and gripper commands (numpy only).
4. **`overlay_video.py`** draws the labels on the three camera views. This is the check that text and boxes line up.
5. **`to_lerobot_dense.py`** converts to a LeRobot dataset and fills the fork's `language_persistent` /
   `language_events` columns through the fork's own validator and writer.

## What each episode gets

| Layer | Example | Computed from |
|---|---|---|
| Step text per frame | "pinch the front of the cup's rim with the left hand" | the program (`api.step`) |
| Events | left starts closing, cup leaves table, right closed, left released, cup on basket, right released, cup dropped | gripper commands, finger joints, cup pose |
| Who holds the cup, per frame | on the table / left hand / both hands / right hand / on the basket / dropped | the events + hand-to-cup distance |
| Grasp, left and right | pinch on the wall, from above, front of the rim (166 deg), pad tips 1.0 cm below the rim | hand and cup poses at the frame the grasp starts carrying the cup |
| Motion phrase per arm, per frame | "move down and left, turn the hand" | hand motion over the next 0.5 s (1.5 cm / 8 deg thresholds) |
| Image labels, 3 cameras | cup box, basket box, both hands' pad points; future hand path in the head view | object and camera poses, pinhole projection |
| Question-answer pairs | "Which side of the cup's rim is the left hand pinching?" -> front | templates filled from the state, one every 2 s |
| Outcome | success / GRASP_LOST / HANDOVER_FAILED / NOT_ON_TRAY, where the cup ended, slide before lift, tilt | collector status + cup pose |
| Progress | 0 to 1 per frame | frame / program length |

Sides are in the robot's frame: **front** = the rim side nearest the robot, **back** = the far side, **left / right** =
the robot's left / right. The side in the text follows the **measured** side; the program's intended side is kept too.

Files per episode: `dense.json` (everything readable), `dense_frames.npz` (per-frame arrays). Per set: `dense_index.json`.

## Commands (repo root)

```bash
D=real2sim/tasks/cup_basket/experiments/dense_annotation
# 1 collect (the usual v6 flags + the labelled program + --dense)
real2sim/run.sh --gpu 4 real2sim/tasks/cup_basket/collect_cup_basket.py --name dense_try1 --episodes 8 --num_envs 8 --max_batches 1 \
    --keep_failed --max_ticks 900 --min_arm_clearance 0.02 --grip_exec_l 1.4 --grip_rec_r 0.70 --real_setup --seed 1 \
    --dense --program $D/cup_handover_v6_dense.py
#   pinch side drawn per episode (env 0 of a batch keeps the front pinch):
#     --params '{"PINCH_SIDE_DEG": {"dist": "choice", "options": [180, 0, 90, 270]}}'     # front, back, left, right
# 2 annotate, 3 review video (inside the container)
docker exec cyclo_lab bash -lc "cd /workspace/cyclo_lab && /isaac-sim/python.sh $D/annotate.py --src data_local/sim_demos/dense_try1"
docker exec cyclo_lab bash -lc "cd /workspace/cyclo_lab && /isaac-sim/python.sh $D/overlay_video.py --src data_local/sim_demos/dense_try1 --episodes 0 --out data_local/dense_annotation/dense_try1"
# 4 LeRobot dataset with language columns (LeRobot environment)
/mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $D/to_lerobot_dense.py --src data_local/sim_demos/dense_try1 --out data_local/lerobot/pick-cup-basket-dense-try1
```

## Results

**Trial 1, front pinch (v6's own), `dense_try1`, seed 1, 8 episodes:** 5 OK, 1 GRASP_LOST, 1 HANDOVER_FAILED, 1 NOT_ON_TRAY.
Each successful episode: 16 step segments, about 180 language rows (4 task rephrasings, 1 plan, 16 steps, ~110 motion
phrases, 15 question-answer pairs, 29 hand paths). Failed episodes keep their labels up to the failure, with the frame
the cup was dropped. LeRobot conversion of the 5 successes (`data_local/lerobot/pick-cup-basket-dense-try1`, 2,195
frames): the fork's validator reports `checked=5 errors=0 warnings=0`; rows read back from the parquet.

**Trial 2, pinch side drawn per episode, `dense_sides1`, seed 2, 24 envs (23 saved; one cup tipped before frame 0):**

| Intended side | Episodes | Measured side = intended | Cup placed on the basket | Collector OK | Failures |
|---|---|---|---|---|---|
| front (180 deg) | 8 | 8 | 6 | 6 | 1 GRASP_LOST, 1 NOT_ON_TRAY |
| back (0 deg) | 5 | 4 | 3 | 3 | 1 GRASP_LOST, 1 CUP_TIPPED |
| left (90 deg) | 6 | 6 | 4 | 4 | 2 GRASP_LOST |
| right (270 deg) | 4 | 4 | 4 | 0 | 4 ARMS_TOO_CLOSE |

- All four sides can be pinched, handed over and placed with the same program; only the pinch pose changes.
- The measured side matched the intended side in 22 of 23 episodes. The exception is the back-pinch episode where the cup
  tipped over (measured on a cup lying at 58 deg; its label is not meaningful).
- **Right pinch:** the cup was placed in 4 of 4, but in all 4 the left gripper passed 1.1 to 1.4 cm from the right arm's
  last link while the left hand retreated after the handover. The collector's rule is 2 cm (`--min_arm_clearance`), so
  it counts them as failures. The left retreat would need a different direction for this side; not tuned here.
- Small numbers: 4 to 8 episodes per side. This shows the sides are possible, not their success rates.

Review videos: `data_local/dense_annotation/dense_try1/` and `dense_sides1/`; page https://claude.ai/artifact/9Qcj5XxZpmRHSbo1ePoVqw.
One label bug found and fixed while reviewing: "cup on basket" first fired when the cup dipped past the basket's height
during the carry; it is now the start of the cup's final stay at the basket top before the right hand opens.

## Limits

- **Boxes ignore occlusion.** A box says where the object is in the image even when an arm is in front of it. Visibility
  needs segmentation cameras (about 12 envs per GPU instead of 24 to 32).
- **Events are not contact events.** They come from gripper commands, finger joints and the cup's motion, not from
  contact forces. "left starts closing" is a command time; the cup first moves about 0.7 s later.
- **Step text marks when a step is commanded**, so it leads the visible effect by a few frames.
- **The text is one fixed wording per step.** The task has four rephrasings; the steps have none yet.
- **Planner runs (`--planner`) have no step text**: only CaP programs call `api.step`.

## Files

| File | What |
|---|---|
| `cup_handover_v6_dense.py` | v6 + `api.step` labels + any of the four rim sides via `PINCH_SIDE_DEG` |
| `annotate.py` | raw episode -> `dense.json`, `dense_frames.npz`, set `dense_index.json` |
| `overlay_video.py` | review video and stills with the labels drawn on the camera views |
| `to_lerobot_dense.py` | LeRobot dataset with `language_persistent` / `language_events` filled |

Shared code touched (all opt-in, defaults unchanged):
`common/cap/skills.py` (`CapAPI.step`, `BiAPI.step`), `common/cap/scheduler.py` (`subtasks()`),
`common/camera_poses.py` (new), `tasks/cup_basket/collect_cup_basket.py` (`--dense`, `--params`).

## Change log

- 2026-11-16 first version. Found on the way: Isaac Lab's camera sensors report the pose they had at start-up (wrist
  camera poses were frozen), so `common/camera_poses.py` rebuilds each camera's pose from its robot link's physics
  pose and the mount read from the USD stage. Checked on the overlay stills: boxes sit on the cup and the basket in the
  head view and in both wrist views.
