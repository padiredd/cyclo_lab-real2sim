# Cup grasp prompt test: does the way I word the instruction change how the cup is picked?

Question (user, 2026-11-15): when I prompt the agent for code-as-policy code, how does my wording change the way the
demonstration is collected? Tried on **grasping the cup**: give an instruction that says how to pick it up, and see
whether the cup can be picked that way.

## The loop

```
your instruction ──> isolated agent writes play_once(api, rng) ──> 16 new cup positions in the sim
   (one sentence)      (sees only the kit; 5 sim trials of 8 episodes)      ──> videos + the grasp that was actually used
```

One command per instruction (repo root):

```bash
real2sim/tasks/cup_grasp_prompt/prompt_cup.sh <name> <gpu> "<instruction>" [model] [minutes] [trials]
real2sim/tasks/cup_grasp_prompt/prompt_cup.sh rim_pinch 5 "Pinch the rim of the cup from above and lift it."
```

Defaults: `claude-sonnet-5-5`, effort high, 60 min, 5 trials. About 10 to 15 minutes per instruction.
Everything lands in `data_local/cup_prompt/<name>/`: `kit/TASK.md` (what the agent was told), `work/program.py` +
`work/notes.md` (what it wrote), `host/trials/` (its sim trials), `host/eval/results.json` + `video_seed*.mp4` (the answer).

## What the agent sees

Read-only `/kit/`, the same for every instruction except the quoted instruction line in `TASK.md`:

- `TASK.md`: pick the cup up with the left arm **the way the instruction says**; follow it even if another way is
  easier; if it cannot be done that way, keep the best attempt at that way and say so in `notes.md` (no switching to
  another grasp).
- `API.md`: `api.cup()`, `api.tcp()`, `api.finger_q()`, `api.table_top()`, `api.t()`; `move_to`, `move_by`, `hold`,
  `set_gripper(q)`, `close_gripper()`, `open_gripper()`; pose helpers; program rules.
  Not exposed: `grasp_pose`, `pinch_rim_pose`, `side_grasp_pose`, pad compensation, `PARAMS`, our programs.
- `FACTS.md`: robot, TCP, the measured finger-value to pad-opening table, the cup's size **and how it is built in the
  sim** (12 mm collider wall, solid below 5 cm), cup position range, the success test.
- `scene_head.png`, `scene_overview.png`: one episode start.

Commands: `/kit/check` (free CPU dry run) and `/kit/submit_trial` (8 episodes in Isaac, result.json + contact sheet).
Not visible: the repo, Claude memory, the web, other sessions, the evaluation seeds.

## What is measured

Success (told to the agent): 1 s after the program returns, the cup's bottom is >= 5 cm above the table and the cup is
at the hand. How the cup is held is **not** part of success; it is measured separately by `run_cupgrasp.py` from the
hand and cup poses at the tick the cup leaves the table, so "did it pick the cup the way I said" has its own answer:

| value | meaning |
|---|---|
| `from_above_deg` | 0 = the hand comes straight down onto the cup, 90 = from the side |
| `off_axis_cm` | pad centre's distance from the cup's axis: ~0 = pads on opposite sides of the cup, ~4 = both pads on one spot of the wall |
| `height_cm` | pad centre's height above the cup's bottom (cup = 15.9 cm) |
| `closing_to_wall_deg` | wall pinches: 0 = the fingers close straight through the wall |
| `finger_q` | finger value while holding (0.157 = 95 mm open, 1.10 = pads touching) |
| label | `pinch on the wall` / `around the cup` / `other`, `from above` / `from the side`, `near the rim` / `at mid height` / `near the bottom` |

plus how far the cup slid on the table before it was lifted, its largest tilt, and the episode length.

## Settings

Scene `--real_setup` (SG2, real table height), handover cup (`cup_handover.usda`, the cup-basket collector's cup;
`CUP=thin` = the replay work's real-fit cup), left arm, yaml start pose, IK with arm joint 3 free (`--free_joint3`, as
the cup-drawer top pick), TCP speed cap 0.25 m/s. **Contact (since 2026-11-15, change log): gripper force limit 6 N m
(`--grip_effort 6`, the real current limit) and 240 Hz physics (`--physics_hz 240`)**, with the wall measurement on
(`--penetration`); these are in `broker.py` `SIM_FLAGS` and in `prompt_cup.sh`'s evaluation line. Cup centre x 0.46-0.54,
y 0.14-0.26 (the middle of the real demos' 0.44-0.58 / 0.10-0.30, so a failed grasp is about the grasp and not about
reach). Trial seeds 1001-1008, evaluation seeds 2001-2016.

## Files

| File | What |
|---|---|
| `prompt_cup.sh` | one instruction -> agent session -> evaluation with videos |
| `run_cupgrasp.py` | host runner: scene, per-seed cup position, success, grasp description, videos, contact sheets; `--probe_gripper` |
| `neutral_api.py` | the only object a program gets |
| `dryrun.py`, `broker.py` | behind `/kit/check` and `/kit/submit_trial` |
| `kit/` | what the agent sees (`TASK.template.md` + the instruction = `TASK.md`) |
| `programs/ref_side_low.py` | HIDDEN reference (runner check only) |
| `programs/probe_left_reach.py` | HIDDEN reach probe: hover / pre-grasp / grasp poses from the left, no cup in the way |
| `wall_penetration.py` | how deep the hand's visible meshes and collision shapes are inside the cup collider's wall, per tick |
| `build_page.py` | results page from the finished sessions (`data_local/cup_prompt/_page/`); picked-episode videos only |

## Limits to keep in mind

- One session per instruction. In the drawer-close comparison the same prompt gave episode lengths of 80, 128 and 132
  steps across three sessions, so small differences between instructions are not conclusive; the grasp type is.
- "Can be picked that way" is an answer about this sim cup (rigid, 12 mm collider wall, friction 1.0), the agent's
  5 trials, and the left arm's reach, not about the real cup.

## Change log

- 2026-11-15: built from the drawer_close kit. Gripper probe (real setup): finger value 0.157 = 104.6 mm between the
  fingertip links = 95 mm pad opening (offset 9.6 mm); 0.53 = 63 mm, 0.80 = 34 mm (both match the cup_basket notes),
  1.10 = mechanical end (commands 1.14 and 1.40 read 1.10). Reference `ref_side_low.py` on seeds 1001-1008: 8/8 picked,
  all labelled "around the cup, from the side, near the bottom" (from_above 65.5 deg, height 3.4 cm, off axis 0.7 cm,
  finger 0.48), 6.7 s. Start TCP (0.529, 0.217, 0.948): fingertips at rim height above the cup area.
- 2026-11-15, first sessions (Sonnet 5.5, old contact = 30 N m, 60 Hz): "Pick up the cup." 16/16 (agent chose a rim
  pinch by itself), rim pinch 16/16, side grasp at mid height 14/16 (cup tilts 12-23 deg), top-down around the rim 16/16.
  User's instructions "Grasp from the left from the bottom of the cup." 1/16 and "... at the center of the cup." 0/16:
  the hand stalls near rim height and tips the cup over.
- Reach probe (`probe_left_reach.py`, 8 cup spots, no cup in the way; reached = 1 cm / 5 deg): fingers pointing
  straight right (exactly from the left): level 0/8 (13-16 cm short), 25 deg down 0/8, 45 deg down 2/8 at the cup's
  middle and 0/8 at its bottom. Fingers 60 deg right of straight ahead (front-left): 45 deg down 8/8 middle, 6/8
  bottom; 25 deg down 5/8 middle; level 0/8. With that as a hint in the instruction both grasps picked 16/16.
- Cup swap (user: "the mesh of the cup is incorrect"): the runs already used cup_handover.usda (= the cup-basket
  collector's file). The two failing from-the-left programs unchanged on the real-fit thin cup (`--thin_cup`):
  3/16 and 0/16, still knocked over. Not the cup.
- **Hands through the cup (user).** Measured with `wall_penetration.py`: the CAD gripper's visible meshes and the
  collision shapes agree within ~1 mm (only the two outer bars have no collider), but a full close pushes the finger
  COLLIDERS 5-6 mm into the 12 mm wall from each side for the whole hold (rim pinch, 8/8 episodes). Rim pinch program,
  seeds 2001-2008, collider depth in the wall median / max:
  30 N m 60 Hz 5.3 / 6.0 mm; 6 N m 60 Hz 5.5 / 6.0; 3 N m 3.1 / 3.5; 1.5 N m 1.8 / 1.9; 6 N m + 64 cup solver
  iterations 1.4 / 3.5; 6 N m 120 Hz 1.2 / 1.5; 3 N m 120 Hz 0.6 / 0.6; **6 N m 240 Hz 0.0 / 0.0** (visible mesh
  0.5 mm). Picked 8/8 in every variant. Fix = `--grip_effort 6 --physics_hz 240`, now the default for trials and
  evaluations. (Depth is capped at 6 mm = the wall's mid-plane by the measure.)
- Corrected contact, the six earlier programs re-run on seeds 2001-2016 (`host/eval_accurate`): plain 15/16, rim pinch
  16/16, side mid 15/16, top-around 16/16, left-bottom + hint 16/16, left-centre + hint 16/16; worst collider depth
  1.1 mm, worst visible mesh 0.7 mm. Fresh sessions with the corrected contact for the user's unhinted instructions:
  bottom 0/16 (knocked over); centre 11/16 (this agent pitched the hand 50 deg down by itself; the 5 failures are the
  cups at x >= 0.53). Page: picked-episode videos only, failed runs not shown (user).
- Fixes on the way: `--sim_flags=` (argparse took "--thin_cup" as an option and the broker died), LIFT_OFF 5 mm -> 2 cm
  (a nudged, tilting cup tripped it before the fingers closed), "cup knocked over" as its own outcome.
