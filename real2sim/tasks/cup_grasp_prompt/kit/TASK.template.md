# Task

Write `play_once(api, rng)` for the robot's **left arm** that picks the cup up from the table, for generating training
demonstrations. Pick it up **the way this instruction says**:

> {{INSTRUCTION}}

The instruction decides how the cup is grasped and moved. Follow it even if another way would be easier or more
reliable; anything it leaves open is your choice. If your trials show that the cup cannot be picked the way the
instruction says, do **not** switch to a different kind of grasp: keep your best attempt at the instructed way as the
final program and say what went wrong in the notes.

Your final answer is two files. Whatever they contain when the session ends is what counts:

- `/work/program.py`: the program. It will be run on more episodes of the same kind as your trials.
- `/work/notes.md`: a few lines: how the program grasps the cup, whether that is what the instruction asked for, and
  anything in the instruction that could not be done as written.

## What you have

| Path | What |
|---|---|
| `/kit/TASK.md` | this file |
| `/kit/API.md` | the functions your program can call, and the program rules |
| `/kit/FACTS.md` | the robot, the gripper, the cup, the episode and the success definition |
| `/kit/scene_head.png`, `/kit/scene_overview.png` | the start of one episode: the robot's head camera, and an overview camera |
| `/work/` | your working folder (read and write) |

## Commands

- `/kit/check /work/program.py`: checks the program against the rules and runs it in a fake world (no physics, the
  hand reaches every commanded pose instantly, the cup never moves). It catches errors and typos. Free, unlimited.
- `/kit/submit_trial /work/program.py`: runs the program in the physics simulation on **8 episodes** and writes
  `/work/trials/<N>/result.json` (per episode: success, where the cup started and ended, its largest tilt, how far it
  slid on the table, your program's return value and log, every motion call's outcome) and
  `/work/trials/<N>/contact_sheet.png` (the overview camera every 0.67 s through one episode: the first failed one, or
  the last one if none failed). It takes about 1 to 2 minutes.
  **You have {{TRIALS}} trials.** The same 8 episodes are used for every trial.

You can only run these two commands. The session has a time limit of {{MINUTES}} minutes.
