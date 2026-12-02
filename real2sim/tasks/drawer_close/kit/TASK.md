# Task

Write `play_once(api, rng)` for the robot's **left arm** that **closes the bottom drawer** of the drawer unit on the
table, for generating training demonstrations. The other two drawers must stay closed.

Your final answer is the file `/work/program.py`. Whatever it contains when the session ends is what counts, and it
will be run on more episodes of the same kind as your trials.

## What you have

| Path | What |
|---|---|
| `/kit/TASK.md` | this file |
| `/kit/API.md` | the functions your program can call, and the program rules |
| `/kit/FACTS.md` | the robot, the scene, the episode and the success definition |
| `/kit/scene.png` | the robot's head camera at the start of one episode |
| `/work/` | your working folder (read and write) |

## Commands

- `/kit/check /work/program.py`: checks the program against the rules and runs it in a fake world (no physics, the
  hand reaches every commanded pose instantly, the drawers never move). It catches errors and typos. Free, unlimited.
- `/kit/submit_trial /work/program.py`: runs the program in the physics simulation on **8 episodes** and writes
  `/work/trials/<N>/result.json` (per episode: success, drawer openings at the start and end, your program's return
  value and log, every motion call's outcome) and `/work/trials/<N>/contact_sheet.png` (the head camera once per second
  through one episode: the first failed one, or the last one if none failed). It takes about 1 to 2 minutes.
  **You have 5 trials.** The same 8 episodes are used for every trial.

You can only run these two commands. The session has a time limit of 90 minutes.
