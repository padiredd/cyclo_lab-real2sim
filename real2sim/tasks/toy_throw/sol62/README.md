# One-arm throw: demo collection on ASU Sol (Isaac Sim 6.2) and the lab server (Isaac Sim 5.1)

The left arm of the FFW SG2 picks up an object and throws it into a container on the table; the right arm hangs
unpowered (the real right arm has no power since 2026-11-26), so nothing of the right arm is recorded. Two objects:
the IKEA panda plush into the woven basket (`Toy_throw_left_arm_only_visual_2k`) and the yellow foam block into the
blue slanted bowl (`Yellow_block_throw_left_arm_only_715` / `_5974`). The collector itself is `../collect_throw.py`
(panda) and `../collect_throw_yb.py` (yellow block); this folder holds what runs it on Sol, the Sol-side port, the
object builder, the converter to LeRobot and the sim-eval protocol of the throw policies.

Moved here on 2026-12-02 from `data_local/scratch_claude/sol62/` (where it was written); logs, object photos and
preview images stayed there.

## Files

| File | What |
|---|---|
| `port_throw.py` | patches a repo checkout on Sol from Isaac Lab 2.3 to 3.0 (Isaac Sim 6.2); each replacement must match a stated number of times |
| `ct_sol.py`, `scene_sol.py` | the Sol checkout's `collect_throw.py` / `common/scene.py` after the port (reference copies, not run from here) |
| `throw_objects/build_throw_objects.py` | builds `yellow_block.usda` + `blue_bowl.usda` (+ `meshes.npz`) into `data_local/throw_objects/` |
| `throw_objects/check_usd.py`, `preview_throw_objects.py` | open / render the built objects |
| `throw_objects/make_collect_throw_yb.py` | makes `collect_throw_yb.py` (yellow block, bowl) from `collect_throw.py` (Isaac Lab 3.0 API) |
| `throw_objects/make_aim_json.py` + `gridcheck*/grid_check.json` | from a `--grid_check` run (where each grid swing lands) to the aim JSON for `--aim_json` |
| `eval_yb/make_collect_throw_yb51.py` | the same generator for the lab server: translates the new code back to Isaac Lab 2.3 (Isaac Sim 5.1) |
| `sbatch/env.sh`, `run62.sh`, `run62_worker.sh` | Isaac Sim 6.2 + Isaac Lab 3.0 in an Apptainer image on Sol (venv unpacked to node-local disk) |
| `sbatch/collect_yb_worker.sh`, `collect_yellow_bowl.sbatch` | yellow-block collection: one worker per GPU, chunks of 6 x 16 envs, stops at the target count of successes; resumable |
| `sbatch/collect_throw_worker.sh`, `collect_rightdown_dr2k*.sh/.sbatch` | panda collection with the right arm hanging (2k demos, visual DR) |
| `convert/to_lerobot_leftonly.py` | raw episodes -> LeRobot set, left arm only (state 14, action 8: left arm joints 1-7 + gripper), head + left wrist cameras |
| `convert/upload_throw_sets.py`, `*_chunks.txt` | uploads the raw + LeRobot sets; the chunk lists that went into each set |
| `export_robotis_mcap_left.py` | sim episodes -> ROBOTIS MCAP (left arm only) for replay on the real robot |
| `make_leftonly_replay_upload.py`, `make_rightdown_replay_upload.py` | the 5-demo real-replay sets on Hugging Face |
| `eval_yb/policy_server.py` | a throw policy (DP / FM / CM) behind a local socket for the sim evals (LeRobot env on the host) |
| `eval_yb/make_points_yb.py`, `points_yellow25.json` | the 25 fixed block / bowl layouts of the sim eval (seed 2027) |
| `eval_yb/run_eval_yb_local.sh` | the sim-eval protocol (sync loop) on the lab server |

Sol paths (`/scratch/padiredd/isaacsim62`, the `cyclo_lab_up` checkout) and lab paths are written into the scripts as
they ran. Sol: public partition only.

## Run (as it was done)

1. Build the objects: `python3 throw_objects/build_throw_objects.py <repo root> data_local/throw_objects` (python with `pxr`,
   or inside the container).
2. Sol: rsync the repo to `cyclo_lab_up`, `python3 port_throw.py <checkout>`, then
   `python3 throw_objects/make_collect_throw_yb.py <checkout>`; submit `sbatch/collect_yellow_bowl.sbatch` (workers
   `collect_yb_worker.sh`). Lab server (Isaac Sim 5.1): `python3 eval_yb/make_collect_throw_yb51.py <repo root>` writes
   `real2sim/tasks/toy_throw/collect_throw_yb.py`; `../yellow_more/collect_local.sh` collects with it.
3. `convert/to_lerobot_leftonly.py` per chunk, merge (`real2sim/tools/merge_lerobot.py`), upload.
4. Train: `../train/yellow_block*/` (DP / FM / CM configs; FM and CM need `real2sim/infra/lerobot_policy_fastdp`).
5. Evaluate: `eval_yb/run_eval_yb_local.sh` (sync loop) and `../train/yellow_block_more/eval_5974_gpu4.sh` (sync + robot
   loop); results in `../train/yellow_block_more/README.md`.

## Change log
- 2026-12-02: moved from `data_local/scratch_claude/sol62/`; path references in `real2sim/tasks/toy_throw/` updated
  (photos and logs keep their old paths). Pushed to GitHub branch `one-arm-throw` with the rest of `tasks/toy_throw/`.
