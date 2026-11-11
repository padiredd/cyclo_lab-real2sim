# tools: command-line tools for any task's data

Run from the repo root. Isaac Sim is not needed except where noted; LeRobot tools run in the LeRobot env
(`$LEROBOT_ENV/bin/python`, see real2sim/README.md).

**Collect at scale**

| tool | use |
|---|---|
| `collect_parts.sh` | run any collector as numbered parts on several GPUs sharing one queue (`--help` for the region10k example) |
| `merge_sets.py` | merge collected sets (raw episodes) into one, renumbered; hard links, so the parts stay valid |
| `inspect_episodes.py` | per-episode / per-phase summary of a collected set (container python: needs numpy) |

**LeRobot datasets and training** (LeRobot env)

| tool | use |
|---|---|
| `to_lerobot.py` | collected set -> LeRobot v3 dataset in the real datasets' layout (`--with_head --resize 240 240` for 3-camera policies) |
| `convert_parts.py` | convert the parts of a `collect_parts.sh` run as they finish (`--watch`) |
| `merge_lerobot.py` | merge LeRobot datasets and verify totals and decoded frames |
| `make_train_config.py` | training config from a recipe: swap dataset and run name, co-training split, `--set` overrides |
| `prune_checkpoints.sh` | delete optimizer states of all but the newest checkpoint (disk), optionally while training runs |
| `upload_policy.py` | upload a finished run to Hugging Face (root = last step, `step-N/` = the others, model card) |

**Look at data and results**

| tool | use |
|---|---|
| `make_preview.sh`, `make_strips.sh` | ffmpeg previews / head-camera frame strips of a set (host) |
| `make_dr_video.py` | grid video of a set, one tile per episode |
| `grid_rollout_video.py`, `compare_rollout_videos.py` | grid of one eval run's episodes; side-by-side of several runs on the same positions |
| `plot_block_positions.py` | top-down map of block positions vs the real grasps and the reach limit |
| `video_frames.py` | contact sheet of chosen frames of an mp4 |

**Robot / USD** (Isaac Sim, via `real2sim/run.sh`)

| tool | use |
|---|---|
| `view_env.py` | open an env in the viewer |
| `make_rigid_mimic_usd.py` | regenerate `source/cyclo_lab/data/robots/FFW/FFW_BG2_rigid_mimic*.usda` |
| `export_robotis_mcap.py` | sim episodes -> ROBOTIS robotis_v2 MCAP (for replay on the real robot) |

Generated files go to `data_local/outputs/real2sim/...`, never into the code tree.
