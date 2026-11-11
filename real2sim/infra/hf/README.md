# hf_datasets: dataset uploads to Hugging Face (padiredd)

| Script | What it does |
|---|---|
| `upload_datasets.py <set> ... [--delete]` | merged LeRobot sets in `data_local/lerobot/<set>` -> public `padiredd/<set>` + card (`BLURB`), sha-verified; `--delete` removes the local copy after verification |
| `upload_raw.py [repo ...] [--verify_only]` | raw collector output in `data_local/sim_demos` -> public `padiredd/<collection>-raw`, one repo per collection (`GROUPS`), size-verified, writes `data_local/scratch_claude/raw_uploads/<repo>.VERIFIED`; never deletes |
| `upload_and_clear.sh` | 2026-11-04 run: upload + verify + delete of all merged block-pick / cap1k / cap2k sets |
| `upload_everything.sh` | 2026-11-05 run: v6 cup sets + all raw collections, no deletion |

## Raw repos (`upload_raw.py` GROUPS)

| Repo | Source folders in `data_local/sim_demos` |
|---|---|
| pick-cup-basket-v6-2k-raw | `cup2k_v6_p*` |
| pick-cup-basket-cap2k-raw | `cup2k_v3_p*` |
| pick-cube-topdown-yaw45-2k-raw | `yaw45_p*` |
| pick-cube-topdown-regiondr10k-raw | `regiondr10k_p*` |
| pick-cube-cap2k-v0-yaw45-raw | `cap2k_v0_p*` |
| pick-cube-2k-withoutpush-yaw45-raw | `2k_withoutpush_p*` |
| pick-cube-cap1k-retry-raw | `cap1k_p*` |
| pick-cube-topdown-500-raw | `pick_cube_topdown_{25cm,25cm_dr,20x25_rt}_500` |
| pick-cube-lime-sim-raw | `pick_cube_lime_100`, `pick_cube_lime_250_board{,_dr}` |
| cyclo-lab-sim-dev-runs-raw | `cup_*` tuning runs, `cmp_*`, previews, all of `logs/` |

(region10k raw is already on the Hub as `padiredd/pick-cube-topdown-region10k-raw`.)

## Change log

- 2026-11-04: `upload_datasets.py` + `upload_and_clear.sh` (merged sets uploaded and deleted locally).
- 2026-11-05: `upload_raw.py` + `upload_everything.sh`; BLURBs for the 5 v6 cup sets (v6-2k, -rstate070, -plus-real,
  v6early-675, cap2k-plus-v6early). Cards note collections whose raw mp4s were pruned to every 10th episode.
  Empty aborted-part folders (cup2k_v6_p033/p107/p115, cup_final_v2_s807) have no files and are not uploaded.
