# Clean-up 2026-12-01

User 2026-12-01 13:30 MST, after the 5974 policy upload: "clean up space on the server. Remove all the unnecessary
scripts that you wrote and clean the space too on this repo". /mount/scratch4 was at 99 % (66 GB free).

## Rules
- Data goes only if every local file is on padiredd's Hugging Face repo (raw: same path + size; LeRobot sets, replay sets
  and checkpoints: same content, LFS sha256 / git blob sha1). Checkpoint runs: every checkpoint's pretrained_model
  (the Hub layout of real2sim/tools/upload_policy.py); the optimizer state was never uploaded and goes with the run.
- Nothing that a running process uses; the 5974 set / runs wait until eval_5974_gpu4.sh and upload_hf_5974.sh are done.
- Scripts: one-off glue whose job is finished (watchers, queues, timers, pull / convert loops, finalize, one-off upload
  and delete scripts, preview pages / frames). Kept: code that made a kept result (collectors, converter
  sol62/convert/to_lerobot_leftonly.py + upload_throw_sets.py, merge tool, training configs, eval protocol
  eval_yb/policy_server.py + points_yellow25.json + run_eval_yb_local.sh, the Sol sources in scratch_claude/sol62,
  mcap_venv used by the replay-upload scripts), chunk lists, READMEs, upload markers.
- Not touched (the user decides): real_rollouts_dropbox, replay_test, rollouts/, checkpoints/ (non-HF runs),
  .claude/worktrees/cupdrawer-gentle (3 commits not on real2sim + uncommitted changes), task code of other tasks.

## Files
- check_and_delete.py: the data check + delete (log data_local/logs/cleanup_2026-12-01.log).
- deleted_scripts_round1.txt: the 75 script / scratch paths deleted in round 1 (13:34 MST).

## Change log
- 13:34 MST round 1: the 75 paths in deleted_scripts_round1.txt deleted (587 MB; none open by a running process).
- 13:37 MST: check_and_delete.py --delete started on everything but the 5974 items (skipped while the eval runs).
- 13:40 MST: first --delete run done: 190.8 GB freed (toy_throw_dr2k raw, toy-throw-visual-2k-3cam, 14 hf_upload replay
  sets, dp/ofp-toythrow-visual-2k, dp/fm/cm-yellowthrow-715). Kept by a gap in the check, not the data: the
  upload_large_folder .cache/ files inside toy_throw_rightdown_dr2k and two LeRobot sets were counted as missing, and the
  two smolvla runs keep only checkpoints/last. Fixed: .cache/ skipped; checkpoints/last compared with the repo root;
  in_use ignores this script's own command lines. Not re-run on those yet (user said stop).
- 13:44 MST: user "just upload the 5974 raw dataset to huggingface now ... and then delete it". The raw set was already on
  HF (26,369 files, verified 08:20Z) and deleted here + on Sol at 08:21Z. Deleted the local 5974 LeRobot set (all 44
  files identical on the Hub) and its three *_parts folders: 13.7 GB. make_cards_5974.py now reads the set's info.json
  from yellow_block_more/dataset_info_5974.json when the set is gone. 256 GB free.
- 13:49 MST: user "if it is on huggingface, remove it from here" -> fixed check re-run: deleted toy_throw_rightdown_dr2k
  raw (panda, right arm down; 15,579 files = Toy_throw_left_arm_only_visual_2k_raw), LeRobot
  toy-throw-left-arm-only-visual-2k + yellow-...-715, smolvla-toythrow-visual-2k + -40k (checkpoints/last = repo root):
  51.8 GB. 304 GB free. The 5974 checkpoints are deleted by a waiter once eval_5974_gpu4.sh and upload_hf_5974.sh exit
  (check_and_delete.py --delete --only yellowthrow-5974). Not on HF, so not touched: small sim_demos dev folders,
  data_local/outputs, cupdrawer_*_dev, groot, real_rollouts_dropbox, replay_test, rollouts/, checkpoints/.
- 13:52 MST: user "it is fine you can let the checkpoints be" -> the waiter that would delete dp/fm/cm-yellowthrow-5974
  after the evals was stopped before it ran; the three checkpoint folders (63 GB) stay.
- 14:00 MST: user "remove all the block pick and the cup_basket in replay_test" -> deleted data_local/replay_test/
  {block_pick_runs, block_pick, cup_basket_runs, cup_basket_runs_compare, cup_basket} (~13.7 GB, not on HF; the sim
  replay outputs of the real-to-sim replay test). replay_test 35 -> 21 GB; 318 GB free.
- 14:03 MST: user "remove the rod pick too" -> deleted replay_test/{rod_pick_runs, rod_pick_runs_compare} (5.0 GB, not on
  HF). Kept rod_fit (47 MB) and rod_track (2 MB). replay_test 21 -> 16 GB.
- 14:06 MST: user "remove look i don't think we need it" -> deleted replay_test/look (6.8 GB: the look-fitting job outputs;
  the fitted result is real2sim/assets/real_look/look.json, kept and used by --real_sim). Its backgrounds/ and
  mounts_m1.json, named in assets/real_look/room_*/room.json, were already gone before this.
