# Yellow block -> blue bowl: the larger Sol set (2026-12-01)

Builds the training set from the Sol collection that ran on 2026-11-30/12-01 (real2sim/tasks/toy_throw/yellow_more/README.md)
and the separate local Isaac Sim 5.1 set from GPU 4. Training choices so far (user): 100k steps as the 715 runs, GPU 4
collection stopped at 00:30 to free GPU 4; which policies and the lab225 disk: waiting for the user.

- pull_loop.sh "2026-12-01 00:30": copies every DONE Sol chunk to data_local/sim_demos/toy_throw_yellow_bowl/ every 10 min
  (marker .pulled); at the cutoff the chunks DONE on Sol are written to chunks_final.txt (= the training set) and copied.
  Log data_local/logs/yb_pull.log.
- convert_loop.sh: converts each copied Sol chunk and each finished local chunk to a LeRobot part
  (real2sim/tasks/toy_throw/sol62/convert/to_lerobot_leftonly.py: left-arm-only, state 14 / action 8, head + left wrist
  240x240, successful = in the bowl and safe), 4 at a time, ~5 s per episode (~7.5 min per chunk). Then merges
  (real2sim/tools/merge_lerobot.py): Sol chunks of chunks_final.txt -> data_local/lerobot/yellow-block-throw-bowl-left-arm-<N>;
  local chunks -> ...-left-arm-local51-<N> (separate). Log data_local/logs/yb_convert.log.

## Change log
- 2026-12-01 22:01 MST: pull_loop.sh started (first start listed nothing: the remote for-loop returned 1 when the last
  chunk had no DONE yet; fixed with "; true").
- 22:10 MST: user "keep converting the collected ones to lerobot format" -> convert_loop.sh started. The 715 set's
  chunks are converted again (their old parts folder was gone).
- 2026-12-01 00:22 MST: user: "stop it and use the current amount of demos including all sol and server ones". Sol jobs
  + backup job 2789929 cancelled 00:23; pull/convert/stop loops stopped. chunks_final.txt = 55 DONE Sol chunks.
  finalize_now.sh: + complete batches of the 8 cut-off Sol chunks (chunks_partial.txt: y11_c002 48, y12-14_c002 32,
  y15-16_c002 16, y18_c001 80, y19_c001 80 episodes; y18's 3 episodes of the cut batch dropped) + the 10 local 5.1
  chunks (798 good) -> converts the rest 8 at a time, checks each part's episode count against its source's successes,
  merges ONE set data_local/lerobot/yellow-block-throw-bowl-left-arm-<N>.
- 00:25 MST: user: "quickly launch the DP on GPU4" -> queue_dp_gpu4.sh (nohup) waits for the merge, writes
  dp-yellowthrow-<N>.json (= the 715 config with the new dataset / output_dir / job_name; 100k steps, save 10k) and
  starts lerobot-train on GPU 4. Queue log checkpoints_train/dp-yellowthrow-more.queue.log.
- 00:30 MST: user: run the FM / CM evaluation on GPU 4 until the DP starts; chose the real-robot loop ->
  data_local/scratch_claude/sol62/eval_yb/run_robotloop_fm_cm.sh (FM 4-step, then CM 1-step, RobotChunkQueue latency
  0.6 s; the CM run is skipped if the set is merged first). queue_dp_gpu4.sh restarted with a wait for that script
  (old copy stopped while it was still waiting for the merge).
- 00:58 MST: MERGED data_local/lerobot/yellow-block-throw-bowl-left-arm-5974 (5,974 episodes, 1,693,519 frames, 6.8 GB;
  73 parts: 55 Sol 4,855 + cut-off batches 321 + local 5.1 798). dp-yellowthrow-5974 started on GPU 4 00:58:45
  (6.93 step/s, ~4 h). Robot-loop evals finished before the merge: FM 4-step 6/25 in, 25 picked, safe 12; CM 1-step
  1/25, 19 picked, safe 0 (sync loop 11-28: FM 8/25 safe 22, CM 3/25 safe 0).
- 01:00 MST: user: "upload the raw dataset on huggingface and delete from everywhere to free up space" ->
  upload_raw_and_delete.py --delete (log data_local/logs/yb_raw_upload.log): PUBLIC
  padiredd/Yellow_block_throw_left_arm_only_5974_raw (sol/ 55 chunks, sol_cutoff/ 8, local_isaacsim51/ 10; hardlinked
  staging data_local/hf_staging/), per-file hash check, then Sol folder (after a per-file size check against the Hub)
  and the local raw folders deleted. LeRobot sets and the per-chunk parts are kept. NOTES entry in hf_collections.py.
- 01:05 MST: user: "upload the lerobot one too" -> upload_lerobot.py (log data_local/logs/yb_lerobot_upload.log): PUBLIC
  padiredd/Yellow_block_throw_left_arm_only_5974, per-file hash check, nothing deleted. Episode order = merge order
  (checked: all 5,974 episode lengths equal the parts in sorted path order): 0-797 local Isaac Sim 5.1, 798-5652 Sol
  finished chunks, 5653-5973 Sol cut-off batches (stated in the card, for a Sol-only filter on episode_index).
- 01:18 MST: user: "after this is done train other 2 policies on GPU4 itself" -> queue_fm_cm_gpu4.sh (nohup): after
  dp-yellowthrow-5974 exits, fm-yellowthrow-5974 (dpflow, 100k, save 20k, ~4 h) then cm-yellowthrow-5974 (dpcm, 50k,
  save 10k, teacher = dp-yellowthrow-5974 100k, ~4-5 h); configs fm/cm-yellowthrow-5974.json here (= the 715 configs with
  the new dataset / output / teacher). Each start waits for GPU 4 < 2000 MiB (up to 12 h). Smoke test (3 steps each,
  scratch output, CM teacher = the 715 DP) passed: FM loss 1.5, CM loss ~0 at the start as in the 715 CM run.
  Queue log checkpoints_train/fm-cm-yellowthrow-5974.queue.log. Expected: DP ~05:00, FM ~09:00, CM ~13:30 MST.

### 2026-12-01 13:20 MST: all three trainings finished (checked)
- dp-yellowthrow-5974: 00:58 -> 04:59, 100k steps, rc 0, final loss 0.001, checkpoints every 10k (31 GB).
- fm-yellowthrow-5974: 05:00 -> 09:00, 100k steps, rc 0, final loss 0.004, checkpoints every 20k (16 GB).
- cm-yellowthrow-5974: 09:01 -> 11:59, 50k steps (teacher dp-yellowthrow-5974 100k), rc 0, checkpoints every 10k (16 GB).
- Raw upload: 26,369 files verified on padiredd/Yellow_block_throw_left_arm_only_5974_raw at 08:20Z; Sol folder and all
  local raw copies deleted 08:21Z ("[RAW] done: Sol deleted True, local deleted True").
- Not done yet (not asked): sim evals of the 5974 policies, HF upload of the 5974 models. /mount/scratch4 is at 99 % (66 GB free).

### 2026-12-01 13:22 MST: sim evals of the 5974 policies on GPU 4 (user: "use GPU4 then")
- eval_5974_gpu4.sh: same protocol as the 715 evals (25 layouts points_yellow25.json, real look, Isaac Sim 5.1 container,
  480 ticks). Order: sync loop DP DDIM-10, FM 4-step, CM 1-step; robot loop (latency 0.6 s) DP / FM / CM; then sync
  FM 10-step, CM 2-step, DP DDPM-100. ~12 min each, ~2 h in all. Outputs eval_yb/<name>_5974/, log data_local/logs/eval_yb_5974.log.
- 13:44 MST: local LeRobot 5974 set + parts deleted (identical on padiredd/Yellow_block_throw_left_arm_only_5974); its
  meta/info.json kept as dataset_info_5974.json for make_cards_5974.py. Clean-up log: real2sim/infra/cleanup_2026-12-01/.
- 15:25 MST: all 9 evals done (in bowl / safe of 25; 715 model in bowl in brackets). Sync loop: DP DDIM-10 14 / 19 (7),
  DP DDPM-100 13 / 22 (8), FM 4-step 12 / 18 (8), FM 10-step 13 / 21 (7), CM 1-step 0 / 0 (3), CM 2-step 3 / 0 (4).
  Robot loop: DP 5 / 5 (4), FM 5 / 11 (6), CM 1 / 0 (1). 15:27 MST: upload_hf_5974.sh re-made the cards (eval table +
  demo placement from demo_layout_5974.json) and uploaded them to padiredd/{dp,fm,cm}-yellowthrow-5974; verify_hf exit 0.
