# region10k: 10K top-down block-pick demos over the whole left-arm region (2026-11-01)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/region10k/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/region10k/`).

User plan: 10,000 demos for a robust policy, blocks anywhere the left hand can pick, with dr2 and wider lighting, no
backdrop / table-look / block-look randomization. Collected on this machine, plus lab225 and ASU Sol if they can render.

## Recipe (same as the 128/128 preview `region_dr2_preview_dz*`)
- Region: x >= 0.275 and reach profile `-45:0.425,-35:0.45,-25:0.48,-15:0.49` from the left shoulder, bounding box
  `--area 0.275 0.50 -0.08 0.64` (`reports/head_cam_region/README.md`).
- `--dr2`: start-pose offsets, slow pushes (1-2 s, 2-3 deg, no jitter), gripper open/close per episode, spotlights,
  camera shifts, varied timing. Lights: one log-uniform level per episode for both ceiling lights 0.15-3x, dome
  0.2-2.5x per batch (`real2sim/common/randomization/README.md`).
- 100 parts x 100 successful episodes, `--keep_failed` (failures saved and flagged), seed 10000 + part, table height
  cycling -2 / -1 / 0 / +1 / +2 cm by part.

## Running
`run_parts.sh <gpu> <queue_file>` claims parts from a queue file ("next max") under flock; several GPUs share one queue.
Output `data_local/sim_demos/region10k_pNNN/`, logs `data_local/sim_demos/logs/`, progress `<queue_file>.log`.

    echo "1 60" > data_local/sim_demos/region10k_queue_local
    for g in 0 3 4 5; do docker exec -d cyclo_lab bash -c "cd /workspace/cyclo_lab && \
      real2sim/tasks/block_pick/experiments/region10k/run_parts.sh $g data_local/sim_demos/region10k_queue_local"; done

Sites (each takes its own range so parts never overlap): local 1-60 (GPUs 0, 3, 4, 5); lab225 and Sol L40 take parts from
61 upward once they render. Edit the max in a queue file to rebalance while it runs.

## Status / change log
- 2026-11-01 00:16 UTC: local started, parts 1-4 on GPUs 0/3/4/5.
- lab225: blocked, driver 595.84 crashes Isaac Sim 5.1 camera rendering (known since 2026-10-22); needs `sudo apt install
  nvidia-driver-580` + reboot by the user.
- Sol: L40 nodes (htc partition, 4 h limit) are the only RTX GPUs; driver probe job 125761 queued; container snapshot
  `robotis/cyclo-lab:sol-snapshot` being exported to /mount/scratch4/prabhath/sol_image/ for an Apptainer image.
- 2026-11-01 01:00-02:30 UTC: local steady at ~18 min/part (4 at a time); 28 parts by 02:30, 3 failed grasps in 2803.
- Sol: L40S driver is 615.71.09 (newer than lab225's crashing 595.84 -> crash risk). Apptainer image built
  /scratch/padiredd/isaac_sim_img/cyclo-lab-sol.sif (11.6 GB, from container snapshot robotis/cyclo-lab:sol-snapshot),
  code in /scratch/padiredd/cyclo_lab_sim, Isaac caches in isaac_sim_img/caches. Render test: TEST=1 sbatch --array=0
  sol/collect_part.sbatch (job 129954).
- 2026-11-01 02:35 UTC: rolling conversion `convert_rolling.sh 4 100` (host, nice 10): each finished part -> its own
  LeRobot dataset data_local/lerobot/region10k_parts/pNNN (to_lerobot.py --with_head --resize 240 240, failed episodes
  excluded), log region10k_parts/convert_rolling.log. Uses our env /mount/scratch4/prabhath/envs/lerobot-cyclo
  (lerobot from real2sim/infra/lerobot-cyclo = ROBOTIS-GIT/lerobot-cyclo). Merge with aggregate_datasets after.
  (First launch counted the converter's helper processes as jobs -> only 2 ran; now marker files .running.)
- 2026-11-01 02:55 UTC: Sol render test (job 130252, scg023, L40S, driver 615.71.09) CRASHED: Vulkan comes up (driver
  listed, GPU table printed), the scene/physics start, then a segfault in librtx.scenedb.plugin.so during
  UsdManager::createHydraEngine (log /scratch/padiredd/cyclo_lab_sim/data_local/sim_demos/logs/sol_test_130252.log).
  Same failure class as lab225 (driver 595.84): Isaac Sim 5.1's RTX renderer vs a driver newer than the 580 branch.
  Sol drivers cannot be changed -> no Sol collection with this image. Local runs all 100 parts (queue max raised to 100).
- 2026-11-01 02:40 UTC: 10 collectors (GPU 0 x4, GPUs 3/4/5 x2), ~22 parts/h; conversion 12 in parallel
  (convert_rolling_v2.sh, limit in region10k_parts/max_parallel).
- 2026-11-01 05:50 UTC: data audit of the 92 finished parts (9,205 eps; script in session scratchpad audit.py). Clean:
  9,200 ok, every part 100, lengths 123-242 (median 167), 3 cams each, no NaN, no out-of-region blocks, blocks never move
  before the grasp, table heights 18-19 parts each, lights/spots/pushes as designed, converted parts match raw
  (episodes + frames), 450 sampled videos with no black or flickering frames.
  FINDING: blocks only reach r ~0.465 m from the shoulder (x max 0.47), not the planned 0.49 (x 0.496). The sampler
  measures r from scene.shoulder_pos_env (fit: x -0.020, y 0.2275), but the profile was measured around (0.006, 0.228)
  -> the region is 2.6 cm further back. Sampled 977 cm2 vs the planned 1154 cm2; the missing 181 cm2 is the far
  2.5 cm band (x 0.47-0.50) and the far-left corner. Conservative (no unsafe positions), but the far band is untrained.
- 2026-11-01 06:29 UTC: TOP-UP of the missing strip (user OK). New sampler options SamplingConfig.reach_centre /
  --reach_centre SX SY (measure the profile from the frame it was measured in, (0.006, 0.228)) and exclude_live_profile /
  --exclude_live_profile (drop blocks inside the old live-shoulder region); unit test 4000 draws: 100 % in planned region,
  0 % in the old one, x 0.275-0.496, y -0.07-0.64. run_parts.sh takes env PREFIX / SEED_BASE / EPISODES / EXTRA:
  18 parts x 95 eps = 1,710 (density matches the 10K), PREFIX=region10k_topup, seed 20000 + p, EXTRA="--reach_centre
  0.006 0.228 --exclude_live_profile --max_shoulder_dist 0.9"; 10 collectors (GPU 0 x4, 3/4/5 x2), queue
  data_local/sim_demos/region10k_topup_queue. Rolling conversion: PREFIX=region10k_topup convert_rolling_v3.sh 12 18 ->
  data_local/lerobot/region10k_topup_parts. Merge: merge_parts.py --parts_dir region10k_parts region10k_topup_parts.
- 2026-11-01 06:27 UTC: all 100 main parts converted; merge of the 10K alone running -> pick-cube-topdown-region10k-dr2-3cam
  (final merged set with the top-up will be a separate folder).
- 2026-11-01 07:58 UTC: final merge OK: 11,710 eps (10,000 main + 1,710 top-up, eps 10000-11709), 1,984,945 frames,
  8.6 GB -> data_local/lerobot/pick-cube-topdown-region10k-full-dr2-3cam. Top-up: 19 failed grasps in 1,729 (1.1 %).
- 2026-11-01 08:00 UTC: uploaded PUBLIC to https://huggingface.co/datasets/padiredd/pick-cube-topdown-region10k-full-dr2-3cam
  (v3.0 tag, loads with LeRobotDataset from the Hub; card with region + randomization; collection 2026-11-01).
- 2026-11-01 10:24 UTC: RAW collector output (118 parts, 11,734 episodes incl. 24 failed, 58,906 files, 99 GB: mp4 at render
  resolution, obs.npz, meta.json, part logs) uploading PUBLIC to https://huggingface.co/datasets/padiredd/pick-cube-topdown-region10k-raw
  (data_local/scratch_claude/upload_region10k_raw.py; verifies every file size on the Hub, writes region10k_raw.VERIFIED).
  User OK: delete data_local/sim_demos/region10k_p* and region10k_topup_p* locally once verified (frees the disk for training).
- 2026-11-01 10:39 UTC: raw upload VERIFIED (58,906 files, 99.0 GB, 0 missing / 0 size mismatch; Hub 58,908 incl. card +
  .gitattributes). Deleted the 118 local raw part folders (root-owned, removed via docker exec cyclo_lab); kept logs/ and
  queue files. Disk 41 -> 134 GB free.
