# Full-region evals of the region10k diffusion policies (2026-11-02)

User (2026-11-01): "evaluate all the trained checkpoints and upload to HuggingFace".

Models (all 100k steps, batch 32, heavy image aug, 3 cams 240x240):

| short | HF repo | data | state noise |
|---|---|---|---|
| dr2 | padiredd/dp-blockpick-fullregion-dr2 | region10k-full-dr2 (11,710 sim eps) | none |
| dr2sn | padiredd/dp-blockpick-fullregion-dr2-statenoise | same | 1 deg, left arm |
| cotrain | padiredd/dp-blockpick-cotrain-real075-statenoise | same + 14 real lime-block eps, 75 % real per sample | 1 deg, left arm |

## Protocol

- Block poses: `points_region100.json` = 100 poses uniform over the measured left-arm pickable region (the collection
  sampler's area 0.275-0.50 x -0.08-0.64 and reach profile -45:0.425, -35:0.45, -25:0.48, -15:0.49 from the shoulder
  point (0.006, 0.228)), yaw +-10 deg, `make_points.py --n 100 --seed 0`. Same poses for every model and condition (paired).
- Scene = the collection scene at nominal settings: SG2 + CAD gripper, calibrated wrists, 29.25 in table (dz 0), board,
  yaml start pose (no start offset), no pushes. `rollout_policy.py`, 25 envs, success = block >= 5 cm up for 15 ticks.
- `--max_steps 400` (26.7 s). A 10-episode smoke test at the default 240 cut off picks: successes took 197-240 ticks and
  one episode was holding the block at the time-out (training demos are 123-242 frames).
- Conditions: **clean** (nominal look) and **dr** (`--dr`: backdrop real photo / texture / grid, table colour / texture,
  block colour, lights, camera mounts; training texture split). None of the three models saw backdrop/table/block DR in
  training (it is in the new pick-cube-topdown-region10k-dr-dr2-3cam set), so dr = appearance generalization test.
- Matrix (`jobs.txt`, 24 runs): 100k DDPM clean + dr, 100k DDIM-10 clean + dr, and DDIM-10 clean at 20k/40k/60k/80k
  (checkpoint sweep, no video).

## Running

    for g in 0 0 0 1 1 1 3 4 5; do docker exec -d cyclo_lab bash -c "real2sim/tasks/block_pick/experiments/region10k/eval/run_evals.sh $g"; done

Workers share `jobs.txt` via a counter file (`next`, flock). Log `evals.log`; results
`rollouts/pick_cube/region_eval/<name>/summary.json` (+ head/left-wrist mp4 per episode unless --no_video).

## Change log
- 2026-11-02 00:20 UTC: smoke test dr2 100k DDIM-10, 10 eps: 5/10 at max_steps 240 (1 time-out while holding, 4 misses
  with the gripper closed on air) -> max_steps 400 for the matrix.
- 2026-11-02 00:25 UTC: 24 runs launched, 9 workers (GPU 0 x3, GPU 1 x3, GPUs 3/4/5 x1; ~12 GB each). GPU 2 not used.
- 2026-11-02 ~01:58 UTC: all 24 done. 100k (DDPM clean / DDIM-10 clean / DDPM dr / DDIM-10 dr): dr2 74/66/60/54, dr2sn
  48/26/31/16, cotrain 78/87/59/63. Sweep (DDIM-10 clean 20k..100k): dr2 0/1/26/49/66, dr2sn 0/5/22/24/26, cotrain
  33/46/76/87/87 -> still rising at 100k. Failures ~all "gripper closed on air" (analyse.py); far band x 0.44-0.50 weakest.
- 2026-11-02 ~02:12 UTC: `upload_eval.py` -> eval/ folder (run jsons, points, by_position.txt, 8 head videos) + "Sim evaluation"
  section on the 3 HF cards. Local rollouts (with videos) 14 GB in rollouts/pick_cube/region_eval.
