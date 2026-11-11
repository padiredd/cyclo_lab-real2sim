# Full-region evals of the regiondr10k diffusion policies (2026-11-02)

User: "use free GPUs to evaluate" (GR00T later). Same protocol as `region10k/eval/README.md` (100 fixed block poses
`region10k/eval/points_region100.json`, nominal collection scene, 25 envs, max_steps 400, success = block >= 5 cm up for
15 ticks), so results pair one-to-one with dr2 / dr2sn / cotrain.

| short | HF repo (downloaded to checkpoints/<repo>, root = 100k, step-N) | data | state noise |
|---|---|---|---|
| drdr2 | padiredd/dp-blockpick-fullregion-dr-dr2 | regiondr10k (10,000 eps, dr2 + backdrop/table/block DR) | none |
| drdr2sn | padiredd/dp-blockpick-fullregion-dr-dr2-statenoise | same | 1 deg, left arm |
| cotraindr | padiredd/dp-blockpick-cotrain-dr-real075-statenoise | same + 14 real eps, 75 % real per sample | 1 deg, left arm |

Matrix (`jobs.txt`, 27 runs): 100k DDPM / DDIM-10 x clean / dr (train texture split, as the region10k evals), 100k
DDIM-10 dr with the HELD-OUT texture split (these models trained on the train split), DDIM-10 clean at 20k-80k (no video).
Workers: GPU 0 x3, GPU 1 x3, GPU 3 x1 (GPUs 4/5 train the CaP DPs; GPU 2 belongs to someone else).

    for g in 0 0 0 1 1 1 3; do docker exec -d cyclo_lab bash -c "real2sim/tasks/block_pick/experiments/regiondr10k/eval/run_evals.sh $g"; done

Log `evals.log`; results rollouts/pick_cube/region_eval/<name>/summary.json; `../../region10k/eval/analyse.py` for tables.

## Change log
