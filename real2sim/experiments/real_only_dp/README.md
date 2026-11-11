# real_only_dp: real-demo-only DPs for the lime block and the cup handover (2026-11-03)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/experiments/real_only_dp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/experiments/real_only_dp/`).

User: "put these two tasks to train using data aug and same diffusion policy recipe ... just the real world training on lab225 together".
Two separate DPs (one per task), trained at the same time on lab225's 4090.

| run | data | episodes |
|---|---|---|
| dp-blockpick-real | omkarpatil/pick-lime-block -> data_local/cotrain_real/lerobot/pick-lime-block-real-240 (ep 8 aborted, dropped) | 14 (2,653 frames) |
| dp-cupbasket-real | omkarpatil/pick-cup-and-place-on-basket -> data_local/real_cup_basket/lerobot/pick-cup-basket-real-240 | 19 |

Recipe = region10k/train/dp-blockpick-fullregion-dr2.json (heavy image aug, no state noise, 100k steps, batch 32, save every 10k,
ResNet18 x 3 cams at 240x240, DDPM 100, horizon 64 / 32, seed 1000), only the data swapped (make_configs.py).

Pipeline: convert_cup.sh (lab Cyclo converter, as cotrain_real/convert_real.sh; the converter does not follow symlinks, so the
episode folders are copied to data_local/real_cup_basket/raw) -> cotrain_real/real_to_sim_format.py --features_from
<lime-240 set> --task "pick up the blue cup with the left hand, hand it to the right hand, and place it on the basket" (the real
recordings carry the wrong instruction "pick up the lime green block with the left arm") -> launch_and_upload.sh (copies to
lab225, starts both runs, prunes optimizer states, uploads ALL checkpoints to padiredd/<run> when complete; log
checkpoints_train/real_only_upload.log).
