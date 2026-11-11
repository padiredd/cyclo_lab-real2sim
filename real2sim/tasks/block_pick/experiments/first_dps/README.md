# first_dps: the first block-pick diffusion policies (2026-10-27 to 2026-10-30)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/train_configs/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/train_configs/`).

Training configs of the first sim block-pick DPs (lime block, BG2 then SG2, 100-500 demos), trained on lab225 with
`lerobot-train --config_path=<config>`. Results and the story of these runs: `../../HISTORY.md` (sections "Training",
"Rollout of the trained policy", "Training on the 250-demo board set", "2026-10-30" onward).

| config | dataset | cameras |
|---|---|---|
| train_config_pick_cube_leftcam_heavyaug.json | 100 demos, block centre (0.50, 0.19) +-3 cm | left head camera |
| train_config_pick_cube_250_board_wrist_heavyaug.json | 250 demos with the far-edge board | both wrist cameras |
| train_config_pick_cube_250_board_3cam_heavyaug.json | same 250 demos | head + both wrists (240x240) |
| train_config_pick_cube_topdown_500_3cam_heavyaug.json | 500 top-down demos | head + both wrists |
| train_config_pick_cube_topdown_rt_3cam_heavyaug.json | top-down, varied timing | head + both wrists |
