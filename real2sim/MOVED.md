# Where things moved

On 2026-11-11 the code in `data_collection/` and `scripts/scripts/` (named `scripts/tools/` before 2026-10-28) moved
into `real2sim/` and was cleaned up. Removed files are kept in git: `git show pre-cleanup-2026-11-11:<path at that tag>`
(tag = the layout right after the move, before the cleanup; the commit before it, `bca40b0`, has the original layout).

2026-12-02: `data_local/scratch_claude/sol62/` (Sol / one-arm throw code) -> `real2sim/tasks/toy_throw/sol62/`.

## Summary

| old | now |
|---|---|
| `data_collection/{scene,scene_rand,arm_ik,grasp_planner,recorder,sampling,collect_config}.py` | `real2sim/common/` (`scene_rand` in `common/randomization/`) |
| `scripts/scripts/lib/dsrl_env.py` | split: `real2sim/common/env.py` (`build_env_cfg`) + `real2sim/tasks/rod_pick/env.py` (rod-pick env) |
| `scripts/scripts/lib/dsrl_policy.py` | split: `real2sim/common/policy/sampler.py` (`DDIMSampler`) + `real2sim/tasks/rod_pick/dsrl/sac.py` |
| `scripts/scripts/lib/{diffusion_policy_model,sim_cameras}.py` | `real2sim/common/policy/diffusion_model.py`, `real2sim/common/cameras.py` |
| `data_collection/{collect,rollout_policy}.py`, `cap/collect_cap.py`, `cap/programs/` | `real2sim/tasks/block_pick/{collect.py, eval/rollout_policy.py, collect_cap.py, programs/}` |
| `data_collection/cap/{skills,program,scheduler,noise}.py` | `real2sim/common/cap/` |
| `data_collection/dr2/` | `real2sim/common/randomization/` |
| `data_collection/can_tray/scene_can_tray.py` (`CanTrayScene`) | `real2sim/common/object_scene.py` (`ObjectTrayScene`) |
| `data_collection/can_tray/assets/`, `hole_block*.py` | `real2sim/assets/objects/` (`assets.py` -> `objects.py`; object dimensions -> `object_specs.py`) |
| `data_collection/bottle_cap/{assets/, screw.py}` | `real2sim/assets/bottle/` |
| `data_collection/{surroundings,real_gripper,drawer_unit,dustbin}/` | `real2sim/assets/...` (`real_gripper/analysis/wrist_calib` -> `real_gripper/wrist_calib`) |
| `data_collection/{cup_basket,bottle_cap,can_tray}/` | `real2sim/tasks/...` (finished runs in `experiments/`, real-demo measurements in `data/`) |
| `data_collection/{region10k,regiondr10k,cap2k_dp,yaw45_dp,...}/` | `real2sim/tasks/block_pick/experiments/` (records: README + configs) |
| `data_collection/{hf_datasets,sol_dp,sol_newton,groot}/`, `state_noise/lerobot-cyclo` | `real2sim/infra/{hf,sol/dp,sol/newton,groot,lerobot-cyclo}` |
| `data_collection/{to_lerobot,merge_sets,inspect_episodes,export_robotis_mcap}.py` | `real2sim/tools/` |
| `scripts/scripts/{real_demos,rollout,dsrl,video}/` | `real2sim/tasks/rod_pick/` |
| every `run_*.sh` wrapper, `analysis/run_probe.sh` | `real2sim/run.sh` |
| per-run `run_parts.sh`, `convert_rolling*.sh`, `merge_parts.py`, `make_configs.py`, `upload_dp_runs.py` | `real2sim/tools/{collect_parts.sh, convert_parts.py, merge_lerobot.py, make_train_config.py, upload_policy.py}` |
| `*/analysis/` one-off probes | removed (results are in the HISTORY.md / README change logs) |
| generated logs, videos, previews | `data_local/outputs/real2sim/<same path as the code>` |

## Every file

<details><summary>586 files (old path -> current path)</summary>

| old | now |
|---|---|
| `(worktree) replay_check/check_close_still.py` | removed |
| `(worktree) replay_check/demo_close_height.py` | removed |
| `(worktree) replay_check/demo_dwell.py` | removed |
| `(worktree) replay_check/demo_reach.py` | removed |
| `(worktree) replay_check/dump_chunks.py` | removed |
| `(worktree) replay_check/dump_images.py` | removed |
| `(worktree) replay_check/dump_joints.py` | removed |
| `(worktree) replay_check/dump_nn.py` | removed |
| `(worktree) replay_check/eval_2k_withoutpush/jobs.txt` | removed |
| `(worktree) replay_check/eval_2k_withoutpush/launch_after_training.sh` | removed |
| `(worktree) replay_check/eval_2k_withoutpush/run_evals.sh` | removed |
| `(worktree) replay_check/launch_2k_withoutpush.sh` | removed |
| `(worktree) replay_check/offline_predict.py` | removed |
| `(worktree) replay_check/points_first25.json` | `real2sim/tasks/block_pick/experiments/cap_vs_planner/points_first25.json` |
| `(worktree) replay_check/programs/block_pick_v1_nocomp.py` | removed |
| `(worktree) replay_check/replay_check.py` | removed |
| `(worktree) replay_check/run_all.sh` | removed |
| `(worktree) replay_check/run_offline.sh` | removed |
| `(worktree) replay_check/stop_evals.sh` | removed |
| `(worktree) replay_check/stop_replay.sh` | removed |
| `(worktree) replay_check/trace_analysis.py` | removed |
| `(worktree) replay_check/trace_close.py` | removed |
| `(worktree) replay_check/trace_nn.py` | removed |
| `(worktree) replay_check/trace_series.py` | removed |
| `(worktree) replay_check/train_2k_withoutpush/dp-blockpick-2k-withoutpush-cotrain-real075.json` | `real2sim/tasks/block_pick/experiments/cap_vs_planner/train_2k_withoutpush/dp-blockpick-2k-withoutpush-cotrain-real075.json` |
| `(worktree) replay_check/train_2k_withoutpush/dp-blockpick-2k-withoutpush.json` | `real2sim/tasks/block_pick/experiments/cap_vs_planner/train_2k_withoutpush/dp-blockpick-2k-withoutpush.json` |
| `(worktree) replay_check/train_2k_withoutpush/make_configs.py` | removed |
| `(worktree) replay_check/train_2k_withoutpush/pipeline.sh` | removed |
| `(worktree) replay_check/train_2k_withoutpush/upload_when_done.sh` | removed |
| `(worktree) replay_check/train_cup2k/dp-cupbasket-cap2k.json` | `real2sim/tasks/cup_basket/experiments/cup2k_dp/dp-cupbasket-cap2k.json` |
| `(worktree) replay_check/train_cup2k/pipeline.sh` | removed |
| `(worktree) replay_check/train_cup2k/rest.txt` | removed |
| `(worktree) replay_check/train_cup2k/upload_dp_runs.py` | removed |
| `data_collection/README.md` | `real2sim/tasks/block_pick/HISTORY.md` |
| `data_collection/REAL_DATA_FINDINGS.md` | `real2sim/tasks/block_pick/REAL_DATA_FINDINGS.md` |
| `data_collection/ablation_eval/README.md` | `real2sim/experiments/ablation_eval/README.md` |
| `data_collection/ablation_eval/eval_both_when_uploaded.sh` | removed |
| `data_collection/ablation_eval/jobs.txt` | removed |
| `data_collection/ablation_eval/run_evals.sh` | removed |
| `data_collection/ablation_vp/README.md` | `real2sim/tasks/block_pick/experiments/ablation_vp/README.md` |
| `data_collection/ablation_vp/convert.sh` | removed |
| `data_collection/ablation_vp/launch.sh` | removed |
| `data_collection/ablation_vp/redo.sh` | removed |
| `data_collection/ablation_vp/run_parts.sh` | removed |
| `data_collection/ablation_vp/train/dp-blockpick-cap2k-both-dr.json` | `real2sim/tasks/block_pick/experiments/ablation_vp/train/dp-blockpick-cap2k-both-dr.json` |
| `data_collection/ablation_vp/train/dp-blockpick-cap2k-no-dr.json` | `real2sim/tasks/block_pick/experiments/ablation_vp/train/dp-blockpick-cap2k-no-dr.json` |
| `data_collection/ablation_vp/train/dp-blockpick-cap2k-physical-dr.json` | `real2sim/tasks/block_pick/experiments/ablation_vp/train/dp-blockpick-cap2k-physical-dr.json` |
| `data_collection/ablation_vp/train/dp-blockpick-cap2k-visual-dr.json` | `real2sim/tasks/block_pick/experiments/ablation_vp/train/dp-blockpick-cap2k-visual-dr.json` |
| `data_collection/ablation_vp/train/make_configs.py` | removed |
| `data_collection/ablation_vp/train/pipeline.sh` | removed |
| `data_collection/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json` | `real2sim/tasks/block_pick/experiments/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json` |
| `data_collection/ablation_vp/train/sol_upload.sh` | removed |
| `data_collection/ablation_vp/train/train_dp_sol.sbatch` | removed |
| `data_collection/ablation_vp/upload_round2.sh` | removed |
| `data_collection/analysis/compare_ik_to_real.py` | removed |
| `data_collection/analysis/compare_rollout_videos.py` | `real2sim/tools/compare_rollout_videos.py` |
| `data_collection/analysis/convert_joint_states_npz.py` | `real2sim/tasks/rod_pick/real_demos/convert_joint_states_npz.py` |
| `data_collection/analysis/dr/dr.json` | `data_local/outputs/real2sim/tasks/block_pick/analysis/dr/dr.json` |
| `data_collection/analysis/grid_rollout_video.py` | `real2sim/tools/grid_rollout_video.py` |
| `data_collection/analysis/logs/probe_push.json` | `data_local/outputs/real2sim/tasks/block_pick/analysis/logs/probe_push.json` |
| `data_collection/analysis/logs/probe_push_jitter.json` | `data_local/outputs/real2sim/tasks/block_pick/analysis/logs/probe_push_jitter.json` |
| `data_collection/analysis/logs/probe_push_x_jitter.json` | `data_local/outputs/real2sim/tasks/block_pick/analysis/logs/probe_push_x_jitter.json` |
| `data_collection/analysis/make_dr_video.py` | `real2sim/tools/make_dr_video.py` |
| `data_collection/analysis/plot_block_positions.py` | `real2sim/tools/plot_block_positions.py` |
| `data_collection/analysis/points/topdown_edge18.json` | `real2sim/tasks/block_pick/eval/points_topdown_edge18.json` |
| `data_collection/analysis/preview_board.py` | removed |
| `data_collection/analysis/preview_dr.py` | `real2sim/tasks/block_pick/preview_dr.py` |
| `data_collection/analysis/probe_push.py` | removed |
| `data_collection/analysis/probe_reach_map.py` | removed |
| `data_collection/analysis/probe_real_grasp.py` | removed |
| `data_collection/analysis/probe_scene_prims.py` | removed |
| `data_collection/analysis/probe_start_camera.py` | removed |
| `data_collection/analysis/real_grasp_poses.txt` | `real2sim/tasks/block_pick/data/real_grasp_poses.txt` |
| `data_collection/analysis/replay_front_view.py` | removed |
| `data_collection/analysis/run_probe.sh` | removed |
| `data_collection/analysis/trace_close_stats.py` | removed |
| `data_collection/arm_ik.py` | `real2sim/common/arm_ik.py` |
| `data_collection/bottle_cap/README.md` | `real2sim/tasks/bottle_cap/README.md` |
| `data_collection/bottle_cap/analysis/debug_glass.py` | removed |
| `data_collection/bottle_cap/analysis/debug_grey.py` | removed |
| `data_collection/bottle_cap/analysis/list_friction.py` | removed |
| `data_collection/bottle_cap/analysis/list_gripper_bodies.py` | removed |
| `data_collection/bottle_cap/analysis/measure_photos.py` | removed |
| `data_collection/bottle_cap/analysis/measure_shoulder.py` | removed |
| `data_collection/bottle_cap/analysis/neck_grid.py` | removed |
| `data_collection/bottle_cap/analysis/preview_lyte.py` | `real2sim/assets/bottle/preview_bottle.py` |
| `data_collection/bottle_cap/analysis/probe_bimanual.py` | removed |
| `data_collection/bottle_cap/analysis/probe_bimanual_roll.py` | removed |
| `data_collection/bottle_cap/analysis/probe_flat_search.py` | removed |
| `data_collection/bottle_cap/analysis/probe_front_pick_reach.py` | removed |
| `data_collection/bottle_cap/analysis/probe_grasp_height.py` | removed |
| `data_collection/bottle_cap/analysis/probe_grasp_twist.py` | removed |
| `data_collection/bottle_cap/analysis/probe_grip_force.py` | removed |
| `data_collection/bottle_cap/analysis/probe_low_grasp_reach.py` | removed |
| `data_collection/bottle_cap/analysis/probe_meet_search.py` | removed |
| `data_collection/bottle_cap/analysis/probe_right_yaw_map.py` | removed |
| `data_collection/bottle_cap/analysis/probe_roll_axis.py` | removed |
| `data_collection/bottle_cap/analysis/probe_screw.py` | removed |
| `data_collection/bottle_cap/analysis/probe_side_open.py` | removed |
| `data_collection/bottle_cap/analysis/probe_side_twist.py` | removed |
| `data_collection/bottle_cap/analysis/probe_straight_wrist_search.py` | removed |
| `data_collection/bottle_cap/analysis/probe_tilt_cone_reach.py` | removed |
| `data_collection/bottle_cap/analysis/probe_top_open.py` | removed |
| `data_collection/bottle_cap/analysis/video_frames.py` | `real2sim/tools/video_frames.py` |
| `data_collection/bottle_cap/assets/build_lyte_usd.py` | `real2sim/assets/bottle/build_lyte_usd.py` |
| `data_collection/bottle_cap/assets/lyte_assets.py` | `real2sim/assets/bottle/lyte_assets.py` |
| `data_collection/bottle_cap/assets/lyte_geometry.py` | `real2sim/assets/bottle/lyte_geometry.py` |
| `data_collection/bottle_cap/assets/lyte_textures.py` | `real2sim/assets/bottle/lyte_textures.py` |
| `data_collection/bottle_cap/collect_bottle_cap.py` | removed |
| `data_collection/bottle_cap/collect_open_v4.py` | `real2sim/tasks/bottle_cap/collect_open_v4.py` |
| `data_collection/bottle_cap/collect_side_open.py` | removed |
| `data_collection/bottle_cap/collect_top_open.py` | removed |
| `data_collection/bottle_cap/make_replay_upload.py` | `real2sim/tasks/bottle_cap/make_replay_upload.py` |
| `data_collection/bottle_cap/merge_sets.py` | removed |
| `data_collection/bottle_cap/programs/bottle_open_flat_v0.py` | removed |
| `data_collection/bottle_cap/screw.py` | `real2sim/assets/bottle/screw.py` |
| `data_collection/bottle_cap/train/dp-openbottle-v4-visual-dr-200.json` | `real2sim/tasks/bottle_cap/experiments/v4_dp/dp-openbottle-v4-visual-dr-200.json` |
| `data_collection/bottle_cap/train/dp-openbottle-v4-visual-dr.json` | `real2sim/tasks/bottle_cap/experiments/v4_dp/dp-openbottle-v4-visual-dr.json` |
| `data_collection/bottle_cap/train/make_config.py` | removed |
| `data_collection/bottle_cap/v4_1000/convert.sh` | removed |
| `data_collection/bottle_cap/v4_1000/launch.sh` | removed |
| `data_collection/bottle_cap/v4_1000/pause.sh` | removed |
| `data_collection/bottle_cap/v4_1000/pipeline.sh` | removed |
| `data_collection/bottle_cap/v4_1000/pipeline200.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch3.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch4.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch5.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch6.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch7.sh` | removed |
| `data_collection/bottle_cap/v4_1000/relaunch8.sh` | removed |
| `data_collection/bottle_cap/v4_1000/run_all.sh` | removed |
| `data_collection/bottle_cap/v4_1000/snap200.py` | removed |
| `data_collection/bottle_cap/v4_1000/status.sh` | removed |
| `data_collection/bottle_cap/v4_1000/train200.sh` | removed |
| `data_collection/bottle_cap/v4_1000/upload_all.sh` | removed |
| `data_collection/bottle_cap/v4_1000/upload_bottle.py` | removed |
| `data_collection/bottle_cap/v4_1000/watch.sh` | removed |
| `data_collection/can_tray/README.md` | `real2sim/tasks/can_tray/README.md` |
| `data_collection/can_tray/analysis/list_link7_prims.py` | removed |
| `data_collection/can_tray/analysis/measure_weave.py` | removed |
| `data_collection/can_tray/analysis/plot_right_reach.py` | removed |
| `data_collection/can_tray/analysis/preview_assets.py` | `real2sim/assets/objects/preview_objects.py` |
| `data_collection/can_tray/analysis/probe_gripper_geometry.py` | removed |
| `data_collection/can_tray/analysis/probe_right_reach.py` | removed |
| `data_collection/can_tray/analysis/probe_screw.py` | removed |
| `data_collection/can_tray/analysis/probe_screw_diag.py` | removed |
| `data_collection/can_tray/analysis/probe_twist_range.py` | removed |
| `data_collection/can_tray/analysis/probe_wrist_axes.py` | removed |
| `data_collection/can_tray/analysis/probe_wrist_camera_gap.py` | removed |
| `data_collection/can_tray/analysis/right_reach_block_az-10.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_block_az-10.json` |
| `data_collection/can_tray/analysis/right_reach_block_az-40.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_block_az-40.json` |
| `data_collection/can_tray/analysis/right_reach_block_az-70.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_block_az-70.json` |
| `data_collection/can_tray/analysis/right_reach_block_raw_plan.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_block_raw_plan.json` |
| `data_collection/can_tray/analysis/right_reach_free.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_free.json` |
| `data_collection/can_tray/analysis/right_reach_locked.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_locked.json` |
| `data_collection/can_tray/analysis/right_reach_raw_plan.json` | `data_local/outputs/real2sim/tasks/can_tray/analysis/right_reach_raw_plan.json` |
| `data_collection/can_tray/analysis/trace_episode.py` | `real2sim/tasks/can_tray/trace_episode.py` |
| `data_collection/can_tray/analysis/tray_in_head_view.py` | removed |
| `data_collection/can_tray/analysis/video_cap_off.py` | removed |
| `data_collection/can_tray/analysis/video_right_reach.py` | removed |
| `data_collection/can_tray/assets/assets.py` | `real2sim/assets/objects/objects.py` |
| `data_collection/can_tray/assets/build_usd.py` | `real2sim/assets/objects/build_usd.py` |
| `data_collection/can_tray/assets/geometry.py` | `real2sim/assets/objects/geometry.py` |
| `data_collection/can_tray/assets/textures.py` | `real2sim/assets/objects/textures.py` |
| `data_collection/can_tray/can_tray_config.py` | `real2sim/tasks/can_tray/can_tray_config.py` |
| `data_collection/can_tray/collect_can_tray.py` | `real2sim/tasks/can_tray/collect_can_tray.py` |
| `data_collection/can_tray/place_planner.py` | `real2sim/tasks/can_tray/place_planner.py` |
| `data_collection/can_tray/run_collect.sh` | removed |
| `data_collection/can_tray/scene_can_tray.py` | `real2sim/common/object_scene.py` |
| `data_collection/cap/README.md` | `real2sim/common/cap/README.md` |
| `data_collection/cap/__init__.py` | `real2sim/common/cap/__init__.py` |
| `data_collection/cap/collect_cap.py` | `real2sim/tasks/block_pick/collect_cap.py` |
| `data_collection/cap/compare_parity.py` | removed |
| `data_collection/cap/compare_sets.py` | removed |
| `data_collection/cap/noise.py` | `real2sim/common/cap/noise.py` |
| `data_collection/cap/program.py` | `real2sim/common/cap/program.py` |
| `data_collection/cap/programs/block_pick_retry.py` | `real2sim/tasks/block_pick/programs/block_pick_retry.py` |
| `data_collection/cap/programs/block_pick_v0.py` | `real2sim/tasks/block_pick/programs/block_pick_v0.py` |
| `data_collection/cap/programs/block_pick_v1_nocomp.py` | `real2sim/tasks/block_pick/programs/block_pick_v1_nocomp.py` |
| `data_collection/cap/run_cap.sh` | removed |
| `data_collection/cap/run_parts.sh` | removed |
| `data_collection/cap/scheduler.py` | `real2sim/common/cap/scheduler.py` |
| `data_collection/cap/skills.py` | `real2sim/common/cap/skills.py` |
| `data_collection/cap/test_skills.py` | `real2sim/tests/test_cap_skills.py` |
| `data_collection/cap/train/dp-blockpick-cap1k-dr2-statenoise.json` | `real2sim/tasks/block_pick/experiments/cap1k_dp/dp-blockpick-cap1k-dr2-statenoise.json` |
| `data_collection/cap/train/dp-blockpick-cap1k-dr2.json` | `real2sim/tasks/block_pick/experiments/cap1k_dp/dp-blockpick-cap1k-dr2.json` |
| `data_collection/cap/train/dp-blockpick-cotrain-cap1k-real075-statenoise.json` | `real2sim/tasks/block_pick/experiments/cap1k_dp/dp-blockpick-cotrain-cap1k-real075-statenoise.json` |
| `data_collection/cap/train/lab225_space.sh` | removed |
| `data_collection/cap/train/make_configs.py` | removed |
| `data_collection/cap/train/upload_when_done.sh` | removed |
| `data_collection/cap2k_dp/README.md` | `real2sim/tasks/block_pick/experiments/cap2k_dp/README.md` |
| `data_collection/cap2k_dp/dp-blockpick-cap2k-v0-cotrain-real075.json` | `real2sim/tasks/block_pick/experiments/cap2k_dp/dp-blockpick-cap2k-v0-cotrain-real075.json` |
| `data_collection/cap2k_dp/dp-blockpick-cap2k-v0.json` | `real2sim/tasks/block_pick/experiments/cap2k_dp/dp-blockpick-cap2k-v0.json` |
| `data_collection/cap2k_dp/make_configs.py` | removed |
| `data_collection/cap2k_dp/pipeline.sh` | removed |
| `data_collection/collect.py` | `real2sim/tasks/block_pick/collect.py` |
| `data_collection/collect_config.py` | `real2sim/common/collect_config.py` |
| `data_collection/cotrain_real/README.md` | `real2sim/tasks/block_pick/experiments/cotrain_real/README.md` |
| `data_collection/cotrain_real/convert_real.sh` | removed |
| `data_collection/cotrain_real/dp-blockpick-cotrain-real075-statenoise.json` | `real2sim/tasks/block_pick/experiments/cotrain_real/dp-blockpick-cotrain-real075-statenoise.json` |
| `data_collection/cotrain_real/make_config.py` | removed |
| `data_collection/cotrain_real/merge_sim_real.py` | removed |
| `data_collection/cotrain_real/real_to_sim_format.py` | removed |
| `data_collection/cup_basket/README.md` | `real2sim/tasks/cup_basket/README.md` |
| `data_collection/cup_basket/ablation_vp/README.md` | `real2sim/tasks/cup_basket/experiments/ablation_vp/README.md` |
| `data_collection/cup_basket/ablation_vp/controller.sh` | removed |
| `data_collection/cup_basket/ablation_vp/controller_priority.sh` | removed |
| `data_collection/cup_basket/ablation_vp/finalize.sh` | removed |
| `data_collection/cup_basket/ablation_vp/preview.sh` | removed |
| `data_collection/cup_basket/ablation_vp/run_parts.sh` | removed |
| `data_collection/cup_basket/ablation_vp/train/dp-cupbasket-abl-both.json` | `real2sim/tasks/cup_basket/experiments/ablation_vp/train/dp-cupbasket-abl-both.json` |
| `data_collection/cup_basket/ablation_vp/train/dp-cupbasket-abl-none.json` | `real2sim/tasks/cup_basket/experiments/ablation_vp/train/dp-cupbasket-abl-none.json` |
| `data_collection/cup_basket/ablation_vp/train/dp-cupbasket-abl-physical.json` | `real2sim/tasks/cup_basket/experiments/ablation_vp/train/dp-cupbasket-abl-physical.json` |
| `data_collection/cup_basket/ablation_vp/train/dp-cupbasket-abl-visual.json` | `real2sim/tasks/cup_basket/experiments/ablation_vp/train/dp-cupbasket-abl-visual.json` |
| `data_collection/cup_basket/ablation_vp/train/make_configs.py` | removed |
| `data_collection/cup_basket/ablation_vp/train/pipeline_set.sh` | removed |
| `data_collection/cup_basket/ablation_vp/train/pipeline_set_v2.sh` | removed |
| `data_collection/cup_basket/ablation_vp/watchdog.sh` | removed |
| `data_collection/cup_basket/ablation_vp/watchdog_v2.sh` | removed |
| `data_collection/cup_basket/analysis/arm_clearance.py` | `real2sim/common/arm_clearance.py` |
| `data_collection/cup_basket/analysis/grip_slip.py` | removed |
| `data_collection/cup_basket/analysis/penetration.py` | `real2sim/common/penetration.py` |
| `data_collection/cup_basket/analysis/probe_pads.py` | removed |
| `data_collection/cup_basket/analysis/real_key_poses.json` | `real2sim/tasks/cup_basket/data/real_key_poses.json` |
| `data_collection/cup_basket/analysis/real_key_poses.py` | `real2sim/tasks/cup_basket/data/real_key_poses.py` |
| `data_collection/cup_basket/analysis/real_positions.json` | `real2sim/tasks/cup_basket/data/real_positions.json` |
| `data_collection/cup_basket/collect2k/README.md` | `real2sim/tasks/cup_basket/experiments/collect2k/README.md` |
| `data_collection/cup_basket/collect2k/progress.sh` | removed |
| `data_collection/cup_basket/collect2k/run_parts.sh` | removed |
| `data_collection/cup_basket/collect2k/watch_topup.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/convert_rolling.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/dp-cupbasket-cap2k-plus-v6early.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/dp-cupbasket-cap2k-plus-v6early.json` |
| `data_collection/cup_basket/collect2k_v6/dp-cupbasket-v6-2k-cotrain-real075-rstate070.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/dp-cupbasket-v6-2k-cotrain-real075-rstate070.json` |
| `data_collection/cup_basket/collect2k_v6/dp-cupbasket-v6-2k-cotrain-real075.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/dp-cupbasket-v6-2k-cotrain-real075.json` |
| `data_collection/cup_basket/collect2k_v6/dp-cupbasket-v6-2k-rstate070.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/dp-cupbasket-v6-2k-rstate070.json` |
| `data_collection/cup_basket/collect2k_v6/dp-cupbasket-v6-2k.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/dp-cupbasket-v6-2k.json` |
| `data_collection/cup_basket/collect2k_v6/lab225_rstate070.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/lab225_v6_2k.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/make_configs.py` | removed |
| `data_collection/cup_basket/collect2k_v6/patch_state_grip.py` | removed |
| `data_collection/cup_basket/collect2k_v6/pipeline.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/pipeline_local.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/pipeline_quick.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/progress.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/run_parts.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/sol/dp-cupbasket-v6early-675-rstate070.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/sol/dp-cupbasket-v6early-675-rstate070.json` |
| `data_collection/cup_basket/collect2k_v6/sol/dp-cupbasket-v6early-675.json` | `real2sim/tasks/cup_basket/experiments/collect2k_v6/sol/dp-cupbasket-v6early-675.json` |
| `data_collection/cup_basket/collect2k_v6/sol/launch_sol.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/sol/launch_sol_rstate070.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/upload_dp_runs.py` | removed |
| `data_collection/cup_basket/collect2k_v6/watch_local.sh` | removed |
| `data_collection/cup_basket/collect2k_v6/watch_topup.sh` | removed |
| `data_collection/cup_basket/collect_cup_basket.py` | `real2sim/tasks/cup_basket/collect_cup_basket.py` |
| `data_collection/cup_basket/cup1k_dp/README.md` | `real2sim/tasks/cup_basket/experiments/cup1k_dp/README.md` |
| `data_collection/cup_basket/cup1k_dp/dp-cupbasket-cap1k-cotrain-real075.json` | `real2sim/tasks/cup_basket/experiments/cup1k_dp/dp-cupbasket-cap1k-cotrain-real075.json` |
| `data_collection/cup_basket/cup1k_dp/dp-cupbasket-cap1k.json` | `real2sim/tasks/cup_basket/experiments/cup1k_dp/dp-cupbasket-cap1k.json` |
| `data_collection/cup_basket/cup1k_dp/make_configs.py` | removed |
| `data_collection/cup_basket/cup1k_dp/parts.txt` | removed |
| `data_collection/cup_basket/cup1k_dp/pipeline.sh` | removed |
| `data_collection/cup_basket/cup1k_dp/sol/launch_sol.sh` | removed |
| `data_collection/cup_basket/cup1k_dp/sol/train_dp_hbenamor.sbatch` | removed |
| `data_collection/cup_basket/cup_basket_config.py` | `real2sim/tasks/cup_basket/cup_basket_config.py` |
| `data_collection/cup_basket/cup_planner.py` | `real2sim/tasks/cup_basket/cup_planner.py` |
| `data_collection/cup_basket/eval/README.md` | `real2sim/tasks/cup_basket/eval/README.md` |
| `data_collection/cup_basket/eval/layouts100.json` | `real2sim/tasks/cup_basket/eval/layouts100.json` |
| `data_collection/cup_basket/eval/make_layouts.py` | `real2sim/tasks/cup_basket/eval/make_layouts.py` |
| `data_collection/cup_basket/eval/rescore.py` | `real2sim/tasks/cup_basket/eval/rescore.py` |
| `data_collection/cup_basket/eval/rollout_cup.py` | `real2sim/tasks/cup_basket/eval/rollout_cup.py` |
| `data_collection/cup_basket/eval/run_eval.sh` | removed |
| `data_collection/cup_basket/preview_scene.py` | `real2sim/tasks/cup_basket/preview_scene.py` |
| `data_collection/cup_basket/preview_scene_layout.py` | `real2sim/tasks/cup_basket/preview_scene_layout.py` |
| `data_collection/cup_basket/programs/cup_handover_v0.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v1.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v2.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v3.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v4.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v5.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v6.py` | `real2sim/tasks/cup_basket/programs/cup_handover_v6.py` |
| `data_collection/cup_basket/programs/cup_handover_v7.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v8.py` | removed |
| `data_collection/cup_basket/programs/cup_handover_v9.py` | removed |
| `data_collection/cup_basket/programs/probe_handover.py` | removed |
| `data_collection/cup_basket/programs/probe_pinch.py` | removed |
| `data_collection/cup_basket/run_cup.sh` | removed |
| `data_collection/cup_basket/scene_cup_basket.py` | `real2sim/tasks/cup_basket/scene_cup_basket.py` |
| `data_collection/cup_basket/visual10k_wide/README.md` | `real2sim/tasks/cup_basket/experiments/visual10k_wide/README.md` |
| `data_collection/cup_basket/visual10k_wide/basket_edges.py` | removed |
| `data_collection/cup_basket/visual10k_wide/chunk_pipeline.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/chunks.py` | removed |
| `data_collection/cup_basket/visual10k_wide/controller.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/draw_layout.py` | removed |
| `data_collection/cup_basket/visual10k_wide/gpu45_waiter.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/head_new/head_camera.json` | `real2sim/tasks/cup_basket/experiments/visual10k_wide/head_new/head_camera.json` |
| `data_collection/cup_basket/visual10k_wide/head_new/layouts.json` | `real2sim/tasks/cup_basket/experiments/visual10k_wide/head_new/layouts.json` |
| `data_collection/cup_basket/visual10k_wide/head_new/names.json` | `real2sim/tasks/cup_basket/experiments/visual10k_wide/head_new/names.json` |
| `data_collection/cup_basket/visual10k_wide/head_view.py` | removed |
| `data_collection/cup_basket/visual10k_wide/probe_parts.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/probe_stats.py` | removed |
| `data_collection/cup_basket/visual10k_wide/proposed_layout.json` | `real2sim/tasks/cup_basket/experiments/visual10k_wide/proposed_layout.json` |
| `data_collection/cup_basket/visual10k_wide/run_parts.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/shade_regions.py` | removed |
| `data_collection/cup_basket/visual10k_wide/upload_vw.py` | removed |
| `data_collection/cup_basket/visual10k_wide/visibility.py` | removed |
| `data_collection/cup_basket/visual10k_wide/watchdog.sh` | removed |
| `data_collection/cup_basket/visual10k_wide/yaw_effect.py` | removed |
| `data_collection/cup_basket/visual_wide_train/README.md` | `real2sim/tasks/cup_basket/experiments/visual_wide_train/README.md` |
| `data_collection/cup_basket/visual_wide_train/build_datasets.sh` | removed |
| `data_collection/cup_basket/visual_wide_train/dp-cupbasket-visual-8k.json` | `real2sim/tasks/cup_basket/experiments/visual_wide_train/dp-cupbasket-visual-8k.json` |
| `data_collection/cup_basket/visual_wide_train/dp-cupbasket-visual-wide-500.json` | `real2sim/tasks/cup_basket/experiments/visual_wide_train/dp-cupbasket-visual-wide-500.json` |
| `data_collection/cup_basket/visual_wide_train/episodes_500.json` | `real2sim/tasks/cup_basket/experiments/visual_wide_train/episodes_500.json` |
| `data_collection/cup_basket/visual_wide_train/make_configs.py` | removed |
| `data_collection/cup_basket/visual_wide_train/make_subset.py` | removed |
| `data_collection/cup_basket/visual_wide_train/pipeline.sh` | removed |
| `data_collection/cup_basket/visual_wide_train/upload_vwt.py` | removed |
| `data_collection/demo_modality/README.md` | `real2sim/tasks/block_pick/experiments/demo_modality/README.md` |
| `data_collection/dr2/README.md` | `real2sim/common/randomization/README.md` |
| `data_collection/dr2/check_preview.py` | removed |
| `data_collection/dr2/dr2_config.py` | `real2sim/common/randomization/dr2_config.py` |
| `data_collection/dr2/make_clips.sh` | removed |
| `data_collection/dr2/motion_noise.py` | `real2sim/common/randomization/motion_noise.py` |
| `data_collection/dr2/spot_lights.py` | `real2sim/common/randomization/spot_lights.py` |
| `data_collection/dr2/start_pose.py` | `real2sim/common/randomization/start_pose.py` |
| `data_collection/dr_collage/frames/all_info.json` | `reports/dr_collage/frames/all_info.json` |
| `data_collection/dr_collage/frames/lights_info.json` | `reports/dr_collage/frames/lights_info.json` |
| `data_collection/dr_collage/frames/nominal_info.json` | `reports/dr_collage/frames/nominal_info.json` |
| `data_collection/dr_collage/frames/surroundings_info.json` | `reports/dr_collage/frames/surroundings_info.json` |
| `data_collection/dr_collage/frames/table_info.json` | `reports/dr_collage/frames/table_info.json` |
| `data_collection/dr_collage/make_collage.py` | `reports/dr_collage/make_collage.py` |
| `data_collection/dr_collage/render_dr_factors.py` | `reports/dr_collage/render_dr_factors.py` |
| `data_collection/dr_train/README.md` | `real2sim/tasks/block_pick/experiments/dr_train/README.md` |
| `data_collection/dr_train/run_evals_AB.sh` | removed |
| `data_collection/dr_train/run_evals_dr.sh` | removed |
| `data_collection/dr_train/run_evals_rest.sh` | removed |
| `data_collection/dr_train/run_evals_wrist_box3.sh` | removed |
| `data_collection/dr_train/run_pipeline.sh` | removed |
| `data_collection/dr_train/train_config_dr_3cam.json` | `real2sim/tasks/block_pick/experiments/dr_train/train_config_dr_3cam.json` |
| `data_collection/dr_train/train_config_topdown_dr_3cam.json` | `real2sim/tasks/block_pick/experiments/dr_train/train_config_topdown_dr_3cam.json` |
| `data_collection/drawer_unit/README.md` | `real2sim/assets/drawer_unit/README.md` |
| `data_collection/drawer_unit/analysis/preview_drawer.py` | `real2sim/assets/drawer_unit/preview_drawer.py` |
| `data_collection/drawer_unit/analysis/video_drawer.py` | `real2sim/assets/drawer_unit/video_drawer.py` |
| `data_collection/drawer_unit/assets/build_drawer_usd.py` | `real2sim/assets/drawer_unit/build_drawer_usd.py` |
| `data_collection/drawer_unit/assets/drawer_assets.py` | `real2sim/assets/drawer_unit/drawer_assets.py` |
| `data_collection/drawer_unit/assets/drawer_textures.py` | `real2sim/assets/drawer_unit/drawer_textures.py` |
| `data_collection/dustbin/README.md` | `real2sim/assets/dustbin/README.md` |
| `data_collection/dustbin/analysis/video_dustbin.py` | `real2sim/assets/dustbin/video_dustbin.py` |
| `data_collection/dustbin/assets/build_dustbin_usd.py` | `real2sim/assets/dustbin/build_dustbin_usd.py` |
| `data_collection/dustbin/assets/dustbin_assets.py` | `real2sim/assets/dustbin/dustbin_assets.py` |
| `data_collection/evals_1103/README.md` | `real2sim/tasks/block_pick/experiments/evals_1103/README.md` |
| `data_collection/evals_1103/jobs.txt` | removed |
| `data_collection/evals_1103/launch_after_collection.sh` | removed |
| `data_collection/evals_1103/points_region100.json` | `real2sim/tasks/block_pick/experiments/evals_1103/points_region100.json` |
| `data_collection/evals_1103/points_region100_yaw45.json` | `real2sim/tasks/block_pick/eval/points_region100_yaw45.json` |
| `data_collection/evals_1103/redo.txt` | removed |
| `data_collection/evals_1103/run_evals.sh` | removed |
| `data_collection/export_robotis_mcap.py` | `real2sim/tools/export_robotis_mcap.py` |
| `data_collection/front_view/collect_cup_front.py` | removed |
| `data_collection/front_view/render_front.py` | removed |
| `data_collection/front_view/sg2_prims.txt` | removed |
| `data_collection/grasp_planner.py` | `real2sim/common/grasp_planner.py` |
| `data_collection/groot/README.md` | `real2sim/infra/groot/README.md` |
| `data_collection/groot/ffw_bg2_pick_cube_3cam_config.py` | `real2sim/infra/groot/ffw_bg2_pick_cube_3cam_config.py` |
| `data_collection/groot/groot_server.py` | `real2sim/infra/groot/groot_server.py` |
| `data_collection/groot/modality.json` | `real2sim/infra/groot/modality.json` |
| `data_collection/groot/run_smoke.sh` | `real2sim/infra/groot/run_smoke.sh` |
| `data_collection/groot/sol/build_flash_attn.sbatch` | `real2sim/infra/groot/sol/build_flash_attn.sbatch` |
| `data_collection/groot/sol/smoke.sbatch` | `real2sim/infra/groot/sol/smoke.sbatch` |
| `data_collection/groot/sol/train_dr.sbatch` | `real2sim/infra/groot/sol/train_dr.sbatch` |
| `data_collection/groot/sol/train_groot.sbatch` | `real2sim/infra/groot/sol/train_groot.sbatch` |
| `data_collection/groot/state_noise_hook.patch` | `real2sim/infra/groot/state_noise_hook.patch` |
| `data_collection/groot/train_groot_topdown.sh` | `real2sim/infra/groot/train_groot_topdown.sh` |
| `data_collection/head_cam_region/README.md` | `reports/head_cam_region/README.md` |
| `data_collection/head_cam_region/draw_missing.py` | `reports/head_cam_region/draw_missing.py` |
| `data_collection/head_cam_region/draw_region.py` | `reports/head_cam_region/draw_region.py` |
| `data_collection/head_cam_region/homography_table_xy_to_head_px.txt` | `reports/head_cam_region/homography_table_xy_to_head_px.txt` |
| `data_collection/hf_datasets/README.md` | `real2sim/infra/hf/README.md` |
| `data_collection/hf_datasets/delete_verified_raw.py` | `real2sim/infra/hf/delete_verified_raw.py` |
| `data_collection/hf_datasets/upload_and_clear.sh` | `real2sim/infra/hf/upload_and_clear.sh` |
| `data_collection/hf_datasets/upload_datasets.py` | `real2sim/infra/hf/upload_datasets.py` |
| `data_collection/hf_datasets/upload_everything.sh` | `real2sim/infra/hf/upload_everything.sh` |
| `data_collection/hf_datasets/upload_raw.py` | `real2sim/infra/hf/upload_raw.py` |
| `data_collection/hole_block.py` | `real2sim/assets/objects/hole_block.py` |
| `data_collection/hole_block_mesh.py` | `real2sim/assets/objects/hole_block_mesh.py` |
| `data_collection/inspect_episodes.py` | `real2sim/tools/inspect_episodes.py` |
| `data_collection/make_preview.sh` | `real2sim/tools/make_preview.sh` |
| `data_collection/make_strips.sh` | `real2sim/tools/make_strips.sh` |
| `data_collection/merge_sets.py` | `real2sim/tools/merge_sets.py` |
| `data_collection/pipeline_2026-10-30.sh` | removed |
| `data_collection/pipeline_2026-10-30_D.sh` | removed |
| `data_collection/pipeline_2026-10-30_E.sh` | removed |
| `data_collection/real_align/compare_real_sim.py` | `reports/real_align/compare_real_sim.py` |
| `data_collection/real_align/make_montage.py` | `reports/real_align/make_montage.py` |
| `data_collection/real_align/out/compare.txt` | `reports/real_align/out/compare.txt` |
| `data_collection/real_align/out/head_cam_scan.json` | `reports/real_align/out/head_cam_scan.json` |
| `data_collection/real_align/out/head_cam_scan.txt` | `reports/real_align/out/head_cam_scan.txt` |
| `data_collection/real_align/out/stats.json` | `reports/real_align/out/stats.json` |
| `data_collection/real_align/scan_head_cam.py` | `reports/real_align/scan_head_cam.py` |
| `data_collection/real_gripper/FFW_BG2_rev1_pads.usda` | `real2sim/assets/real_gripper/FFW_BG2_rev1_pads.usda` |
| `data_collection/real_gripper/FFW_SG2_rev1_pads.usda` | `real2sim/assets/real_gripper/FFW_SG2_rev1_pads.usda` |
| `data_collection/real_gripper/FFW_SG2_rigid_mimic.usda` | `real2sim/assets/real_gripper/FFW_SG2_rigid_mimic.usda` |
| `data_collection/real_gripper/README.md` | `real2sim/assets/real_gripper/README.md` |
| `data_collection/real_gripper/analysis/calibrate_wrist_cam.py` | `real2sim/assets/real_gripper/calibration/calibrate_wrist_cam.py` |
| `data_collection/real_gripper/analysis/dump_usd_gripper_meshes.py` | removed |
| `data_collection/real_gripper/analysis/grasp_orientation.py` | removed |
| `data_collection/real_gripper/analysis/overlay_drawing.py` | removed |
| `data_collection/real_gripper/analysis/photo_compare.py` | `real2sim/assets/real_gripper/calibration/photo_compare.py` |
| `data_collection/real_gripper/analysis/probe_finger_collision.py` | removed |
| `data_collection/real_gripper/analysis/probe_usd_layout.py` | removed |
| `data_collection/real_gripper/analysis/probe_wrist_fk.py` | removed |
| `data_collection/real_gripper/analysis/real_start_poses.json` | `real2sim/assets/real_gripper/calibration/real_start_poses.json` |
| `data_collection/real_gripper/analysis/real_wrist_survey/survey.json` | `real2sim/assets/real_gripper/calibration/real_wrist_survey/survey.json` |
| `data_collection/real_gripper/analysis/survey_real_wrist.py` | `real2sim/assets/real_gripper/calibration/survey_real_wrist.py` |
| `data_collection/real_gripper/analysis/urdf_fk.py` | `real2sim/assets/real_gripper/urdf_fk.py` |
| `data_collection/real_gripper/analysis/wrist_calib/left.json` | `real2sim/assets/real_gripper/wrist_calib/left.json` |
| `data_collection/real_gripper/analysis/wrist_calib/right.json` | `real2sim/assets/real_gripper/wrist_calib/right.json` |
| `data_collection/real_gripper/analysis/wrist_fk_configs.json` | `real2sim/assets/real_gripper/calibration/wrist_fk_configs.json` |
| `data_collection/real_gripper/analysis/wrist_fk_urdf.json` | `real2sim/assets/real_gripper/calibration/wrist_fk_urdf.json` |
| `data_collection/real_gripper/cad/FFW_SG2_cad_gripper.usda` | `real2sim/assets/real_gripper/cad/FFW_SG2_cad_gripper.usda` |
| `data_collection/real_gripper/cad/make_cad_layer.py` | `real2sim/assets/real_gripper/cad/make_cad_layer.py` |
| `data_collection/real_gripper/cad/probe_mimic_joints.py` | removed |
| `data_collection/real_gripper/cad/probe_right_cam.py` | removed |
| `data_collection/real_gripper/cad/probe_sg2_gripper_prims.py` | removed |
| `data_collection/real_gripper/cad/rh_p12_rn_cad.usda` | `real2sim/assets/real_gripper/cad/rh_p12_rn_cad.usda` |
| `data_collection/real_gripper/cad/step_meshes/parts.json` | `real2sim/assets/real_gripper/cad/step_meshes/parts.json` |
| `data_collection/real_gripper/cad/step_to_meshes.py` | `real2sim/assets/real_gripper/cad/step_to_meshes.py` |
| `data_collection/real_gripper/compose_photos.py` | `real2sim/assets/real_gripper/compose_photos.py` |
| `data_collection/real_gripper/compose_preview.py` | `real2sim/assets/real_gripper/compose_preview.py` |
| `data_collection/real_gripper/make_pad_layer.py` | `real2sim/assets/real_gripper/make_pad_layer.py` |
| `data_collection/real_gripper/photo_shoot.py` | `real2sim/assets/real_gripper/photo_shoot.py` |
| `data_collection/real_gripper/photos/cameras.json` | `real2sim/assets/real_gripper/photos/cameras.json` |
| `data_collection/real_gripper/preview/bg2/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/bg2/tips.json` |
| `data_collection/real_gripper/preview/sg2_cad_calib/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_cad_calib/tips.json` |
| `data_collection/real_gripper/preview/sg2_cad_calib2/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_cad_calib2/tips.json` |
| `data_collection/real_gripper/preview/sg2_cad_calib_88deg/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_cad_calib_88deg/tips.json` |
| `data_collection/real_gripper/preview/sg2_cad_robotis_cam/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_cad_robotis_cam/tips.json` |
| `data_collection/real_gripper/preview/sg2_pads_29in/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_pads_29in/tips.json` |
| `data_collection/real_gripper/preview/sg2_yaw-2.5/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_yaw-2.5/tips.json` |
| `data_collection/real_gripper/preview/sg2_yaw0/tips.json` | `data_local/outputs/real2sim/assets/real_gripper/preview/sg2_yaw0/tips.json` |
| `data_collection/real_gripper/preview_real_gripper.py` | `real2sim/assets/real_gripper/preview_real_gripper.py` |
| `data_collection/real_gripper/rollouts/bg2_old_seed0/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/bg2_old_seed0/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/bg2_old_seed0/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/bg2_old_seed0/start_state.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed0/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed0/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed0/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed0/start_state.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed1/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed1/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed1/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed1/start_state.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed2/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed2/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed2/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed2/start_state.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed3/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed3/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed3/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed3/start_state.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed4/rollout_summary.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed4/rollout_summary.json` |
| `data_collection/real_gripper/rollouts/cylinder_left_seed4/start_state.json` | `data_local/outputs/real2sim/assets/real_gripper/rollouts/cylinder_left_seed4/start_state.json` |
| `data_collection/real_only_dp/README.md` | `real2sim/experiments/real_only_dp/README.md` |
| `data_collection/real_only_dp/convert_cup.sh` | removed |
| `data_collection/real_only_dp/dp-blockpick-real.json` | `real2sim/experiments/real_only_dp/dp-blockpick-real.json` |
| `data_collection/real_only_dp/dp-cupbasket-real.json` | `real2sim/experiments/real_only_dp/dp-cupbasket-real.json` |
| `data_collection/real_only_dp/launch_and_upload.sh` | removed |
| `data_collection/real_only_dp/make_configs.py` | removed |
| `data_collection/recorder.py` | `real2sim/common/recorder.py` |
| `data_collection/region10k/README.md` | `real2sim/tasks/block_pick/experiments/region10k/README.md` |
| `data_collection/region10k/convert_rolling.sh` | removed |
| `data_collection/region10k/convert_rolling_v2.sh` | removed |
| `data_collection/region10k/convert_rolling_v3.sh` | removed |
| `data_collection/region10k/eval/README.md` | `real2sim/tasks/block_pick/experiments/region10k/eval/README.md` |
| `data_collection/region10k/eval/analyse.py` | removed |
| `data_collection/region10k/eval/jobs.txt` | removed |
| `data_collection/region10k/eval/make_points.py` | removed |
| `data_collection/region10k/eval/points_region100.json` | `real2sim/tasks/block_pick/eval/points_region100.json` |
| `data_collection/region10k/eval/points_smoke10.json` | `real2sim/tasks/block_pick/eval/points_smoke10.json` |
| `data_collection/region10k/eval/run_evals.sh` | removed |
| `data_collection/region10k/eval/upload_eval.py` | removed |
| `data_collection/region10k/make_front5.py` | removed |
| `data_collection/region10k/merge_parts.py` | removed |
| `data_collection/region10k/run_parts.sh` | removed |
| `data_collection/region10k/sol/collect_part.sbatch` | removed |
| `data_collection/region10k/train/README.md` | `real2sim/tasks/block_pick/experiments/region10k/train/README.md` |
| `data_collection/region10k/train/dp-blockpick-fullregion-dr2-statenoise.json` | `real2sim/tasks/block_pick/experiments/region10k/train/dp-blockpick-fullregion-dr2-statenoise.json` |
| `data_collection/region10k/train/dp-blockpick-fullregion-dr2.json` | `real2sim/tasks/block_pick/experiments/region10k/train/dp-blockpick-fullregion-dr2.json` |
| `data_collection/region10k/train/prune_optimizer.sh` | removed |
| `data_collection/region10k/train/upload_dp_runs.py` | removed |
| `data_collection/region10k/videos/front5/list.txt` | removed |
| `data_collection/regiondr10k/README.md` | `real2sim/tasks/block_pick/experiments/regiondr10k/README.md` |
| `data_collection/regiondr10k/add_after_training.sh` | removed |
| `data_collection/regiondr10k/convert_rolling_prune.sh` | removed |
| `data_collection/regiondr10k/eval/README.md` | `real2sim/tasks/block_pick/experiments/regiondr10k/eval/README.md` |
| `data_collection/regiondr10k/eval/cleanup_after.sh` | removed |
| `data_collection/regiondr10k/eval/jobs.txt` | removed |
| `data_collection/regiondr10k/eval/launch_when_downloaded.sh` | removed |
| `data_collection/regiondr10k/eval/run_evals.sh` | removed |
| `data_collection/regiondr10k/run_redo.sh` | removed |
| `data_collection/regiondr10k/sub500/dp-blockpick-regiondr500-dr-dr2-statenoise.json` | `real2sim/tasks/block_pick/experiments/regiondr10k/sub500/dp-blockpick-regiondr500-dr-dr2-statenoise.json` |
| `data_collection/regiondr10k/sub500/episodes.json` | `real2sim/tasks/block_pick/experiments/regiondr10k/sub500/episodes.json` |
| `data_collection/regiondr10k/sub500/make_subset.py` | removed |
| `data_collection/regiondr10k/sub500/prune_local.sh` | removed |
| `data_collection/regiondr10k/train/README.md` | `real2sim/tasks/block_pick/experiments/regiondr10k/train/README.md` |
| `data_collection/regiondr10k/train/dp-blockpick-cotrain-dr-real075-statenoise.json` | `real2sim/tasks/block_pick/experiments/regiondr10k/train/dp-blockpick-cotrain-dr-real075-statenoise.json` |
| `data_collection/regiondr10k/train/dp-blockpick-fullregion-dr-dr2-statenoise.json` | `real2sim/tasks/block_pick/experiments/regiondr10k/train/dp-blockpick-fullregion-dr-dr2-statenoise.json` |
| `data_collection/regiondr10k/train/dp-blockpick-fullregion-dr-dr2.json` | `real2sim/tasks/block_pick/experiments/regiondr10k/train/dp-blockpick-fullregion-dr-dr2.json` |
| `data_collection/regiondr10k/train/make_configs.py` | removed |
| `data_collection/regiondr10k/train/prune_optimizer.sh` | removed |
| `data_collection/regiondr10k/train/upload_when_done.sh` | removed |
| `data_collection/regiondr10k/watchdog.sh` | removed |
| `data_collection/rollout_policy.py` | `real2sim/tasks/block_pick/eval/rollout_policy.py` |
| `data_collection/run_collect.sh` | removed |
| `data_collection/run_rollout.sh` | removed |
| `data_collection/sampling.py` | `real2sim/common/sampling.py` |
| `data_collection/scene.py` | `real2sim/common/scene.py` |
| `data_collection/scene_rand.py` | `real2sim/common/randomization/scene_rand.py` |
| `data_collection/sol_dp/README.md` | `real2sim/infra/sol/dp/README.md` |
| `data_collection/sol_dp/build_dp_env.sbatch` | `real2sim/infra/sol/dp/build_dp_env.sbatch` |
| `data_collection/sol_dp/configs/dr_hvy_sn1.json` | `real2sim/infra/sol/dp/configs/dr_hvy_sn1.json` |
| `data_collection/sol_dp/configs/dr_noaug_sn1.json` | `real2sim/infra/sol/dp/configs/dr_noaug_sn1.json` |
| `data_collection/sol_dp/configs/reg_hvy.json` | `real2sim/infra/sol/dp/configs/reg_hvy.json` |
| `data_collection/sol_dp/configs/reg_hvy_sn1.json` | `real2sim/infra/sol/dp/configs/reg_hvy_sn1.json` |
| `data_collection/sol_dp/configs/rt_hvy_sn1.json` | `real2sim/infra/sol/dp/configs/rt_hvy_sn1.json` |
| `data_collection/sol_dp/configs/rt_noaug.json` | `real2sim/infra/sol/dp/configs/rt_noaug.json` |
| `data_collection/sol_dp/hf_collections.py` | `real2sim/infra/hf/hf_collections.py` |
| `data_collection/sol_dp/make_sol_configs.py` | `real2sim/infra/sol/dp/make_sol_configs.py` |
| `data_collection/sol_dp/train_dp.sbatch` | `real2sim/infra/sol/dp/train_dp.sbatch` |
| `data_collection/sol_dp/train_dp_a100.sbatch` | `real2sim/infra/sol/dp/train_dp_a100.sbatch` |
| `data_collection/sol_dp/upload_completed_runs.py` | `real2sim/infra/sol/dp/upload_completed_runs.py` |
| `data_collection/sol_newton/README.md` | `real2sim/infra/sol/newton/README.md` |
| `data_collection/sol_newton/il3.sh` | `real2sim/infra/sol/newton/il3.sh` |
| `data_collection/sol_newton/smoke_newton.py` | `real2sim/infra/sol/newton/smoke_newton.py` |
| `data_collection/sol_newton/smoke_newton.sbatch` | `real2sim/infra/sol/newton/smoke_newton.sbatch` |
| `data_collection/state_noise/README.md` | `real2sim/tasks/block_pick/experiments/state_noise/README.md` |
| `data_collection/state_noise/check_augment.py` | removed |
| `data_collection/state_noise/fork.patch` | `real2sim/infra/lerobot-cyclo-fork.patch` |
| `data_collection/state_noise/make_configs.py` | removed |
| `data_collection/state_noise/run_train.sh` | removed |
| `data_collection/state_noise/train_config_A.json` | `real2sim/tasks/block_pick/experiments/state_noise/train_config_A.json` |
| `data_collection/state_noise/train_config_B.json` | `real2sim/tasks/block_pick/experiments/state_noise/train_config_B.json` |
| `data_collection/surroundings/README.md` | `real2sim/assets/surroundings/README.md` |
| `data_collection/surroundings/backdrop.py` | `real2sim/assets/surroundings/backdrop.py` |
| `data_collection/surroundings/bake_backdrops.py` | `real2sim/assets/surroundings/bake_backdrops.py` |
| `data_collection/surroundings/extract_backgrounds.py` | `real2sim/assets/surroundings/extract_backgrounds.py` |
| `data_collection/surroundings/fetch_textures.py` | `real2sim/assets/surroundings/fetch_textures.py` |
| `data_collection/surroundings/fit_tone_lut.py` | `real2sim/assets/surroundings/fit_tone_lut.py` |
| `data_collection/surroundings/geometry.py` | `real2sim/assets/surroundings/geometry.py` |
| `data_collection/surroundings/head_camera.json` | `real2sim/assets/surroundings/head_camera.json` |
| `data_collection/surroundings/materials.py` | `real2sim/assets/surroundings/materials.py` |
| `data_collection/surroundings/preview/stats.json` | `real2sim/assets/surroundings/preview/stats.json` |
| `data_collection/surroundings/preview_backdrop.py` | `real2sim/assets/surroundings/preview_backdrop.py` |
| `data_collection/surroundings/probe_head_pose.py` | `real2sim/assets/surroundings/probe_head_pose.py` |
| `data_collection/surroundings/tone_lut.json` | `real2sim/assets/surroundings/tone_lut.json` |
| `data_collection/to_lerobot.py` | `real2sim/tools/to_lerobot.py` |
| `data_collection/train_config_pick_cube_250_board_3cam_heavyaug.json` | `real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_250_board_3cam_heavyaug.json` |
| `data_collection/train_config_pick_cube_250_board_wrist_heavyaug.json` | `real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_250_board_wrist_heavyaug.json` |
| `data_collection/train_config_pick_cube_leftcam_heavyaug.json` | `real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_leftcam_heavyaug.json` |
| `data_collection/train_config_pick_cube_topdown_500_3cam_heavyaug.json` | `real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_topdown_500_3cam_heavyaug.json` |
| `data_collection/train_config_pick_cube_topdown_rt_3cam_heavyaug.json` | `real2sim/tasks/block_pick/experiments/first_dps/train_config_pick_cube_topdown_rt_3cam_heavyaug.json` |
| `data_collection/yaw45_dp/README.md` | `real2sim/tasks/block_pick/experiments/yaw45_dp/README.md` |
| `data_collection/yaw45_dp/dp-blockpick-yaw45-2k-cotrain-real075.json` | `real2sim/tasks/block_pick/experiments/yaw45_dp/dp-blockpick-yaw45-2k-cotrain-real075.json` |
| `data_collection/yaw45_dp/dp-blockpick-yaw45-2k.json` | `real2sim/tasks/block_pick/experiments/yaw45_dp/dp-blockpick-yaw45-2k.json` |
| `data_collection/yaw45_dp/launch_and_upload.sh` | removed |
| `data_collection/yaw45_dp/make_configs.py` | removed |
| `rollouts/launch_id_ood.sh` | removed |
| `rollouts/launch_right_arm.sh` | removed |
| `rollouts/launch_right_arm_realstart.sh` | removed |
| `rollouts/rollout_video.sh` | removed |
| `scripts/scripts/README.md` | `real2sim/tasks/rod_pick/README.md` |
| `scripts/scripts/dsrl/golden_ticket_search.py` | `real2sim/tasks/rod_pick/dsrl/golden_ticket_search.py` |
| `scripts/scripts/dsrl/measure_noise_control.py` | `real2sim/tasks/rod_pick/dsrl/measure_noise_control.py` |
| `scripts/scripts/dsrl/measure_noise_param.py` | `real2sim/tasks/rod_pick/dsrl/measure_noise_param.py` |
| `scripts/scripts/dsrl/train_dsrl.py` | `real2sim/tasks/rod_pick/dsrl/train_dsrl.py` |
| `scripts/scripts/lib/diffusion_policy_model.py` | `real2sim/common/policy/diffusion_model.py` |
| `scripts/scripts/lib/dsrl_env.py` | split: `real2sim/common/env.py` + `real2sim/tasks/rod_pick/env.py` |
| `scripts/scripts/lib/dsrl_policy.py` | split: `real2sim/common/policy/sampler.py` + `real2sim/tasks/rod_pick/dsrl/sac.py` |
| `scripts/scripts/lib/sim_cameras.py` | `real2sim/common/cameras.py` |
| `scripts/scripts/real_demos/align_rod_to_real.py` | `real2sim/tasks/rod_pick/real_demos/align_rod_to_real.py` |
| `scripts/scripts/real_demos/extract_episode.py` | `real2sim/tasks/rod_pick/real_demos/extract_episode.py` |
| `scripts/scripts/real_demos/extract_joint_states.py` | `real2sim/tasks/rod_pick/real_demos/extract_joint_states.py` |
| `scripts/scripts/real_demos/replay_episode.py` | `real2sim/tasks/rod_pick/real_demos/replay_episode.py` |
| `scripts/scripts/real_demos/run_rod_alignment.sh` | `real2sim/tasks/rod_pick/real_demos/run_rod_alignment.sh` |
| `scripts/scripts/rollout/eval_batched.py` | `real2sim/tasks/rod_pick/rollout/eval_batched.py` |
| `scripts/scripts/rollout/eval_policy_on_real.py` | `real2sim/tasks/rod_pick/rollout/eval_policy_on_real.py` |
| `scripts/scripts/rollout/make_mixed_rod_poses.py` | `real2sim/tasks/rod_pick/rollout/make_mixed_rod_poses.py` |
| `scripts/scripts/rollout/make_ood_rod_poses.py` | `real2sim/tasks/rod_pick/rollout/make_ood_rod_poses.py` |
| `scripts/scripts/rollout/probe_first_chunk.py` | `real2sim/tasks/rod_pick/rollout/probe_first_chunk.py` |
| `scripts/scripts/rollout/rollout_diffusion_policy.py` | `real2sim/tasks/rod_pick/rollout/rollout_diffusion_policy.py` |
| `scripts/scripts/rollout/run_eval_batched.sh` | removed |
| `scripts/scripts/rollout/run_rollout_seeds.sh` | `real2sim/tasks/rod_pick/rollout/run_rollout_seeds.sh` |
| `scripts/scripts/rollout/summarize_rollouts.py` | `real2sim/tasks/rod_pick/rollout/summarize_rollouts.py` |
| `scripts/scripts/usd/make_rigid_mimic_usd.py` | `real2sim/tools/make_rigid_mimic_usd.py` |
| `scripts/scripts/video/compose_all_policy_vs_real.sh` | `real2sim/tasks/rod_pick/video/compose_all_policy_vs_real.sh` |
| `scripts/scripts/video/compose_policy_vs_real.sh` | `real2sim/tasks/rod_pick/video/compose_policy_vs_real.sh` |
| `scripts/scripts/video/compose_replay.sh` | `real2sim/tasks/rod_pick/video/compose_replay.sh` |
| `scripts/scripts/view_env.py` | `real2sim/tools/view_env.py` |

</details>
