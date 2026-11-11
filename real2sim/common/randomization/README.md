# dr2: second round of randomization for the top-down block pick (2026-10-31)

User plan (agreed 2026-10-31):

| # | what | where | code |
|---|---|---|---|
| 1 | very slight start-pose change | collection | `start_pose.py`, `StartPoseRandConfig` |
| 2 | noise in the joint + gripper **readings** | training | (training hook, not here: 1 deg joints + ~0.015 gripper, one offset per sample + small per-frame jitter) |
| 2b | gripper open / close commands per episode | collection | `start_pose.py`, `GripperCmdRandConfig` |
| 2c | arm pushed off course in reach/approach, recorded action = the clean correction | collection | `motion_noise.py`, `MotionNoiseConfig` |
| 3 | table height -2 .. +2 cm | collection, one height per part | `collect.py --table_dz`, `TABLE_DZ_PARTS` |
| 4 | more lighting change + light pools on the table | collection | `spot_lights.py`, `SpotLightConfig`, `DR2_LIGHTS` |
| 5 | very slight camera pose change | collection | existing `CameraRandomizer`, `DR2_CAMERAS` (wrist rot 1.5 deg) |

Always together with the varied timing (`--rand_traj`, the fix for the fixed-clock grasp) and the block area x 0.28-0.48.
Backdrop / table texture / block colour DR are NOT part of dr2 (not asked); add `--surroundings --rand_table --rand_cube` if wanted.

## Numbers and why

- **Start pose**: yaml + uniform +-2 deg on arm joints 1, 2, 4, 5, 6, 7 of both arms (joint3 never moves on the real robot);
  10 % of episodes exactly at the yaml. The real first frames spread +-0.2-0.5 rad (10-30 deg) around the yaml
  (`REAL_DATA_FINDINGS.md`), so this is "very slight" as asked. The idle right arm is offset too (visible in the head and
  right wrist cameras).
- **Gripper commands**: open 0.157-0.258 (0.157 = real demos, 0.258 = yaml; 0 = fully open), close 0.75-0.83 (real median
  0.79). The episode starts at its own open value. Success uses the episode's close value.
- **Motion pushes**: during REACH and APPROACH only; never while closing, holding or lifting. Per tick Gaussian jitter
  0.5 deg on the 6 moving joints; 1-2 nudges per episode, each a raised-cosine bump 0.4-1.0 s long along a random
  joint-space direction whose largest joint peaks at 2-3 deg, ending >= 0.3 s before the planned approach ends.
  The IK re-solves from the measured joints each tick, so `action` (the clean IK target) is the correction toward the plan
  and only the executed command (`scene.exec_offset`) carries the push. The push is saved per tick as `exec_push` in obs.npz.
- **Table**: parts at -2, -1, 0, +1, +2 cm on top of `--table_in 29.25` (`TABLE_DZ_PARTS`). A per-episode height would need
  a movable table in every env; per part is the same spread for no physics risk.
- **Lights**: ceiling lights p_nominal 0.1 (was 0.2), shift +-0.8 m (0.6), height 2.2-3.4 m (2.4-3.2), intensity 0.3-2.0x
  (0.4-1.6), dome 0.5-1.6x (0.6-1.4). Plus 0-3 spotlights per env aimed at the table around the work area, 0.6-1.6 m away,
  tilted 0-35 deg, cone 8-25 deg half angle, edge softness 0.05-0.6, bulb 1-6 cm, brightness 0.3-1.5 of the main ceiling
  light's irradiance, 3000-6500 K.
- **Cameras**: wrist +-5 mm / +-1.5 deg (was 1.0), head +-15 mm / +-2 deg, FOV +-3 %, 20 % nominal.

## Files touched outside this folder

- `collect.py`: flags `--start_pose_rand --gripper_rand --motion_noise --spot_lights --table_dz --dr2`; per-batch sampling,
  exec push, `exec_push` array, `meta.json` keys `start_pose` / `motion_noise`, `index.json` key `dr2`; success uses the
  per-env close command.
- `scene.py`: `reset(..., joint_offsets=None)`; `set_arm_exec_offset()`; `step()` sends `targets + exec_offset`.
- `grasp_planner.py`: per-env `grip_open` / `grip_close` (defaults = GraspConfig, so old runs are unchanged).

## Usage

    real2sim/run.sh --gpu <gpu> real2sim/tasks/block_pick/collect.py --name <name> --episodes 100 --num_envs 16 --seed <s> \
      --real_setup --area 0.28 0.48 0.065 0.315 --dr2 --table_dz <dz>

## Change log
- 2026-10-31 19:40 UTC: folder created; config, start pose / gripper sampler, motion noise, spotlights, collect.py wiring.
  Previews: dr2_preview_dz{-0.02,0.0,0.02} (16 eps each, failures kept) on GPUs 3/5/4.
- 2026-10-31 20:30 UTC: preview results (`check_preview.py`), 16 eps per table height, failures kept:
  | table | success | push-induced TCP deviation p95 (median ep) / max | exec push max | over-exposed px (head / wrist, max) |
  |---|---|---|---|---|
  | -2 cm | 16/16 | 1.92 / 6.93 cm | 3.85 deg | 2.0 % / 4.5 % |
  |  0 cm | 16/16 | 1.80 / 5.42 cm | 3.63 deg | 1.8 % / 3.2 % |
  | +2 cm | 16/16 | 1.98 / 5.51 cm | 3.66 deg | 2.1 % / 2.5 % |
  Reference (varied-timing set, no pushes): 0.70 / 2.19 cm, 0 % over-exposed. Recorded action vs push during nudges:
  cosine(action - state, push) = -0.66 median (every episode negative), i.e. the labels point back against the push.
  Start offsets |max| 2.0 deg, gripper open 0.157-0.256, close 0.753-0.829, nudges 1-2, spots 0-3 as configured.
  Video: dr2/videos/dr2_preview_8eps.mp4 (8 eps, head + both wrists, labelled), frames dr2/videos/dr2_preview_sheet.jpg.
  Note: on the dark glossy table the spot pools look similar to the ceiling glare spots; make them larger/brighter if
  they should stand out more (SpotLightConfig.cone_deg / brightness).
- 2026-10-31 21:35 UTC: per-change clips (`make_clips.sh` -> `videos/clips/`): pushes (half speed, PUSH label), 0-3 spots,
  table -2/0/+2, start pose + camera flicker, gripper open 0.157 vs 0.256. Review page `videos/index.html`, published as a
  private artifact https://claude.ai/artifact/DWm3jPyVYTVXtVEWAHhLuL
- 2026-10-31 21:50 UTC: per-tick jitter REMOVED (`MotionNoiseConfig.jitter_deg` 0.5 -> 0; user: jittery arms = bad data).
  It made the arm + wrist cams shake: fingertip high-frequency wobble 4.7 mm vs 0.15 mm in the clean set. Old previews
  deleted, re-collected with the same seeds (same cubes / lights / start poses / nudges):
  | table | success | wobble | push dev p95 (median ep) / max |
  |---|---|---|---|
  | -2 cm | 16/16 | 0.70 mm | 1.49 / 6.06 cm |
  |  0 cm | 16/16 | 0.55 mm | 1.26 / 4.28 cm |
  | +2 cm | 16/16 | 0.61 mm | 1.69 / 5.63 cm |
  Clean reference: 0.15 mm, 0.65 / 2.27 cm. The remaining wobble is the nudges' own curve (0.4 s bumps). Videos and clips
  rebuilt (`make_clips.sh` now also builds dr2_preview_8eps.mp4 and reads push windows from meta.json); page republished.
- 2026-10-31 22:05 UTC: still jittery after removing the jitter -> the nudges themselves were too fast (0.4 s bump = 2.8 deg in
  2 ticks; the PD drive overshot ~2 deg and rang ~0.5 s). `nudge_s` 0.4-1.0 -> 1.0-2.0 s. Re-collected (same seeds):
  | table | success | wobble in push / outside | push dev p95 / max | action vs push cosine |
  |---|---|---|---|---|
  | -2 cm | 16/16 | 0.82 / 0.22 mm | 2.86 / 5.80 cm | -0.95 |
  |  0 cm | 16/16 | 0.90 / 0.22 mm | 2.30 / 4.63 cm | -0.97 |
  | +2 cm | 16/16 | 0.84 / 0.23 mm | 2.38 / 7.03 cm | -0.93 |
  Clean: 0.16 mm, 0.65 / 2.27 cm. (Fast nudges were 2.87 mm in push.) The in-push number is the push's own smooth curve;
  joint speed rises and falls once per push with no sign flips. Videos rebuilt, page republished.
- 2026-10-31 22:20 UTC: sim_demos cleanup (user: remove sets not used to train). Deleted previews/tests (can_grasp_*,
  can_tray_preview, cup_*, pick_cube_*_preview, pick_cube_dr2_smoke, rev1pads/rg tests) and the part folders of the three
  merged 500 sets (topdown_25cm_p1-p4, 25cm_dr_p1-p2, 20x25_rt_p1-p2; the _500 sets are full copies). Reference set for
  check_preview is now pick_cube_topdown_20x25_rt_500. 27 GB -> 15 GB.
- 2026-11-01 00:20 UTC: full-region preview for the 10K plan (user: whole left-arm region, dr2, NO backdrop/table/block
  look DR, wider light intensity). Region sampler --reach_profile=-45:0.425,-35:0.45,-25:0.48,-15:0.49 with --area 0.275
  0.50 -0.08 0.64 (needs the = form: the value starts with "-"). Lights: ceiling 0.15-3.0x, dome 0.3-2.0x, spots 0.2-2.0;
  but independent per-light draws barely changed the scene (head mean 123-170) and the dome (one shared light) sets most
  of the brightness -> new LightRandConfig.shared_level (one log-uniform level per episode for both ceiling lights,
  x0.7-1.4 each) and dome_level (log-uniform per reset/batch, 0.2-2.5). Preview region_dr2_preview_dz{-0.02,-0.01,0.0,0.02}
  (2 batches each, GPUs 3/0/4/5): 128/128 ok, head-camera mean 84-174, overexposed max 4.2 % head / 8.4 % wrist.
  Video videos/region_dr2_preview_8eps.mp4, map head_cam_region/head_cam_region_region_dr2_preview.png.
