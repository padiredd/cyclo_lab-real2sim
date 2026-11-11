# common: the shared simulation library

Imported by every task (`from real2sim.common.scene import PickCubeScene`); nothing here is run directly.
Changing a module here changes every task, so check with `python3 real2sim/tests/test_static.py` and a short collection
of each task (an A/B against the previous commit with the same seed should give identical `obs.npz`).

| module | what it provides |
|---|---|
| `env.py` | `build_env_cfg()`: the ROBOTIS FFW tabletop env (`Cyclo-Reach-FFW-BG2-v0`) set up for 15 Hz absolute joint control of both arms and grippers, start-pose overrides, per-env lights, wrist cameras |
| `scene.py` | `PickCubeScene`: robot (BG2 or SG2, CAD gripper, Rev 1 pads), table (height), block, board, head camera, randomizers; reset, observations in the real data layout, joint targets, step |
| `object_scene.py` | `ObjectTrayScene(PickCubeScene)`: the same scene with an object (cup, can or bottle with its screw cap) and a tray; base of the cup-basket and can-tray tasks |
| `collect_config.py` | every number of the scene and the block pick (block, sampling, grasp, timings, gripper, IK, cameras, success rule, randomization configs), each with its real-data source |
| `arm_ik.py` | `ArmIK`: fingertip-frame damped-least-squares IK for one arm (joint3 locked), posture pull, joint limits |
| `grasp_planner.py` | `GraspPlanner`: the scripted reach / approach / close / hold / lift planner (batched) |
| `recorder.py` | `EpisodeRecorder`: per-env buffers -> `obs.npz`, camera mp4s, `meta.json` |
| `sampling.py` | block placement sampling (area, reach profile, rings, yaw) |
| `cameras.py` | the real SG2 wrist and head cameras in sim (mounts, lens, calibration) |
| `cli.py` | `--real_setup` preset (SG2 + CAD gripper + calibrated wrist cameras + 29.25 in table + board) |
| `arm_clearance.py`, `penetration.py` | per-tick checks: closest left-right arm distance; gripper meshes inside an object |
| `randomization/` | domain randomization: `scene_rand.py` (table, lights, cameras, block look, backdrop), dr2 (`start_pose`, `motion_noise`, `spot_lights`, `dr2_config`); see its README |
| `cap/` | code-as-policy runtime: `skills.py` (the API programs call), `program.py` (sandboxed loading, parameters), `scheduler.py`, `noise.py`; see its README |
| `policy/` | `diffusion_model.py` (LeRobot diffusion policy loader), `sampler.py` (`DDIMSampler`: DDPM/DDIM action chunks, state joint order) |
