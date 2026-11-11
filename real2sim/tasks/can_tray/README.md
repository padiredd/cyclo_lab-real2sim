# Object in tray (left arm)

The left hand picks up an object (the blue cup by default, or a full Pepsi 7.5 oz can with `--object can`) with the
block-style grasp, carries it to a woven tray on its right, sets it upright inside the tray, and returns home. Demos are
made by a scripted planner (`place_planner.py`). Status: collector verified (8/8 preview episodes upright in the tray);
no large dataset or policy yet. The object-and-tray scene it built became the base of the cup-to-basket task
(`real2sim/common/object_scene.py`). Notes and change log: [HISTORY.md](HISTORY.md).

## Commands (repo root; GPU 4 or 5)

```bash
real2sim/run.sh --gpu 5 real2sim/tasks/can_tray/collect_can_tray.py --name can_tray_preview --episodes 8 --num_envs 8 \
    --keep_failed --max_batches 1 [--object can]
real2sim/tools/make_preview.sh data_local/sim_demos/can_tray_preview can_tray_preview 0 1 2 3   # host, needs ffmpeg
```

Output: `data_local/sim_demos/<name>/` in the same layout as every other task (convert with `real2sim/tools/to_lerobot.py`).

## Code

| file | role |
|---|---|
| `collect_can_tray.py` | collector: batches of envs, success = object upright on the tray floor inside its walls |
| `place_planner.py` | `CanPlacePlanner`: grasp, lift, straighten the object in the hand, carry, lower, release, retreat, home |
| `can_tray_config.py` | placement, grasp and success settings (object dimensions: `real2sim/assets/objects/object_specs.py`) |
| `trace_episode.py` | per-phase trace of a recorded episode (object tilt, height, offset from the hand, gripper) |
| `real2sim/assets/objects/` | can, cup, tray (and bottle) USD builders and textures |
